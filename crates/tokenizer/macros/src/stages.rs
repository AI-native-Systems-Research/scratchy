// SPDX-License-Identifier: Apache-2.0
//! The compiler's driver for one `tokenizer.json`: the stages around the model, each written
//! as the type that is that stage, and the model, which is compiled: read as a grammar
//! ([`crate::grammar`]), written as a program ([`crate::lower`]), transformed
//! ([`crate::opt`]) and printed ([`crate::print`]).

use serde_json::Value;

use crate::HOME;
use crate::dfa;
use crate::emit::{Blobs, le, quote, set};
use crate::grammar::Grammar;
use crate::maps::Near;
use crate::passes::{derive, number, prove};
use crate::text::Text;
use crate::{lower, machine, opt, print, profile};

/// Why there is no tokenizer.
pub enum Fail {
    /// The file is not a `tokenizer.json` this can read at all.
    File(String),
    /// The file names a stage this crate does not have: the path the stage would be at. The
    /// expansion names it, so the compiler reports a type it cannot find.
    Stage(String),
}

impl From<String> for Fail {
    fn from(why: String) -> Self {
        Fail::File(why)
    }
}

impl From<&str> for Fail {
    fn from(why: &str) -> Self {
        Fail::File(why.to_string())
    }
}

/// A stage this crate does not have, as the path it would be at.
pub fn missing(stanza: &str, name: &str) -> Fail {
    let name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    Fail::Stage(format!("{HOME}::{stanza}::{name}"))
}

pub struct Stages {
    pub normalizer: String,
    pub pre_tokenizer: String,
    pub model: String,
    pub decoder: String,
    /// The fields of the `Pipeline`.
    pub fields: String,
}

/// What a `ByteLevel` pre-tokenizer splits on when it splits (`use_regex`).
use bitcannon::regexes::GPT2;

/// The program that finds `pattern`'s matches, if it is one a program is written for.
fn program(pattern: &str) -> &'static str {
    use bitcannon::regexes::{CL100K, KIMI_K2, O200K, QWEN35, TEKKEN};
    let qwen = CL100K.replace(r"\p{N}{1,3}", r"\p{N}");
    match pattern {
        GPT2 => "Walked",
        CL100K => "Cl100k",
        QWEN35 => "Qwen35",
        O200K => "O200k",
        TEKKEN => "Tekken",
        KIMI_K2 => "Kimi",
        _ if pattern == qwen => "Qwen",
        _ => "Walked",
    }
}

pub fn kind(stanza: &Value) -> &str {
    stanza["type"].as_str().unwrap_or("None")
}

pub fn flag(stanza: &Value, key: &str) -> bool {
    stanza[key].as_bool().unwrap_or(false)
}

/// A pre-tokenizer: its type, the expression of that type, and whether its words are bytes.
fn pre_tokenizer(stanza: &Value, blobs: &mut Blobs) -> Result<(String, String, bool), Fail> {
    let home = format!("{HOME}::pre_tokenizer");
    let mut split_regex = |pattern: &str, behavior: &str| -> Result<(String, String), Fail> {
        let (patterns, gives_back) = dfa::split_patterns(pattern);
        let table = dfa::compile(&patterns)?;
        let mut words = dfa::words(&table, &gives_back);
        // As many entries as a power of two, so that an entry is read by a number that is cut
        // to the table and cannot be outside it.
        words.table.resize(words.table.len().next_power_of_two(), 0);
        let (entries, rows) = (words.table.len(), blobs.bytes(le(&words.table)));
        let name = format!("Split{}", blobs.0.len());
        let scan = crate::scanner::scan(&patterns, &gives_back, &home);
        let starts = crate::scanner::stream(&patterns, &gives_back);
        let (dfa, patterns) = (blobs.dfa(&table), blobs.u32s(&words.patterns));
        let item = format!(
            "pub struct {name};
            impl {home}::Pattern for {name} {{
                type Program = {home}::{program};
                const STARTS: bool = {starts_known};
                #[inline(always)]
                fn stream<G: FnMut(usize, usize, u64)>(text: &[u8], from: usize, mut give: G) -> usize {{
                    use {home}::bits;
                    {all_starts}
                }}
                const SCANS: bool = {scans};
                #[inline(always)]
                fn scan(text: &[u8], at: usize) -> Option<usize> {{
                    {scan}
                }}
                const DFA: &'static {HOME}::tables::Dfa = &{dfa};
                const START: u32 = {start};
                const LAST_MATCH: u32 = {last_match};
                const PATTERNS: {HOME}::tables::U32s = {patterns};
                const STARTS_FROM: u32 = {starts};
                const ONE_BACK_FROM: u32 = {one_back};
                const BACK_FROM: u32 = {back};
                const ENDED_FROM: u32 = {ended};
                const CAREFUL_FROM: u32 = {careful};
                const GIVES_BACK: &'static [bool] = &{gives_back:?};
                #[inline(always)]
                fn next(state: u32, byte: u8) -> u32 {{
                    const CLASSES: [u8; 256] = {classes:?};
                    let rows = {rows};
                    let at = ((state as usize + CLASSES[byte as usize] as usize) & {mask}) * 4;
                    u32::from_le_bytes([rows[at], rows[at + 1], rows[at + 2], rows[at + 3]])
                }}
            }}
            ",
            program = program(pattern),
            starts_known = starts.is_some(),
            all_starts = starts.as_deref().unwrap_or("let _ = (text, &mut give, bits); from"),
            scans = scan.is_some(),
            scan = scan.as_deref().unwrap_or("let _ = (text, at); None"),
            start = words.start,
            last_match = words.last_match,
            starts = words.starts_from,
            one_back = words.one_back_from,
            back = words.back_from,
            ended = words.ended_from,
            careful = words.careful_from,
            classes = table.classes,
            mask = entries - 1,
        );
        blobs.1 += &item;
        Ok((
            format!("{home}::SplitRegex<{name}, {home}::{behavior}>"),
            format!("{home}::SplitRegex::NEW"),
        ))
    };
    if stanza.is_null() {
        return Ok((format!("{home}::Whole"), format!("{home}::Whole"), false));
    }
    let byte_level = (format!("{home}::ByteLevel"), format!("{home}::ByteLevel"));
    let then = |a: (String, String), b: (String, String)| {
        (
            format!("{home}::Then<{}, {}>", a.0, b.0),
            format!("{home}::Then({}, {})", a.1, b.1),
        )
    };
    let behavior = stanza["behavior"].as_str().unwrap_or("NoBehavior");
    let (stage, bytes) = match kind(stanza) {
        "Sequence" => {
            let mut stages = stanza["pretokenizers"].as_array().into_iter().flatten();
            let first = stages.next().ok_or("an empty pre-tokenizer Sequence")?;
            let (ty, value, mut bytes) = pre_tokenizer(first, blobs)?;
            let mut all = (ty, value);
            for stage in stages {
                let (ty, value, more) = pre_tokenizer(stage, blobs)?;
                all = then(all, (ty, value));
                bytes |= more;
            }
            (all, bytes)
        }
        "Split" if flag(stanza, "invert") => return Err(missing("pre_tokenizer", "SplitInverted")),
        "Split" => match (&stanza["pattern"]["String"], &stanza["pattern"]["Regex"]) {
            (Value::String(on), _) => (
                (
                    {
                        let name = format!("Literal{}", blobs.1.len());
                        blobs.1 += &format!(
                            "pub struct {name};
                            impl {home}::Literal for {name} {{
                                const ON: &'static str = {};
                            }}
                            ",
                            quote(on)
                        );
                        format!("{home}::SplitLiteral<{name}, {home}::{behavior}>")
                    },
                    format!("{home}::SplitLiteral::NEW"),
                ),
                false,
            ),
            (_, Value::String(pattern)) => (split_regex(pattern, behavior)?, false),
            _ => return Err("a Split with no pattern".into()),
        },
        "ByteLevel" if flag(stanza, "add_prefix_space") => {
            return Err(missing("pre_tokenizer", "ByteLevelWithPrefixSpace"));
        }
        "ByteLevel" if flag(stanza, "use_regex") => {
            (then(split_regex(GPT2, "Isolated")?, byte_level), true)
        }
        "ByteLevel" => (byte_level, true),
        "Digits" if flag(stanza, "individual_digits") => (
            (
                format!("{home}::IndividualDigits"),
                format!("{home}::IndividualDigits"),
            ),
            false,
        ),
        other => return Err(missing("pre_tokenizer", other)),
    };
    Ok((stage.0, stage.1, bytes))
}

fn normalizer(stanza: &Value) -> Result<(String, String), Fail> {
    let home = format!("{HOME}::normalizer");
    Ok(match kind(stanza) {
        _ if stanza.is_null() => (format!("{home}::Identity"), format!("{home}::Identity")),
        // What it replaces is written by `stages`, which may turn it around.
        "Replace" if !stanza["pattern"]["String"].is_string() => {
            return Err(missing("normalizer", "ReplaceRegex"));
        }
        "Replace" if !stanza["content"].is_string() => {
            return Err("a Replace with no content".into());
        }
        "Replace" => (
            format!("{home}::Replace<Replaced>"),
            format!("{home}::Replace::NEW"),
        ),
        // A unit stage is written by its name: one this crate has (`NFC`) is found, and one it
        // has not is the compiler's to report.
        other => {
            let Fail::Stage(path) = missing("normalizer", other) else {
                unreachable!("`missing` is a stage")
            };
            (path.clone(), path)
        }
    })
}

/// A decoder: its type, and what it replaces in every token before the tokens are joined.
fn decoder(stanza: &Value) -> Result<(String, Vec<(String, String)>), Fail> {
    let home = format!("{HOME}::decoder");
    match kind(stanza) {
        "ByteLevel" => Ok((format!("{home}::ByteLevel"), Vec::new())),
        "Sequence" => {
            let stages: Vec<&Value> = stanza["decoders"]
                .as_array()
                .into_iter()
                .flatten()
                .collect();
            let Some((fallback, replaces)) = stages
                .split_last()
                .filter(|(last, _)| kind(last) == "Fuse")
                .and_then(|(_, before)| before.split_last())
                .filter(|(fallback, _)| kind(fallback) == "ByteFallback")
            else {
                let odd = stages
                    .iter()
                    .map(|s| kind(s))
                    .find(|k| !matches!(*k, "Replace" | "ByteFallback" | "Fuse"));
                return Err(missing("decoder", odd.unwrap_or("Sequence")));
            };
            let _ = fallback;
            let mut pairs = Vec::new();
            for replace in replaces {
                let (Value::String(from), Some(to), "Replace") = (
                    &replace["pattern"]["String"],
                    replace["content"].as_str(),
                    kind(replace),
                ) else {
                    return Err(missing("decoder", kind(replace)));
                };
                pairs.push((from.clone(), to.to_string()));
            }
            Ok((format!("{home}::ByteFallback"), pairs))
        }
        other => Err(missing("decoder", other)),
    }
}

/// The ids a post-processor puts before and after a text.
fn frame(stanza: &Value) -> Result<(Vec<u32>, Vec<u32>), Fail> {
    match kind(stanza) {
        _ if stanza.is_null() => Ok(Default::default()),
        "ByteLevel" => Ok(Default::default()),
        "Sequence" => {
            let mut found = (Vec::new(), Vec::new());
            for stage in stanza["processors"].as_array().into_iter().flatten() {
                let (prefix, suffix) = frame(stage)?;
                found.0.extend(prefix);
                found.1.extend(suffix);
            }
            Ok(found)
        }
        "TemplateProcessing" => {
            let mut sides = (Vec::new(), Vec::new());
            let mut after_text = false;
            for part in stanza["single"].as_array().into_iter().flatten() {
                if !part["Sequence"].is_null() {
                    after_text = true;
                    continue;
                }
                let name = part["SpecialToken"]["id"]
                    .as_str()
                    .ok_or("a template part that is neither a Sequence nor a SpecialToken")?;
                let ids = stanza["special_tokens"][name]["ids"]
                    .as_array()
                    .ok_or_else(|| format!("the template's {name} has no ids"))?;
                let side = if after_text {
                    &mut sides.1
                } else {
                    &mut sides.0
                };
                side.extend(ids.iter().filter_map(|id| id.as_u64()).map(|id| id as u32));
            }
            Ok(sides)
        }
        other => Err(missing("post_processor", other)),
    }
}

struct AddedToken {
    content: String,
    id: u32,
    special: bool,
    lstrip: bool,
    rstrip: bool,
}

fn added_tokens(doc: &Value, normalized_is_raw: bool) -> Result<Vec<AddedToken>, Fail> {
    let mut tokens = Vec::new();
    for token in doc["added_tokens"].as_array().into_iter().flatten() {
        if flag(token, "single_word") {
            return Err(missing("added_tokens", "SingleWord"));
        }
        // A `normalized` token is looked for in the normalized text, which is the text itself
        // only where nothing normalizes.
        if flag(token, "normalized") && !normalized_is_raw {
            return Err(missing("added_tokens", "Normalized"));
        }
        tokens.push(AddedToken {
            content: token["content"]
                .as_str()
                .ok_or("an added token with no content")?
                .into(),
            id: token["id"].as_u64().ok_or("an added token with no id")? as u32,
            special: flag(token, "special"),
            lstrip: flag(token, "lstrip"),
            rstrip: flag(token, "rstrip"),
        });
    }
    // The longer first: the automaton takes the first pattern that matches.
    tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
    Ok(tokens)
}

pub fn stages(doc: &Value, profile: Option<&str>, blobs: &mut Blobs) -> Result<Stages, Fail> {
    let model = &doc["model"];
    let (normalizer_type, normalizer) = normalizer(&doc["normalizer"])?;
    // A split on what the normalizer has just replaced with something else finds nothing:
    // the text is one word, as it is with no pre-tokenizer.
    let split_on = doc["pre_tokenizer"]["pattern"]["String"].as_str();
    let replaced = doc["normalizer"]["pattern"]["String"].as_str();
    let with = doc["normalizer"]["content"].as_str();
    let never_splits = kind(&doc["pre_tokenizer"]) == "Split"
        && kind(&doc["normalizer"]) == "Replace"
        && !flag(&doc["pre_tokenizer"], "invert")
        && matches!(
            (split_on, replaced, with),
            (Some(on), Some(replaced), Some(with)) if !on.is_empty() && on == replaced && !with.contains(on)
        );
    let pre_stanza = if never_splits {
        &Value::Null
    } else {
        &doc["pre_tokenizer"]
    };
    let (pre_type, pre, byte_level) = pre_tokenizer(pre_stanza, blobs)?;
    // A normalizer that writes one character for one ASCII character (`▁` for a space), before
    // a model of characters that takes the text as one word: the model is built as if its
    // tokens were spelled with the ASCII character, and reads the text as it came, with no
    // copy of it made. What the normalizer does instead is the reverse, to a text that has
    // the other character written out in it, which few do. Every table that is read by a
    // token's text is built from that spelling, so the two give the same tokens; a token with
    // the ASCII character in it was one no text could be, and still is.
    let one = |text: Option<&str>| {
        let mut characters = text?.chars();
        characters.next().filter(|_| characters.next().is_none())
    };
    let spelled_with: Option<(char, char)> = one(replaced).zip(one(with)).filter(|(from, to)| {
        kind(&doc["normalizer"]) == "Replace"
            && from.is_ascii()
            && from != to
            && !byte_level
            && pre_type.ends_with("::Whole")
            && !flag(model, "ignore_merges")
            && model["vocab"][to.to_string()].is_u64()
    });
    if let ("Replace", Some(replaced), Some(with)) = (kind(&doc["normalizer"]), replaced, with) {
        let (from, to) = match spelled_with {
            Some((from, to)) => (to.to_string(), from.to_string()),
            None => (replaced.to_string(), with.to_string()),
        };
        blobs.1 += &format!(
            "pub struct Replaced;
            impl {HOME}::normalizer::Replacement for Replaced {{
                const FROM: &'static str = {};
                const TO: &'static str = {};
            }}
            ",
            quote(&from),
            quote(&to)
        );
    }
    let (decoder_type, replaces) = decoder(&doc["decoder"])?;
    let (prefix, suffix) = frame(&doc["post_processor"])?;
    let added = added_tokens(doc, doc["normalizer"].is_null())?;

    // The model: its grammar, through the passes, to its code.
    let splits = !pre_type.ends_with("::Whole");
    let ids = added.iter().map(|token| token.id);
    let grammar = Grammar::read(model, ids, (byte_level, splits), spelled_with)?;
    let derived = derive::derive(&grammar);
    let numbers = number::number(&grammar, &derived);
    let joins = prove::joins(&grammar, &derived);
    let words = match profile {
        Some(sample) => Some(profile::words(pre_stanza, sample)?),
        None => None,
    };
    let text = match &words {
        Some(words) => Text::measured(words, (&grammar, &derived, &numbers), joins.as_ref()),
        None => Text::assumed(&grammar, &derived, joins.as_ref()),
    };
    // The text where some of its cuts are missed.
    let missing = |missed: &[(u32, u32)]| match (&words, &joins) {
        (Some(words), Some(joins)) if !missed.is_empty() => {
            Some(text.missing(words, (&grammar, &derived), joins, missed))
        }
        _ => None,
    };
    let turn = text.turns.second;
    let lowered = |near: Near| lower::lower(&grammar, &derived, &numbers, (near, turn));
    let program = opt::optimize(
        &lowered,
        (&grammar, &derived, &numbers, joins.as_ref()),
        &machine::host(),
        &text,
        &missing,
    );
    let items = print::model(&program, grammar.byte_level, blobs);
    blobs.1 += &items;
    let (model_type, model) = ("Model".to_string(), "Model".to_string());
    let (ids, vocab) = (grammar.ids, &grammar.vocab);

    // What each id decodes to. An added token's text is its own, whatever the vocab says of
    // its id; a byte-level token that is not in the alphabet is its text as it is written.
    let mut names: Vec<Option<&str>> = vec![None; ids];
    for (token, id) in vocab {
        names[*id as usize] = Some(token);
    }
    for token in &added {
        names[token.id as usize] = Some(&token.content);
    }
    let mut raw = vec![0u8; ids.div_ceil(8)];
    let mut special = vec![0u8; ids.div_ceil(8)];
    let mut decoded = Vec::with_capacity(ids);
    for (id, name) in names.iter().enumerate() {
        let Some(name) = name else {
            decoded.push(Vec::new());
            continue;
        };
        if byte_level {
            decoded.push(
                grammar
                    .spell(name)
                    .unwrap_or_else(|| name.as_bytes().to_vec()),
            );
            continue;
        }
        let mut text = name.to_string();
        for (from, to) in &replaces {
            text = text.replace(from, to);
        }
        let byte = (text.len() == 6 && text.starts_with("<0x") && text.ends_with('>'))
            .then(|| u8::from_str_radix(&text[3..5], 16).ok())
            .flatten();
        match byte {
            Some(byte) => {
                set(&mut raw, id as u32);
                decoded.push(vec![byte]);
            }
            None => decoded.push(text.into_bytes()),
        }
    }
    for token in added.iter().filter(|token| token.special) {
        set(&mut special, token.id);
    }

    let patterns: Vec<String> = added
        .iter()
        .map(|t| regex_syntax::escape(&t.content))
        .collect();
    let added_dfa = dfa::compile(&patterns)?;
    // The bytes tokens start with, written out as what a byte is compared to.
    let mut firsts: Vec<u8> = added
        .iter()
        .filter_map(|t| t.content.bytes().next())
        .collect();
    firsts.sort_unstable();
    firsts.dedup();
    let first = match firsts.len() {
        1..=16 => {
            let compares: Vec<String> =
                firsts.iter().map(|byte| format!("(a == {byte})")).collect();
            compares.join(" | ")
        }
        _ => "true".to_string(),
    };
    // A bit for each two bytes a token starts with, the first byte the low one: all of the
    // bits of its byte for a token of one byte, which may be followed by any byte or by none.
    let mut pairs = vec![0u8; 1 << 13];
    for token in &added {
        let mut bytes = token.content.bytes();
        let Some(first) = bytes.next() else { continue };
        let seconds = bytes.next().map_or(0..=255, |second| second..=second);
        for second in seconds {
            let pair = first as usize | (second as usize) << 8;
            pairs[pair >> 3] |= 1 << (pair & 7);
        }
    }
    let pairs = blobs.bits(&pairs);
    let added_tokens: String = added
        .iter()
        .map(|t| {
            format!(
                "{HOME}::added_tokens::AddedToken {{ content: {}, id: {}, special: {}, lstrip: {}, rstrip: {} }}, ",
                quote(&t.content),
                t.id,
                t.special,
                t.lstrip,
                t.rstrip
            )
        })
        .collect();

    let added_dfa = blobs.dfa(&added_dfa);
    blobs.1 += &format!(
        "pub struct AddedTokens;
        impl {HOME}::added_tokens::AddedTokens for AddedTokens {{
            const DFA: &'static {HOME}::tables::Dfa = &{added_dfa};
            #[inline(always)]
            fn maybe(block: &[u8; 64]) -> u64 {{
                let mut maybe = [0u8; 64];
                for at in 0..62 {{
                    let a = block[at];
                    maybe[at] = ({first}) as u8;
                }}
                {HOME}::pre_tokenizer::bits(&maybe)
            }}
            const PAIRS: {HOME}::tables::Bits = {pairs};
            const TOKENS: &'static [{HOME}::added_tokens::AddedToken] = &[{added_tokens}];
        }}
        "
    );
    let vocabulary = format!(
        "pub struct Vocabulary;
        impl {HOME}::post_processor::Vocabulary for Vocabulary {{
            const PREFIX: &'static [u32] = &{prefix:?};
            const SUFFIX: &'static [u32] = &{suffix:?};
            const PIECES: {HOME}::tables::Pieces = {};
            const SPECIAL: {HOME}::tables::Bits = {};
            const RAW: {HOME}::tables::Bits = {};
            const TABLES: &'static [&'static [u8]] = &TABLES;
        }}
        ",
        blobs.pieces(&decoded),
        blobs.bits(&special),
        blobs.bits(&raw),
    );
    blobs.1 += &vocabulary;
    let fields = format!(
        "vocabulary: ::core::marker::PhantomData, added: {HOME}::added_tokens::Added::NEW, \
         normalizer: {normalizer}, pre: {pre}, model: {model}, decoder: {decoder_type}",
    );
    Ok(Stages {
        normalizer: normalizer_type,
        pre_tokenizer: pre_type,
        model: model_type,
        decoder: decoder_type,
        fields,
    })
}
