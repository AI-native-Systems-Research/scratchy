// SPDX-License-Identifier: Apache-2.0
//! The stages of one `tokenizer.json`, each written as the type that is that stage.

use std::collections::HashSet;

use scratchy_tokenizer_core::names::{Names, Piece};
use serde_json::Value;

use crate::HOME;
use crate::dfa;
use crate::emit::{Blobs, quote, set};
use crate::grammar::{Alphabet, Grammar, Words};
use crate::passes::{derive, number};
use crate::tables;

/// Why there is no tokenizer.
#[derive(Debug)]
pub enum Fail {
    /// The file is not a `tokenizer.json` this can read at all.
    File(String),
    /// The file names a stage this crate does not have: the path the stage would be at. The
    /// expansion names it, so the compiler reports a type it cannot find.
    Stage(String),
}

impl std::fmt::Display for Fail {
    fn fmt(&self, to: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fail::File(why) => to.write_str(why),
            Fail::Stage(path) => write!(to, "there is no {path}"),
        }
    }
}

impl std::error::Error for Fail {}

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

/// The path a stage is at, or would be if this crate had it.
fn path_of(stanza: &str, name: &str) -> String {
    let name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("{HOME}::{stanza}::{name}")
}

/// A stage this crate does not have.
pub(crate) fn missing(stanza: &str, name: &str) -> Fail {
    Fail::Stage(path_of(stanza, name))
}

pub(crate) struct Stages {
    pub(crate) normalizer: String,
    pub(crate) normalized: String,
    pub(crate) pre_tokenizer: String,
    pub(crate) model: String,
    pub(crate) decoder: String,
    /// The fields of the `Pipeline`.
    pub(crate) fields: String,
}

/// What a `ByteLevel` pre-tokenizer splits on when it splits (`use_regex`): GPT-2's pattern, which
/// `tokenizers` has in its code and no file states.
const BYTE_LEVEL: &str = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub(crate) fn kind(stanza: &Value) -> &str {
    stanza["type"].as_str().unwrap_or("None")
}

pub(crate) fn flag(stanza: &Value, key: &str) -> bool {
    stanza[key].as_bool().unwrap_or(false)
}

/// A pre-tokenizer: its type, the expression of that type, and whether its words are bytes.
fn pre_tokenizer(stanza: &Value, blobs: &mut Blobs) -> Result<(String, String, bool), Fail> {
    let home = format!("{HOME}::pre_tokenizer");
    let mut split_regex = |pattern: &str, behavior: &str| -> Result<(String, String), Fail> {
        let (patterns, gives_back) = dfa::split_patterns(pattern);
        let table = dfa::compile(&patterns)?;
        let words = dfa::words(&table, &gives_back);
        let starts = crate::scanner::stream(&patterns, &gives_back);
        // With no code of its own to find its matches, a text is walked by these rows, one for
        // every byte of it.
        let rows = match starts {
            None => blobs.wide(&words.table),
            Some(_) => blobs.u32s(&words.table),
        };
        let name = format!("Split{}", blobs.items.len());
        let back = blobs.bits(&words.gives_back);
        let item = format!(
            "pub struct {name};
            impl {home}::Pattern for {name} {{
                const STARTS: bool = {starts_known};
                #[inline(always)]
                fn stream<'a, F: {home}::Words<'a>>(whole: &'a str, from: {home}::At, each: &mut F) -> {home}::At {{
                    use {home}::{{Any, Ascii}};
                    #[inline(always)]
                    fn bits(bytes: &[u8; 64]) -> u64 {{ {home}::bits(bytes).into() }}
                    #[inline(always)]
                    fn stream<'a, F: {home}::Words<'a>>(whole: &'a str, from: usize, each: &mut F) -> usize {{
                        let text = whole.as_bytes();
                        {all_starts}
                    }}
                    stream(whole, from.into(), each).into()
                }}
                const ROWS: {HOME}::tables::U32s = {rows};
                const STRIDE: u32 = {stride};
                const CLASSES: &'static [u8; 256] = &{classes:?};
                const START: u32 = {start};
                const LAST_MATCH: u32 = {last_match};
                const GIVES_BACK: {HOME}::tables::Bits = {back};
                const STARTS_FROM: u32 = {starts};
                const ONE_BACK_FROM: u32 = {one_back};
                const BACK_FROM: u32 = {back_from};
                const ENDED_FROM: u32 = {ended};
                const CAREFUL_FROM: u32 = {careful};
            }}
            ",
            starts_known = starts.is_some(),
            all_starts = starts.as_deref().unwrap_or("let _ = (text, each, bits, Any, Ascii); from"),
            start = words.start,
            last_match = words.last_match,
            starts = words.starts_from,
            one_back = words.one_back_from,
            back_from = words.back_from,
            stride = table.stride,
            ended = words.ended_from,
            careful = words.careful_from,
            classes = table.classes,
        );
        blobs.items += &item;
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
    // The one behavior there is of each kind of split.
    let has = |only: &str, split: &str| match behavior == only {
        true => Ok(()),
        false => Err(missing("pre_tokenizer", &format!("{split}{behavior}"))),
    };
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
        // The matches are the words, and what is between them is left out: nothing is, if there
        // is a match everywhere, and then the words are those of a split around the matches.
        "Split" if flag(stanza, "invert") => match stanza["pattern"]["Regex"].as_str() {
            Some(pattern)
                if matches!(behavior, "Removed" | "Isolated")
                    && dfa::leaves_nothing_out(pattern)? =>
            {
                (split_regex(pattern, "Isolated")?, false)
            }
            _ => return Err(missing("pre_tokenizer", "SplitInverted")),
        },
        "Split" => match (&stanza["pattern"]["String"], &stanza["pattern"]["Regex"]) {
            (Value::String(on), _) => (
                (
                    {
                        has("MergedWithPrevious", "SplitLiteral")?;
                        let name = format!("Literal{}", blobs.items.len());
                        blobs.items += &format!(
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
            (_, Value::String(pattern)) => {
                has("Isolated", "SplitRegex")?;
                (split_regex(pattern, behavior)?, false)
            }
            _ => return Err("a Split with no pattern".into()),
        },
        "ByteLevel" if flag(stanza, "add_prefix_space") => {
            return Err(missing("pre_tokenizer", "ByteLevelWithPrefixSpace"));
        }
        "ByteLevel" if flag(stanza, "use_regex") => {
            (then(split_regex(BYTE_LEVEL, "Isolated")?, byte_level), true)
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

/// What a file does to a text by replacing one string with another: a `Replace`, one with a
/// `Prepend` beside it, or a `Metaspace` that does not split, which is the two in one.
struct Rewrite {
    from: String,
    to: String,
    /// What is written before a text, once it is replaced, and which `Before` of the crate's says
    /// where.
    before: Option<(String, &'static str)>,
}

impl Rewrite {
    /// The rewrite `doc` has, if it has one, and whether it is its pre-tokenizer that does it.
    fn read(doc: &Value) -> Result<Option<(Self, bool)>, Fail> {
        let (normalizer, pre_tokenizer) = (&doc["normalizer"], &doc["pre_tokenizer"]);
        if kind(pre_tokenizer) == "Metaspace" {
            if !normalizer.is_null() || pre_tokenizer["split"].as_bool().unwrap_or(true) {
                return Err(missing("pre_tokenizer", "MetaspaceSplit"));
            }
            let to = pre_tokenizer["replacement"]
                .as_str()
                .ok_or("a Metaspace with no replacement")?;
            let scheme = match pre_tokenizer["add_prefix_space"].as_bool() {
                Some(false) => "never",
                _ => pre_tokenizer["prepend_scheme"].as_str().unwrap_or("always"),
            };
            let before = match scheme {
                "always" => Some((to.to_string(), "Without")),
                "first" => Some((to.to_string(), "FirstWithout")),
                _ => None,
            };
            let (from, to) = (" ".to_string(), to.to_string());
            return Ok(Some((Self { from, to, before }, true)));
        }
        let one = std::slice::from_ref(normalizer);
        let stages = match kind(normalizer) {
            "Replace" => one,
            "Sequence" => normalizer["normalizers"]
                .as_array()
                .map_or(one, Vec::as_slice),
            _ => return Ok(None),
        };
        let (mut replace, mut before) = (None, None);
        for stage in stages {
            match kind(stage) {
                "Replace" if replace.is_none() => {
                    let from = stage["pattern"]["String"]
                        .as_str()
                        .ok_or_else(|| missing("normalizer", "ReplaceRegex"))?;
                    let to = stage["content"]
                        .as_str()
                        .ok_or("a Replace with no content")?;
                    before = before.map(|(before, at): (String, _)| (before.replace(from, to), at));
                    replace = Some((from.to_string(), to.to_string()));
                }
                "Prepend" if before.is_none() => {
                    let what = stage["prepend"].as_str().ok_or("a Prepend of nothing")?;
                    before = Some((what.to_string(), "Every"));
                }
                // Each may be a stage there is, and there is none that is them all.
                _ => {
                    let all: Vec<&str> = stages.iter().map(kind).collect();
                    return Err(missing("normalizer", &all.join("Then")));
                }
            }
        }
        let (from, to) = replace.ok_or_else(|| missing("normalizer", "PrependAlone"))?;
        Ok(Some((Self { from, to, before }, false)))
    }

    /// `text`, rewritten as a stretch in the middle of a text is.
    fn of(&self, text: &str) -> String {
        let before = match &self.before {
            Some((before, "Every")) => before,
            _ => "",
        };
        before.to_string() + &text.replace(&self.from, &self.to)
    }
}

fn normalizer(stanza: &Value) -> Result<(String, String), Fail> {
    let home = format!("{HOME}::normalizer");
    let stage = match kind(stanza) {
        _ if stanza.is_null() => "Identity",
        "NFC" => "NFC",
        other => return Err(missing("normalizer", other)),
    };
    Ok((format!("{home}::{stage}"), format!("{home}::{stage}")))
}

/// What a decoder replaces in each token, one after another.
type Replaces = Vec<(String, String)>;

/// A decoder: its type, the expression of that type, and what it replaces in every token before the tokens are joined.
fn decoder(stanza: &Value) -> Result<((String, String), Replaces), Fail> {
    let home = format!("{HOME}::decoder");
    let unit = |name: &str| (format!("{home}::{name}"), format!("{home}::{name}"));
    // A `Strip` after all else: the text without the space it starts with.
    let stages = stanza["decoders"].as_array().map_or(&[][..], Vec::as_slice);
    if let [before @ .., strip] = stages
        && kind(strip) == "Strip"
        && matches!(before, [.., fuse] if kind(fuse) == "Fuse")
        && (
            strip["content"].as_str(),
            strip["start"].as_u64(),
            strip["stop"].as_u64(),
        ) == (Some(" "), Some(1), Some(0))
    {
        let rest = serde_json::json!({ "type": "Sequence", "decoders": before });
        let (inner, replaces) = decoder(&rest)?;
        return Ok((
            (
                format!("{home}::SpaceStripped<{}>", inner.0),
                format!("{home}::SpaceStripped::of({})", inner.1),
            ),
            replaces,
        ));
    }
    match kind(stanza) {
        "ByteLevel" => Ok((unit("ByteLevel"), Vec::new())),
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
            Ok((unit("ByteFallback"), pairs))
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
    /// What it is once normalized, if it is looked for in the normalized text, and that is not
    /// the text itself.
    normalized: Option<String>,
    id: u32,
    special: bool,
    lstrip: bool,
    rstrip: bool,
}

impl AddedToken {
    /// The token as it is in the text it is looked for in.
    fn read(&self) -> &str {
        self.normalized.as_ref().unwrap_or(&self.content)
    }
}

fn added_tokens(doc: &Value, rewrite: Option<&Rewrite>) -> Result<Vec<AddedToken>, Fail> {
    let mut tokens = Vec::new();
    for token in doc["added_tokens"].as_array().into_iter().flatten() {
        if flag(token, "single_word") {
            return Err(missing("added_tokens", "SingleWord"));
        }
        let content = token["content"]
            .as_str()
            .ok_or("an added token with no content")?;
        // Where nothing normalizes, the normalized text is the text itself.
        let normalized = match rewrite {
            _ if !flag(token, "normalized") || doc["normalizer"].is_null() => None,
            // What takes the whitespace beside it takes what the normalizer made of it.
            _ if flag(token, "lstrip") || flag(token, "rstrip") => {
                return Err(missing("added_tokens", "NormalizedStrip"));
            }
            Some(rewrite) => Some(rewrite.of(content)),
            None if content.is_ascii() => Some(content.to_string()),
            None => return Err(missing("added_tokens", "NormalizedToComposed")),
        };
        tokens.push(AddedToken {
            normalized,
            content: content.into(),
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

/// The added tokens `tokens`, as the crate's own constants of them.
fn listed(tokens: &[&AddedToken]) -> String {
    let token = |t: &&AddedToken| {
        format!(
            "{HOME}::added_tokens::AddedToken {{ content: {}, id: {HOME}::units::TokenId::constant::<{}>(), special: {}, lstrip: {}, rstrip: {} }}, ",
            quote(&t.content),
            t.id,
            t.special,
            t.lstrip,
            t.rstrip
        )
    };
    tokens.iter().map(token).collect()
}

/// Writes the type `name`: the search of a text for `tokens`, each as it is read there.
fn looked_for(name: &str, tokens: &[&AddedToken], blobs: &mut Blobs) -> Result<(), Fail> {
    let spelled = || tokens.iter().map(|token| token.read());
    let patterns: Vec<String> = spelled().map(regex_syntax::escape).collect();
    let added_dfa = dfa::compile(&patterns)?;
    // The bytes tokens start with, written out as what a byte is compared to.
    let mut firsts: Vec<u8> = spelled().filter_map(|t| t.bytes().next()).collect();
    firsts.sort_unstable();
    firsts.dedup();
    let first = match firsts.len() {
        1..=16 => {
            let compares: Vec<String> = (firsts.iter())
                .map(|byte| format!("(block[at] == {byte}) as u8"))
                .collect();
            compares.join(" | ")
        }
        // Any byte: there is no 255 in a text.
        _ => "(block[at] != 255) as u8".to_string(),
    };
    // A bit for each two bytes a token starts with, the first byte the low one: all of the
    // bits of its byte for a token of one byte, which may be followed by any byte or by none.
    let mut pairs = vec![0u8; 1 << 13];
    for token in spelled() {
        let mut bytes = token.bytes();
        let Some(first) = bytes.next() else { continue };
        let seconds = bytes.next().map_or(0..=255, |second| second..=second);
        for second in seconds {
            let pair = first as usize | (second as usize) << 8;
            pairs[pair >> 3] |= 1 << (pair & 7);
        }
    }
    let pairs = blobs.bits(&pairs);
    let (dfa, of) = blobs.dfa(&added_dfa);
    blobs.items += &format!(
        "pub struct {name};
        impl {HOME}::added_tokens::AddedTokens for {name} {{
            type Dfa = {dfa};
            const DFA: &'static Self::Dfa = &{of};
            #[inline(always)]
            fn maybe(block: &[u8; 64]) -> {HOME}::units::Marked {{
                let mut maybe = [0u8; 64];
                for at in 0..62 {{
                    maybe[at] = {first};
                }}
                {HOME}::pre_tokenizer::bits(&maybe)
            }}
            const PAIRS: {HOME}::tables::Bits = {pairs};
            const TOKENS: &'static [{HOME}::added_tokens::AddedToken] = &[{tokens}];
        }}
        ",
        tokens = listed(tokens),
    );
    Ok(())
}

pub(crate) fn stages(doc: &Value, blobs: &mut Blobs) -> Result<Stages, Fail> {
    let model = &doc["model"];
    let rewrite = Rewrite::read(doc)?;
    let (normalizer_type, normalizer) = match &rewrite {
        Some(_) => (
            format!("{HOME}::normalizer::Replace<Replaced>"),
            format!("{HOME}::normalizer::Replace::NEW"),
        ),
        None => normalizer(&doc["normalizer"])?,
    };
    // A split on what the normalizer has just replaced with something else finds nothing:
    // the text is one word, as it is with no pre-tokenizer.
    let split_on = doc["pre_tokenizer"]["pattern"]["String"].as_str();
    let never_splits = match (&rewrite, split_on) {
        (Some((_, true)), _) => true,
        (Some((rewrite, false)), Some(on)) => {
            let before = rewrite.before.as_ref().map_or("", |(before, _)| before);
            kind(&doc["pre_tokenizer"]) == "Split"
                && !flag(&doc["pre_tokenizer"], "invert")
                && !on.is_empty()
                && on == rewrite.from
                && !rewrite.to.contains(on)
                && !before.contains(on)
        }
        _ => false,
    };
    let rewrite = rewrite.map(|(rewrite, _)| rewrite);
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
    let one = |text: &str| {
        let mut characters = text.chars();
        characters.next().filter(|_| characters.next().is_none())
    };
    let spelled_with: Option<(char, char)> = rewrite
        .as_ref()
        .and_then(|rewrite| one(&rewrite.from).zip(one(&rewrite.to)))
        .filter(|(from, to)| {
            from.is_ascii()
                && from != to
                && !byte_level
                && pre_type.ends_with("::Whole")
                && !flag(model, "ignore_merges")
                && model["vocab"][to.to_string()].is_u64()
        });
    // The rewrite as the text is read: the other way around where the model's spelling is.
    let rewrite = rewrite.map(|rewrite| match spelled_with {
        Some(_) => Rewrite {
            before: (rewrite.before.as_ref())
                .map(|(before, at)| (before.replace(&rewrite.to, &rewrite.from), *at)),
            from: rewrite.to,
            to: rewrite.from,
        },
        None => rewrite,
    });
    if let Some(Rewrite { from, to, before }) = &rewrite {
        let home = format!("{HOME}::normalizer");
        let before = before.as_ref().map_or("None".to_string(), |(before, at)| {
            format!("Some(({}, {home}::Before::{at}))", quote(before))
        });
        blobs.items += &format!(
            "pub struct Replaced;
            impl {home}::Replacement for Replaced {{
                const FROM: &'static str = {};
                const TO: &'static str = {};
                const BEFORE: Option<(&'static str, {home}::Before)> = {before};
            }}
            ",
            quote(from),
            quote(to)
        );
    }
    let ((decoder_type, decoder), replaces) = decoder(&doc["decoder"])?;
    let (prefix, suffix) = frame(&doc["post_processor"])?;
    let added = added_tokens(doc, rewrite.as_ref())?;

    // The model: the one there is, of the grammar the file is.
    let ids = added.iter().map(|token| token.id);
    let words = match pre_type.ends_with("::Whole") {
        true => Words::Whole,
        false => Words::Split,
    };
    let alphabet = match spelled_with {
        _ if byte_level => Alphabet::Bytes,
        Some((from, to)) => Alphabet::TextWith(from, to),
        None => Alphabet::Text,
    };
    let grammar = Grammar::read(model, ids, words, alphabet)?;
    let derived = derive::derive(&grammar);
    let numbers = number::number(&grammar, &derived)
        .ok_or_else(|| format!("a vocabulary of {} tokens", grammar.ids))?;
    let item = tables::grammar(&grammar, &derived, &numbers, blobs)?;
    blobs.items += &item;
    let model_type = format!("{HOME}::model::Bpe<Grammar>");
    let model = format!("{HOME}::model::Bpe::NEW");
    let (ids, vocab) = (grammar.ids, &grammar.vocab);

    // What each id decodes to. An added token's text is its own, whatever the vocab says of
    // its id; a byte-level token that is not in the alphabet is its text as it is written.
    let mut names: Vec<Option<&str>> = vec![None; ids];
    for (token, id) in vocab {
        names[*id as usize] = Some(token);
    }
    for token in &added {
        names[token.id as usize] = Some(token.read());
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
    // How a token's name follows from what it decodes to, and the names that do not.
    let written = (replaces.iter()).find_map(|(from, to)| one(to).zip(one(from)));
    let (scheme, written_as) = match byte_level {
        true => (Names::Bytes, "Bytes".to_string()),
        false => (Names::Text(written), format!("Text({written:?})")),
    };
    let is_raw = |id: usize| raw[id >> 3] >> (id & 7) & 1 == 1;
    let piece = |id: usize| match is_raw(id) {
        true => Piece::Byte(&decoded[id]),
        false => Piece::Whole(&decoded[id]),
    };
    let of_added: HashSet<u32> = added.iter().map(|token| token.id).collect();
    let mut otherwise: Vec<(u32, &str)> = (vocab.iter())
        .filter(|(_, id)| !of_added.contains(id))
        .filter(|(name, id)| {
            let id = **id as usize;
            decoded[id].is_empty()
                || scheme.name(piece(id)).as_deref() != Some(*name)
                || scheme.piece(name).as_ref() != Some(&decoded[id])
        })
        .map(|(name, id)| (*id, *name))
        .collect();
    otherwise.sort_unstable();
    let named = |(id, name): &(u32, &str)| {
        format!(
            "{HOME}::post_processor::Named {{ id: {HOME}::units::TokenId::constant::<{id}>(), name: {} }}, ",
            quote(name)
        )
    };
    let otherwise: String = otherwise.iter().map(named).collect();
    // A byte that is no text of its own may be a replacement character, which is three.
    let adds = |id: usize| -> usize {
        let bytes = decoded[id].iter();
        match (byte_level, is_raw(id)) {
            (true, _) => bytes.map(|byte| if byte.is_ascii() { 1 } else { 3 }).sum(),
            (false, true) => 3,
            (false, false) => bytes.len(),
        }
    };
    let longest = (0..ids).map(adds).max().unwrap_or(0);

    let (after, before): (Vec<&AddedToken>, Vec<&AddedToken>) =
        added.iter().partition(|token| token.normalized.is_some());
    looked_for("AddedTokens", &before, blobs)?;
    let normalized = if after.is_empty() {
        format!("{HOME}::added_tokens::NoTokens")
    } else {
        looked_for("NormalizedTokens", &after, blobs)?;
        "NormalizedTokens".to_string()
    };
    let all = listed(&added.iter().collect::<Vec<_>>());
    let vocabulary = format!(
        "pub struct Vocabulary;
        impl {HOME}::post_processor::Vocabulary for Vocabulary {{
            const PREFIX: &'static [u32] = &{prefix:?};
            const SUFFIX: &'static [u32] = &{suffix:?};
            const ADDED: &'static [{HOME}::added_tokens::AddedToken] = &[{all}];
            const PIECES: {HOME}::tables::Pieces = {};
            const SPECIAL: {HOME}::tables::Bits = {};
            const RAW: {HOME}::tables::Bits = {};
            const NAMES: {HOME}::post_processor::Names = {HOME}::post_processor::Names::{written_as};
            const OTHERWISE: &'static [{HOME}::post_processor::Named] = &[{otherwise}];
            const LONGEST: usize = {longest};
            const TABLES: &'static [&'static [u8]] = &TABLES;
        }}
        ",
        blobs.pieces(&decoded),
        blobs.bits(&special),
        blobs.bits(&raw),
    );
    blobs.items += &vocabulary;
    let fields = format!(
        "vocabulary: ::core::marker::PhantomData, added: {HOME}::added_tokens::Added::NEW, \
         normalizer: {normalizer}, normalized: {HOME}::added_tokens::Added::NEW, pre: {pre}, model: {model}, decoder: {decoder}",
    );
    Ok(Stages {
        normalizer: normalizer_type,
        normalized,
        pre_tokenizer: pre_type,
        model: model_type,
        decoder: decoder_type,
        fields,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{Fail, stages};
    use crate::emit::Blobs;

    /// A stage there is none of is said to be missing, by its path, and is not written: what is
    /// written has to compile.
    #[test]
    fn a_stage_there_is_none_of_is_named() {
        let file: Value =
            serde_json::from_str(include_str!("../../tests/data/bytes.json")).unwrap();
        assert!(stages(&file, &mut Blobs::default()).is_ok());
        let split = |pattern: Value, behavior: &str| json!({ "type": "Split", "pattern": pattern, "behavior": behavior, "invert": false });
        for (stanza, value, path) in [
            (
                "normalizer",
                json!({ "type": "Lowercase" }),
                "normalizer::Lowercase",
            ),
            ("normalizer", json!({ "type": "NFKC" }), "normalizer::NFKC"),
            (
                "pre_tokenizer",
                json!({ "type": "Whitespace" }),
                "pre_tokenizer::Whitespace",
            ),
            (
                "pre_tokenizer",
                split(json!({ "String": " " }), "Removed"),
                "pre_tokenizer::SplitLiteralRemoved",
            ),
            (
                "pre_tokenizer",
                split(json!({ "Regex": "\\s+" }), "MergedWithNext"),
                "pre_tokenizer::SplitRegexMergedWithNext",
            ),
            ("model", json!({ "type": "Unigram" }), "model::Unigram"),
            (
                "decoder",
                json!({ "type": "WordPiece" }),
                "decoder::WordPiece",
            ),
        ] {
            let mut file = file.clone();
            file[stanza] = value;
            let Err(Fail::Stage(missing)) = stages(&file, &mut Blobs::default()) else {
                panic!("{path} is written, and there is none");
            };
            assert_eq!(missing, format!("::scratchy_tokenizer::{path}"));
        }
    }
}
