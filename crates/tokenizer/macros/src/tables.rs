// SPDX-License-Identifier: Apache-2.0
//! A `tokenizer.json` as the stages it names, each with the tables it reads.

use std::collections::HashMap;

use scratchy_tokenizer_core::bpe::{
    ASCII_SEAMS, Atoms, Bpe, Built, Bytes, CHAR_ROWS, Chars, Scratch, byte_seam, char_seam,
};
use scratchy_tokenizer_core::data::{EMPTY, Lookup, Pieces, U32s, hash_bytes, hash_pair, slot};
use serde_json::Value;

use crate::HOME;
use crate::dfa;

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
fn missing(stanza: &str, name: &str) -> Fail {
    let name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    Fail::Stage(format!("{HOME}::{stanza}::{name}"))
}

/// The tables of one expansion, each written into the binary once, and the items written
/// beside them: the types that are this tokenizer's own.
#[derive(Default)]
pub struct Blobs(pub Vec<Vec<u8>>, pub String);

impl Blobs {
    const PLACEHOLDER: &'static str = "__scratchy_tokenizer_table_";

    /// What stands for table `index` in the generated source until the literal takes its place.
    pub fn name(index: usize) -> String {
        format!("{}{index}", Self::PLACEHOLDER)
    }

    pub fn index(ident: &str) -> Option<usize> {
        ident.strip_prefix(Self::PLACEHOLDER)?.parse().ok()
    }

    /// The name of the static holding `bytes`. Equal tables are one static.
    fn bytes(&mut self, bytes: Vec<u8>) -> String {
        let index = self.0.iter().position(|b| *b == bytes).unwrap_or_else(|| {
            self.0.push(bytes);
            self.0.len() - 1
        });
        format!("&B{index}")
    }

    fn u32s(&mut self, values: &[u32]) -> String {
        let table = self.bytes(le(values));
        format!("{HOME}::tables::U32s({table})")
    }

    fn bits(&mut self, bits: &[u8]) -> String {
        let table = self.bytes(bits.to_vec());
        format!("{HOME}::tables::Bits({table})")
    }

    fn pieces(&mut self, pieces: &[Vec<u8>]) -> String {
        let (ends, pool) = pack(pieces);
        let (ends, pool) = (self.u32s(&ends), self.bytes(pool));
        format!("{HOME}::tables::Pieces {{ ends: {ends}, pool: {pool} }}")
    }

    fn dfa(&mut self, table: &dfa::Table) -> String {
        format!(
            "{HOME}::tables::Dfa {{ classes: {:?}, stride: {}, start: {}, last_match: {}, \
             transitions: {}, patterns: {} }}",
            table.classes,
            table.stride,
            table.start,
            table.last_match,
            self.u32s(&table.transitions),
            self.u32s(&table.patterns),
        )
    }
}

fn le(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Pieces as [`Pieces`] reads them: where each ends, and all of them end to end.
fn pack(pieces: &[Vec<u8>]) -> (Vec<u32>, Vec<u8>) {
    let mut ends = vec![0u32];
    let mut pool = Vec::new();
    for piece in pieces {
        pool.extend_from_slice(piece);
        ends.push(pool.len() as u32);
    }
    (ends, pool)
}

fn leak(bytes: Vec<u8>) -> &'static [u8] {
    Box::leak(bytes.into_boxed_slice())
}

fn set(bits: &mut [u8], id: u32) {
    bits[id as usize >> 3] |= 1 << (id & 7);
}

/// A Rust string literal.
fn quote(text: &str) -> String {
    format!("{text:?}")
}

pub struct Stages {
    pub normalizer: String,
    pub pre_tokenizer: String,
    pub model: String,
    pub decoder: String,
    /// The fields of the `Pipeline`.
    pub fields: String,
}

/// The character the byte-level alphabet writes each byte as: itself where that is a printable
/// character, and the characters from U+0100 on, in order, where it is not.
fn byte_alphabet() -> [char; 256] {
    let mut next = 256u32;
    std::array::from_fn(|byte| {
        let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if printable { byte as u32 } else { next };
        next += !printable as u32;
        char::from_u32(code).expect("below U+0200")
    })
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
        O200K => "Walked",
        TEKKEN => "Tekken",
        KIMI_K2 => "Kimi",
        _ if pattern == qwen => "Qwen",
        _ => "Walked",
    }
}

fn kind(stanza: &Value) -> &str {
    stanza["type"].as_str().unwrap_or("None")
}

fn flag(stanza: &Value, key: &str) -> bool {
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

/// The model's tables, before the proof of `whole`.
struct Model {
    slots: Vec<u32>,
    pieces: Vec<Vec<u8>>,
    pairs: Vec<u32>,
    merged: Vec<u32>,
    ignore_merges: bool,
}

/// Which tokens are themselves when their own text is merged ([`Bpe::whole`]).
fn prove_whole<A: Atoms>(atoms: A, model: &Model, insertable: &[bool]) -> Vec<u8> {
    let (ends, pool) = pack(&model.pieces);
    let bpe = Bpe(Built {
        atoms,
        vocab: Lookup {
            slots: U32s(leak(le(&model.slots))),
            pieces: Pieces {
                ends: U32s(leak(le(&ends))),
                pool: leak(pool),
            },
        },
        pairs: U32s(leak(le(&model.pairs))),
        merged: U32s(leak(le(&model.merged))),
    });
    let mut whole = vec![0u8; model.pieces.len().div_ceil(8)];
    let mut scratch = Scratch::default();
    for (id, piece) in model.pieces.iter().enumerate() {
        let Ok(word) = std::str::from_utf8(piece) else {
            continue;
        };
        if insertable[id] && bpe.merge(word.as_bytes(), &mut scratch) == [id as u32] {
            set(&mut whole, id as u32);
        }
    }
    whole
}

/// [`Bytes::chars`] and [`Bytes::ragged`].
///
/// While a character of a word is still in parts, one of its own merges is there to make, and
/// it ranks no later than the character's last. So if every merge that could touch the
/// character from outside ranks after that (one its token is a side of, or one that joins some
/// of its bytes to what is beside it), the lowest merge the word has is inside a character
/// until each is its token: merging the bytes passes through the characters' tokens, and goes
/// on as merging those does.
fn characters(
    pieces: &[Vec<u8>],
    insertable: &[bool],
    ranks: &HashMap<(u32, u32), u32>,
    merged: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let text = |id: u32| std::str::from_utf8(&pieces[id as usize]).ok();
    let made = |pair: &(u32, u32)| insertable[pair.0 as usize] && insertable[pair.1 as usize];
    let mut ragged = vec![EMPTY; 2 << 16];
    let mut first_use = vec![EMPTY; pieces.len()];
    for (pair, rank) in ranks.iter().filter(|(pair, _)| made(pair)) {
        for side in [pair.0, pair.1] {
            first_use[side as usize] = first_use[side as usize].min(*rank);
        }
        let (left, right) = (&pieces[pair.0 as usize], &pieces[pair.1 as usize]);
        let (Some(last), Some(first)) = (left.last(), right.first()) else {
            continue;
        };
        // Text that is whole characters is no part of one.
        let junction = 2 * ((*last as usize) << 8 | *first as usize);
        for (side, part) in [(junction, pair.1), (junction + 1, pair.0)] {
            if text(part).is_none() {
                ragged[side] = ragged[side].min(*rank);
            }
        }
    }
    let ids: HashMap<&[u8], u32> = (0..pieces.len())
        .filter(|id| insertable[*id] && pieces[*id].len() == 1)
        .map(|id| (&pieces[id][..], id as u32))
        .collect();
    let mut rows = vec![EMPTY; CHAR_ROWS + 512];
    let mut row_of: HashMap<usize, usize> = HashMap::new();
    for id in (0..pieces.len()).filter(|id| insertable[*id]) {
        let Some(character) = text(id as u32).and_then(|text| {
            let mut chars = text.chars();
            chars
                .next()
                .filter(|c| chars.next().is_none() && !c.is_ascii())
        }) else {
            continue;
        };
        let Some(mut symbols) = pieces[id]
            .chunks(1)
            .map(|byte| ids.get(byte).copied())
            .collect::<Option<Vec<u32>>>()
        else {
            continue;
        };
        let mut last = None;
        while let Some((rank, at)) = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(at, pair)| Some((*ranks.get(&(pair[0], pair[1]))?, at)))
            .min()
        {
            symbols[at] = merged[rank as usize];
            symbols.remove(at + 1);
            last = last.max(Some(rank));
        }
        let Some(last) = last.filter(|last| symbols == [id as u32] && first_use[id] > *last) else {
            continue;
        };
        let character = character as usize;
        let next = rows.len();
        let row = *row_of.entry(character >> 8).or_insert(next);
        if row == next {
            rows.resize(next + 512, EMPTY);
        }
        rows[row + 2 * (character & 0xFF)..][..2].copy_from_slice(&[id as u32, last + 1]);
    }
    for (high, row) in rows[..CHAR_ROWS].iter_mut().enumerate() {
        *row = row_of.get(&high).copied().unwrap_or(CHAR_ROWS) as u32;
    }
    (rows, ragged)
}

/// How many bits [`Bpe::seams`] has for a model of characters.
const CHAR_SEAMS: usize = 1 << 22;

/// [`Bpe::seams`]: a bit for each end of a left token and start of a right one that some merge
/// joins. If a merge names a token that stands for other text, every bit: no word is cut.
fn seams(
    byte_level: bool,
    pieces: &[Vec<u8>],
    merges: impl Iterator<Item = (u32, u32)>,
    stand_ins: &[u32],
) -> Vec<u8> {
    let bits = if byte_level { 1 << 16 } else { CHAR_SEAMS };
    let mut seams = vec![0u8; bits / 8];
    for (left, right) in merges {
        let (before, after) = (&pieces[left as usize], &pieces[right as usize]);
        let bit = if stand_ins.contains(&left) || stand_ins.contains(&right) {
            None
        } else if byte_level {
            before
                .last()
                .zip(after.first())
                .map(|(before, after)| byte_seam(*before, *after))
        } else {
            let before = std::str::from_utf8(before)
                .ok()
                .and_then(|text| text.chars().next_back());
            let after = std::str::from_utf8(after)
                .ok()
                .and_then(|text| text.chars().next());
            before
                .zip(after)
                .map(|(before, after)| char_seam(before as u32, after as u32, bits))
        };
        match bit {
            Some(bit) => set(&mut seams, bit),
            None => return vec![0xFF; if byte_level { bits } else { 2 * ASCII_SEAMS } / 8],
        }
    }
    seams
}

pub fn stages(doc: &Value, blobs: &mut Blobs) -> Result<Stages, Fail> {
    let model = &doc["model"];
    if kind(model) != "BPE" {
        return Err(missing("model", kind(model)));
    }
    if model["dropout"].as_f64().is_some_and(|p| p != 0.0) {
        return Err(missing("model", "BPEWithDropout"));
    }
    let affix = |key: &str| model[key].as_str().is_some_and(|s| !s.is_empty());
    if affix("continuing_subword_prefix") || affix("end_of_word_suffix") {
        return Err(missing("model", "BPEWithAffixes"));
    }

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

    let vocab: HashMap<&str, u32> = model["vocab"]
        .as_object()
        .ok_or("the model has no vocab")?
        .iter()
        .map(|(token, id)| Some((token.as_str(), u32::try_from(id.as_u64()?).ok()?)))
        .collect::<Option<_>>()
        .ok_or("a vocab id that is not a u32")?;
    let ids = vocab
        .values()
        .chain(added.iter().map(|token| &token.id))
        .max()
        .map_or(0, |id| *id as usize + 1);

    // What the model reads each token as: its bytes, for a byte-level model, and its text
    // otherwise. A token the byte-level alphabet cannot spell is one no word can be.
    let alphabet = byte_alphabet();
    let byte_of: HashMap<char, u8> = alphabet
        .iter()
        .zip(0..=255u8)
        .map(|(c, b)| (*c, b))
        .collect();
    let spell = |token: &str| -> Option<Vec<u8>> {
        if byte_level {
            token.chars().map(|c| byte_of.get(&c).copied()).collect()
        } else if let Some((from, to)) = spelled_with {
            (!token.contains(from)).then(|| {
                token
                    .replace(to, from.encode_utf8(&mut [0; 4]))
                    .into_bytes()
            })
        } else {
            Some(token.as_bytes().to_vec())
        }
    };
    let mut pieces = vec![Vec::new(); ids];
    let mut insertable = vec![false; ids];
    for (token, id) in &vocab {
        if let Some(bytes) = spell(token) {
            pieces[*id as usize] = bytes;
            insertable[*id as usize] = true;
        }
    }
    let slot_count = insertable.iter().filter(|i| **i).count() * 3 / 2 + 1;
    let mut slots = vec![EMPTY; slot_count];
    for id in (0..ids).filter(|id| insertable[*id]) {
        let mut at = slot(hash_bytes(&pieces[id]), slot_count);
        while slots[at] != EMPTY {
            at = if at + 1 == slot_count { 0 } else { at + 1 };
        }
        slots[at] = id as u32;
    }

    // The merge list. A pair named twice is the later of the two, as it is for `tokenizers`.
    let mut ranks: HashMap<(u32, u32), u32> = HashMap::new();
    let mut merged = Vec::new();
    for (rank, merge) in model["merges"].as_array().into_iter().flatten().enumerate() {
        let (left, right) = match merge {
            Value::String(both) => both.split_once(' '),
            _ => merge[0].as_str().zip(merge[1].as_str()),
        }
        .ok_or_else(|| format!("merge {rank} is not a pair of tokens"))?;
        let id = |token: &str| {
            vocab
                .get(token)
                .copied()
                .ok_or_else(|| format!("merge {rank} names {token:?}, which is no token"))
        };
        ranks.insert((id(left)?, id(right)?), rank as u32);
        merged.push(id(&format!("{left}{right}"))?);
    }
    let pair_slots = (ranks.len() * 2).next_power_of_two();
    let mut pairs = vec![EMPTY; pair_slots * 4];
    let mut by_rank: Vec<(u32, (u32, u32))> =
        ranks.iter().map(|(pair, rank)| (*rank, *pair)).collect();
    by_rank.sort_unstable();
    for (rank, (left, right)) in by_rank {
        let mut at = slot(hash_pair(left, right), pair_slots);
        while pairs[at * 4] != EMPTY {
            at = if at + 1 == pair_slots { 0 } else { at + 1 };
        }
        pairs[at * 4..at * 4 + 4].copy_from_slice(&[left, right, rank, merged[rank as usize]]);
    }
    // A merge of a token no word can be is never made.
    let made = ranks
        .keys()
        .copied()
        .filter(|(left, right)| insertable[*left as usize] && insertable[*right as usize]);
    let seams = seams(byte_level, &pieces, made, &{
        // The tokens that stand for text other than their own: no seam can be read off them.
        let mut stand_ins: Vec<&str> = model["unk_token"].as_str().into_iter().collect();
        let fallback: Vec<String> = (0..256).map(|byte| format!("<0x{byte:02X}>")).collect();
        if !byte_level && flag(model, "byte_fallback") {
            stand_ins.extend(fallback.iter().map(String::as_str));
        }
        stand_ins
            .iter()
            .filter_map(|token| vocab.get(*token).copied())
            .collect::<Vec<u32>>()
    });
    let tables = Model {
        slots,
        pieces,
        pairs,
        merged,
        ignore_merges: flag(model, "ignore_merges"),
    };

    let id_of = |token: &str| vocab.get(token).copied().unwrap_or(EMPTY);
    let home = format!("{HOME}::model");
    let (atoms_type, atoms, whole) = if byte_level {
        let ids: [u32; 256] = std::array::from_fn(|byte| id_of(&alphabet[byte].to_string()));
        let (chars, ragged) = characters(&tables.pieces, &insertable, &ranks, &tables.merged);
        let atoms = Bytes {
            ids,
            chars: U32s(leak(le(&chars))),
            ragged: U32s(leak(le(&ragged))),
        };
        (
            format!("{home}::Bytes"),
            format!(
                "{home}::Bytes {{ ids: {ids:?}, chars: {}, ragged: {} }}",
                blobs.u32s(&chars),
                blobs.u32s(&ragged),
            ),
            prove_whole(atoms, &tables, &insertable),
        )
    } else {
        let ascii: [u32; 128] = std::array::from_fn(|c| match spelled_with {
            Some((from, to)) if from == c as u8 as char => id_of(&to.to_string()),
            _ => id_of(&(c as u8 as char).to_string()),
        });
        let bytes: Option<[u32; 256]> = flag(model, "byte_fallback")
            .then(|| std::array::from_fn(|byte| id_of(&format!("<0x{byte:02X}>"))));
        let unk = model["unk_token"].as_str().map_or(EMPTY, id_of);
        let fuse_unk = flag(model, "fuse_unk");
        let chars = Chars {
            ascii,
            bytes: bytes.map(|table| &*Box::leak(Box::new(table))),
            unk,
            fuse_unk,
        };
        (
            format!("{home}::Chars"),
            format!(
                "{home}::Chars {{ ascii: {ascii:?}, bytes: {}, unk: {unk}, fuse_unk: {fuse_unk} }}",
                bytes.map_or("None".to_string(), |table| format!("Some(&{table:?})")),
            ),
            prove_whole(chars, &tables, &insertable),
        )
    };
    let (trees, told) = match byte_level {
        true => trees(&tables.pieces, &insertable, &ranks, &tables.merged),
        false => (Vec::new(), vec![false; ids]),
    };
    let (word_slots, word_marks) = words(&tables.pieces, &insertable, &whole, &told);
    let joins: Vec<u8> = tables
        .pairs
        .chunks(4)
        .map(|pair| match pair[0] {
            EMPTY => 0,
            left => (hash_pair(left, pair[1]) & 0x7F) as u8 + 1,
        })
        .collect();
    let model_type = format!("{home}::BPE<Model>");
    let tables = format!(
        "pub struct Model;
        impl {home}::Tables for Model {{
            type Atoms = {atoms_type};
            #[inline(always)]
            fn atoms(&self) -> &{atoms_type} {{
                const ATOMS: &{atoms_type} = &{atoms};
                ATOMS
            }}
            #[inline(always)]
            fn vocab(&self) -> {HOME}::tables::Lookup {{
                {HOME}::tables::Lookup {{ slots: {}, pieces: {} }}
            }}
            #[inline(always)]
            fn whole(&self) -> {HOME}::tables::Bits {{ {} }}
            #[inline(always)]
            fn pairs(&self) -> {HOME}::tables::U32s {{ {} }}
            #[inline(always)]
            fn merged(&self) -> {HOME}::tables::U32s {{ {} }}
            #[inline(always)]
            fn ignore_merges(&self) -> bool {{ {} }}
            #[inline(always)]
            fn longest(&self) -> usize {{ {} }}
            #[inline(always)]
            fn seams(&self) -> {HOME}::tables::Bits {{ {} }}
            #[inline(always)]
            fn words(&self) -> {home}::Words {{ {home}::Words({}, {}) }}
            #[inline(always)]
            fn joins(&self) -> &'static [u8] {{ {} }}
            #[inline(always)]
            fn trees(&self) -> {HOME}::tables::U32s {{ {} }}
        }}
        ",
        blobs.u32s(&tables.slots),
        blobs.pieces(&tables.pieces),
        blobs.bits(&whole),
        blobs.u32s(&tables.pairs),
        blobs.u32s(&tables.merged),
        tables.ignore_merges,
        tables.pieces.iter().map(Vec::len).max().unwrap_or(0),
        blobs.bits(&seams),
        blobs.bytes(word_slots),
        blobs.bytes(word_marks),
        blobs.bytes(joins),
        blobs.u32s(&trees),
    );
    blobs.1 += &tables;
    let model = format!("{home}::BPE(Model)");

    // What each id decodes to. An added token's text is its own, whatever the vocab says of
    // its id; a byte-level token that is not in the alphabet is its text as it is written.
    let mut names: Vec<Option<&str>> = vec![None; ids];
    for (token, id) in &vocab {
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
            decoded.push(spell(name).unwrap_or_else(|| name.as_bytes().to_vec()));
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

/// Every token of one to fifteen bytes by its bytes, for [`bpe::Words`]: slots of three `u64`s,
/// a token's bytes and length as a word of text is read ([`bpe::short_key`]), then its id,
/// with the top bit set if the token is what its own text merges into. A slot whose length is
/// zero is empty, and half of them are.
/// How each token merges from its own bytes ([`Tables::trees`]), and which tokens that is told
/// of: a token of one byte, or one whose bytes merge into it by merges whose ranks never fall
/// and whose two halves are told of too.
fn trees(
    pieces: &[Vec<u8>],
    insertable: &[bool],
    ranks: &HashMap<(u32, u32), u32>,
    merged: &[u32],
) -> (Vec<u32>, Vec<bool>) {
    let mut atoms = [EMPTY; 256];
    for (id, piece) in pieces.iter().enumerate() {
        if let ([byte], true) = (&piece[..], insertable[id]) {
            atoms[*byte as usize] = id as u32;
        }
    }
    let mut trees = vec![0u32; pieces.len() * 3];
    let mut told = vec![false; pieces.len()];
    let mut order: Vec<usize> = (0..pieces.len()).filter(|id| insertable[*id]).collect();
    order.sort_by_key(|id| pieces[*id].len());
    for id in order {
        let mut symbols: Vec<u32> = pieces[id]
            .iter()
            .map(|byte| atoms[*byte as usize])
            .collect();
        if symbols.is_empty() || symbols.contains(&EMPTY) {
            continue;
        }
        if symbols == [id as u32] {
            told[id] = true;
            continue;
        }
        let (mut last, mut rising) = ((EMPTY, EMPTY, 0), true);
        loop {
            let lowest = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(at, pair)| Some((*ranks.get(&(pair[0], pair[1]))?, at)))
                .min();
            let Some((rank, at)) = lowest else { break };
            rising &= rank + 1 >= last.2;
            last = (symbols[at], symbols[at + 1], rank + 1);
            symbols[at] = merged[rank as usize];
            symbols.remove(at + 1);
        }
        if symbols == [id as u32] && rising && told[last.0 as usize] && told[last.1 as usize] {
            told[id] = true;
            trees[id * 3..id * 3 + 3].copy_from_slice(&[last.0, last.1, last.2]);
        }
    }
    // The last and the first symbol of each as it merges, back to an atom.
    let mut rows = vec![0u32; pieces.len() * 16];
    let mut shallow = vec![false; pieces.len()];
    for id in (0..pieces.len()).filter(|id| told[*id]) {
        let mut fits = true;
        for (half, side) in [(0, 1), (1, 0)] {
            let mut token = id;
            for at in 0..4 {
                let made = trees[token * 3 + 2];
                rows[id * 16 + half * 8 + 4 + at] = made;
                if made == 0 {
                    break;
                }
                token = trees[token * 3 + side] as usize;
                rows[id * 16 + half * 8 + at] = token as u32;
                fits &= at < 3 || trees[token * 3 + 2] == 0;
            }
        }
        shallow[id] = fits;
    }
    (rows, shallow)
}

fn words(
    pieces: &[Vec<u8>],
    insertable: &[bool],
    whole: &[u8],
    told: &[bool],
) -> (Vec<u8>, Vec<u8>) {
    let short: Vec<usize> = (0..pieces.len())
        .filter(|id| insertable[*id] && (1..=15).contains(&pieces[*id].len()))
        .collect();
    let slots = (short.len() * 2).next_power_of_two().max(2);
    let mut table = vec![[0u64; 3]; slots];
    for id in short {
        let mut text = pieces[id].clone();
        text.resize(16, 0);
        let (key, _) = scratchy_tokenizer_core::bpe::short_key(&text, 0, pieces[id].len(), 0);
        let mut at = scratchy_tokenizer_core::bpe::Words::place(key) & (slots - 1);
        while table[at][1] != 0 {
            at = (at + 1) & (slots - 1);
        }
        let is_whole = whole
            .get(id / 8)
            .is_some_and(|byte| byte >> (id % 8) & 1 == 1);
        table[at] = [
            key[0],
            key[1],
            id as u64 | (is_whole as u64) << 31 | (told[id] as u64) << 30,
        ];
    }
    let marks = table
        .iter()
        .map(|slot| match *slot {
            [_, 0, _] => 0,
            [first, second, _] => scratchy_tokenizer_core::bpe::Words::mark([first, second]),
        })
        .collect();
    let slots = table
        .iter()
        .flatten()
        .flat_map(|part| part.to_le_bytes())
        .collect();
    (slots, marks)
}
