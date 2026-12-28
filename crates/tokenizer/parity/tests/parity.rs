// SPDX-License-Identifier: Apache-2.0
//! A compiled tokenizer is the `tokenizer.json` it was compiled from: the ids and the text
//! Hugging Face's `tokenizers` makes of the same file, for every text here.

use scratchy_tokenizer::{Scratch, Specials, Stream, TokenId};
use scratchy_tokenizer_tests::{Case, cases};
use tokenizers::Normalizer as _;

/// A small generator, so the random texts are the same texts every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
    fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[self.below(of.len())]
    }
}

/// What the random texts are made of: the pieces the split patterns tell apart, in every script
/// they have a class for.
const PARTS: &[&str] = &[
    " ",
    " ",
    " ",
    "  ",
    "   ",
    "\n",
    "\n\n",
    "\r\n",
    "\t",
    "\u{a0}",
    "\u{3000}",
    "\u{2028}",
    "a",
    "the",
    "The",
    "HELLO",
    "word",
    "Word",
    "tokenizer",
    "ing",
    "un",
    "ß",
    "é",
    "e\u{301}",
    "Ω",
    "я",
    "Привет",
    "שלום",
    "مرحبا",
    "नमस्ते",
    "中",
    "中文",
    "日本語",
    "한국어",
    "ไทย",
    "0",
    "1",
    "23",
    "456",
    "7890",
    "٣",
    "४",
    "½",
    "Ⅻ",
    "²",
    ".",
    ",",
    "!",
    "?",
    ":",
    ";",
    "-",
    "_",
    "/",
    "\\",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "<",
    ">",
    "'",
    "\"",
    "’",
    "—",
    "…",
    "=",
    "+",
    "*",
    "&",
    "%",
    "$",
    "#",
    "@",
    "|",
    "~",
    "^",
    "`",
    "'s",
    "'t",
    "'re",
    "'ve",
    "'m",
    "'ll",
    "'d",
    "'S",
    "'LL",
    "’s",
    "😀",
    "👍🏽",
    "👨\u{200d}👩\u{200d}👧",
    "🇺🇸",
    "\u{200b}",
    "\u{feff}",
    "\u{301}",
    "\u{20dd}",
    "<",
    "<|",
    "|>",
    "<0x41>",
    "</",
    "▁",
    "Ġ",
    "Ċ",
    "\u{0}",
    "\u{7f}",
    "\u{80}",
    "\u{ffff}",
    "ſ",
    "'ſ",
    "１２３４",
    "１",
    "\u{2003}",
    "\u{85}",
    "𝒜",
    "𝟙",
];

/// The texts every tokenizer is held to: this crate's corpus, this repository's prose, and
/// random texts, each also with the tokenizer's own added tokens written into it.
fn texts(case: &Case) -> Vec<String> {
    let mut texts: Vec<String> = Vec::new();
    let corpus = include_str!("../../tests/data/sample.txt");
    texts.extend(corpus.split('\n').map(str::to_string));
    texts.push(corpus.to_string());
    texts.push(String::new());
    // The text the crate's own tests pin the ids of.
    texts.push("Hello, tokenizer!".to_string());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    for file in [
        "README.md",
        "CLAUDE.md",
        "docs/BUILD.md",
        "docs/MODELS.md",
        "docs/TESTING.md",
    ] {
        let prose = std::fs::read_to_string(root.join(file)).expect("the repository's prose");
        texts.extend(prose.lines().map(str::to_string));
        texts.push(prose);
    }
    let added: Vec<&str> = case
        .compiled
        .added_tokens()
        .iter()
        .map(|t| t.content)
        .collect();
    // Every character there is, between letters, between digits and after a space: what each
    // is to the split pattern, and to the normalizer.
    for block in (0..0x11_0000u32).step_by(128) {
        let mut text = String::new();
        for character in (block..block + 128).filter_map(char::from_u32) {
            text.extend([
                'a', character, 'a', ' ', '1', character, '1', ' ', character, ' ',
            ]);
        }
        texts.push(text);
    }
    // Words of the characters of one block: a script a tokenizer has few tokens of is written
    // out a character at a time, which is right where no merge reaches between any two.
    let mut random = Random(0x2545_F491_4F6C_DD1D);
    for block in (0x80..0x3_0000u32).step_by(128) {
        let block: Vec<char> = (block..block + 128).filter_map(char::from_u32).collect();
        let mut text = String::new();
        for _ in 0..if block.is_empty() { 0 } else { 96 } {
            text.extend((0..1 + random.below(9)).map(|_| block[random.below(block.len())]));
            text += random.pick(&[" ", " ", "  ", "\n", "a", "."]);
        }
        texts.push(text);
    }
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for _ in 0..4000 {
        let mut text = String::new();
        for _ in 0..1 + random.below(24) {
            if !added.is_empty() && random.below(12) == 0 {
                text += random.pick(&added);
            } else {
                text += random.pick(PARTS);
            }
        }
        texts.push(text);
    }
    // Long ones: what is read sixty-four bytes at a time is read across many blocks, with
    // characters of several bytes over their edges.
    for _ in 0..600 {
        let mut text = String::new();
        for _ in 0..1 + random.below(400) {
            if !added.is_empty() && random.below(40) == 0 {
                text += random.pick(&added);
            } else {
                text += random.pick(PARTS);
            }
        }
        texts.push(text);
    }
    // The tokenizer's own tokens: each alone, which is what its own text merges into, and
    // then side by side at random, where the bytes of one meet those of another. Those of
    // more than one byte to a character are half of what is put side by side: a token may
    // end or start inside such a character.
    let tokens: Vec<&str> = (case.compiled.ids().map(TokenId::from))
        .filter(|id| !case.compiled.is_special(*id))
        .filter_map(|id| case.compiled.piece(id))
        .filter_map(|piece| std::str::from_utf8(piece).ok())
        .filter(|text| !text.is_empty())
        .collect();
    texts.extend(tokens.iter().map(|token| token.to_string()));
    let wide: Vec<&str> = (tokens.iter().copied())
        .filter(|token| !token.is_ascii())
        .collect();
    for of in [&tokens, &wide] {
        for _ in 0..if of.is_empty() { 0 } else { 30_000 } {
            let mut text = String::new();
            for _ in 0..2 + random.below(5) {
                text += random.pick(of);
            }
            texts.push(text);
        }
    }
    // Characters at random, side by side: every script's bytes beside every other's.
    const RANGES: &[(u32, u32)] = &[
        (0x20, 0x7F),
        (0xA0, 0x250),
        (0x370, 0x530),
        (0x590, 0x700),
        (0x900, 0xE00),
        (0x2000, 0x2100),
        (0x3000, 0x3100),
        (0x4E00, 0xA000),
        (0xAC00, 0xD7A4),
        (0xFF00, 0xFFF0),
        (0x1F300, 0x1F700),
        (0x20000, 0x20100),
    ];
    for _ in 0..1500 {
        let mut text = String::new();
        let narrow = RANGES[random.below(RANGES.len())];
        for _ in 0..1 + random.below(60) {
            let (from, to) = match random.below(3) {
                0 => RANGES[random.below(RANGES.len())],
                _ => narrow,
            };
            text.extend(char::from_u32(
                from + random.below((to - from) as usize) as u32,
            ));
        }
        texts.push(text);
    }
    texts
}

fn oracle(case: &Case) -> tokenizers::Tokenizer {
    let mut oracle =
        tokenizers::Tokenizer::from_file(&case.file).expect("tokenizers reads the file");
    oracle.with_padding(None);
    oracle.with_truncation(None).expect("no truncation");
    oracle
}

/// The first few of `wrong`, and how many there were.
fn report(case: &Case, what: &str, wrong: &[String]) -> Option<String> {
    (!wrong.is_empty()).then(|| {
        format!(
            "{}: {} {what} differ, the first:\n{}",
            case.name,
            wrong.len(),
            wrong.iter().take(5).cloned().collect::<Vec<_>>().join("\n")
        )
    })
}

/// `check` of every case, each on a thread of its own: none may find anything wrong.
fn every(check: impl Fn(&Case) -> Option<String> + Sync) {
    let failures: Vec<String> = std::thread::scope(|scope| {
        let checks: Vec<_> = (cases().into_iter())
            .map(|case| {
                scope.spawn(|| {
                    let case = case;
                    check(&case)
                })
            })
            .collect();
        (checks.into_iter())
            .filter_map(|check| match check.join() {
                Ok(failure) => failure,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn encodes_as_tokenizers_does() {
    every(|case| {
        let oracle = oracle(case);
        let mut scratch = Scratch::default();
        let mut wrong = Vec::new();
        let texts = texts(case);
        for text in &texts {
            for (specials, add) in [(Specials::With, true), (Specials::Without, false)] {
                let expected = oracle
                    .encode(text.as_str(), add)
                    .expect("tokenizers encodes");
                let mut ids = Vec::new();
                case.compiled
                    .encode_with(text, specials, &mut scratch, &mut ids);
                if ids != expected.get_ids() {
                    wrong.push(format!(
                        "  {text:?} ({specials:?})\n    tokenizers {:?}\n    compiled   {ids:?}",
                        expected.get_ids()
                    ));
                }
            }
        }
        println!("{}: {} texts encoded", case.name, texts.len());
        report(case, "encodings", &wrong)
    });
}

/// [`oracle`], whose offsets are of all a token is: a `ByteLevel` stage may leave the whitespace a
/// token starts or ends with out of them, which changes no id.
fn untrimmed(case: &Case) -> tokenizers::Tokenizer {
    fn keep(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(fields) => {
                if let Some(trim) = fields.get_mut("trim_offsets") {
                    *trim = false.into();
                }
                fields.values_mut().for_each(keep);
            }
            serde_json::Value::Array(all) => all.iter_mut().for_each(keep),
            _ => {}
        }
    }
    let file = std::fs::read(&case.file).expect("the file is there");
    let mut json: serde_json::Value = serde_json::from_slice(&file).expect("the file is JSON");
    for stage in ["pre_tokenizer", "post_processor"] {
        keep(&mut json[stage]);
    }
    let mut oracle: tokenizers::Tokenizer =
        json.to_string().parse().expect("tokenizers reads the file");
    oracle.with_padding(None);
    oracle.with_truncation(None).expect("no truncation");
    oracle
}

#[test]
fn marks_a_text_where_tokenizers_offsets_do() {
    every(|case| {
        let oracle = untrimmed(case);
        let mut scratch = Scratch::default();
        let mut wrong = Vec::new();
        let mut random = Random(0xA076_1D64_78BD_642F);
        for text in &texts(case) {
            let mut marks: Vec<usize> = (0..4).map(|_| random.below(text.len() + 1)).collect();
            for mark in &mut marks {
                while !text.is_char_boundary(*mark) {
                    *mark -= 1;
                }
            }
            let expected = oracle
                .encode(text.as_str(), true)
                .expect("tokenizers encodes");
            // A mark between two characters that are read as one is in the middle of a token,
            // and `tokenizers` says that one ends before the second of them.
            if let Some(normalizer) = oracle.get_normalizer() {
                let read = |text: &str| {
                    let mut text = tokenizers::NormalizedString::from(text);
                    normalizer.normalize(&mut text).expect("it is normalized");
                    text.get().to_string()
                };
                let whole = read(text);
                marks.retain(|mark| whole.starts_with(&read(&text[..*mark])));
            }
            let offsets = expected.get_offsets();
            let past = |mark: &usize| offsets.iter().position(|(_, end)| end > mark);
            let expected: Vec<usize> = (marks.iter())
                .map(|mark| past(mark).unwrap_or(offsets.len()))
                .collect();
            let through = case.compiled.encode_through(
                text,
                Specials::With,
                &marks,
                &mut scratch,
                &mut Vec::new(),
            );
            if through != expected {
                wrong.push(format!(
                    "  {text:?} at {marks:?}\n    tokenizers {expected:?}\n    compiled   {through:?}"
                ));
            }
        }
        report(case, "marks", &wrong)
    });
}

#[test]
fn decodes_as_tokenizers_does() {
    every(|case| {
        let oracle = oracle(case);
        let normalized: Vec<u32> = (oracle.get_added_tokens_decoder().into_iter())
            .filter(|(_, token)| token.special && token.normalized)
            .map(|(id, _)| id)
            .collect();
        let mut wrong = Vec::new();
        // The ids of every text, and random ids: runs no text encodes to, cut mid-character.
        let mut runs: Vec<Vec<u32>> = texts(case)
            .iter()
            .map(|text| case.compiled.encode(text))
            .collect();
        let mut random = Random(0xD1B5_4A32_D192_ED03);
        let size = case.compiled.ids().len();
        for _ in 0..4000 {
            runs.push(
                (0..1 + random.below(12))
                    .map(|_| random.below(size + 3) as u32)
                    .collect(),
            );
        }
        for ids in &runs {
            for (specials, skip) in [(Specials::With, false), (Specials::Without, true)] {
                // `tokenizers` means to leave a special token out, and does not where the token
                // is also `normalized`: it looks for what the token is once normalized among
                // what the special ones are before.
                let kept: Vec<u32> = (ids.iter().copied())
                    .filter(|id| !skip || !normalized.contains(id))
                    .collect();
                let expected = oracle.decode(&kept, skip).expect("tokenizers decodes");
                let mut text = String::new();
                case.compiled.decode_into(ids, specials, &mut text);
                if text != expected {
                    wrong.push(format!(
                        "  {ids:?} ({specials:?})\n    tokenizers {expected:?}\n    compiled   {text:?}"
                    ));
                }
            }
        }
        println!("{}: {} runs decoded", case.name, runs.len());
        report(case, "decodings", &wrong)
    });
}

#[test]
fn names_its_tokens_as_tokenizers_does() {
    every(|case| {
        let oracle = oracle(case);
        let compiled = case.compiled;
        let added = oracle.get_added_tokens_decoder();
        let mut wrong = Vec::new();
        for id in 0..compiled.ids().end + 3 {
            // `tokenizers` names a `normalized` token as it is once normalized, not as written.
            let written = added.get(&id).map(|token| token.content.clone());
            let (name, expected) = (compiled.name(id.into()), written.or(oracle.id_to_token(id)));
            if name != expected {
                wrong.push(format!(
                    "  {id}: tokenizers {expected:?}, compiled {name:?}"
                ));
            }
        }
        let mut random = Random(0x9FB2_1C65_1E98_DF25);
        let mut names: Vec<String> = (compiled.added_tokens().iter().take(200))
            .map(|token| token.content.to_string())
            .collect();
        names.extend(
            (0..200).filter_map(|_| oracle.id_to_token(random.below(compiled.ids().len()) as u32)),
        );
        names.extend(
            [
                "<0x41>",
                "<0xZZ>",
                "Ġthe",
                "▁the",
                " the",
                "",
                "no such token",
            ]
            .map(str::to_string),
        );
        for name in names {
            let (id, expected) = (compiled.id(&name).map(u32::from), oracle.token_to_id(&name));
            if id != expected {
                wrong.push(format!(
                    "  {name:?}: tokenizers {expected:?}, compiled {id:?}"
                ));
            }
        }
        report(case, "names", &wrong)
    });
}

/// No run of tokens decodes to more text than [`Tokenizer::longest`] of each.
///
/// [`Tokenizer::longest`]: scratchy_tokenizer::Tokenizer::longest
#[test]
fn no_token_adds_more_than_the_longest() {
    every(|case| {
        let compiled = case.compiled;
        let mut random = Random(0xC2B2_AE3D_27D4_EB4F);
        let mut wrong = Vec::new();
        for _ in 0..20_000 {
            let ids: Vec<u32> = (0..1 + random.below(6))
                .map(|_| random.below(compiled.ids().len()) as u32)
                .collect();
            if compiled.decode(&ids).len() > ids.len() * usize::from(compiled.longest()) {
                wrong.push(format!("  {ids:?}"));
            }
        }
        report(case, "lengths", &wrong)
    });
}

/// Pieces pushed one at a time are the bytes of the pieces end to end, read leniently.
#[test]
fn a_stream_of_pieces_is_their_bytes() {
    every(|case| {
        for text in texts(case).iter().take(400) {
            let ids = case.compiled.encode(text);
            let bytes: Vec<u8> = ids
                .iter()
                .filter_map(|id| case.compiled.piece((*id).into()))
                .flatten()
                .copied()
                .collect();
            let (mut stream, mut streamed) = (Stream::default(), String::new());
            for id in &ids {
                stream.push(
                    case.compiled
                        .piece((*id).into())
                        .expect("an encoded id is a token"),
                    &mut streamed,
                );
            }
            stream.finish(&mut streamed);
            assert_eq!(
                streamed,
                String::from_utf8_lossy(&bytes),
                "{}: {text:?}",
                case.name
            );
        }
        None
    });
}
