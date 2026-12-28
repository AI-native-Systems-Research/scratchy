// SPDX-License-Identifier: Apache-2.0
//! The kinds of words a grammar has: one for each script it has tokens of.

use crate::HOME;
use crate::grammar::Grammar;

/// A script: its name, the blocks of characters that are its, and whether it puts spaces
/// between words. The blocks are Unicode's, and so is what is said of them: nothing here is of
/// a grammar or of how long anything takes.
struct Script {
    name: &'static str,
    blocks: &'static [(char, char)],
    spaced: bool,
}

const fn script(name: &'static str, blocks: &'static [(char, char)], spaced: bool) -> Script {
    Script {
        name,
        blocks,
        spaced,
    }
}

const SCRIPTS: [Script; 22] = [
    script(
        "Latin",
        &[('\u{80}', '\u{2FF}'), ('\u{1E00}', '\u{1EFF}')],
        true,
    ),
    script(
        "Greek",
        &[('\u{380}', '\u{3FF}'), ('\u{1F00}', '\u{1FFF}')],
        true,
    ),
    script("Cyrillic", &[('\u{400}', '\u{52F}')], true),
    script("Armenian", &[('\u{530}', '\u{58F}')], true),
    script("Hebrew", &[('\u{590}', '\u{5FF}')], true),
    script(
        "Arabic",
        &[('\u{600}', '\u{6FF}'), ('\u{740}', '\u{77F}')],
        true,
    ),
    script("Devanagari", &[('\u{900}', '\u{97F}')], true),
    script("Bengali", &[('\u{980}', '\u{9FF}')], true),
    script("Gurmukhi", &[('\u{A00}', '\u{A7F}')], true),
    script("Gujarati", &[('\u{A80}', '\u{AFF}')], true),
    script("Tamil", &[('\u{B80}', '\u{BFF}')], true),
    script("Telugu", &[('\u{C00}', '\u{C7F}')], true),
    script("Kannada", &[('\u{C80}', '\u{CFF}')], true),
    script("Malayalam", &[('\u{D00}', '\u{D7F}')], true),
    script("Thai", &[('\u{E00}', '\u{E7F}')], false),
    script("Lao", &[('\u{E80}', '\u{EFF}')], false),
    script("Myanmar", &[('\u{1000}', '\u{107F}')], false),
    script("Georgian", &[('\u{1080}', '\u{10FF}')], true),
    script("Ethiopic", &[('\u{1200}', '\u{137F}')], true),
    script("Khmer", &[('\u{1780}', '\u{17FF}')], false),
    script(
        "Han",
        &[
            ('\u{3040}', '\u{30FF}'),
            ('\u{3400}', '\u{4DBF}'),
            ('\u{4E00}', '\u{9FFF}'),
        ],
        false,
    ),
    script(
        "Hangul",
        &[('\u{1100}', '\u{11FF}'), ('\u{AC00}', '\u{D7BF}')],
        true,
    ),
];

/// The first two bytes of a character, as they compare.
fn lead(character: char) -> [u8; 2] {
    let mut bytes = [0; 4];
    character.encode_utf8(&mut bytes);
    [bytes[0], bytes[1]]
}

/// The types that are `grammar`'s kinds, and the body of its `fn script`.
pub fn kinds(grammar: &Grammar) -> (String, String) {
    let model = format!("{HOME}::model");
    let mut has = [false; SCRIPTS.len()];
    let texts = grammar
        .pieces
        .iter()
        .filter_map(|piece| std::str::from_utf8(piece).ok());
    for character in texts
        .flat_map(str::chars)
        .filter(|character| !character.is_ascii())
    {
        let of =
            |script: &Script| (script.blocks.iter()).any(|(a, b)| (*a..=*b).contains(&character));
        if let Some(script) = SCRIPTS.iter().position(of) {
            has[script] = true;
        }
    }
    let (mut types, mut arms) = (String::new(), String::new());
    for (script, _) in SCRIPTS.iter().zip(has).filter(|(_, has)| *has) {
        let name = script.name;
        let merge = if script.spaced { "Lanes" } else { "Searched" };
        types += &format!(
            "pub struct {name};
            impl {model}::Kind for {name} {{
                type Ask = {model}::KeptFirst;
                type Merge = {model}::{merge};
                type Part = {model}::Part<Self>;
            }}
            "
        );
        for (from, to) in script.blocks {
            let ([a, b], [c, d]) = (lead(*from), lead(*to));
            arms += &format!(
                "{}..={} => each.of::<{name}>(),\n",
                u16::from_be_bytes([a, b]),
                u16::from_be_bytes([c, d])
            );
        }
    }
    let body = format!(
        "match u16::from_be_bytes(lead) {{
            {arms}
            _ => each.of::<{model}::Other>(),
        }}"
    );
    (types, body)
}
