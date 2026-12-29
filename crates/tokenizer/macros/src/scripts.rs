// SPDX-License-Identifier: Apache-2.0
//! The kinds of words a grammar has: one for each script it has tokens of, or whose words are
//! their characters' tokens one after another.

use std::collections::{HashMap, HashSet};

use scratchy_tokenizer_core::kind::Alone;

use crate::HOME;
use crate::emit::Blobs;
use crate::grammar::Grammar;
use crate::passes::derive::{Derived, merge};
use crate::tables::option;

/// A script: its name, the blocks of characters that are its, and whether it puts spaces
/// between words. The blocks are Unicode's, and so is what is said of them: nothing here is of
/// a grammar or of how long anything takes.
struct Script {
    name: &'static str,
    blocks: &'static [(char, char)],
    spaced: bool,
}

/// A script that puts spaces between words.
const fn spaced(name: &'static str, blocks: &'static [(char, char)]) -> Script {
    Script {
        name,
        blocks,
        spaced: true,
    }
}

/// A script that puts none.
const fn unspaced(name: &'static str, blocks: &'static [(char, char)]) -> Script {
    Script {
        name,
        blocks,
        spaced: false,
    }
}

const SCRIPTS: [Script; 22] = [
    spaced("Latin", &[('\u{80}', '\u{2FF}'), ('\u{1E00}', '\u{1EFF}')]),
    spaced("Greek", &[('\u{380}', '\u{3FF}'), ('\u{1F00}', '\u{1FFF}')]),
    spaced("Cyrillic", &[('\u{400}', '\u{52F}')]),
    spaced("Armenian", &[('\u{530}', '\u{58F}')]),
    spaced("Hebrew", &[('\u{590}', '\u{5FF}')]),
    spaced("Arabic", &[('\u{600}', '\u{6FF}'), ('\u{740}', '\u{77F}')]),
    spaced("Devanagari", &[('\u{900}', '\u{97F}')]),
    spaced("Bengali", &[('\u{980}', '\u{9FF}')]),
    spaced("Gurmukhi", &[('\u{A00}', '\u{A7F}')]),
    spaced("Gujarati", &[('\u{A80}', '\u{AFF}')]),
    spaced("Tamil", &[('\u{B80}', '\u{BFF}')]),
    spaced("Telugu", &[('\u{C00}', '\u{C7F}')]),
    spaced("Kannada", &[('\u{C80}', '\u{CFF}')]),
    spaced("Malayalam", &[('\u{D00}', '\u{D7F}')]),
    unspaced("Thai", &[('\u{E00}', '\u{E7F}')]),
    unspaced("Lao", &[('\u{E80}', '\u{EFF}')]),
    unspaced("Myanmar", &[('\u{1000}', '\u{107F}')]),
    spaced("Georgian", &[('\u{1080}', '\u{10FF}')]),
    spaced("Ethiopic", &[('\u{1200}', '\u{137F}')]),
    unspaced("Khmer", &[('\u{1780}', '\u{17FF}')]),
    unspaced(
        "Han",
        &[
            ('\u{3040}', '\u{30FF}'),
            ('\u{3400}', '\u{4DBF}'),
            ('\u{4E00}', '\u{9FFF}'),
        ],
    ),
    spaced(
        "Hangul",
        &[('\u{1100}', '\u{11FF}'), ('\u{AC00}', '\u{D7BF}')],
    ),
];

/// The first two bytes of a character, as they compare.
fn lead(character: char) -> [u8; 2] {
    let mut bytes = [0; 4];
    character.encode_utf8(&mut bytes);
    [bytes[0], bytes[1]]
}

/// The tokens that reach across from one character of more than one byte to another, each
/// place one does: the bytes before it, and those after.
fn across<'g>(grammar: &'g Grammar, derived: &Derived) -> Vec<(&'g [u8], &'g [u8])> {
    // A word that is a token may be it though its text does not merge into it, where the
    // grammar says so.
    let whole = |id: usize| grammar.ignore_merges && grammar.insertable[id];
    (0..grammar.ids)
        .filter(|id| derived.split[*id].is_some() || whole(*id))
        .flat_map(|id| {
            let piece = &grammar.pieces[id][..];
            (1..piece.len())
                .filter(|at| piece[*at] >= 0xC0 && piece[*at - 1] >= 0x80)
                .map(|at| piece.split_at(at))
        })
        .collect()
}

/// The tokens of each character of `script`, alone and after a space, as [`Alone`] reads them;
/// or nothing, where a token may reach across from one of its characters to the next.
///
/// Every token a word holds is what its own text merges into, so where none reaches across no
/// merge does, and the characters of a word merge each as it does alone.
fn alone(
    script: &Script,
    grammar: &Grammar,
    across: &[(&[u8], &[u8])],
    blobs: &mut Blobs,
) -> Option<String> {
    let &[(from, to)] = script.blocks else {
        return None;
    };
    let wide = from.len_utf8();
    if !grammar.byte_level() || wide != to.len_utf8() || !(2..=3).contains(&wide) {
        return None;
    }
    let bytes = |character: char| character.to_string().into_bytes();
    let all: Vec<Vec<u8>> = (from..=to).map(bytes).collect();
    let starts: HashSet<&[u8]> = (all.iter())
        .flat_map(|one| (1..=wide).map(|to| &one[..to]))
        .collect();
    let ends: HashSet<&[u8]> = (all.iter())
        .flat_map(|one| (0..wide).map(|from| &one[from..]))
        .collect();
    let reaches = |(before, after): &(&[u8], &[u8])| {
        starts.contains(&after[..after.len().min(wide)])
            && ends.contains(&before[before.len().saturating_sub(wide)..])
    };
    if across.iter().any(reaches) {
        return None;
    }
    let tokens: HashMap<&[u8], u32> = (0..grammar.ids)
        .filter(|id| grammar.insertable[*id])
        .map(|id| (&grammar.pieces[id][..], id as u32))
        .collect();
    let mut table: Vec<u32> = Vec::new();
    for before in [&b""[..], b" "] {
        for character in &all {
            let word = [before, character].concat();
            let mut ids: Vec<u32> = (word.chunks(1))
                .map(|byte| tokens.get(byte).copied())
                .collect::<Option<_>>()?;
            merge(grammar, &mut ids);
            // The word that is this alone is asked after among the tokens first.
            let is = tokens.get(&word[..]).filter(|_| grammar.ignore_merges);
            if is.is_some_and(|token| ids != [*token]) || ids.iter().any(|id| *id > Alone::ID) {
                return None;
            }
            ids[0] |= (ids.len() as u32) << Alone::COUNT;
            ids.resize(Alone::MOST, 0);
            table.extend(ids);
        }
    }
    Some(format!(
        "{HOME}::model::Alone::of::<{}, {wide}>({})",
        from as u32,
        blobs.bytes(table.iter().flat_map(|token| token.to_le_bytes()).collect())
    ))
}

/// The types that are `grammar`'s kinds, and the body of its `fn script`.
pub(crate) fn kinds(grammar: &Grammar, derived: &Derived, blobs: &mut Blobs) -> (String, String) {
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
    let across = across(grammar, derived);
    for (script, has) in SCRIPTS.iter().zip(has) {
        let alone = alone(script, grammar, &across, blobs);
        if !has && alone.is_none() {
            continue;
        }
        let name = script.name;
        let alone = option(alone);
        let merge = if script.spaced { "Lanes" } else { "Searched" };
        types += &format!(
            "pub struct {name};
            impl {model}::Kind for {name} {{
                type Ask = {model}::KeptFirst;
                type Merge = {model}::{merge};
                type Part = {model}::Part<Self>;
                const ALONE: ::core::option::Option<{model}::Alone> = {alone};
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
