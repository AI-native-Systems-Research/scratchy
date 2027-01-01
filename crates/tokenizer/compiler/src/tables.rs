// SPDX-License-Identifier: Apache-2.0
//! A grammar written out as the type that is it: its facts and its tables, each a constant.
//!
//! Nothing is chosen here, nor how a table is laid out, which
//! [`scratchy_tokenizer_core::layout`] says.

use std::collections::HashMap;

use scratchy_tokenizer_core::data::EMPTY;
use scratchy_tokenizer_core::layout::{self, Character, Word};
use scratchy_tokenizer_core::units::Number;

use crate::HOME;
use crate::emit::{Blobs, set};
use crate::grammar::{Grammar, Words};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::passes::prove;
use crate::passes::whole;
use crate::scripts;
use crate::stages::Fail;
use crate::steps;

/// The item that is `grammar`, a type named `Grammar`.
pub(crate) fn grammar(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    blobs: &mut Blobs,
) -> Result<String, Fail> {
    let atoms: HashMap<&[u8], u32> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id])
        .map(|id| (&grammar.pieces[id][..], u32::from(numbers.of(id as u32))))
        .collect();
    let bytes: Vec<u32> = (0..=255u8)
        .map(|byte| atoms.get(&[byte][..]).copied().unwrap_or(EMPTY))
        .collect();
    let others = match grammar.byte_level() {
        true => "Bytes".to_string(),
        false => {
            let number = |token: u32| u32::from(numbers.of(token));
            let stand_in = |byte| grammar.stand_in(byte).map_or(EMPTY, number);
            let spelled = grammar.byte_fallback.then(|| {
                let tokens: Vec<u32> = (0..=u8::MAX).map(stand_in).collect();
                blobs.u32s(&tokens)
            });
            // Unwrapped where it is a constant: a number that is none does not compile.
            let unk = grammar.unk.map(number);
            let unk = unk.map(|unk| format!("{HOME}::units::Number::constant::<{unk}>()"));
            format!(
                "Unknown {{ spelled: {}, token: {}, fused: {} }}",
                option(spelled),
                option(unk),
                grammar.fuse_unk
            )
        }
    };
    let joins = prove::joins(grammar, derived).map(|proved| joins(&proved, blobs));
    let (types, body) = scripts::kinds(grammar, derived, blobs);
    Ok(format!(
        "{types}
        pub(crate) struct Grammar;
        impl {HOME}::model::Grammar for Grammar {{
            type Alphabet = {HOME}::model::{alphabet};
            const IGNORE_MERGES: bool = {ignore_merges};
            const WORDS: {HOME}::tables::Words = {words};
            const BYTES: {HOME}::tables::U32s = {bytes};
            const CHARACTERS: {HOME}::tables::Characters = {characters};
            const OTHERS: {HOME}::model::Others = {HOME}::model::Others::{others};
            const PAIRS: {HOME}::tables::Pairs = {pairs};
            const TOKENS: ::core::option::Option<{HOME}::tables::Tokens> = {tokens};
            const JOINS: ::core::option::Option<{HOME}::tables::Joins> = {joins};
            const IDS: {HOME}::tables::U32s = {ids};
            const WHOLE: bool = {whole};
            #[inline(always)]
            fn script<E: {HOME}::model::Each>(lead: [u8; 2], each: E) -> E::Out {{
                {body}
            }}
        }}
        ",
        alphabet = if grammar.byte_level() {
            "Bytes"
        } else {
            "Text"
        },
        ignore_merges = grammar.ignore_merges,
        words = words(grammar, derived, blobs)?,
        bytes = blobs.u32s(&bytes),
        characters = characters(grammar, derived, numbers, blobs),
        pairs = pairs(derived, numbers, blobs)?,
        tokens = option(steps::tokens(grammar, derived, numbers, blobs)),
        joins = option(joins),
        ids = blobs.u32s(&numbers.unmap),
        whole = grammar.words == Words::Whole,
    ))
}

pub(crate) fn option(value: Option<String>) -> String {
    match value {
        Some(value) => format!("::core::option::Option::Some({value})"),
        None => "::core::option::Option::None".to_string(),
    }
}

/// The table of keys `table` is.
fn once(table: &layout::Once, blobs: &mut Blobs) -> String {
    let (turns, slots) = (
        blobs.bytes(table.turns.clone()),
        blobs.bytes(table.slots.clone()),
    );
    format!("{HOME}::tables::Once::of({turns}, {slots})")
}

/// The words that are one token: those whose text merges into it; and, where the grammar
/// looks a word up before it merges it, every other token, which is marked as only a whole
/// word's.
fn words(grammar: &Grammar, derived: &Derived, blobs: &mut Blobs) -> Result<String, Fail> {
    let merges = |id: usize| derived.atoms[id] || derived.split[id].is_some();
    let all: Vec<Word> = (0..grammar.ids)
        .filter(|id| merges(*id) || grammar.ignore_merges && grammar.insertable[*id])
        .map(|id| Word {
            id: (id as u32).into(),
            piece: &grammar.pieces[id],
            whole: !merges(id),
        })
        .filter(|word| !word.piece.is_empty())
        .collect();
    let words = layout::Words::of(&all).ok_or("two tokens of one text")?;
    Ok(format!(
        "{HOME}::tables::Words::of({HOME}::tables::By::{:?}, {HOME}::units::Length::constant::<{}>(), {}, {}, {})",
        words.by,
        usize::from(words.longest),
        once(&words.short, blobs),
        once(&words.long, blobs),
        blobs.bytes(words.pool),
    ))
}

fn pairs(derived: &Derived, numbers: &Numbers, blobs: &mut Blobs) -> Result<String, Fail> {
    let made: Vec<[Number; 3]> = (derived.split.iter().enumerate())
        .filter_map(|(id, split)| {
            let (left, right, _) = (*split)?;
            Some([left, right, id as u32].map(|token| numbers.of(token)))
        })
        .collect();
    let pairs = layout::Pairs::of(&made).ok_or("two merges of one pair")?;
    Ok(format!(
        "{HOME}::tables::Pairs {{ grid: {}, slots: {} }}",
        blobs.u32s(&pairs.grid),
        once(&pairs.slots, blobs)
    ))
}

fn characters(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    blobs: &mut Blobs,
) -> String {
    let found = |character, token, not_after| Character {
        character,
        token,
        not_after,
    };
    let mut characters: Vec<Character> = match grammar.byte_level() {
        true => (whole::whole(grammar, derived, numbers).into_iter())
            .map(|(character, (token, after))| found(character, token, after))
            .collect(),
        false => (0..grammar.ids)
            .filter(|id| derived.atoms[*id] && grammar.pieces[*id].len() > 1)
            .filter_map(|id| {
                let text = std::str::from_utf8(&grammar.pieces[id]).ok()?;
                let token = numbers.of(id as u32);
                Some(found(text.chars().next()?, token, Default::default()))
            })
            .collect(),
    };
    characters.sort_unstable();
    let characters = layout::Characters::of(&characters);
    format!(
        "{HOME}::tables::Characters {{ blocks: {}, tokens: {}, after: {} }}",
        blobs.u32s(&characters.blocks),
        blobs.u32s(&characters.tokens),
        blobs.bytes(characters.after)
    )
}

fn joins(proved: &prove::Joins, blobs: &mut Blobs) -> String {
    let mut ascii = vec![0u8; 1 << 11];
    for before in 0..0x80u8 {
        for after in 0..0x80u8 {
            if proved.joined(&[before], &[after]) {
                set(&mut ascii, (before as u32) << 7 | after as u32);
            }
        }
    }
    // A character that may be no symbol of its own joins whatever is beside it.
    let mut bytes = vec![0u8; 1 << 13];
    let firm = |byte: u8| match byte {
        ..0x80 => proved.firm[byte as usize],
        _ => proved.wide_firm,
    };
    for before in 0..=255u8 {
        for after in 0..=255u8 {
            if proved.bytes.contains(&(before, after)) || !firm(before) || !firm(after) {
                set(&mut bytes, (before as u32) << 8 | after as u32);
            }
        }
    }
    let wide = |two: &&(u32, u32)| two.0 >= 0x80 || two.1 >= 0x80;
    let pairs: Vec<(u32, u32)> = proved.pairs.iter().filter(wide).copied().collect();
    format!(
        "{HOME}::tables::Joins {{ ascii: {}, bytes: {}, pairs: {} }}",
        blobs.bits(&ascii),
        blobs.bits(&bytes),
        blobs.bits(&layout::joined(&pairs))
    )
}
