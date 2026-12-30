// SPDX-License-Identifier: Apache-2.0
//! Which characters of a word of bytes are one token before anything beside them merges,
//! proved once from the grammar: such a character is a symbol of its word from the start, and
//! none of the merges that make it of its bytes is made.
//!
//! A character's bytes merge, in a word, as they do alone for as long as no merge joins a
//! part of it to what is beside it; and while a part is there, there is a merge inside the
//! character to make, named no later than the latest of those made while it is. So where
//! every merge that could join a part to a neighbour is named after those, none is made
//! before the character is whole: a part that starts the character is the right half of such
//! a merge, of which the left half ends where a character may, and a part that ends it is the
//! left half of one whose right half starts where a character does. The merges made meanwhile
//! of what is beside the character are each named before a merge inside it, and so before any
//! merge the whole character is a half of, where those too are all named after the last merge
//! inside it. A word that starts with the character whole then makes those same merges first
//! and comes to where the word of bytes is when the character is whole, and from there the
//! two are one word.
//!
//! A merge that is named too early for that has a left half which ends in some byte, and is
//! not there where the byte before the character is another: so for each character this
//! holds, it holds but after some bytes, often none.

use std::collections::HashMap;

use scratchy_tokenizer_core::keyed::width;
use scratchy_tokenizer_core::units::Length;
use scratchy_tokenizer_core::units::Number;

use super::derive::Derived;
use super::number::Numbers;
use crate::grammar::Grammar;

/// Whether a character may end where `piece` does: the last character it has the first
/// byte of is as long as that byte says, or it has the first byte of none and is the end
/// of one that starts before it.
fn ends(piece: &[u8]) -> bool {
    let lead = piece.iter().rposition(|byte| !(0x80..0xC0).contains(byte));
    lead.is_none_or(|lead| width(&piece[lead..]) == Length::from(piece.len() - lead))
}

/// A set of bytes, a bit each.
pub(crate) type Bytes = [u64; 4];

/// The characters that are symbols from the start, each with its token's number and the
/// bytes it is not one after.
pub(crate) fn whole(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
) -> HashMap<char, (Number, Bytes)> {
    // What each two tokens make, and the merge named first of those each token is the
    // left half of with a neighbour of a character as the other half, and of those it is
    // the right half of, by the last byte of the left: a merge is named when what it makes
    // is numbered.
    let mut makes: HashMap<(Number, Number), Number> = HashMap::new();
    let mut after: HashMap<Number, Number> = HashMap::new();
    let mut before: HashMap<Number, HashMap<u8, Number>> = HashMap::new();
    for (id, split) in derived.split.iter().enumerate() {
        let Some((left, right, _)) = *split else {
            continue;
        };
        // A text is whole characters: what is beside a character ends where one may end,
        // or starts where one starts, so a merge of a token that does not is not one that
        // joins a character to its neighbour.
        let piece = &grammar.pieces[left as usize];
        let end = piece.last().copied().filter(|_| ends(piece));
        let starts = !(0x80..0xC0).contains(&grammar.pieces[right as usize][0]);
        let (left, right, made) = (numbers.of(left), numbers.of(right), numbers.of(id as u32));
        makes.insert((left, right), made);
        let next = starts.then(|| after.entry(left).or_insert(made));
        let last = end.map(|end| before.entry(right).or_default().entry(end).or_insert(made));
        for first in next.into_iter().chain(last) {
            *first = (*first).min(made);
        }
    }
    let atom: HashMap<u8, Number> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id] && grammar.pieces[*id].len() == 1)
        .map(|id| (grammar.pieces[id][0], numbers.of(id as u32)))
        .collect();
    // Whether every merge that joins `token` to what is after it is named after `last`, the latest
    // made, if one is.
    let later = |token: Number, last: Option<Number>| {
        (after.get(&token)).is_none_or(|named| Some(*named) > last)
    };
    // The bytes after which `token` is the right half of a merge named no later than `last`.
    let joined = |not: &mut Bytes, token: Number, last: Option<Number>| {
        for (byte, named) in before.get(&token).into_iter().flatten() {
            if Some(*named) <= last {
                not[*byte as usize / 64] |= 1 << (byte % 64);
            }
        }
    };
    let mut found = HashMap::new();
    for (id, piece) in grammar.pieces.iter().enumerate().take(grammar.ids) {
        let token = numbers.of(id as u32);
        let character = std::str::from_utf8(piece).ok().and_then(|text| {
            let mut chars = text.chars();
            chars.next().filter(|_| chars.next().is_none())
        });
        let Some(character) = character.filter(|_| piece.len() > 1) else {
            continue;
        };
        // Its bytes merged alone. Each part there is on the way, with the latest merge
        // made while it is there: the one it is a half of at last, and any before it.
        let Some(mut parts) = (piece.iter())
            .map(|byte| Some((*atom.get(byte)?, None)))
            .collect::<Option<Vec<(Number, Option<Number>)>>>()
        else {
            continue;
        };
        let (mut apart, mut not) = (true, Bytes::default());
        let mut last = None;
        while let Some((made, at)) = (parts.windows(2).enumerate())
            .filter_map(|(at, pair)| Some((*makes.get(&(pair[0].0, pair[1].0))?, at)))
            .min()
        {
            last = last.max(Some(made));
            for part in &mut parts {
                part.1 = part.1.max(Some(made));
            }
            // The two halves are gone: no merge named before the latest either was
            // there for may join the first part to what is before the character, or
            // the last to what is after it.
            let ends = at + 2 == parts.len();
            if at == 0 {
                joined(&mut not, parts[0].0, parts[0].1);
            }
            apart &= !ends || later(parts[at + 1].0, parts[at + 1].1);
            parts[at] = (made, None);
            parts.remove(at + 1);
        }
        // And none the whole character is a half of is named before the last inside it.
        joined(&mut not, token, last);
        apart &= later(token, last);
        if parts.len() == 1 && parts[0].0 == token && apart {
            found.insert(character, (token, not));
        }
    }
    found
}
