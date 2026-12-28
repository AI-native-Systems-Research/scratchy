// SPDX-License-Identifier: Apache-2.0
//! Characters first: a character of more than one byte that is a token is a symbol of its
//! word from the start, and none of the merges that make it of its bytes is made.
//!
//! The analysis is of the grammar. A character's bytes merge, in a word, as they do alone
//! for as long as no merge joins a part of it to what is beside it; and while a part is
//! there, there is a merge inside the character to make, named no later than the latest
//! of those made while it is. So where every merge that could join a part to a neighbour
//! is named after those, none is made before the character is whole: a part that starts
//! the character is the right half of such a merge, of which the left half ends where a
//! character may, and a part that ends it is the left half of one whose right half
//! starts where a character does. The merges made meanwhile of what is beside the
//! character are each named before a merge inside it, and so before any merge the whole
//! character is a half of, where those too are all named after the last merge inside it.
//! A word that starts with the character whole then makes those same merges first and
//! comes to where the word of bytes is when the character is whole, and from there the
//! two are one word.
//!
//! A merge that is named too early for that has a left half which ends in some byte, and
//! is not there where the byte before the character is another: so for each character the
//! analysis holds, it holds but after some bytes, often none.
//!
//! The rewrite reads the word a character at a time. One of more than one byte is looked
//! up by its number among the characters the analysis holds for, and is its token where
//! the byte before it is not one of those it does not hold after; any other is the tokens
//! of its bytes, as before.

use std::collections::HashMap;

use crate::grammar::Grammar;
use crate::ir::{Build, Expr, LEN, Odds, Program, Stmt, byte, c, eight, load, select, var};
use crate::lower::Merging;
use crate::maps::{NONE, le32};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::passes::prove;
use crate::text::Text;

/// How likely a byte of a text is one the grammar has a token for.
const KNOWN: f64 = 1.0 - 1e-3;

/// How many characters a block of the table holds, as a power of two.
const BLOCK: u64 = 6;

/// Whether a character may end where `piece` does: the last character it has the first
/// byte of is as long as that byte says, or it has the first byte of none and is the end
/// of one that starts before it.
fn ends(piece: &[u8]) -> bool {
    let lead = piece.iter().rposition(|byte| !(0x80..0xC0).contains(byte));
    lead.is_none_or(|lead| prove::wide(piece[lead]) == piece.len() - lead)
}

/// A set of bytes, a bit each.
type Bytes = [u64; 4];

/// Whether `byte` is one of `bytes`.
fn among(bytes: &Bytes, byte: u8) -> bool {
    bytes[byte as usize / 64] >> (byte % 64) & 1 == 1
}

/// The characters that are symbols from the start, each with its token's number and the
/// bytes it is not one after.
fn whole(grammar: &Grammar, derived: &Derived, numbers: &Numbers) -> HashMap<char, (u32, Bytes)> {
    // What each two tokens make, and the merge named first of those each token is the
    // left half of with a neighbour of a character as the other half, and of those it is
    // the right half of, by the last byte of the left: a merge is named when what it makes
    // is numbered.
    let mut makes: HashMap<(u32, u32), u32> = HashMap::new();
    let mut after: HashMap<u32, u32> = HashMap::new();
    let mut before: HashMap<u32, HashMap<u8, u32>> = HashMap::new();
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
    let atom: HashMap<u8, u32> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id] && grammar.pieces[*id].len() == 1)
        .map(|id| (grammar.pieces[id][0], numbers.of(id as u32)))
        .collect();
    let later = |token: u32, last: u32| after.get(&token).is_none_or(|named| *named > last);
    // The bytes after which `token` is the right half of a merge named no later than `last`.
    let joined = |not: &mut Bytes, token: u32, last: u32| {
        for (byte, named) in before.get(&token).into_iter().flatten() {
            if *named <= last {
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
            .map(|byte| Some((*atom.get(byte)?, 0)))
            .collect::<Option<Vec<(u32, u32)>>>()
        else {
            continue;
        };
        let (mut apart, mut not) = (true, Bytes::default());
        let mut last = 0;
        while let Some((made, at)) = (parts.windows(2).enumerate())
            .filter_map(|(at, pair)| Some((*makes.get(&(pair[0].0, pair[1].0))?, at)))
            .min()
        {
            last = last.max(made);
            for part in &mut parts {
                part.1 = part.1.max(made);
            }
            // The two halves are gone: no merge named before the latest either was
            // there for may join the first part to what is before the character, or
            // the last to what is after it.
            let ends = at + 2 == parts.len();
            if at == 0 {
                joined(&mut not, parts[0].0, parts[0].1);
            }
            apart &= !ends || later(parts[at + 1].0, parts[at + 1].1);
            parts[at] = (made, 0);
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

/// How many of a text's characters of more than one byte are among `found`.
fn share(found: &HashMap<char, (u32, Bytes)>, numbers: &Numbers, text: &Text) -> f64 {
    let (mut held, mut all) = (0.0, 0.0);
    let fresh = text
        .fresh()
        .filter_map(|word| std::str::from_utf8(word).ok());
    for word in fresh {
        for (at, character) in word.char_indices().filter(|(_, c)| c.len_utf8() > 1) {
            let before = at.checked_sub(1).map(|at| word.as_bytes()[at]);
            let taken = |(_, not): &(u32, Bytes)| before.is_none_or(|byte| !among(not, byte));
            held += found.get(&character).is_some_and(taken) as u8 as f64;
            all += 1.0;
        }
    }
    if all > 0.0 {
        return held / all;
    }
    // Where no sample says: a token is as frequent as its merge is early, and a character
    // that is no token at all is as one made last.
    let often = |token: &u32| 1.0 / (*token as f64 + 1.0);
    let held: f64 = found.values().map(|(token, _)| often(token)).sum();
    held / (held + often(&numbers.made))
}

/// `program` with the characters that are symbols from the start taken so, where it gives
/// a word of bytes its symbols and there are such characters.
pub fn chars(
    program: &Program,
    merging: &Merging,
    (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
    text: &Text,
) -> Option<Program> {
    let spelled = merging.spelled.as_ref()?;
    let found = whole(grammar, derived, numbers);
    let highest = found.keys().map(|character| *character as u64).max()?;
    let held = share(&found, numbers, text);
    // The table: for each block of characters which of the blocks of tokens is its, the
    // first being that of the blocks that hold none.
    // A token has with it which of the sets of bytes is of those it is not taken after,
    // the first being that of none.
    let mut sets = vec![Bytes::default()];
    let most = found.values().map(|(token, _)| *token).max()?;
    let token_bits = u32::BITS - most.leading_zeros();
    let size = 1usize << BLOCK;
    let limit = (highest >> BLOCK) + 1;
    let mut blocks = vec![0u32; limit as usize];
    let mut tokens = vec![NONE as u32; size];
    let mut found: Vec<(char, (u32, Bytes))> = found.into_iter().collect();
    found.sort_unstable();
    for (character, (token, not)) in &found {
        let point = *character as usize;
        let set = sets.iter().position(|set| set == not).unwrap_or(sets.len());
        if set == sets.len() {
            sets.push(*not);
        }
        let block = &mut blocks[point >> BLOCK];
        if *block == 0 {
            *block = (tokens.len() / size) as u32;
            tokens.resize(tokens.len() + size, NONE as u32);
        }
        tokens[*block as usize * size + point % size] = token | (set as u32) << token_bits;
    }
    if sets.len() >= 1 << (u32::BITS - token_bits) {
        return None;
    }
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let (blocks, tokens) = (b.table(4, le32(&blocks)), b.table(4, le32(&tokens)));
    let not = (sets.len() > 1).then(|| {
        let bytes = sets.iter().flatten().flat_map(|bits| bits.to_le_bytes());
        b.table(1, bytes.collect())
    });
    let (symbols, count) = (spelled.symbols, var(spelled.count));
    let push = |b: &mut Build, token: Expr| {
        b.store(symbols, count.clone(), token);
        b.set(&count, count.clone() + c(1));
    };
    // A byte that is no token is no symbol.
    let one = |b: &mut Build, lead: &Expr, at: &Expr| {
        let atom = b.local(load(spelled.atoms, lead.clone()));
        b.when(atom.clone().differs(c(NONE)).likely(KNOWN), |b| {
            push(b, atom)
        });
        b.set(at, at.clone() + c(1));
    };
    let mut written = false;
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Scope(name, _) if *name == spelled.block => {
            b.again(*name, |b| {
                let at = b.local(c(0));
                b.repeat(|b| {
                    b.leave_if(at.clone().lt(var(LEN)).not().odds(Odds::Ends));
                    let lead = b.local(byte(at.clone()));
                    // A byte that goes on a character is here only after one that was
                    // taken alone.
                    b.either(
                        lead.clone().lt(c(0xC0)).odds(Odds::Plain),
                        |b| one(b, &lead, &at),
                        |b| {
                            let wide = select(lead.clone().lt(c(0xF0)), c(3), c(4));
                            let bytes = b.local(select(lead.clone().lt(c(0xE0)), c(2), wide));
                            // The character's number, of four bytes and then of as many
                            // as it has.
                            let four = b.local(eight(at.clone()));
                            let six = |at: u64| (four.clone() >> c(8 * at)) & c(0x3F);
                            let point = (lead.clone() & (c(0xFF) >> (bytes.clone() + c(1))))
                                << c(18)
                                | six(1) << c(12)
                                | six(2) << c(6)
                                | six(3);
                            let point = b.local(point >> ((c(4) - bytes.clone()) * c(6)));
                            let high = b.local(point.clone() >> c(BLOCK));
                            let block = load(blocks, select(high.clone().lt(c(limit)), high, c(0)));
                            let place = block << c(BLOCK) | point & c(size as u64 - 1);
                            let token = b.local(load(tokens, place));
                            let mut taken = token.clone().differs(c(NONE));
                            if let Some(not) = not {
                                // The word's first character has none before it, and is
                                // looked at itself: its first byte, which ends no token
                                // that ends where a character does.
                                let first = at.clone().is(c(0));
                                let before = byte(select(first, c(0), at.clone() - c(1)));
                                let before = b.local(before);
                                let set = (token.clone() >> c(token_bits as u64)) << c(5);
                                let eight = load(not, set + (before.clone() >> c(3)));
                                let one = (eight >> (before & c(7))) & c(1);
                                taken = taken.and(one.not());
                            }
                            let number = token & c((1 << token_bits) - 1);
                            b.either(
                                taken.likely(held),
                                |b| {
                                    push(b, number.clone());
                                    b.set(&at, at.clone() + bytes.clone());
                                },
                                |b| one(b, &lead, &at),
                            );
                        },
                    );
                });
            });
            written = true;
            true
        }
        _ => false,
    });
    written.then(|| b.finish())
}
