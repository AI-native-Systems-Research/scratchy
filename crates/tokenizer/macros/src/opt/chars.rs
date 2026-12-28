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
//! The rewrite reads the word a character at a time. One of more than one byte is looked
//! up by its number among the characters the analysis holds for, and is its token; any
//! other is the tokens of its bytes, as before.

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

/// The characters that are symbols from the start, each with its token's number.
fn whole(grammar: &Grammar, derived: &Derived, numbers: &Numbers) -> Vec<(char, u32)> {
    // What each two tokens make, and the merge named first of those each token is the
    // left half of, and the right, with a neighbour of a character as the other half: a
    // merge is named when what it makes is numbered.
    let mut makes: HashMap<(u32, u32), u32> = HashMap::new();
    let (mut after, mut before): (HashMap<u32, u32>, HashMap<u32, u32>) = Default::default();
    for (id, split) in derived.split.iter().enumerate() {
        let Some((left, right, _)) = *split else {
            continue;
        };
        // A text is whole characters: what is beside a character ends where one may end,
        // or starts where one starts, so a merge of a token that does not is not one that
        // joins a character to its neighbour.
        let ends = ends(&grammar.pieces[left as usize]);
        let starts = !(0x80..0xC0).contains(&grammar.pieces[right as usize][0]);
        let (left, right, made) = (numbers.of(left), numbers.of(right), numbers.of(id as u32));
        makes.insert((left, right), made);
        for (first, half, beside) in [(&mut after, left, starts), (&mut before, right, ends)] {
            if beside {
                let first = first.entry(half).or_insert(made);
                *first = (*first).min(made);
            }
        }
    }
    let atom: HashMap<u8, u32> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id] && grammar.pieces[*id].len() == 1)
        .map(|id| (grammar.pieces[id][0], numbers.of(id as u32)))
        .collect();
    let later = |first: &HashMap<u32, u32>, token: u32, last: u32| {
        first.get(&token).is_none_or(|named| *named > last)
    };
    let mut found = Vec::new();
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
        let mut apart = true;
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
            apart &= at > 0 || later(&before, parts[0].0, parts[0].1);
            apart &= !ends || later(&after, parts[at + 1].0, parts[at + 1].1);
            parts[at] = (made, 0);
            parts.remove(at + 1);
        }
        // And none the whole character is a half of is named before the last inside it.
        apart &= later(&before, token, last) && later(&after, token, last);
        if parts.len() == 1 && parts[0].0 == token && apart {
            found.push((character, token));
        }
    }
    found
}

/// How many of a text's characters of more than one byte are among `found`.
fn share(found: &HashMap<char, u32>, numbers: &Numbers, text: &Text) -> f64 {
    let (mut held, mut all) = (0.0, 0.0);
    let fresh = text
        .fresh()
        .filter_map(|word| std::str::from_utf8(word).ok());
    for character in fresh.flat_map(str::chars).filter(|c| c.len_utf8() > 1) {
        held += found.contains_key(&character) as u8 as f64;
        all += 1.0;
    }
    if all > 0.0 {
        return held / all;
    }
    // Where no sample says: a token is as frequent as its merge is early, and a character
    // that is no token at all is as one made last.
    let often = |token: &u32| 1.0 / (*token as f64 + 1.0);
    let held: f64 = found.values().map(often).sum();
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
    let found: HashMap<char, u32> = whole(grammar, derived, numbers).into_iter().collect();
    let highest = found.keys().map(|character| *character as u64).max()?;
    let held = share(&found, numbers, text);
    // The table: for each block of characters which of the blocks of tokens is its, the
    // first being that of the blocks that hold none.
    let size = 1usize << BLOCK;
    let limit = (highest >> BLOCK) + 1;
    let mut blocks = vec![0u32; limit as usize];
    let mut tokens = vec![NONE as u32; size];
    for (character, token) in &found {
        let point = *character as usize;
        let block = &mut blocks[point >> BLOCK];
        if *block == 0 {
            *block = (tokens.len() / size) as u32;
            tokens.resize(tokens.len() + size, NONE as u32);
        }
        tokens[*block as usize * size + point % size] = *token;
    }
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let (blocks, tokens) = (b.table(4, le32(&blocks)), b.table(4, le32(&tokens)));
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
                            b.either(
                                token.clone().differs(c(NONE)).likely(held),
                                |b| {
                                    push(b, token.clone());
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
