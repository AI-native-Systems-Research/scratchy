// SPDX-License-Identifier: Apache-2.0
//! The front end's last step: a grammar's own meaning, as a program.
//!
//! A word starts as its atoms, and of the pairs the merge list names the one named first is
//! merged, leftmost first, until none is left. That is all this writes, as plainly as the
//! operations allow: every pair of the word is looked at for every merge. It is the program
//! every other is measured against, and the one the transformations start from.
//!
//! The tokens are known here by the numbers [`crate::passes::number`] gave them, by which
//! the merge named first is the one that makes the lowest number.

use std::collections::HashMap;

use scratchy_tokenizer_core::data::EMPTY;

use crate::grammar::Grammar;
use crate::ir::{
    Build, Expr, Keys, LEN, Life, Odds, Program, Stmt, Var, byte, c, eight, load, read, select, var,
};
use crate::maps::{Characters, NONE, Pairs, Words, le32};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;

/// The side of the grid the merges of the earliest tokens are read from, until a
/// transformation chooses one.
const SIDE: usize = 256;

/// How likely a character of a text is one the grammar has a token for.
const KNOWN: f64 = 1.0 - 1e-3;

/// The block of a program that merges a word's symbols and gives out what is left, and
/// the tables it reads.
#[derive(Clone)]
pub struct Merging {
    /// The name of the block.
    pub block: usize,
    pub pairs: Pairs,
    /// The vocabulary's id of each number.
    pub unmap: usize,
    /// Where a word of bytes is given its symbols, one for each byte.
    pub spelled: Option<Spelled>,
}

/// The block in which a word is given its first symbols: its name, the token of each byte,
/// and where the symbols are put and counted.
#[derive(Clone)]
pub struct Spelled {
    pub block: usize,
    pub atoms: usize,
    pub symbols: usize,
    pub count: Var,
}

/// The program a grammar is, as it reads: where it looks a word up among its tokens, one of
/// `near` bytes or fewer is kept as a short one.
pub fn lower(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    near: u64,
) -> (Program, Merging) {
    let mut b = Build::default();
    let len = var(LEN);
    // A word that is a token is that token, where the grammar says so.
    if grammar.ignore_merges {
        let pieces: Vec<Option<&[u8]>> = (0..grammar.ids)
            .map(|id| grammar.insertable[id].then(|| &grammar.pieces[id][..]))
            .collect();
        let words = Words::write(&mut b, &pieces, near);
        let id = words.get(&mut b);
        b.when(
            id.clone().differs(c(NONE)).odds(Odds::Token {
                one: 1.0,
                more: 0.0,
            }),
            |b| {
                b.push(Stmt::Emit(id));
                b.push(Stmt::Return);
            },
        );
    }

    // What a word is before any merge: the token of each byte, or of each character.
    let atom: HashMap<&[u8], u32> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id])
        .map(|id| (&grammar.pieces[id][..], numbers.of(id as u32)))
        .collect();
    let one = |byte: u8| match grammar.byte_level || byte < 0x80 {
        true => atom.get(&[byte][..]).copied().unwrap_or(NONE as u32),
        false => NONE as u32,
    };
    let atoms: Vec<u32> = (0..=255).map(one).collect();
    let atoms = b.table(4, le32(&atoms));
    let unmap = b.keyed(Keys::Tokens, 4, le32(&numbers.unmap));
    let mut made: Vec<(u32, u32, u32)> = (0..grammar.ids)
        .filter_map(|id| {
            let (left, right, _) = derived.split[id]?;
            Some((numbers.of(left), numbers.of(right), numbers.of(id as u32)))
        })
        .collect();
    made.sort_unstable_by_key(|(_, _, made)| *made);
    let pairs = Pairs::write(&mut b, &made, numbers.made as usize, SIDE);

    let mut block = 0;
    let mut spelled = None;
    b.scope(|b, name| {
        block = name;
        let symbols = b.array("the word's symbols", 4, Life::Scratch);
        let makes = b.array("what each symbol and the next make", 4, Life::Scratch);
        b.push(Stmt::Grow(symbols, len.clone()));
        b.push(Stmt::Grow(makes, len.clone()));
        let count = b.local(c(0));
        let Expr::Var(counted) = count else {
            unreachable!("a local is a local")
        };
        let push = |b: &mut Build, token: Expr| {
            b.store(symbols, count.clone(), token);
            b.set(&count, count.clone() + c(1));
        };
        if grammar.byte_level {
            // A byte that is no token is no symbol.
            b.scope(|b, name| {
                spelled = Some(Spelled {
                    block: name,
                    atoms,
                    symbols,
                    count: counted,
                });
                b.each(c(0), len, |b, i| {
                    let atom = b.local(load(atoms, byte(i.clone())));
                    b.when(atom.clone().differs(c(NONE)).likely(KNOWN), |b| {
                        push(b, atom)
                    });
                });
            });
        } else {
            characters(b, grammar, numbers, (&atom, atoms), &push);
        }
        b.each(c(1), count.clone(), |b, i| {
            let before = i.clone() - c(1);
            let made = pairs.get(b, read(symbols, before.clone()), read(symbols, i.clone()));
            b.store(makes, before, made);
        });
        b.repeat(|b| {
            // The merge named first, and of equals the leftmost.
            let least = b.local(c(NONE));
            let place = b.local(c(0));
            b.each(c(1), count.clone(), |b, i| {
                let before = i.clone() - c(1);
                let made = b.local(read(makes, before.clone()));
                let lower = b.local(made.clone().lt(least.clone()));
                b.set(&least, select(lower.clone(), made, least.clone()));
                b.set(&place, select(lower, before, place.clone()));
            });
            b.leave_if(least.clone().is(c(NONE)).odds(Odds::Merged(counted)));
            b.store(symbols, place.clone(), least);
            // What came after the symbol that is gone moves up.
            let (from, to) = (place.clone() + c(1), count.clone() - c(1));
            b.each_ending(from, to, Some(Odds::Shifted(counted)), |b, i| {
                b.store(symbols, i.clone(), read(symbols, i.clone() + c(1)));
                b.store(makes, i.clone(), read(makes, i.clone() + c(1)));
            });
            b.set(&count, count.clone() - c(1));
            b.store(makes, place.clone(), c(NONE));
            // The merge is as likely anywhere in the word.
            let (first, last) = (Odds::Shifted(counted), Odds::Shifted(counted));
            b.when(
                (place.clone() + c(1))
                    .lt(count.clone())
                    .not()
                    .odds(last)
                    .not(),
                |b| {
                    let (left, right) = (
                        read(symbols, place.clone()),
                        read(symbols, place.clone() + c(1)),
                    );
                    let made = pairs.get(b, left, right);
                    b.store(makes, place.clone(), made);
                },
            );
            b.when(c(0).lt(place.clone()).not().odds(first).not(), |b| {
                let before = place.clone() - c(1);
                let made = pairs.get(
                    b,
                    read(symbols, before.clone()),
                    read(symbols, place.clone()),
                );
                b.store(makes, before, made);
            });
        });
        b.each(c(0), count, |b, i| {
            b.push(Stmt::Emit(load(unmap, read(symbols, i.clone()))));
        });
    });
    let merging = Merging {
        block,
        pairs,
        unmap,
        spelled,
    };
    (b.finish(), merging)
}

/// The symbols of a word of a model of characters. A character that is a token is that
/// token. One that is not is the tokens of its bytes, where the grammar falls back to
/// bytes and has a token for each of them; and else the unknown token, where there is one,
/// which a grammar that fuses them gives once for any number in a row.
fn characters(
    b: &mut Build,
    grammar: &Grammar,
    numbers: &Numbers,
    (atom, ascii): (&HashMap<&[u8], u32>, usize),
    push: &dyn Fn(&mut Build, Expr),
) {
    let wide: Vec<(u32, u32)> = (atom.iter())
        .filter(|(piece, _)| piece.len() > 1)
        .map(|(piece, token)| {
            let mut bytes = [0u8; 4];
            bytes[..piece.len()].copy_from_slice(piece);
            (u32::from_le_bytes(bytes), *token)
        })
        .collect();
    let wide = Characters::write(b, &wide);
    let stand_in = |byte: usize| numbers.of(grammar.id_of(&format!("<0x{byte:02X}>")));
    let spelled = grammar.byte_fallback.then(|| {
        let tokens: Vec<u32> = (0..256).map(stand_in).collect();
        b.table(4, le32(&tokens))
    });
    let unknown = numbers.of(grammar.unk);
    let len = var(LEN);
    let at = b.local(c(0));
    let after_unknown = b.local(c(0));
    b.repeat(|b| {
        b.leave_if(at.clone().lt(len).not());
        let lead = b.local(byte(at.clone()));
        let two = select(
            lead.clone().lt(c(0xE0)),
            c(2),
            select(lead.clone().lt(c(0xF0)), c(3), c(4)),
        );
        let bytes = b.local(select(lead.clone().lt(c(0x80)), c(1), two));
        let token = b.local(c(NONE));
        b.either(
            lead.clone().lt(c(0x80)),
            |b| b.set(&token, load(ascii, lead.clone())),
            |b| {
                let character = eight(at.clone()) & ((c(1) << (bytes.clone() << c(3))) - c(1));
                let character = b.local(character);
                let found = wide.get(b, character, KNOWN);
                b.set(&token, found);
            },
        );
        let lost = |b: &mut Build| {
            if unknown == EMPTY {
                return;
            }
            match grammar.fuse_unk {
                true => b.when(after_unknown.clone().not(), |b| push(b, c(unknown as u64))),
                false => push(b, c(unknown as u64)),
            }
            b.set(&after_unknown, c(1));
        };
        b.either(
            token.clone().differs(c(NONE)).likely(KNOWN),
            |b| {
                push(b, token.clone());
                b.set(&after_unknown, c(0));
            },
            |b| {
                let Some(spelled) = spelled else {
                    return lost(b);
                };
                let all = b.local(c(1));
                b.each(c(0), bytes.clone(), |b, i| {
                    let token = load(spelled, byte(at.clone() + i.clone()));
                    b.set(&all, all.clone().and(token.differs(c(NONE))));
                });
                b.either(
                    all,
                    |b| {
                        b.each(c(0), bytes.clone(), |b, i| {
                            push(b, load(spelled, byte(at.clone() + i.clone())));
                        });
                        b.set(&after_unknown, c(0));
                    },
                    lost,
                );
            },
        );
        b.set(&at, at.clone() + bytes);
    });
}
