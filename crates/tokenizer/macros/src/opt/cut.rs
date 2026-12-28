// SPDX-License-Identifier: Apache-2.0
//! Cutting: a word is the stretches between the places no merge reaches across, and its
//! tokens are theirs, one stretch after another.
//!
//! The analysis is [`crate::passes::prove`], of the grammar: the pairs of neighbouring
//! characters some merge joins. The rewrite reads the word a character at a time, and runs
//! the program as it was on each stretch that ends where two characters meet that no merge
//! joins. Where the program first gives out the token of a word that is one, that is of
//! the word and not of its stretches: what is cut is what it does after. A word that is one
//! stretch is run on as it is, so what a later transformation does for a stretch it does
//! for those that are a part of their word.

use super::known;
use crate::ir::{Build, Expr, Given, LEN, Odds, Program, Stmt, byte, c, eight, load, select, var};
use crate::mix::{mix_two, two};
use crate::passes::prove::Joins;

/// How far the second of two characters is turned, to be none of the first's bits.
const APART: u32 = 32;

/// How many characters are one byte.
const PLAIN: usize = 128;

/// Bit `index` of a table of bits.
fn bit(table: usize, index: Expr) -> Expr {
    (load(table, index.clone() >> c(3)) >> (index & c(7))) & c(1)
}

fn set(bits: &mut [u8], index: usize) {
    bits[index / 8] |= 1 << (index % 8);
}

/// The joins as the tables a program reads them from.
struct Tables {
    /// The pairs of one-byte characters, each a bit of its own.
    near: usize,
    /// Every other pair, a bit where its characters say, and how far what they mix to is
    /// shifted to say it: one bit may be many pairs', and a stretch is then not ended
    /// where it could have been.
    far: (usize, u64),
    /// A bit for a last byte and a first byte, where what is joined is known by those.
    edges: Option<usize>,
}

impl Tables {
    fn place(before: u64, after: u64, shift: u64) -> u64 {
        two(before, after, APART) >> shift
    }

    fn write(b: &mut Build, joins: &Joins) -> Self {
        let mut near = vec![0u8; PLAIN * PLAIN / 8];
        for before in 0..PLAIN {
            for after in 0..PLAIN {
                if joins.joined(&[before as u8], &[after as u8]) {
                    set(&mut near, before * PLAIN + after);
                }
            }
        }
        let wide: Vec<&(u32, u32)> = (joins.pairs.iter())
            .filter(|(before, after)| (*before | *after) as usize >= PLAIN)
            .collect();
        let bits = (wide.len() * 16).next_power_of_two().max(64);
        let shift = 64 - bits.trailing_zeros() as u64;
        let mut far = vec![if joins.wide_firm { 0u8 } else { 0xFF }; bits / 8];
        for (before, after) in wide {
            set(
                &mut far,
                Self::place(*before as u64, *after as u64, shift) as usize,
            );
        }
        // A one-byte character that is not always a symbol of its own is joined to
        // whatever is beside it.
        let mut edges = vec![0u8; 256 * 256 / 8];
        for (last, first) in &joins.bytes {
            set(&mut edges, *last as usize * 256 + *first as usize);
        }
        for soft in (0..PLAIN).filter(|byte| !joins.firm[*byte]) {
            for other in 0..256 {
                set(&mut edges, soft * 256 + other);
                set(&mut edges, other * 256 + soft);
            }
        }
        let any = edges.iter().any(|bits| *bits != 0);
        Tables {
            near: b.table(1, near),
            far: (b.table(1, far), shift),
            edges: any.then(|| b.table(1, edges)),
        }
    }
}

/// `body` for each stretch of the word.
fn stretches(b: &mut Build, body: &[Stmt], tables: &Tables) {
    let len = var(LEN);
    let wide_of = |lead: &Expr| {
        let two = select(
            lead.clone().lt(c(0xE0)),
            c(2),
            select(lead.clone().lt(c(0xF0)), c(3), c(4)),
        );
        select(lead.clone().lt(c(0x80)), c(1), two)
    };
    let (start, at) = (b.local(c(0)), b.local(c(0)));
    b.repeat(|b| {
        let lead = b.local(byte(at.clone()));
        // Where the next character starts is known as soon as it is taken to be one byte
        // on, and not only once this one is read.
        let bytes = b.local(c(1));
        let wide = lead.clone().lt(c(PLAIN as u64)).odds(Odds::Plain).not();
        b.when(wide, |b| b.set(&bytes, wide_of(&lead)));
        let next = b.local(at.clone() + bytes.clone());
        let last = b.local(next.clone().lt(len.clone()).not().odds(Odds::Ends));
        let after = b.local(byte(next.clone()));
        let joined = b.local(c(0));
        b.when(last.clone().not(), |b| {
            let both = lead.clone() | after.clone();
            b.either(
                both.lt(c(PLAIN as u64)).odds(Odds::Plain),
                |b| {
                    b.set(
                        &joined,
                        bit(tables.near, lead.clone() * c(PLAIN as u64) + after.clone()),
                    )
                },
                |b| {
                    let mask = |bytes: Expr| (c(1) << (bytes << c(3))) - c(1);
                    let before = eight(at.clone()) & mask(bytes.clone());
                    let behind = eight(next.clone()) & mask(wide_of(&after));
                    let (far, shift) = tables.far;
                    let mixed = mix_two(before, behind, APART);
                    let pair = bit(far, mixed >> c(shift));
                    b.set(
                        &joined,
                        match tables.edges {
                            Some(edges) => {
                                let ends = byte(next.clone() - c(1)) * c(256) + after.clone();
                                pair | bit(edges, ends)
                            }
                            None => pair,
                        },
                    );
                },
            );
        });
        b.when(joined.not().odds(Odds::Cut), |b| {
            // A word that is one stretch is run on as it is, below.
            let alone = start.clone().is(c(0)).and(last.clone());
            b.leave_if(alone.odds(Odds::Alone));
            b.given(Given::Parts, |b| {
                let end = select(last.clone(), len.clone(), next.clone());
                b.within(start.clone(), end, |b| b.copy(body, &mut |_, _| false));
            });
            b.set(&start, next.clone());
        });
        b.leave_if(last.odds(Odds::Ends));
        b.set(&at, next);
    });
    let own = b.apart(body);
    b.when(start.is(c(0)).odds(Odds::Whole), |b| {
        b.copy(&own, &mut |_, _| false)
    });
}

fn returns(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Return => true,
        Stmt::If(_, then, otherwise) => returns(then) || returns(otherwise),
        Stmt::Loop(body)
        | Stmt::Scope(_, body)
        | Stmt::Within(_, _, body)
        | Stmt::Given(_, body) => returns(body),
        _ => false,
    })
}

/// `program` cut, where the grammar's joins are known and what would be cut is run to its
/// end for every word it is run on.
pub fn cut(program: &Program, joins: Option<&Joins>) -> Option<Program> {
    let body = program.body.clone();
    let (first, rest) = body.split_at(known(&body).map_or(0, |at| at + 1));
    if returns(rest) {
        return None;
    }
    let mut b = Build::on(program.clone());
    let tables = Tables::write(&mut b, joins?);
    b.copy(first, &mut |_, _| false);
    stretches(&mut b, rest, &tables);
    Some(b.finish())
}
