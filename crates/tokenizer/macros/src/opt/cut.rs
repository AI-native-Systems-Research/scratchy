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

use std::rc::Rc;

use super::known;
use crate::ir::{Build, Expr, Given, LEN, Odds, Program, Stmt, byte, c, eight, load, select, var};
use crate::mix::{mix_two, two};
use crate::passes::prove::Joins;

/// Two characters that are neighbours, each its bytes as a number.
pub type Pair = (u32, u32);

/// The pairs of characters some merge joins, but those both of one byte: so many bits of the
/// one entry that what the two mix to says. They may all be bits of other pairs: a stretch
/// is then not ended where it could have been, and is longer and comes again less often.
#[derive(Clone)]
pub struct Table {
    /// How many bits a pair is, how far its second character is turned, and how far what the
    /// two mix to is shifted to say its entry.
    bits: u64,
    turn: u32,
    shift: u64,
    entries: Rc<Vec<u64>>,
    /// Which pairs of those a text has are taken to be joined and are not, and how many of
    /// all the places it could be cut at are between such.
    pub missed: Vec<Pair>,
    pub share: f64,
}

impl Table {
    /// How far what a pair mixes to is shifted to say bit `nth` of the pair's.
    fn bit(shift: u64, nth: u64) -> u64 {
        shift - 6 * (nth + 1)
    }

    /// The entry of a pair, and its bits there.
    fn at(pair: Pair, (bits, turn, shift): (u64, u32, u64)) -> (usize, u64) {
        let mixed = two(pair.0 as u64, pair.1 as u64, turn);
        let own = (0..bits).fold(0, |own, nth| {
            own | 1 << (mixed >> Self::bit(shift, nth) & 63)
        });
        ((mixed >> shift) as usize, own)
    }

    /// The tables there are to choose from, each of so many bits a pair and so much room:
    /// of those alike in that, the one turned as misses fewest of the places `parted` says a
    /// text could be cut at; and none that another is no larger than, asks no more of, and
    /// misses no more than.
    pub fn all(joins: &Joins, parted: &[(Pair, f64)]) -> Vec<Table> {
        let wide: Vec<Pair> = (joins.pairs.iter().copied())
            .filter(|(before, after)| (*before | *after) as usize >= PLAIN)
            .collect();
        let places: f64 = parted.iter().map(|(_, often)| often).sum();
        let table = |bits: u64, count: usize, turn: u32| {
            let shift = 64 - count.trailing_zeros() as u64;
            let mut entries = vec![if joins.wide_firm { 0u64 } else { !0 }; count];
            for pair in &wide {
                let (at, own) = Self::at(*pair, (bits, turn, shift));
                entries[at] |= own;
            }
            let missed: Vec<&(Pair, f64)> = (parted.iter())
                .filter(|(pair, _)| {
                    let (at, own) = Self::at(*pair, (bits, turn, shift));
                    entries[at] & own == own
                })
                .collect();
            let often: f64 = missed.iter().map(|(_, often)| often).sum();
            Table {
                bits,
                turn,
                shift,
                missed: missed.iter().map(|(pair, _)| *pair).collect(),
                share: often / places.max(1.0),
                entries: Rc::new(entries),
            }
        };
        let least = (wide.len() / 8).next_power_of_two().max(2);
        let sizes = [least, 2 * least, 4 * least, 8 * least];
        let ways = sizes
            .into_iter()
            .flat_map(|count| (1..=4).map(move |bits| (bits, count)));
        let best = ways.filter_map(|(bits, count)| {
            let turned = (1..u64::BITS).map(|turn| table(bits, count, turn));
            turned.min_by(|a, b| a.share.total_cmp(&b.share))
        });
        let mut kept: Vec<Table> = Vec::new();
        for table in best {
            let worse = |other: &Table| other.bits <= table.bits && other.share <= table.share;
            if !kept.iter().any(worse) {
                kept.push(table);
            }
        }
        kept
    }
}

/// How a word is read as it is cut.
#[derive(Clone, Copy, Default)]
pub struct Walk {
    /// Whether two characters of as many bytes as each other are read at once.
    pub paired: bool,
    /// Whether a word that has no character of more than one byte in its first eight bytes
    /// is left as it is: a word's tokens are the same whether it is cut or not.
    pub skips: bool,
}

impl Walk {
    /// Every way there is, of the words a text is split into or, where it is not, of the
    /// text: that is as long as it is, and is never left as it is.
    pub fn all(splits: bool) -> impl Iterator<Item = Walk> {
        let ways = [false, true].map(|paired| [false, true].map(|skips| Walk { paired, skips }));
        (ways.into_iter().flatten()).filter(move |walk| splits || !walk.skips)
    }
}

/// How a word is cut: by which table, and how it is read.
#[derive(Clone)]
pub struct Way {
    pub table: Table,
    pub walk: Walk,
}

/// How many characters are one byte.
const PLAIN: usize = 128;
/// The bits of eight bytes that say one is not such a character.
const HIGH: u64 = 0x8080_8080_8080_8080;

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
    /// Every other pair.
    far: usize,
    /// A bit for a last byte and a first byte, where what is joined is known by those.
    edges: Option<usize>,
}

impl Tables {
    fn write(b: &mut Build, joins: &Joins, table: &Table) -> Self {
        let mut near = vec![0u8; PLAIN * PLAIN / 8];
        for before in 0..PLAIN {
            for after in 0..PLAIN {
                if joins.joined(&[before as u8], &[after as u8]) {
                    set(&mut near, before * PLAIN + after);
                }
            }
        }
        let far = table.entries.iter().flat_map(|entry| entry.to_le_bytes());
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
            far: b.table(8, far.collect()),
            edges: any.then(|| b.table(1, edges)),
        }
    }
}

/// `body` for each stretch of the word.
fn stretches(b: &mut Build, body: &[Stmt], tables: &Tables, way: &Way) {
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
    // Whether some merge joins two characters, not both of one byte: they, and the last byte
    // of the one and the first of the other.
    let far = |b: &mut Build, (before, behind): (Expr, Expr), ends: Expr| {
        let Table {
            bits, turn, shift, ..
        } = way.table;
        let mixed = b.local(mix_two(before, behind, turn));
        let entry = b.local(load(tables.far, mixed.clone() >> c(shift)));
        let own = |nth| entry.clone() >> (mixed.clone() >> c(Table::bit(shift, nth)));
        let pair = (1..bits).fold(own(0), |all, nth| all & own(nth)) & c(1);
        match tables.edges {
            Some(edges) => pair | self::bit(edges, ends),
            None => pair,
        }
    };
    let below = |bytes: Expr| (c(1) << (bytes << c(3))) - c(1);
    let walk = |b: &mut Build| {
        b.repeat(|b| {
            let lead = b.local(byte(at.clone()));
            let (next, last) = (b.local(c(0)), b.local(c(0)));
            let joined = b.local(c(0));
            // Of a character of `bytes` bytes, whatever comes after it.
            let one = |b: &mut Build, bytes: Expr| {
                let bytes = b.local(bytes);
                b.set(&next, at.clone() + bytes.clone());
                b.set(&last, next.clone().lt(len.clone()).not().odds(Odds::Ends));
                let after = b.local(byte(next.clone()));
                b.when(last.clone().not().odds(Odds::Goes), |b| {
                    let both = lead.clone() | after.clone();
                    b.either(
                        both.lt(c(PLAIN as u64)).odds(Odds::Plain),
                        |b| {
                            let near = lead.clone() * c(PLAIN as u64) + after.clone();
                            b.set(&joined, bit(tables.near, near));
                        },
                        |b| {
                            let before = eight(at.clone()) & below(bytes.clone());
                            let behind = eight(next.clone()) & below(wide_of(&after));
                            let ends = byte(next.clone() - c(1)) * c(256) + after.clone();
                            let is = far(b, (before, behind), ends);
                            b.set(&joined, is);
                        },
                    );
                });
            };
            // Where the next character starts waits on nothing that is read where how long this
            // one is is foretold: so one of one byte is told apart by a branch, and so are two
            // of as many bytes as each other, which most of more than one are, where that costs
            // less. Those are read at once.
            b.either(
                lead.clone().lt(c(PLAIN as u64)).odds(Odds::Plain),
                |b| one(b, c(1)),
                |b| {
                    if !way.walk.paired {
                        return one(b, wide_of(&lead));
                    }
                    let read = b.local(eight(at.clone()));
                    let two = |b: &mut Build, bytes: u32| {
                        let up = c(bytes as u64 * 8);
                        b.set(&next, at.clone() + c(bytes as u64));
                        let before = read.clone() & below(c(bytes as u64));
                        let behind = b.local(read.clone() >> up.clone());
                        let ends = ((read.clone() >> (up - c(8))) & c(255)) * c(256)
                            + (behind.clone() & c(255));
                        let is = far(b, (before, behind & below(c(bytes as u64))), ends);
                        b.set(&joined, is);
                    };
                    // The bits of a first byte that say it is of so many, and what they are.
                    let are = |bytes: u32, (bits, is): (u64, u64)| {
                        let both = |of: u64| c(of | of << (bytes * 8));
                        (read.clone() & both(bits))
                            .is(both(is))
                            .odds(Odds::Pair(bytes))
                    };
                    b.either(
                        are(2, (0xE0, 0xC0)),
                        |b| two(b, 2),
                        |b| {
                            b.either(
                                are(3, (0xF0, 0xE0)),
                                |b| two(b, 3),
                                |b| one(b, wide_of(&lead)),
                            )
                        },
                    );
                },
            );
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
        })
    };
    let skips = way.walk.skips;
    match skips {
        true => {
            let starts = (eight(c(0)) & c(HIGH)).is(c(0));
            b.when(starts.not().odds(Odds::Wide), |b| {
                b.given(Given::Wide, walk)
            });
        }
        false => walk(b),
    }
    let own = b.apart(body);
    b.when(start.is(c(0)).odds(Odds::Whole { skips }), |b| {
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
/// end for every word it is run on, as `way` says.
pub fn cut(program: &Program, joins: Option<&Joins>, way: Option<&Way>) -> Option<Program> {
    let (joins, way) = (joins?, way?);
    let body = program.body.clone();
    let (first, rest) = body.split_at(known(&body).map_or(0, |at| at + 1));
    if returns(rest) {
        return None;
    }
    let mut b = Build::on(program.clone());
    let tables = Tables::write(&mut b, joins, &way.table);
    b.copy(first, &mut |_, _| false);
    stretches(&mut b, rest, &tables, way);
    Some(b.finish())
}
