// SPDX-License-Identifier: Apache-2.0
//! Searching: a word's tokens are found as the one row of tokens that spells it of which no
//! two neighbours merge, and no pair of the word is merged to find them.
//!
//! The analysis is of the grammar. A token a word holds is what its own text merges into
//! ([`crate::passes::derive`]). The merges of a word are those of each such token alone
//! for as long as no merge reaches across where two of them meet, and the first that did
//! would reach across there with the two standing alone as well. So a row of such tokens
//! that spells the word, with no two neighbours that merge across where they meet, is the
//! word's tokens.
//!
//! Whether two tokens merge across where they meet is read from how each is made, without
//! their text, where each is made in the order the merge list names: every merge in it
//! after the merges of its two halves. The merges of two such tokens side by side then go
//! in that one order, so a token on the left ends, at any time, in a right half of what it
//! is made of, one on the right starts with a left half, and the pair of those merges
//! across if its merge is named before the one that makes the half's whole. A grammar
//! names a few merges before a half of theirs: of a token made by one, or of one, this is
//! not known.
//!
//! The rewrite takes the longest token the word goes on with, read from the grammar's
//! tokens laid out by what each starts with; takes the next shorter where the one before
//! merges with it, or where the word has no such row from its end; and takes the token
//! before back where there is none shorter. The program as it was is kept behind it, and
//! is run on a word the search comes to a token on of which the above is not known.
//!
//! A word of one character over and over has a token for every length of it, and the
//! search takes back nearly all it takes. So it is left for the program as it was once it
//! has cost what that program would: how many tokens it may try for a word of a length is
//! where [`crate::cost`] has the two cost the same.

use std::collections::HashMap;

use crate::cost;
use crate::grammar::Grammar;
use crate::ir::{Build, Expr, LEN, Life, Odds, Program, Stmt, byte, c, load, read, select, var};
use crate::lower::Merging;
use crate::machine::Machine;
use crate::maps::{NONE, Pairs, Probes, le32};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::text::Text;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const FOLD: u64 = 0xFF51_AFD7_ED55_8CCD;

/// What the grammar's tokens are laid out as, where the analysis holds.
struct Tokens {
    /// The token of each byte.
    first: Vec<u32>,
    /// What each start of a token and the byte after it go on to: the start, the byte, and
    /// the longer start. A start that is a token is known by that token's number, and one
    /// that is not by a number above every token's.
    steps: Vec<(u32, u8, u32)>,
    /// One more than the last number of a token.
    made: u32,
    /// By token: how many bytes it is, the longest token it starts with that is not it, and
    /// the two tokens it is made of, which for a token of one byte are itself.
    lens: Vec<u32>,
    shorter: Vec<u32>,
    halves: Vec<(u32, u32)>,
    /// Whether some merge that makes it is named before a half of that merge is made.
    odd: Vec<bool>,
}

/// Lays the tokens out, if every byte is one token and no two tokens are the same text.
fn tokens(grammar: &Grammar, derived: &Derived, numbers: &Numbers) -> Option<Tokens> {
    if !grammar.byte_level {
        return None;
    }
    let made = numbers.made;
    let piece = |number: u32| &grammar.pieces[numbers.unmap[number as usize] as usize][..];
    let mut known: HashMap<&[u8], u32> = HashMap::new();
    for number in 0..made {
        if piece(number).is_empty() || known.insert(piece(number), number).is_some() {
            return None;
        }
    }
    let first: Option<Vec<u32>> = (0..=255u8)
        .map(|byte| known.get(&[byte][..]).copied())
        .collect();
    let mut halves = Vec::with_capacity(made as usize);
    for number in 0..made {
        let id = numbers.unmap[number as usize] as usize;
        halves.push(match derived.split[id] {
            _ if derived.atoms[id] => (number, number),
            Some((left, right, _)) => (numbers.of(left), numbers.of(right)),
            None => return None,
        });
    }
    // A token is numbered by when its merge is named: a half with a higher number is made
    // after it. One made of such a token is as little known, however many times over.
    let mut odd: Vec<bool> = (halves.iter().zip(0..))
        .map(|((left, right), number)| *left > number || *right > number)
        .collect();
    while (0..made as usize).fold(false, |more, number| {
        let (left, right) = halves[number];
        let found = !odd[number] && (odd[left as usize] || odd[right as usize]);
        odd[number] |= found;
        more | found
    }) {}
    // Every start of a token, by its bytes.
    let mut starts: HashMap<&[u8], u32> = HashMap::new();
    let mut steps = Vec::new();
    let (mut lens, mut shorter) = (Vec::new(), Vec::new());
    for number in 0..made {
        let piece = piece(number);
        let (mut before, mut last) = (NONE as u32, NONE as u32);
        for end in 1..=piece.len() {
            let start = &piece[..end];
            let node = match known.get(start) {
                Some(token) => *token,
                None => {
                    let next = made + starts.len() as u32;
                    *starts.entry(start).or_insert(next)
                }
            };
            if end > 1 && (node >= made || node == number) {
                // Written once for each longer start: by the first token that has it.
                steps.push((before, piece[end - 1], node));
            }
            if node < made && node != number {
                last = node;
            }
            before = node;
        }
        lens.push(piece.len() as u32);
        shorter.push(last);
    }
    steps.sort_unstable();
    steps.dedup();
    // A start and a byte are one number of 32 bits where a slot holds them.
    if made as usize + starts.len() >= 1 << 24 {
        return None;
    }
    Some(Tokens {
        first: first?,
        steps,
        made,
        lens,
        shorter,
        halves,
        odd,
    })
}

/// The tables the search reads.
struct Tables {
    first: usize,
    /// The slots of the steps, how many there are, and what is known of reading them.
    steps: (usize, u64, Probes),
    made: u64,
    lens: usize,
    shorter: usize,
    halves: usize,
}

impl Tables {
    fn write(b: &mut Build, tokens: &Tokens, bytes: impl Fn(u32) -> Vec<u8>) -> Self {
        // A step is in the first free slot from where the bytes of the longer start say,
        // so where it is depends on nothing that is read on the way to it.
        let count = (tokens.steps.len() * 2).next_power_of_two().max(2);
        let mut slots = vec![u64::MAX; count];
        let mut read = 0;
        for (before, byte, node) in &tokens.steps {
            let hash = (bytes(*node).iter())
                .fold(MIX, |hash, byte| (hash ^ *byte as u64).wrapping_mul(FOLD));
            let mut at = (hash >> (64 - count.trailing_zeros())) as usize;
            read += 1;
            while slots[at] != u64::MAX {
                at = (at + 1) & (count - 1);
                read += 1;
            }
            slots[at] = ((*before as u64) << 8 | *byte as u64) | (*node as u64) << 32;
        }
        let free: Vec<bool> = slots.iter().map(|slot| *slot == u64::MAX).collect();
        let probes = Probes::of(&free, tokens.steps.len(), read);
        // How long a token is, and above that a bit for one of which nothing is known.
        let lens: Vec<u32> = (tokens.lens.iter().zip(&tokens.odd))
            .map(|(len, odd)| len | (*odd as u32) << 31)
            .collect();
        let halves = (tokens.halves.iter())
            .flat_map(|(left, right)| (*left as u64 | (*right as u64) << 32).to_le_bytes())
            .collect();
        Tables {
            first: b.table(4, le32(&tokens.first)),
            steps: (
                b.table(
                    8,
                    slots.iter().flat_map(|slot| slot.to_le_bytes()).collect(),
                ),
                count as u64,
                probes,
            ),
            made: tokens.made as u64,
            lens: b.table(4, le32(&lens)),
            shorter: b.table(4, le32(&tokens.shorter)),
            halves: b.table(8, halves),
        }
    }

    /// The longest token the word goes on with from `from`: a new local.
    fn longest(&self, b: &mut Build, from: &Expr) -> Expr {
        let (steps, count, probes) = self.steps;
        let lead = b.local(byte(from.clone()));
        let node = b.local(load(self.first, lead.clone()));
        let best = b.local(node.clone());
        let hash = b.local((c(MIX) ^ lead) * c(FOLD));
        let at = b.local(from.clone() + c(1));
        b.repeat(|b| {
            let next = b.local(byte(at.clone()));
            b.set(&hash, (hash.clone() ^ next.clone()) * c(FOLD));
            let key = b.local((node.clone() << c(8)) | next);
            let place = b.local(hash.clone() >> c(64 - count.trailing_zeros() as u64));
            let longer = b.local(c(NONE));
            b.repeat(|b| {
                let slot = b.local(load(steps, place.clone()));
                b.leave_if(slot.clone().is(c(u64::MAX)).odds(Odds::Bytes));
                let same = (slot.clone() & c(0xffff_ffff)).is(key.clone());
                b.when(same.likely(probes.hit()), |b| {
                    b.set(&longer, slot.clone() >> c(32));
                    b.push(Stmt::Break);
                });
                b.set(&place, (place.clone() + c(1)) & c(count - 1));
            });
            // Past the word's end a byte reads as zero, which some token may go on with.
            let ended = at.clone().lt(var(LEN)).not() | longer.clone().is(c(NONE));
            b.leave_if(ended.odds(Odds::Bytes));
            b.set(&node, longer.clone());
            let token = longer.clone().lt(c(self.made));
            b.set(&best, select(token, longer, best.clone()));
            b.set(&at, at.clone() + c(1));
        });
        best
    }

    /// Whether no merge reaches across where `left` and `right` meet: a new local.
    fn apart(&self, b: &mut Build, pairs: &Pairs, left: Expr, right: Expr) -> Expr {
        let halves = self.halves;
        let apart = b.local(c(1));
        let (left, right) = (b.local(left), b.local(right));
        // A pair merges across if what it makes is made before this.
        let before = b.local(c(NONE));
        b.repeat(|b| {
            let made = pairs.get(b, left.clone(), right.clone());
            b.when(made.lt(before.clone()).likely(0.1), |b| {
                b.set(&apart, c(0));
                b.push(Stmt::Break);
            });
            // The one made later is taken apart: the left into its right half, the right
            // into its left. One of a single byte is its own halves.
            let whole = b.local(c(0));
            let right_half = |b: &mut Build| {
                b.set(&before, left.clone());
                b.set(&left, load(halves, left.clone()) >> c(32));
            };
            let left_half = |b: &mut Build| {
                b.set(&before, right.clone() + c(1));
                b.set(&right, load(halves, right.clone()) & c(0xffff_ffff));
            };
            b.either(
                right.clone().lt(left.clone()).likely(0.5),
                |b| {
                    right_half(b);
                    b.when(left.clone().is(before.clone()).likely(0.3), |b| {
                        left_half(b);
                        b.set(&whole, (right.clone() + c(1)).is(before.clone()));
                    });
                },
                |b| {
                    left_half(b);
                    b.when((right.clone() + c(1)).is(before.clone()).likely(0.3), |b| {
                        right_half(b);
                        b.set(&whole, left.clone().is(before.clone()));
                    });
                },
            );
            b.leave_if(whole.likely(0.3));
        });
        apart
    }
}

/// The search for a word's tokens, and behind it `merging`, the block it stands for. Of a
/// word of `len` bytes it tries `len * len >> tries` tokens and `len` more before it is
/// left for that block.
fn write(
    b: &mut Build,
    tables: &Tables,
    merging: &Merging,
    (name, reference): (usize, &[Stmt]),
    tries: u64,
) {
    let len = var(LEN);
    let bit = |at: &Expr| (at.clone() >> c(6), c(1) << (at.clone() & c(63)));
    b.scope(|b, done| {
        b.scope(|b, lost| {
            let found = b.array("the tokens found so far", 4, Life::Scratch);
            // A bit for each place in the word no row of tokens goes on from.
            let ends = b.array("the places nothing goes on from", 8, Life::Scratch);
            b.push(Stmt::Grow(found, len.clone()));
            b.push(Stmt::Grow(ends, (len.clone() >> c(6)) + c(1)));
            b.each(c(0), (len.clone() >> c(6)) + c(1), |b, i| {
                b.store(ends, i.clone(), c(0));
            });
            let (count, at) = (b.local(c(0)), b.local(c(0)));
            let (token, taken) = (b.local(c(NONE)), b.local(c(1)));
            let left = b.local(((len.clone() * len.clone()) >> c(tries)) + len.clone());
            b.repeat(|b| {
                b.leave_if(at.clone().lt(len.clone()).not().odds(Odds::Tokens));
                b.when(left.clone().is(c(0)).likely(0.0), |b| {
                    b.push(Stmt::Exit(lost))
                });
                b.set(&left, left.clone() - c(1));
                b.when(taken.clone().likely(0.9), |b| {
                    let longest = tables.longest(b, &at);
                    b.set(&token, longest);
                    b.set(&taken, c(0));
                });
                let long = b.local(load(tables.lens, token.clone()));
                b.when((long.clone() >> c(31)).likely(0.0), |b| {
                    b.push(Stmt::Exit(lost))
                });
                let end = b.local(at.clone() + long);
                let (word, mask) = bit(&end);
                let fits = b.local((read(ends, word) & mask).is(c(0)));
                b.when(fits.clone().and(c(0).lt(count.clone())).likely(0.7), |b| {
                    let before = read(found, count.clone() - c(1));
                    let apart = tables.apart(b, &merging.pairs, before, token.clone());
                    b.set(&fits, apart);
                });
                b.either(
                    fits.likely(0.9),
                    |b| {
                        b.store(found, count.clone(), token.clone());
                        b.set(&count, count.clone() + c(1));
                        b.set(&at, end.clone());
                        b.set(&taken, c(1));
                    },
                    |b| {
                        let shorter = b.local(load(tables.shorter, token.clone()));
                        b.either(
                            shorter.clone().differs(c(NONE)).likely(0.9),
                            |b| b.set(&token, shorter.clone()),
                            |b| {
                                b.when(count.clone().is(c(0)).likely(0.0), |b| {
                                    b.push(Stmt::Exit(lost));
                                });
                                let (word, mask) = bit(&at);
                                b.store(ends, word.clone(), read(ends, word) | mask);
                                b.set(&count, count.clone() - c(1));
                                b.set(&token, read(found, count.clone()));
                                b.set(&at, at.clone() - load(tables.lens, token.clone()));
                            },
                        );
                    },
                );
            });
            b.each(c(0), count, |b, i| {
                b.push(Stmt::Emit(load(merging.unmap, read(found, i.clone()))));
            });
            b.push(Stmt::Exit(done));
        });
        b.again(name, |b| b.copy(reference, &mut |_, _| false));
    });
}

/// The length of the words the two programs are told apart by, and how many tokens such a
/// word is taken to have.
const LONG: (f64, f64) = (64.0, 16.0);

/// `program` with its merging searched for, where the grammar allows it.
pub fn search(
    program: &Program,
    merging: &Merging,
    (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
    (machine, text): (&Machine, &Text),
) -> Option<Program> {
    // What the program as it was costs for a long word grows as the square of its length,
    // and what the search costs as the tokens it tries.
    let long = text.of_words(LONG.0, LONG.1);
    let merged = cost::estimate(program, machine, &long).cycles;
    let searched = searched(program, merging, (grammar, derived, numbers), 0)?;
    let tried = cost::estimate(&searched, machine, &long).cycles / (LONG.1 + 1.0);
    // As many tries as cost what merging a word of that length does.
    let tries = (LONG.0 * LONG.0 * tried / merged.max(1.0))
        .log2()
        .ceil()
        .clamp(0.0, 32.0);
    self::searched(program, merging, (grammar, derived, numbers), tries as u64)
}

fn searched(
    program: &Program,
    merging: &Merging,
    (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
    tries: u64,
) -> Option<Program> {
    let tokens = tokens(grammar, derived, numbers)?;
    // The bytes of a start, which is a token or what one starts with.
    let mut starts: HashMap<u32, (u32, usize)> = HashMap::new();
    for number in 0..tokens.made {
        starts.insert(number, (number, tokens.lens[number as usize] as usize));
    }
    let piece = |number: u32| &grammar.pieces[numbers.unmap[number as usize] as usize][..];
    for number in 0..tokens.made {
        // A start that is no token is some token's bytes up to a step that reaches it.
        let piece = piece(number);
        let mut node = tokens.first[piece[0] as usize];
        for end in 2..=piece.len() {
            let Ok(step) = (tokens.steps)
                .binary_search_by_key(&(node, piece[end - 1]), |(before, byte, _)| {
                    (*before, *byte)
                })
            else {
                break;
            };
            node = tokens.steps[step].2;
            starts.entry(node).or_insert((number, end));
        }
    }
    let bytes = |node: u32| {
        let (token, len) = starts[&node];
        piece(token)[..len].to_vec()
    };
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let tables = Tables::write(&mut b, &tokens, bytes);
    let mut searched = false;
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Scope(name, reference) if *name == merging.block => {
            write(b, &tables, merging, (*name, reference), tries);
            searched = true;
            true
        }
        _ => false,
    });
    searched.then(|| b.finish())
}
