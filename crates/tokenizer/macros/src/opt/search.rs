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
//!
//! A short word's merges read little and a search reads the grammar's tokens wherever
//! they lie, so which is cheaper depends on how long the word is: from what length words
//! are searched is one program for each, and the cheapest is taken.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::cost;
use crate::grammar::Grammar;
use crate::ir::{
    Build, Expr, Given, Keys, LEN, Life, Odds, Program, Sought, Stmt, byte, c, load, read, var,
};
use crate::lower::Merging;
use crate::machine::Machine;
use crate::maps::{NONE, Pairs, le32};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::text::Text;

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
    /// By start: how often a text is taken to come to it where no sample says, a token
    /// being as frequent as its merge is early. One more than there are starts: the last
    /// is the start of nothing, which every token starts with.
    often: Vec<f64>,
}

impl Tokens {
    /// The start of nothing.
    fn root(&self) -> u32 {
        self.often.len() as u32 - 1
    }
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
    let mut came: Vec<(u32, f64)> = Vec::new();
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
            came.push((node, 1.0 / (number as f64 + 1.0)));
            before = node;
        }
        lens.push(piece.len() as u32);
        shorter.push(last);
    }
    steps.sort_unstable();
    steps.dedup();
    // A start and a byte are one number of 32 bits where a sample counts them.
    if made as usize + starts.len() >= (1 << 24) - 1 {
        return None;
    }
    let mut often = vec![0.0; made as usize + starts.len() + 1];
    for (node, share) in came {
        often[node as usize] += share;
    }
    Some(Tokens {
        first: first?,
        steps,
        made,
        lens,
        shorter,
        halves,
        odd,
        often,
    })
}

/// The tables the search reads.
struct Tables {
    steps: usize,
    lens: usize,
    shorter: usize,
    halves: usize,
}

/// A start that goes on to no longer one is counted from here, and no other is: so no slot
/// read from here is a step.
const LAST: u32 = 1;
/// Of a slot: the byte it is the step of, with a bit above it that every step has set;
/// above those, in so many bits, where the start it reaches is counted from; and in the
/// rest the longest token that start starts with, which may be the start itself.
const BYTE: u64 = 0x1ff;
const STEP: u64 = 0x100;
const BASE: u32 = 23;

/// Where the steps are in their table.
struct Laid {
    /// By start: what the slots of its steps are counted from, the slot of each being
    /// its byte further on. No two starts that go on are counted from the same slot, so
    /// a slot is the step of one start and one byte alone.
    bases: Vec<u32>,
    slots: Vec<u64>,
}

/// Lays the steps out: a step is read at a place its start names, with no search for it,
/// and the starts a text comes to most, `heat`, are laid first and so together, in the
/// fewest lines a cache has to hold.
fn laid(tokens: &Tokens, heat: &[u64]) -> Option<Laid> {
    let root = tokens.root() as usize;
    // The steps of each start: they are in the order of what each is from.
    let mut of = vec![(0, 0); root + 1];
    let mut at = 0;
    while at < tokens.steps.len() {
        let before = tokens.steps[at].0;
        let end = at + tokens.steps[at..].partition_point(|step| step.0 == before);
        of[before as usize] = (at, end);
        at = end;
    }
    let mut order: Vec<usize> = (0..root).filter(|node| of[*node].1 > of[*node].0).collect();
    order.sort_by(|a, b| {
        (heat[*b].cmp(&heat[*a]))
            .then(tokens.often[*b].total_cmp(&tokens.often[*a]))
            .then(a.cmp(b))
    });
    // The start of nothing goes on with every byte, from the first slot.
    let mut bases = vec![LAST; root + 1];
    bases[root] = 0;
    let mut taken = vec![true; 256];
    let mut used: HashSet<u32> = HashSet::from([0, LAST]);
    // The slots that are free before the last that is taken.
    let mut holes: BTreeSet<u32> = BTreeSet::new();
    for node in order {
        let steps = &tokens.steps[of[node].0..of[node].1];
        let lead = steps[0].1 as u32;
        let free = |slot: u32| taken.get(slot as usize).is_none_or(|taken| !taken);
        // The first free slot its first step fits with the rest of them free as well.
        let base = (holes.iter().copied())
            .chain(taken.len() as u32..)
            .filter(|slot| *slot >= lead)
            .map(|slot| slot - lead)
            .find(|base| {
                !used.contains(base) && steps[1..].iter().all(|step| free(base + step.1 as u32))
            })?;
        if base >> BASE != 0 {
            return None;
        }
        used.insert(base);
        bases[node] = base;
        for (_, byte, _) in steps {
            let slot = base + *byte as u32;
            if slot as usize >= taken.len() {
                holes.extend(taken.len() as u32..slot);
                taken.resize(slot as usize + 1, false);
            }
            taken[slot as usize] = true;
            holes.remove(&slot);
        }
    }
    // A read from any start is of a slot there is: the last start's 256th is.
    let mut slots = vec![0u64; taken.len() + 256];
    let slot = |byte: u8, node: u32, best: u32| {
        byte as u64 | STEP | (bases[node as usize] as u64) << 9 | (best as u64) << 32
    };
    let mut left: Vec<(u32, u32)> = Vec::new();
    for byte in 0..=255u8 {
        let node = tokens.first[byte as usize];
        slots[byte as usize] = slot(byte, node, node);
        left.push((node, node));
    }
    while let Some((node, best)) = left.pop() {
        let (from, to) = of[node as usize];
        for (_, byte, longer) in &tokens.steps[from..to] {
            let best = if *longer < tokens.made { *longer } else { best };
            slots[(bases[node as usize] + *byte as u32) as usize] = slot(*byte, *longer, best);
            left.push((*longer, best));
        }
    }
    Some(Laid { bases, slots })
}

/// What a search of a word does, as the program [`seek`] writes does it: each step it
/// takes, and each thing it decides. It reads what that program's tables are written from.
struct Sample<'t> {
    tokens: &'t Tokens,
    /// What each start and byte go on to.
    longer: HashMap<(u32, u8), u32>,
    /// What each two tokens make.
    made: HashMap<(u32, u32), u32>,
    /// Below what number two tokens are both of a low number.
    side: u32,
    tries: u64,
}

impl Sample<'_> {
    /// The longest token `word` goes on with from `from`. Each read of the table is
    /// said as the start it is from and the byte, as one number.
    fn longest(
        &self,
        word: &[u8],
        from: usize,
        step: &mut dyn FnMut(u64),
        say: &mut dyn FnMut(Sought, bool),
    ) -> u32 {
        step((self.tokens.root() as u64) << 8 | word[from] as u64);
        let mut node = self.tokens.first[word[from] as usize];
        let mut best = node;
        let mut at = from + 1;
        loop {
            let next = word.get(at).copied().unwrap_or(0);
            step((node as u64) << 8 | next as u64);
            let longer = self.longer.get(&(node, next));
            let ended = at >= word.len() || longer.is_none();
            say(Sought::Ended, ended);
            let Some(longer) = longer.filter(|_| !ended) else {
                return best;
            };
            node = *longer;
            if node < self.tokens.made {
                best = node;
            }
            at += 1;
        }
    }

    fn apart(&self, (mut left, mut right): (u32, u32), say: &mut dyn FnMut(Sought, bool)) -> bool {
        let halves = &self.tokens.halves;
        let mut before = NONE;
        loop {
            let near = left < self.side && right < self.side;
            let made = self.made.get(&(left, right));
            say(Sought::Near, near);
            if !near {
                say(Sought::Made, made.is_some());
            }
            let merges = made.is_some_and(|made| (*made as u64) < before);
            say(Sought::Merges, merges);
            if merges {
                return false;
            }
            let later = right < left;
            say(Sought::Later, later);
            let whole = if later {
                before = left as u64;
                left = halves[left as usize].1;
                let one = left as u64 == before;
                say(Sought::Both, one);
                one && {
                    before = right as u64 + 1;
                    right = halves[right as usize].0;
                    right as u64 + 1 == before
                }
            } else {
                before = right as u64 + 1;
                right = halves[right as usize].0;
                let one = right as u64 + 1 == before;
                say(Sought::Both, one);
                one && {
                    before = left as u64;
                    left = halves[left as usize].1;
                    left as u64 == before
                }
            };
            say(Sought::Whole, whole);
            if whole {
                return true;
            }
        }
    }

    fn seek(&self, word: &[u8], step: &mut dyn FnMut(u64), say: &mut dyn FnMut(Sought, bool)) {
        let tokens = self.tokens;
        let len = word.len();
        let mut found: Vec<u32> = Vec::new();
        let mut ends = vec![false; len + 1];
        let (mut at, mut token, mut taken) = (0, NONE as u32, true);
        let mut left = ((len as u64 * len as u64) >> self.tries) + len as u64;
        loop {
            say(Sought::Done, at >= len);
            if at >= len {
                return;
            }
            say(Sought::Spent, left == 0);
            if left == 0 {
                return;
            }
            left -= 1;
            say(Sought::Next, taken);
            if taken {
                token = self.longest(word, at, step, say);
                taken = false;
            }
            say(Sought::Odd, tokens.odd[token as usize]);
            if tokens.odd[token as usize] {
                return;
            }
            let end = at + tokens.lens[token as usize] as usize;
            let mut fits = !ends[end];
            let meets = fits && !found.is_empty();
            say(Sought::Meets, meets);
            if meets {
                fits = self.apart((found[found.len() - 1], token), say);
            }
            say(Sought::Fits, fits);
            if fits {
                found.push(token);
                at = end;
                taken = true;
                continue;
            }
            let shorter = tokens.shorter[token as usize];
            say(Sought::Shorter, shorter != NONE as u32);
            if shorter != NONE as u32 {
                token = shorter;
                continue;
            }
            say(Sought::Stuck, found.is_empty());
            let Some(last) = found.pop() else {
                return;
            };
            ends[at] = true;
            token = last;
            at -= tokens.lens[token as usize] as usize;
        }
    }
}

impl Tables {
    fn write(b: &mut Build, tokens: &Tokens, slots: &[u64]) -> Self {
        // How long a token is, and above that a bit for one of which nothing is known.
        let lens: Vec<u32> = (tokens.lens.iter().zip(&tokens.odd))
            .map(|(len, odd)| len | (*odd as u32) << 31)
            .collect();
        let halves = (tokens.halves.iter())
            .flat_map(|(left, right)| (*left as u64 | (*right as u64) << 32).to_le_bytes())
            .collect();
        let steps = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        Tables {
            steps: b.keyed(Keys::Steps, 8, steps),
            lens: b.keyed(Keys::Tokens, 4, le32(&lens)),
            shorter: b.keyed(Keys::Tokens, 4, le32(&tokens.shorter)),
            halves: b.keyed(Keys::Tokens, 8, halves),
        }
    }

    /// The longest token the word goes on with from `from`: a new local. A slot names the
    /// longest token its start starts with, so the last step taken says it.
    fn longest(&self, b: &mut Build, from: &Expr) -> Expr {
        let base = |slot: &Expr| (slot.clone() >> c(9)) & c((1 << BASE) - 1);
        let slot = b.local(load(self.steps, byte(from.clone())));
        let best = b.local(slot.clone() >> c(32));
        let from_slot = b.local(base(&slot));
        let at = b.local(from.clone() + c(1));
        b.repeat(|b| {
            // Past the word's end a byte reads as zero, which some token may go on with.
            let next = b.local(byte(at.clone()));
            let slot = b.local(load(self.steps, from_slot.clone() + next.clone()));
            let step = (slot.clone() & c(BYTE)).is(next | c(STEP));
            let ended = at.clone().lt(var(LEN)).not() | step.not();
            b.leave_if(ended.odds(Odds::Sought(Sought::Ended)));
            b.set(&best, slot.clone() >> c(32));
            b.set(&from_slot, base(&slot));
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
            let made = pairs.asked(b, left.clone(), right.clone());
            b.when(
                made.lt(before.clone()).odds(Odds::Sought(Sought::Merges)),
                |b| {
                    b.set(&apart, c(0));
                    b.push(Stmt::Break);
                },
            );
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
                right
                    .clone()
                    .lt(left.clone())
                    .odds(Odds::Sought(Sought::Later)),
                |b| {
                    right_half(b);
                    let one = left.clone().is(before.clone());
                    b.when(one.odds(Odds::Sought(Sought::Both)), |b| {
                        left_half(b);
                        b.set(&whole, (right.clone() + c(1)).is(before.clone()));
                    });
                },
                |b| {
                    left_half(b);
                    let one = (right.clone() + c(1)).is(before.clone());
                    b.when(one.odds(Odds::Sought(Sought::Both)), |b| {
                        right_half(b);
                        b.set(&whole, left.clone().is(before.clone()));
                    });
                },
            );
            b.leave_if(whole.odds(Odds::Sought(Sought::Whole)));
        });
        apart
    }
}

/// The search for a word's tokens, and behind it `merging`, the block it stands for. Of a
/// word of `len` bytes it tries `len * len >> tries` tokens and `len` more before it is
/// left for that block. A word of fewer than `from` bytes is not searched.
fn write(
    b: &mut Build,
    tables: &Tables,
    merging: &Merging,
    (name, reference): (usize, &[Stmt]),
    (from, tries): (u32, u64),
) {
    let len = var(LEN);
    b.scope(|b, done| {
        let short = len
            .clone()
            .lt(c(from as u64))
            .odds(Odds::Within(from.max(1) - 1));
        b.when(short.not(), |b| {
            b.given(Given::Longer(from), |b| {
                seek(b, tables, merging, tries, done)
            });
        });
        b.again(name, |b| b.copy(reference, &mut |_, _| false));
    });
}

/// The search itself: leaves the block `done` when it has given a word's tokens out.
fn seek(b: &mut Build, tables: &Tables, merging: &Merging, tries: u64, done: usize) {
    let len = var(LEN);
    let bit = |at: &Expr| (at.clone() >> c(6), c(1) << (at.clone() & c(63)));
    {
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
                b.leave_if(
                    at.clone()
                        .lt(len.clone())
                        .not()
                        .odds(Odds::Sought(Sought::Done)),
                );
                b.when(
                    left.clone().is(c(0)).odds(Odds::Sought(Sought::Spent)),
                    |b| b.push(Stmt::Exit(lost)),
                );
                b.set(&left, left.clone() - c(1));
                b.when(taken.clone().odds(Odds::Sought(Sought::Next)), |b| {
                    let longest = tables.longest(b, &at);
                    b.set(&token, longest);
                    b.set(&taken, c(0));
                });
                let long = b.local(load(tables.lens, token.clone()));
                b.when(
                    (long.clone() >> c(31)).odds(Odds::Sought(Sought::Odd)),
                    |b| b.push(Stmt::Exit(lost)),
                );
                let end = b.local(at.clone() + long);
                let (word, mask) = bit(&end);
                let fits = b.local((read(ends, word) & mask).is(c(0)));
                let meets = fits.clone().and(c(0).lt(count.clone()));
                b.when(meets.odds(Odds::Sought(Sought::Meets)), |b| {
                    let before = read(found, count.clone() - c(1));
                    let apart = tables.apart(b, &merging.pairs, before, token.clone());
                    b.set(&fits, apart);
                });
                b.either(
                    fits.odds(Odds::Sought(Sought::Fits)),
                    |b| {
                        b.store(found, count.clone(), token.clone());
                        b.set(&count, count.clone() + c(1));
                        b.set(&at, end.clone());
                        b.set(&taken, c(1));
                    },
                    |b| {
                        let shorter = b.local(load(tables.shorter, token.clone()));
                        b.either(
                            shorter
                                .clone()
                                .differs(c(NONE))
                                .odds(Odds::Sought(Sought::Shorter)),
                            |b| b.set(&token, shorter.clone()),
                            |b| {
                                let none = count.clone().is(c(0));
                                b.when(none.odds(Odds::Sought(Sought::Stuck)), |b| {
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
    }
}

/// The length of the words the two programs are told apart by, and how many tokens such a
/// word is taken to have.
pub const LONG: (f64, f64) = (64.0, 16.0);

/// A program whose merging can be searched for: what the search reads is written, and
/// what is left is from how long a word is searched.
pub struct Search {
    /// The program with what the search reads.
    pub tabled: Program,
    tables: Tables,
    /// How many tries a search has, as a power of two.
    tries: u64,
}

impl Search {
    /// `program`, which is [`Self::tabled`] or that with its merging rewritten, with the
    /// words of `from` bytes or more searched.
    pub fn from(&self, program: &Program, merging: &Merging, from: u32) -> Option<Program> {
        let mut b = Build::on(program.clone());
        let mut searched = false;
        b.copy(&program.body, &mut |b, stmt| match stmt {
            Stmt::Scope(name, reference) if *name == merging.block => {
                let limits = (from, self.tries);
                write(b, &self.tables, merging, (*name, reference), limits);
                searched = true;
                true
            }
            _ => false,
        });
        searched.then(|| b.finish())
    }
}

/// `program` as one whose merging can be searched for, where the grammar allows it.
pub fn search(
    program: &Program,
    merging: &Merging,
    (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
    (machine, text): (&Machine, &Text),
) -> Option<Search> {
    let tokens = tokens(grammar, derived, numbers)?;
    let made = (tokens.halves.iter().zip(0..))
        .filter(|((left, right), number)| (left, right) != (number, number))
        .map(|((left, right), number)| ((*left, *right), number));
    let mut sample = Sample {
        tokens: &tokens,
        longer: (tokens.steps.iter())
            .map(|(before, byte, longer)| ((*before, *byte), *longer))
            .collect(),
        made: made.collect(),
        side: merging.pairs.side() as u32,
        tries: 0,
    };
    // A word that is a token is not searched where the grammar has it stand for itself.
    let whole: HashSet<&[u8]> = (0..grammar.ids)
        .filter(|id| grammar.ignore_merges && grammar.insertable[*id])
        .map(|id| &grammar.pieces[id][..])
        .collect();
    // How often a search of the sample's new words reads from each start.
    let mut heat = vec![0u64; tokens.often.len()];
    for word in text.fresh().filter(|word| !whole.contains(word)) {
        sample.seek(
            word,
            &mut |step| heat[(step >> 8) as usize] += 1,
            &mut |_, _| {},
        );
    }
    let laid = laid(&tokens, &heat)?;
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let tables = Tables::write(&mut b, &tokens, &laid.slots);
    let mut search = Search {
        tabled: Program { body, ..b.finish() },
        tables,
        tries: 0,
    };
    // What the program as it was costs for a long word grows as the square of its length,
    // and what the search costs as the tokens it tries.
    let long = text.of_words(LONG.0, LONG.1);
    let merged = cost::estimate(program, machine, &long).cycles;
    let tried = cost::estimate(&search.from(&search.tabled, merging, 0)?, machine, &long).cycles
        / (LONG.1 + 1.0);
    // As many tries as cost what merging a word of that length does.
    let tries = (LONG.0 * LONG.0 * tried / merged.max(1.0)).log2().ceil();
    search.tries = tries.clamp(0.0, 32.0) as u64;
    sample.tries = search.tries;
    // What a search of each word of the sample that is new does, each read it makes said
    // as the line of the table it is of.
    let line = |step: u64| {
        let slot = laid.bases[(step >> 8) as usize] as u64 + (step & 0xff);
        slot * 8 / machine.line as u64
    };
    for text in std::iter::once(text).chain(text.start.as_deref()) {
        text.searched(|word, step, say| {
            if !whole.contains(word) {
                sample.seek(word, &mut |read| step(line(read)), say);
            }
        });
    }
    Some(search)
}
