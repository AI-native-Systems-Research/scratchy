// SPDX-License-Identifier: Apache-2.0
//! What the grammar gives as a function of finitely many keys, as tables and the operations
//! that read them: the merges by their two tokens, the vocabulary by a word's bytes.

use crate::ir::{Build, Expr, Keys, LEN, Odds, Sought, Stmt, c, eight, load, select, var};

/// What a table says of a key it does not have.
pub const NONE: u64 = u32::MAX as u64;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// How many slots are read to find a key and to find there is none, in a table of slots
/// where a key is in the first free one from its own: what is known of it once it is
/// written.
#[derive(Clone, Copy)]
pub struct Probes {
    found: f64,
    none: f64,
}

impl Probes {
    /// Of a table where `free` says which slots are, and whose keys were `read` slots from
    /// their own in all.
    pub fn of(free: &[bool], keys: usize, read: usize) -> Self {
        // From each slot, how many are read up to the first free one.
        let mut run = 0;
        let mut none = 0;
        for at in (0..free.len() * 2).rev() {
            run = if free[at % free.len()] { 1 } else { run + 1 };
            if at < free.len() {
                none += run.min(free.len());
            }
        }
        Probes {
            found: read as f64 / keys.max(1) as f64,
            none: none as f64 / free.len().max(1) as f64,
        }
    }

    /// How likely a slot read is the key's, where the table has it.
    pub fn hit(self) -> f64 {
        1.0 / self.found.max(1.0)
    }

    /// How likely a slot read is free, where the table has no such key.
    fn miss(self) -> f64 {
        1.0 / self.none.max(1.0)
    }
}

/// What two tokens make, by their numbers.
///
/// A pair of two numbers below `side` is an entry of a grid. Every other pair is in a table
/// of slots, twice as many as there are such pairs: a slot is the pair and what it makes in
/// one entry, and a pair is in the first free slot from where its numbers say.
#[derive(Clone, Copy)]
pub struct Pairs {
    side: u64,
    grid: usize,
    slots: Option<(usize, u64, Probes)>,
    bits: u64,
}

impl Pairs {
    /// Writes the tables for `made`, each a left number, a right number, and what they make.
    pub fn write(b: &mut Build, made: &[(u32, u32, u32)], tokens: usize, side: usize) -> Self {
        let bits = (usize::BITS - tokens.saturating_sub(1).leading_zeros()).max(1) as u64;
        let near = |token: u32| (token as usize) < side;
        let mut grid = vec![NONE as u32; side * side];
        let apart = made
            .iter()
            .filter(|(left, right, _)| !(near(*left) && near(*right)))
            .count();
        let count = (apart * 2).next_power_of_two();
        let mut slots = vec![u64::MAX; if apart == 0 { 0 } else { count }];
        let mut read = 0;
        for (left, right, made) in made {
            if near(*left) && near(*right) {
                grid[*left as usize * side + *right as usize] = *made;
                continue;
            }
            let mut at = Self::place(*left as u64, *right as u64, count as u64) as usize;
            read += 1;
            while slots[at] != u64::MAX {
                at = (at + 1) & (count - 1);
                read += 1;
            }
            slots[at] = *left as u64 | (*right as u64) << bits | (*made as u64) << (2 * bits);
        }
        let grid = b.keyed(Keys::Pairs, 4, le32(&grid));
        let slots = (apart != 0).then(|| {
            let free: Vec<bool> = slots.iter().map(|slot| *slot == u64::MAX).collect();
            let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
            (
                b.keyed(Keys::Pairs, 8, bytes),
                count as u64,
                Probes::of(&free, apart, read),
            )
        });
        Pairs {
            side: side as u64,
            grid,
            slots,
            bits,
        }
    }

    fn place(left: u64, right: u64, count: u64) -> u64 {
        ((left << 32 | right).wrapping_mul(MIX)) >> (64 - count.trailing_zeros())
    }

    /// Below what number two tokens are both of a low number.
    pub fn side(&self) -> u64 {
        self.side
    }

    /// What `left` and `right` make, or [`NONE`]: a new local. The two are neighbours
    /// that merging asks after.
    pub fn get(&self, b: &mut Build, left: Expr, right: Expr) -> Expr {
        let side = self.side as u32;
        let apart = |merge: f64, none: f64| Odds::Apart { side, merge, none };
        self.read(b, (left, right), Odds::Near(side), &apart)
    }

    /// The same, of two tokens a search asks after.
    pub fn asked(&self, b: &mut Build, left: Expr, right: Expr) -> Expr {
        let apart = |merge: f64, none: f64| Odds::Asked { merge, none };
        self.read(b, (left, right), Odds::Sought(Sought::Near), &apart)
    }

    /// What `left` and `right` make: `near` is how likely both have a low number, and
    /// `apart` how likely a thing is of two that do not, given how likely it is where
    /// they are a merge's and where they are not.
    fn read(
        &self,
        b: &mut Build,
        (left, right): (Expr, Expr),
        near: Odds,
        apart: &dyn Fn(f64, f64) -> Odds,
    ) -> Expr {
        let made = b.local(c(NONE));
        let (side, grid, bits) = (self.side, self.grid, self.bits);
        let near = (left.clone() | right.clone()).lt(c(side)).odds(near);
        let cell = left.clone() * c(side) + right.clone();
        let Some((slots, count, probes)) = self.slots else {
            b.when(near, |b| b.set(&made, load(grid, cell)));
            return made;
        };
        b.either(
            near,
            |b| b.set(&made, load(grid, cell)),
            |b| {
                let pair = b.local(left.clone() | (right.clone() << c(bits)));
                let mixed = ((left << c(32)) | right) * c(MIX);
                let at = b.local(mixed >> c(64 - count.trailing_zeros() as u64));
                b.repeat(|b| {
                    let slot = b.local(load(slots, at.clone()));
                    let free = slot.clone().is(c(u64::MAX));
                    b.leave_if(free.odds(apart(0.0, probes.miss())));
                    b.when(
                        (slot.clone() & c((1 << (2 * bits)) - 1))
                            .is(pair.clone())
                            .odds(apart(probes.hit(), 0.0)),
                        |b| {
                            b.set(&made, slot.clone() >> c(2 * bits));
                            b.push(Stmt::Break);
                        },
                    );
                    b.set(&at, (at.clone() + c(1)) & c(count - 1));
                });
            },
        );
        made
    }
}

/// A table of keys, each kept at one of two places that it alone says.
///
/// There are two tables of as many slots. A key has one slot in each, where what it mixes
/// to says, and is in one of the two: so it is found, or found not to be there, in two
/// reads at most and no search. The keys are put in turn each in its slot of the first
/// table where that is free, so those that come first are found in one read; the rest go
/// to their slot of the second, and a key that was there to its slot of the other table,
/// until none is left over. A slot is two entries: the key, and beside it what is kept
/// with it, which is not zero.
#[derive(Clone, Copy)]
struct Twice {
    tables: [usize; 2],
    turns: [u64; 2],
    bits: u32,
    /// How likely a key that is asked for is in the first table, where the key that
    /// comes `n`th is asked for `1 / n` as often as the first: Zipf's law.
    first: f64,
}

const FOLD: u64 = 0xFF51_AFD7_ED55_8CCD;
const TURN: u64 = 0xD6E8_FEB8_6659_FD93;

impl Twice {
    fn slot(mixed: u64, turn: u64, bits: u32) -> usize {
        (mixed.wrapping_mul(turn) >> (64 - bits)) as usize
    }

    /// Which of `keys`, each what it mixes to, each slot of each table of `1 << bits`
    /// slots holds, where every key can be given one.
    fn seated(keys: &[u64], turns: [u64; 2], bits: u32) -> Option<[Vec<u32>; 2]> {
        const FREE: u32 = u32::MAX;
        let mut tables = [vec![FREE; 1 << bits], vec![FREE; 1 << bits]];
        let mut left = Vec::new();
        for (key, mixed) in keys.iter().enumerate() {
            let slot = &mut tables[0][Self::slot(*mixed, turns[0], bits)];
            match *slot {
                FREE => *slot = key as u32,
                _ => left.push(key as u32),
            }
        }
        for key in left {
            // A key that is moved on and on has come round to where it was.
            let (mut key, mut table, mut moves) = (key, 1, 0);
            while key != FREE {
                if moves > 512 {
                    return None;
                }
                let slot = Self::slot(keys[key as usize], turns[table], bits);
                key = std::mem::replace(&mut tables[table][slot], key);
                table = 1 - table;
                moves += 1;
            }
        }
        Some(tables)
    }

    /// Writes the tables for `keys`: what each mixes to, the key, and what is kept with
    /// it. No more than two of them mix to the same; those asked for most come first.
    fn write(b: &mut Build, keys: &[(u64, u64, u64)]) -> Self {
        let mixed: Vec<u64> = keys.iter().map(|(mixed, ..)| *mixed).collect();
        let least = keys.len().next_power_of_two().max(2).trailing_zeros();
        // Other multipliers where these leave a key nowhere to go, and more slots where
        // four pairs of them do.
        let tries = (0..16u32).map(|nth| {
            let turns = [MIX.rotate_left(nth) | 1, TURN.rotate_left(nth) | 1];
            (turns, least + nth / 4)
        });
        let seated = tries
            .filter_map(|(turns, bits)| Some((Self::seated(&mixed, turns, bits)?, turns, bits)))
            .next();
        let Some((seated, turns, bits)) = seated else {
            unreachable!("keys that differ have slots of their own among eight times as many")
        };
        let asked = |key: &u32| 1.0 / (*key as f64 + 1.0);
        let first: f64 = (seated[0].iter().filter(|key| **key != u32::MAX))
            .map(asked)
            .sum();
        let all: f64 = (0..keys.len() as u32).map(|key| asked(&key)).sum();
        let tables = seated.map(|table| {
            let slots = table.iter().flat_map(|key| match keys.get(*key as usize) {
                Some((_, key, kept)) => [*key, *kept],
                None => [0, 0],
            });
            b.keyed(
                Keys::Units,
                8,
                slots.flat_map(|entry| entry.to_le_bytes()).collect(),
            )
        });
        Twice {
            tables,
            turns,
            bits,
            first: if all > 0.0 { first / all } else { 1.0 },
        }
    }

    /// What is kept with the key `key`, which mixes to `mixed`, where the low half of what
    /// is kept is `low`; or zero: a new local.
    fn get(&self, b: &mut Build, mixed: &Expr, key: &Expr, low: &Expr) -> Expr {
        let kept = b.local(c(0));
        let read = |b: &mut Build, table: usize| {
            let at = (mixed.clone() * c(self.turns[table])) >> c(64 - self.bits as u64);
            let at = b.local(at << c(1));
            let held = b.local(load(self.tables[table], at.clone() + c(1)));
            let same = load(self.tables[table], at)
                .is(key.clone())
                .and((held.clone() & c(0xffff_ffff)).is(low.clone()));
            (same, held)
        };
        // A word that is a token is found, and one that is not is not.
        let token = |one: f64| Odds::Token { one, more: 0.0 };
        let (same, held) = read(b, 0);
        b.either(
            same.odds(token(self.first)),
            |b| b.set(&kept, held),
            |b| {
                let (same, held) = read(b, 1);
                b.when(same.odds(token(1.0 - self.first)), |b| b.set(&kept, held));
            },
        );
        kept
    }
}

/// Which token a word is, by its bytes.
///
/// A token of eight bytes or fewer is kept by its bytes as a number and how many they are.
/// A longer one is kept by what all its bytes mix to, which no other does, and is the word
/// if its bytes, read eight at a time from where they are kept, are the word's. Each is
/// kept in a [`Twice`], with how long it is and its id.
pub struct Words {
    short: Twice,
    long: Option<Long>,
}

struct Long {
    slots: Twice,
    /// What the first eight bytes are multiplied by, for which no two tokens mix alike.
    seed: u64,
    /// How long the longest token is.
    longest: u64,
    starts: usize,
    pool: usize,
}

fn eights(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes.chunks(8).map(|chunk| {
        let mut eight = [0u8; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        u64::from_le_bytes(eight)
    })
}

/// What the bytes of a word of more than eight mix to: [`Words::get`] works out the same.
fn mixed(piece: &[u8], seed: u64) -> u64 {
    (eights(piece).zip((0u64..).step_by(8))).fold(
        (piece.len() as u64).wrapping_mul(MIX),
        |mixed, (eight, at)| {
            mixed
                ^ eight.wrapping_mul(match at {
                    0 => seed,
                    8 => FOLD,
                    at => MIX.wrapping_add(at << 1),
                })
        },
    )
}

impl Words {
    /// Writes the tables for the tokens that have `pieces`, by id; `None` is no token a
    /// word can be. A vocabulary mostly numbers its tokens in the order it learned them,
    /// those there are most of first: so they are put, and found in one read.
    pub fn write(b: &mut Build, pieces: &[Option<&[u8]>]) -> Self {
        let known = |id: usize| pieces[id].filter(|piece| !piece.is_empty());
        let (short, long): (Vec<usize>, Vec<usize>) = (0..pieces.len())
            .filter(|id| known(*id).is_some())
            .partition(|id| known(*id).is_some_and(|piece| piece.len() <= 8));
        let kept = |id: usize| pieces[id].map_or(0, |piece| piece.len() as u64) | (id as u64) << 32;
        // Bytes that are fewer than eight leave the highest byte zero: how many there are
        // is told apart there, of all but a token of eight bytes that ends in zeros.
        let keys = short.iter().map(|id| {
            let piece = pieces[*id].unwrap_or_default();
            let key = eights(piece).next().unwrap_or(0);
            (key ^ (piece.len() as u64) << 56, key, kept(*id))
        });
        let short = Twice::write(b, &keys.collect::<Vec<_>>());

        let long = (!long.is_empty()).then(|| {
            let piece = |id: &usize| pieces[*id].unwrap_or_default();
            let seeds = (0..64).map(|nth| TURN.rotate_left(nth) | 1);
            let apart = |seed: &u64| {
                let mut all: Vec<u64> = long.iter().map(|id| mixed(piece(id), *seed)).collect();
                all.sort_unstable();
                all.windows(2).all(|two| two[0] != two[1])
            };
            let Some(seed) = seeds.into_iter().find(apart) else {
                unreachable!("tokens that differ mix apart for one of many multipliers")
            };
            let mut starts = vec![0u32; pieces.len()];
            let mut pool: Vec<u64> = Vec::new();
            let keys = long.iter().map(|id| {
                starts[*id] = pool.len() as u32;
                pool.extend(eights(piece(id)));
                let mixed = mixed(piece(id), seed);
                (mixed, mixed, kept(*id))
            });
            let keys: Vec<_> = keys.collect();
            Long {
                slots: Twice::write(b, &keys),
                seed,
                longest: long.iter().map(|id| piece(id).len()).max().unwrap_or(0) as u64,
                starts: b.keyed(Keys::Units, 4, le32(&starts)),
                pool: b.keyed(
                    Keys::Units,
                    8,
                    pool.iter().flat_map(|eight| eight.to_le_bytes()).collect(),
                ),
            }
        });
        Words { short, long }
    }

    /// The id of the token that is the word, or [`NONE`]: a new local.
    pub fn get(&self, b: &mut Build) -> Expr {
        let len = var(LEN);
        let found = b.local(c(NONE));
        let near = |b: &mut Build| {
            let key = b.local(eight(c(0)));
            let mixed = b.local(key.clone() ^ (len.clone() << c(56)));
            let kept = self.short.get(b, &mixed, &key, &len);
            let id = select(kept.clone().differs(c(0)), kept >> c(32), c(NONE));
            b.set(&found, id);
        };
        let Some(long) = &self.long else {
            b.when(len.clone().lt(c(9)).odds(Odds::Within(8)), near);
            return found;
        };
        let far = |b: &mut Build| {
            let first = (eight(c(0)) * c(long.seed)) ^ (eight(c(8)) * c(FOLD));
            let mixed = b.local(first ^ (len.clone() * c(MIX)));
            let at = b.local(c(16));
            b.repeat(|b| {
                b.leave_if(at.clone().lt(len.clone()).not().odds(Odds::Eights));
                let turn = c(MIX) + (at.clone() << c(1));
                b.set(&mixed, mixed.clone() ^ (eight(at.clone()) * turn));
                b.set(&at, at.clone() + c(8));
            });
            let kept = long.slots.get(b, &mixed, &mixed, &len);
            let token = |one: f64, more: f64| Odds::Token { one, more };
            b.when(kept.clone().differs(c(0)).odds(token(1.0, 0.0)), |b| {
                let id = b.local(kept.clone() >> c(32));
                let start = b.local(load(long.starts, id.clone()));
                let same = b.local(c(1));
                let chunk = b.local(c(0));
                b.repeat(|b| {
                    b.leave_if((chunk.clone() << c(3)).lt(len.clone()).not());
                    let kept = load(long.pool, start.clone() + chunk.clone());
                    let other = kept.differs(eight(chunk.clone() << c(3)));
                    b.when(other.likely(1e-9), |b| {
                        b.set(&same, c(0));
                        b.push(Stmt::Break);
                    });
                    b.set(&chunk, chunk.clone() + c(1));
                });
                b.when(same.likely(1.0 - 1e-9), |b| b.set(&found, id));
            });
        };
        let short = len.clone().lt(c(9)).odds(Odds::Within(8));
        let longest = long.longest as u32;
        b.either(short, near, |b| {
            let within = len.clone().lt(c(long.longest + 1));
            b.when(within.odds(Odds::Within(longest)), far);
        });
        found
    }
}

/// Which token a character is, by its bytes as a number, the first the lowest.
///
/// A table of slots, twice as many as there are such characters: a slot is the character
/// and its token in one entry, and a character is in the first free slot from where its
/// bytes say.
pub struct Characters {
    slots: usize,
    count: u64,
    probes: Probes,
}

impl Characters {
    pub fn write(b: &mut Build, tokens: &[(u32, u32)]) -> Self {
        let count = (tokens.len() * 2).next_power_of_two().max(2);
        let mut slots = vec![u64::MAX; count];
        let mut read = 0;
        for (character, token) in tokens {
            let mut at = Self::place(*character as u64, count as u64) as usize;
            read += 1;
            while slots[at] != u64::MAX {
                at = (at + 1) & (count - 1);
                read += 1;
            }
            slots[at] = *character as u64 | (*token as u64) << 32;
        }
        let free: Vec<bool> = slots.iter().map(|slot| *slot == u64::MAX).collect();
        let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        Characters {
            slots: b.table(8, bytes),
            count: count as u64,
            probes: Probes::of(&free, tokens.len(), read),
        }
    }

    fn place(character: u64, count: u64) -> u64 {
        character.wrapping_mul(MIX) >> (64 - count.trailing_zeros())
    }

    /// The token of `character`, or [`NONE`]: a new local. `known` is how likely it has
    /// one.
    pub fn get(&self, b: &mut Build, character: Expr, known: f64) -> Expr {
        let (slots, count, probes) = (self.slots, self.count, self.probes);
        let found = b.local(c(NONE));
        let at = b.local((character.clone() * c(MIX)) >> c(64 - count.trailing_zeros() as u64));
        b.repeat(|b| {
            let slot = b.local(load(slots, at.clone()));
            let free = slot.clone().is(c(u64::MAX));
            b.leave_if(free.likely((1.0 - known) * probes.miss()));
            let same = (slot.clone() & c(0xffff_ffff)).is(character.clone());
            b.when(same.likely(known * probes.hit()), |b| {
                b.set(&found, slot.clone() >> c(32));
                b.push(Stmt::Break);
            });
            b.set(&at, (at.clone() + c(1)) & c(count - 1));
        });
        found
    }
}

pub fn le32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
