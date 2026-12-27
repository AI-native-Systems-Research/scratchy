// SPDX-License-Identifier: Apache-2.0
//! What the grammar gives as a function of finitely many keys, as tables and the operations
//! that read them: the merges by their two tokens, the vocabulary by a word's bytes.

use crate::ir::{Build, Expr, Keys, LEN, Odds, Sought, Stmt, c, eight, load, var};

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

/// Which token a word is, by its bytes.
///
/// A token of eight bytes or fewer is in a table of slots, twice as many as there are such
/// tokens: a slot is the token's bytes as a number, and beside it how many they are and the
/// token's id; a token is in the first free slot from where its bytes say. A longer token
/// is in a table of ids laid out likewise, and is the word if its bytes, read eight at a
/// time from where they are kept, are the word's.
pub struct Words {
    short: (usize, u64, Probes),
    long: Option<Long>,
}

struct Long {
    slots: usize,
    count: u64,
    probes: Probes,
    lens: usize,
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

const FOLD: u64 = 0xFF51_AFD7_ED55_8CCD;

impl Words {
    /// Writes the tables for the tokens that have `pieces`, by id; `None` is no token a
    /// word can be.
    pub fn write(b: &mut Build, pieces: &[Option<&[u8]>]) -> Self {
        let known = |id: usize| pieces[id].filter(|piece| !piece.is_empty());
        let (short, long): (Vec<usize>, Vec<usize>) = (0..pieces.len())
            .filter(|id| known(*id).is_some())
            .partition(|id| known(*id).is_some_and(|piece| piece.len() <= 8));

        let count = (short.len() * 2).next_power_of_two().max(2);
        let mut slots = vec![0u64; count * 2];
        let mut read = 0;
        for id in &short {
            let piece = pieces[*id].unwrap_or_default();
            let key = eights(piece).next().unwrap_or(0);
            let mut at = (key.wrapping_mul(MIX) >> (64 - count.trailing_zeros())) as usize;
            read += 1;
            while slots[at * 2 + 1] != 0 {
                at = (at + 1) & (count - 1);
                read += 1;
            }
            slots[at * 2] = key;
            slots[at * 2 + 1] = piece.len() as u64 | (*id as u64) << 8;
        }
        let free: Vec<bool> = slots.chunks(2).map(|slot| slot[1] == 0).collect();
        let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        let short = (
            b.keyed(Keys::Units, 8, bytes),
            count as u64,
            Probes::of(&free, short.len(), read),
        );

        let long = (!long.is_empty()).then(|| {
            let count = (long.len() * 2).next_power_of_two();
            let mut slots = vec![NONE as u32; count];
            let (mut lens, mut starts) = (vec![0u32; pieces.len()], vec![0u32; pieces.len()]);
            let mut pool: Vec<u64> = Vec::new();
            let mut read = 0;
            for id in &long {
                let piece = pieces[*id].unwrap_or_default();
                let hash = eights(piece).fold(MIX, |hash, eight| (hash ^ eight).wrapping_mul(FOLD));
                let mut at = (hash >> (64 - count.trailing_zeros())) as usize;
                read += 1;
                while slots[at] != NONE as u32 {
                    at = (at + 1) & (count - 1);
                    read += 1;
                }
                slots[at] = *id as u32;
                (lens[*id], starts[*id]) = (piece.len() as u32, pool.len() as u32);
                pool.extend(eights(piece));
            }
            let free: Vec<bool> = slots.iter().map(|slot| *slot == NONE as u32).collect();
            Long {
                slots: b.keyed(Keys::Units, 4, le32(&slots)),
                count: count as u64,
                probes: Probes::of(&free, long.len(), read),
                lens: b.keyed(Keys::Units, 4, le32(&lens)),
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
        let (short, count, probes) = self.short;
        // A word that is a token is found, and one that is not is not.
        let token = |one: f64, more: f64| Odds::Token { one, more };
        let near = |b: &mut Build| {
            let key = b.local(eight(c(0)));
            let at = b.local((key.clone() * c(MIX)) >> c(64 - count.trailing_zeros() as u64));
            b.repeat(|b| {
                // A slot is two entries of eight bytes, read as one of sixteen.
                let slot = b.local(at.clone() << c(1));
                let held = b.local(load(short, slot.clone() + c(1)));
                b.leave_if(held.clone().is(c(0)).odds(token(0.0, probes.miss())));
                let same = (load(short, slot).is(key.clone()))
                    .and((held.clone() & c(0xff)).is(len.clone()));
                b.when(same.odds(token(probes.hit(), 0.0)), |b| {
                    b.set(&found, held.clone() >> c(8));
                    b.push(Stmt::Break);
                });
                b.set(&at, (at.clone() + c(1)) & c(count - 1));
            });
        };
        let Some(long) = &self.long else {
            b.when(len.clone().lt(c(9)).odds(Odds::Within(8)), near);
            return found;
        };
        let far = |b: &mut Build| {
            let hash = b.local(c(MIX));
            let at = b.local(c(0));
            b.repeat(|b| {
                b.leave_if(at.clone().lt(len.clone()).not());
                b.set(&hash, (hash.clone() ^ eight(at.clone())) * c(FOLD));
                b.set(&at, at.clone() + c(8));
            });
            let at = b.local(hash >> c(64 - long.count.trailing_zeros() as u64));
            b.repeat(|b| {
                let id = b.local(load(long.slots, at.clone()));
                let free = id.clone().is(c(NONE));
                b.leave_if(free.odds(token(0.0, long.probes.miss())));
                let as_long = load(long.lens, id.clone()).is(len.clone());
                // Another token's slot is as likely any other length.
                b.when(as_long.odds(token(long.probes.hit(), 0.1)), |b| {
                    let start = b.local(load(long.starts, id.clone()));
                    let same = b.local(c(1));
                    let chunk = b.local(c(0));
                    b.repeat(|b| {
                        b.leave_if((chunk.clone() << c(3)).lt(len.clone()).not());
                        let kept = load(long.pool, start.clone() + chunk.clone());
                        let other = kept.differs(eight(chunk.clone() << c(3)));
                        b.when(other.odds(token(0.0, 1.0)), |b| {
                            b.set(&same, c(0));
                            b.push(Stmt::Break);
                        });
                        b.set(&chunk, chunk.clone() + c(1));
                    });
                    b.when(same.odds(token(1.0, 0.0)), |b| {
                        b.set(&found, id.clone());
                        b.push(Stmt::Break);
                    });
                });
                b.set(&at, (at.clone() + c(1)) & c(long.count - 1));
            });
        };
        b.either(len.clone().lt(c(9)).odds(Odds::Within(8)), near, far);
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
