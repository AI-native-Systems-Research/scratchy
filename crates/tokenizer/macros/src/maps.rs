// SPDX-License-Identifier: Apache-2.0
//! What the grammar gives as a function of finitely many keys, as tables and the operations
//! that read them: the merges by their two tokens, the vocabulary by a word's bytes.

use crate::emit::pack;
use crate::ir::{Build, Expr, Stmt, byte, c, load};

/// What a table says of a key it does not have.
pub const NONE: u64 = u32::MAX as u64;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// What two tokens make, by their numbers.
///
/// A pair of two numbers below `side` is an entry of a grid. Every other pair is in a table
/// of slots, twice as many as there are such pairs: a slot is the pair and what it makes in
/// one entry, and a pair is in the first free slot from where its numbers say.
pub struct Pairs {
    side: u64,
    grid: usize,
    slots: Option<(usize, u64)>,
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
        for (left, right, made) in made {
            if near(*left) && near(*right) {
                grid[*left as usize * side + *right as usize] = *made;
                continue;
            }
            let mut at = Self::place(*left as u64, *right as u64, count as u64) as usize;
            while slots[at] != u64::MAX {
                at = (at + 1) & (count - 1);
            }
            slots[at] = *left as u64 | (*right as u64) << bits | (*made as u64) << (2 * bits);
        }
        let grid = b.table(4, le32(&grid));
        let slots = (apart != 0).then(|| {
            let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
            (b.table(8, bytes), count as u64)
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

    /// What `left` and `right` make, or [`NONE`]: a new local.
    pub fn get(&self, b: &mut Build, left: Expr, right: Expr) -> Expr {
        let made = b.local(c(NONE));
        let (side, grid, bits) = (self.side, self.grid, self.bits);
        let near = (left.clone() | right.clone()).lt(c(side));
        let cell = left.clone() * c(side) + right.clone();
        let Some((slots, count)) = self.slots else {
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
                    b.leave_if(slot.clone().is(c(u64::MAX)));
                    b.when(
                        (slot.clone() & c((1 << (2 * bits)) - 1)).is(pair.clone()),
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
/// A table of slots, each a token's id, twice as many as there are tokens; a token is in the
/// first free slot from where its bytes say, and is the word if its bytes are the word's.
pub struct Words {
    slots: usize,
    count: u64,
    ends: usize,
    pool: usize,
}

impl Words {
    /// Writes the tables for the tokens that have `pieces`, by id; `None` is no token a
    /// word can be.
    pub fn write(b: &mut Build, pieces: &[Option<&[u8]>]) -> Self {
        let count = (pieces.iter().flatten().count() * 2).next_power_of_two();
        let mut slots = vec![NONE as u32; count];
        for (id, piece) in pieces.iter().enumerate() {
            let Some(piece) = piece else { continue };
            let mut at = (Self::hash(piece) >> (64 - count.trailing_zeros())) as usize;
            while slots[at] != NONE as u32 {
                at = (at + 1) & (count - 1);
            }
            slots[at] = id as u32;
        }
        let all: Vec<Vec<u8>> = pieces
            .iter()
            .map(|piece| piece.map(<[u8]>::to_vec).unwrap_or_default())
            .collect();
        let (ends, pool) = pack(&all);
        Words {
            slots: b.table(4, le32(&slots)),
            count: count as u64,
            ends: b.table(4, le32(&ends)),
            pool: b.table(1, pool),
        }
    }

    fn hash(bytes: &[u8]) -> u64 {
        bytes.iter().fold(MIX, |hash, byte| {
            (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01B3)
        })
    }

    /// The id of the token that is the word, which is `len` bytes, or [`NONE`]: a new local.
    pub fn get(&self, b: &mut Build, len: Expr) -> Expr {
        let (slots, count, ends, pool) = (self.slots, self.count, self.ends, self.pool);
        let hash = b.local(c(MIX));
        b.each(c(0), len.clone(), |b, i| {
            b.set(
                &hash,
                (hash.clone() ^ byte(i.clone())) * c(0x0000_0100_0000_01B3),
            );
        });
        let place = b.local(hash >> c(64 - count.trailing_zeros() as u64));
        let found = b.local(c(NONE));
        b.repeat(|b| {
            let id = b.local(load(slots, place.clone()));
            b.leave_if(id.clone().is(c(NONE)));
            let start = b.local(load(ends, id.clone()));
            let stop = load(ends, id.clone() + c(1));
            let same = b.local((stop - start.clone()).is(len.clone()));
            b.when(same.clone(), |b| {
                b.each(c(0), len.clone(), |b, i| {
                    let theirs = load(pool, start.clone() + i.clone());
                    b.when(theirs.differs(byte(i.clone())), |b| {
                        b.set(&same, c(0));
                        b.push(Stmt::Break);
                    });
                });
            });
            b.when(same, |b| {
                b.set(&found, id);
                b.push(Stmt::Break);
            });
            b.set(&place, (place.clone() + c(1)) & c(count - 1));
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
}

impl Characters {
    pub fn write(b: &mut Build, tokens: &[(u32, u32)]) -> Self {
        let count = (tokens.len() * 2).next_power_of_two().max(2);
        let mut slots = vec![u64::MAX; count];
        for (character, token) in tokens {
            let mut at = Self::place(*character as u64, count as u64) as usize;
            while slots[at] != u64::MAX {
                at = (at + 1) & (count - 1);
            }
            slots[at] = *character as u64 | (*token as u64) << 32;
        }
        let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        Characters {
            slots: b.table(8, bytes),
            count: count as u64,
        }
    }

    fn place(character: u64, count: u64) -> u64 {
        character.wrapping_mul(MIX) >> (64 - count.trailing_zeros())
    }

    /// The token of `character`, or [`NONE`]: a new local.
    pub fn get(&self, b: &mut Build, character: Expr) -> Expr {
        let (slots, count) = (self.slots, self.count);
        let found = b.local(c(NONE));
        let at = b.local((character.clone() * c(MIX)) >> c(64 - count.trailing_zeros() as u64));
        b.repeat(|b| {
            let slot = b.local(load(slots, at.clone()));
            b.leave_if(slot.clone().is(c(u64::MAX)));
            b.when((slot.clone() & c(0xffff_ffff)).is(character.clone()), |b| {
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
