// SPDX-License-Identifier: Apache-2.0
//! What the grammar gives as a function of finitely many keys, as tables and the operations
//! that read them: the merges by their two tokens, the vocabulary by a word's bytes.

use crate::ir::{Build, Expr, Keys, LEN, Odds, Sought, Stmt, c, eight, load, select, var};
use crate::mix::{MIX, TURNED, mix_two, two};

/// What a table says of a key it does not have.
pub const NONE: u64 = u32::MAX as u64;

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
/// A pair of two numbers below `side` is an entry of a grid. Every other pair is in a
/// [`Once`]: a slot is the pair and what it makes in one entry.
#[derive(Clone, Copy)]
pub struct Pairs {
    side: u64,
    grid: usize,
    slots: Option<Once>,
    bits: u64,
    /// The lowest number of what a pair makes.
    least: u64,
}

impl Pairs {
    /// Writes the tables for `made`, each a left number, a right number, and what they make.
    pub fn write(b: &mut Build, made: &[(u32, u32, u32)], tokens: usize, side: usize) -> Self {
        let bits = (usize::BITS - tokens.saturating_sub(1).leading_zeros()).max(1) as u64;
        let near = |token: u32| (token as usize) < side;
        let mut grid = vec![NONE as u32; side * side];
        let mut apart = Vec::new();
        for (left, right, made) in made {
            if near(*left) && near(*right) {
                grid[*left as usize * side + *right as usize] = *made;
                continue;
            }
            let (left, right) = (*left as u64, *right as u64);
            let pair = left | right << bits;
            apart.push((
                Self::mixed(left, right),
                Vec::new(),
                pair | (*made as u64) << (2 * bits),
            ));
        }
        let grid = b.keyed(Keys::Pairs, 4, le32(&grid));
        let low = (1 << (2 * bits)) - 1;
        let slots =
            (!apart.is_empty()).then(|| Once::write(b, Keys::Pairs, (0, low), &apart, false));
        Pairs {
            side: side as u64,
            grid,
            slots,
            bits,
            least: made
                .iter()
                .map(|(.., made)| *made as u64)
                .min()
                .unwrap_or(0),
        }
    }

    /// What a pair mixes to: [`Self::read`] works out the same.
    fn mixed(left: u64, right: u64) -> u64 {
        (left << 32 | right).wrapping_mul(MIX)
    }

    /// Below what number two tokens are both of a low number.
    pub fn side(&self) -> u64 {
        self.side
    }

    /// What `left` and `right` make, or [`NONE`]: a new local. The two are neighbours
    /// that merging asks after.
    pub fn get(&self, b: &mut Build, left: Expr, right: Expr) -> Expr {
        let side = self.side as u32;
        self.read(b, (left, right), (Odds::Near(side), Odds::Makes(side)))
    }

    /// The same, of two tokens a search asks after.
    pub fn asked(&self, b: &mut Build, left: Expr, right: Expr) -> Expr {
        let odds = (Odds::Sought(Sought::Near), Odds::Sought(Sought::Made));
        self.read(b, (left, right), odds)
    }

    /// Whether [`Self::made`] says what two tokens make: no pair of which one was made is
    /// in the grid, and none of them is zero.
    pub fn parted(&self) -> bool {
        self.slots.is_some() && self.least >= self.side.max(1)
    }

    /// What `left` and `right` make, one of which was made: every bit is set where they make
    /// nothing. They make nothing either where `none` is one.
    pub fn made(&self, b: &mut Build, (left, right): (Expr, Expr), none: Expr) -> Option<Expr> {
        let slots = self.slots.filter(|_| self.parted())?;
        let pair = b.local(left.clone() | (right.clone() << c(self.bits)));
        let mixed = b.local(((left << c(32)) | right) * c(MIX));
        let turn = load(slots.turns, mixed.clone() >> c(64 - slots.buckets as u64));
        let (held, same) = slots.kept(b, (&mixed, turn), &[], &pair);
        let made = b.local(c(!0));
        let makes = Odds::Makes(self.side as u32);
        b.when((same & none.not()).odds(makes), |b| {
            b.set(&made, held >> c(2 * self.bits))
        });
        Some(made)
    }

    /// What `left` and `right` make: `near` is how likely both have a low number, and
    /// `makes` how likely two that do not make something. Whether they do is a branch: most
    /// make nothing, and where that is foretold nothing waits for the read that says so.
    fn read(
        &self,
        b: &mut Build,
        (left, right): (Expr, Expr),
        (near, makes): (Odds, Odds),
    ) -> Expr {
        let made = b.local(c(NONE));
        let (side, grid, bits) = (self.side, self.grid, self.bits);
        let near = (left.clone() | right.clone()).lt(c(side)).odds(near);
        let cell = left.clone() * c(side) + right.clone();
        let Some(slots) = self.slots else {
            b.when(near, |b| b.set(&made, load(grid, cell)));
            return made;
        };
        b.either(
            near,
            |b| b.set(&made, load(grid, cell)),
            |b| {
                let pair = b.local(left.clone() | (right.clone() << c(bits)));
                let mixed = b.local(((left << c(32)) | right) * c(MIX));
                let turn = load(slots.turns, mixed.clone() >> c(64 - slots.buckets as u64));
                let (held, same) = slots.kept(b, (&mixed, turn), &[], &pair);
                b.when(same.odds(makes), |b| b.set(&made, held >> c(2 * bits)));
            },
        );
        made
    }
}

/// A table of keys, each kept at the one place that is its alone.
///
/// The keys are parted into buckets by what they mix to, and each bucket has a turn, found
/// when the table is written, with which every one of its keys mixes to a slot no other
/// key has. A key is so found, or found not to be there, in one read of the turns, which
/// are a byte a bucket and few, and one read of the slots: there is no search, no second
/// place to look in, and nothing to choose between that a text could not foretell. Beside
/// its turn a bucket may have eight marks, one for every eighth of what its keys mix to: a
/// key that is not marked is not there, which is known before the slots are read. A slot
/// is the key, as many entries as it has, and after it what is kept with it, which is not
/// zero; it is as many entries as a power of two, and so within a line of the table.
#[derive(Clone, Copy)]
struct Once {
    turns: usize,
    slots: usize,
    /// How many buckets and how many slots there are, each as a power of two.
    buckets: u32,
    bits: u32,
    /// How many entries a key is.
    keys: u64,
    /// The bits of what is kept that it is told apart by.
    low: u64,
    /// Where a turn has marks beside it: how likely a key that is not there is marked.
    marked: Option<f64>,
}

/// How far up a turn is added to the multiplier: a turn then moves a key by the lowest bits of
/// what is multiplied. The highest bits of what it mixes to are put in with those: they say
/// which bucket it is in, and two keys of one bucket may differ in no others but the few
/// after them.
const UNDER: u64 = 40;
const HALF: u64 = 32;

impl Once {
    /// How many keys a bucket has, at most, where they are spread evenly.
    const BUCKET: usize = 4;

    fn slot(mixed: u64, turn: u64, bits: u32) -> usize {
        let folded = mixed ^ (mixed >> HALF);
        (folded.wrapping_mul(MIX.wrapping_add(turn << UNDER)) >> (64 - bits)) as usize
    }

    /// Which of its bucket's marks a key has.
    fn mark(mixed: u64, buckets: u32) -> u64 {
        (mixed >> (61 - buckets)) & 7
    }

    /// The turn of each of `1 << buckets` buckets and which of the keys, each what it
    /// mixes to, each of `1 << bits` slots holds, where every bucket has a turn that
    /// gives its keys slots of their own. The buckets of most keys are seated first,
    /// while most slots are free.
    fn seated(mixed: &[u64], buckets: u32, bits: u32) -> Option<(Vec<u8>, Vec<u32>)> {
        const FREE: u32 = u32::MAX;
        let mut within: Vec<Vec<u32>> = vec![Vec::new(); 1 << buckets];
        for (key, mixed) in mixed.iter().enumerate() {
            within[(*mixed >> (64 - buckets)) as usize].push(key as u32);
        }
        let mut order: Vec<usize> = (0..within.len()).collect();
        order.sort_by_key(|bucket| std::cmp::Reverse(within[*bucket].len()));
        let mut slots = vec![FREE; 1 << bits];
        let mut turns = vec![0u8; 1 << buckets];
        let mut places = Vec::new();
        for bucket in order {
            let keys = &within[bucket];
            let turn = (0..=u8::MAX).find(|turn| {
                places.clear();
                keys.iter().all(|key| {
                    let place = Self::slot(mixed[*key as usize], *turn as u64, bits);
                    let free = slots[place] == FREE && !places.contains(&place);
                    places.push(place);
                    free
                })
            })?;
            turns[bucket] = turn;
            for key in keys {
                slots[Self::slot(mixed[*key as usize], turn as u64, bits)] = *key;
            }
        }
        Some((turns, slots))
    }

    /// Writes the table for `entries`, which is read at `read`: what each key mixes to,
    /// which no other does and which is well mixed, the key, as many entries as every
    /// other, and what is kept with it, of which the bits of `low` are told apart by.
    /// The table is the smallest that seats them: of as few slots as hold them, and
    /// then of as few buckets.
    fn write(
        b: &mut Build,
        read: Keys,
        (keys, low): (u64, u64),
        entries: &[(u64, Vec<u64>, u64)],
        marked: bool,
    ) -> Self {
        let mixed: Vec<u64> = entries.iter().map(|(mixed, ..)| *mixed).collect();
        let count = entries.len().max(1);
        let buckets = count.div_ceil(Self::BUCKET).next_power_of_two();
        let least = (
            buckets.trailing_zeros().max(1),
            count.next_power_of_two().trailing_zeros().max(1),
        );
        // Where no turn seats a bucket there are more buckets, each of fewer keys, and
        // where that does not do, more slots.
        let tries = (0..8u32).flat_map(|more| (0..3u32).map(move |fewer| (fewer, more)));
        let seated = tries
            .map(|(fewer, more)| (least.0 + fewer, least.1 + more))
            .filter(|(buckets, bits)| *buckets < 64 && *bits < 64)
            .find_map(|(buckets, bits)| {
                Some((Self::seated(&mixed, buckets, bits)?, buckets, bits))
            });
        let Some(((turns, seated), buckets, bits)) = seated else {
            unreachable!("keys that mix apart have slots of their own among many times as many")
        };
        let stride = (keys + 1).next_power_of_two() as usize;
        let mut slots = vec![0u64; stride << bits];
        for (slot, key) in seated.iter().enumerate() {
            if let Some((_, key, kept)) = entries.get(*key as usize) {
                let at = slot * stride;
                slots[at..at + key.len()].copy_from_slice(key);
                slots[at + keys as usize] = *kept;
            }
        }
        let mut marks = vec![0u16; turns.len()];
        for mixed in &mixed {
            marks[(mixed >> (64 - buckets)) as usize] |= 1 << Self::mark(*mixed, buckets);
        }
        let set: u32 = marks.iter().map(|marks| marks.count_ones()).sum();
        let share = set as f64 / (8 * marks.len()) as f64;
        let beside = (turns.iter().zip(&marks))
            .flat_map(|(turn, marks)| (*turn as u16 | marks << 8).to_le_bytes());
        Once {
            turns: match marked {
                true => b.keyed(read, 2, beside.collect()),
                false => b.keyed(read, 1, turns),
            },
            marked: marked.then_some(share),
            slots: b.keyed(
                read,
                8,
                slots.iter().flat_map(|entry| entry.to_le_bytes()).collect(),
            ),
            buckets,
            bits,
            keys,
            low,
        }
    }

    /// What is kept with the key `key`, which mixes to `mixed`, where the low bits of
    /// what is kept are `low`; or zero.
    fn get(&self, b: &mut Build, mixed: &Expr, key: &[Expr], low: &Expr) -> Expr {
        let turn = load(self.turns, mixed.clone() >> c(64 - self.buckets as u64));
        self.slot_of(b, (mixed, turn), key, low)
    }

    /// The turn of the bucket a key that mixes to `mixed` is in, and whether the key is
    /// marked, where there are marks.
    fn turn(&self, b: &mut Build, mixed: &Expr) -> (Expr, Option<Expr>) {
        let turn = load(self.turns, mixed.clone() >> c(64 - self.buckets as u64));
        let Some(share) = self.marked else {
            return (turn, None);
        };
        let turn = b.local(turn);
        let mark = (mixed.clone() >> c(61 - self.buckets as u64)) & c(7);
        let marked = ((turn.clone() >> (mark + c(8))) & c(1)).odds(Odds::Token {
            one: 1.0,
            more: share,
        });
        (turn & c(0xFF), Some(marked))
    }

    /// [`Self::get`] with the turn of the key's bucket.
    fn slot_of(
        &self,
        b: &mut Build,
        (mixed, turn): (&Expr, Expr),
        key: &[Expr],
        low: &Expr,
    ) -> Expr {
        let (held, same) = self.kept(b, (mixed, turn), key, low);
        select(same, held, c(0))
    }

    /// What is kept at the slot of the key `key`, and whether it is that key's: a slot that
    /// is no key's is the key's that is all zeros.
    fn kept(
        &self,
        b: &mut Build,
        (mixed, turn): (&Expr, Expr),
        key: &[Expr],
        low: &Expr,
    ) -> (Expr, Expr) {
        let stride = (self.keys + 1).next_power_of_two();
        let folded = mixed.clone() ^ (mixed.clone() >> c(HALF));
        let slot = (folded * (c(MIX) + (turn << c(UNDER)))) >> c(64 - self.bits as u64);
        let at = b.local(slot << c(stride.trailing_zeros() as u64));
        let entry = |nth: u64| match nth {
            0 => load(self.slots, at.clone()),
            nth => load(self.slots, at.clone() + c(nth)),
        };
        let held = b.local(entry(self.keys));
        let mut same = (held.clone() & c(self.low)).is(low.clone());
        for (nth, key) in key.iter().enumerate() {
            same = same.and(entry(nth as u64).is(key.clone()));
        }
        (held, same)
    }
}

/// Which token a word is, by its bytes.
///
/// A token of no more bytes than `near`, which is eight or sixteen, is kept by its bytes as
/// one number or two and how many they are. A longer one is kept by what all its bytes mix
/// to, which no other does, and is the word if its bytes, read eight at a time from where
/// they are kept, are the word's. Each is kept in a [`Once`], with how long it is and its
/// id. Whether a word is one of the short ones is all a text has to be right about before
/// the word is looked for: with sixteen there is seldom a word that is not, and with eight
/// a slot is half as large.
///
/// Whether a word is a token is not foretold by the words before it, and is known once the
/// slot it would be in is read, which is far. With marks beside the turns, most of the
/// words that are none are known by those.
#[derive(Clone, Copy)]
pub struct Words {
    short: Once,
    near: u64,
    /// How far the second eight bytes are turned, for which no two tokens mix alike.
    by: u32,
    long: Option<Long>,
}

/// How the short tokens are kept: how many bytes one is at most, and whether there are
/// marks beside the turns.
#[derive(Clone, Copy, PartialEq)]
pub struct Near {
    bytes: u64,
    marked: bool,
}

impl Near {
    const fn of(bytes: u64, marked: bool) -> Self {
        Near { bytes, marked }
    }
}

#[derive(Clone, Copy)]
struct Long {
    slots: Once,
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

/// What the bytes of a word mix to: [`Words::get`] works out the same.
fn mixed(piece: &[u8], by: u32) -> u64 {
    let mut eights = eights(piece);
    let (first, second) = (eights.next().unwrap_or(0), eights.next().unwrap_or(0));
    (eights.zip((16u64..).step_by(8))).fold(
        two(first, second, by) ^ piece.len() as u64,
        |mixed, (eight, at)| mixed ^ eight.wrapping_mul(MIX.wrapping_add(at << 1)),
    )
}

impl Words {
    /// The ways a short token may be kept.
    pub const NEAR: [Near; 4] = [
        Near::of(8, false),
        Near::of(16, false),
        Near::of(8, true),
        Near::of(16, true),
    ];

    /// Writes the tables for the tokens that have `pieces`, by id; `None` is no token a
    /// word can be, with the short ones kept as `near` says.
    pub fn write(b: &mut Build, pieces: &[Option<&[u8]>], near: Near) -> Self {
        let Near {
            bytes: near,
            marked,
        } = near;
        let known = |id: usize| pieces[id].filter(|piece| !piece.is_empty());
        let piece = |id: &usize| pieces[*id].unwrap_or_default();
        let all: Vec<usize> = (0..pieces.len())
            .filter(|id| known(*id).is_some())
            .collect();
        let ways = (0..u64::BITS).map(|nth| (TURNED + nth) % u64::BITS);
        let apart = |by: &u32| {
            let mut all: Vec<u64> = all.iter().map(|id| mixed(piece(id), *by)).collect();
            all.sort_unstable();
            all.windows(2).all(|two| two[0] != two[1])
        };
        let Some(by) = ways.into_iter().find(apart) else {
            unreachable!("tokens that differ mix apart for one of many turns")
        };
        let (short, long): (Vec<usize>, Vec<usize>) =
            (all.iter()).partition(|id| piece(id).len() as u64 <= near);
        let kept = |id: usize| pieces[id].map_or(0, |piece| piece.len() as u64) | (id as u64) << 32;
        let keys = near / 8;
        let entries = short.iter().map(|id| {
            let mut key: Vec<u64> = eights(piece(id)).collect();
            key.resize(keys as usize, 0);
            (mixed(piece(id), by), key, kept(*id))
        });
        let short = Once::write(
            b,
            Keys::Units,
            (keys, 0xffff_ffff),
            &entries.collect::<Vec<_>>(),
            marked,
        );

        let long = (!long.is_empty()).then(|| {
            let mut starts = vec![0u32; pieces.len()];
            let mut pool: Vec<u64> = Vec::new();
            let entries = long.iter().map(|id| {
                starts[*id] = pool.len() as u32;
                pool.extend(eights(piece(id)));
                let mixed = mixed(piece(id), by);
                (mixed, vec![mixed], kept(*id))
            });
            let entries: Vec<_> = entries.collect();
            Long {
                slots: Once::write(b, Keys::Units, (1, 0xffff_ffff), &entries, false),
                longest: long.iter().map(|id| piece(id).len()).max().unwrap_or(0) as u64,
                starts: b.keyed(Keys::Units, 4, le32(&starts)),
                pool: b.keyed(
                    Keys::Units,
                    8,
                    pool.iter().flat_map(|eight| eight.to_le_bytes()).collect(),
                ),
            }
        });
        Words {
            short,
            near,
            by,
            long,
        }
    }

    /// These, where their tables are so many further on among a program's.
    pub fn after(self, tables: usize) -> Self {
        let once = |once: Once| Once {
            turns: once.turns + tables,
            slots: once.slots + tables,
            ..once
        };
        Words {
            short: once(self.short),
            long: self.long.map(|long| Long {
                slots: once(long.slots),
                starts: long.starts + tables,
                pool: long.pool + tables,
                ..long
            }),
            ..self
        }
    }

    /// Whether `id`, which [`Self::get`] gave, is a token's.
    pub fn is(&self, id: &Expr) -> Expr {
        id.clone().differs(c(NONE)).odds(match self.short.marked {
            Some(share) => Odds::Foretold(share),
            None => Odds::Token {
                one: 1.0,
                more: 0.0,
            },
        })
    }

    /// The id of the token that is the word, or [`NONE`]: a new local.
    pub fn get(&self, b: &mut Build) -> Expr {
        let len = var(LEN);
        let found = b.local(c(NONE));
        // The bytes a short word is, and what they mix to: every word's first.
        let key: Vec<Expr> = (0..self.near / 8)
            .map(|nth| b.local(eight(c(nth * 8))))
            .collect();
        let two = |second: Expr| mix_two(key[0].clone(), second, self.by) ^ len.clone();
        let first = b.local(two(key.get(1).cloned().unwrap_or(c(0))));
        let near = |b: &mut Build| {
            let (turn, marked) = self.short.turn(b, &first);
            let look = |b: &mut Build| {
                let kept = self.short.slot_of(b, (&first, turn), &key, &len);
                let kept = b.local(kept);
                let id = select(kept.clone().differs(c(0)), kept >> c(32), c(NONE));
                b.set(&found, id);
            };
            match marked {
                Some(marked) => b.when(marked, look),
                None => look(b),
            }
        };
        let short = len
            .clone()
            .lt(c(self.near + 1))
            .odds(Odds::Within(self.near as u32));
        let Some(long) = &self.long else {
            b.when(short, near);
            return found;
        };
        let far = |b: &mut Build| {
            let mixed = b.local(match key.len() {
                1 => two(eight(c(8))),
                _ => first.clone(),
            });
            let at = b.local(c(16));
            b.repeat(|b| {
                b.leave_if(at.clone().lt(len.clone()).not().odds(Odds::Eights));
                let turn = c(MIX) + (at.clone() << c(1));
                b.set(&mixed, mixed.clone() ^ (eight(at.clone()) * turn));
                b.set(&at, at.clone() + c(8));
            });
            let kept = long
                .slots
                .get(b, &mixed, std::slice::from_ref(&mixed), &len);
            let kept = b.local(kept);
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
