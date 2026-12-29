// SPDX-License-Identifier: Apache-2.0
//! The tables of [`crate::keyed`], written: each key put where that looks for it.
//!
//! `tokenizer!` calls this when it writes a tokenizer out. A program that has one calls none of it.

use std::cmp::Reverse;

use crate::data::EMPTY;
use crate::keyed::{self, MIX, NUMBER, mix, mix_more};
use crate::units::{Length, Number, TokenId, Turn};

/// [`keyed::Once`], as the two tables it reads.
pub struct Once {
    pub turns: Vec<u8>,
    pub slots: Vec<u8>,
}

impl Once {
    /// The table of `keys`, each what it mixes to and its slot; or nothing, where two mix alike.
    ///
    /// The buckets of most keys are given their turns first, while most slots are free. There are
    /// as few slots as hold the keys, and more buckets, and then more slots, only where some
    /// bucket has no turn that gives its keys slots of their own.
    fn of<const SLOT: usize>(keys: &[(u64, [u8; SLOT])]) -> Option<Self> {
        /// How many keys a bucket has, where they are spread evenly.
        const BUCKET: usize = 4;
        let least = |count: usize| count.next_power_of_two().trailing_zeros().max(1);
        let (buckets, bits) = (least(keys.len().div_ceil(BUCKET)), least(keys.len()));
        let (turns, seats) = (0..8)
            .flat_map(|more| (0..3).map(move |fewer| (buckets + fewer, bits + more)))
            .find_map(|(buckets, bits)| seated(keys, buckets, bits))?;
        // A free slot is every bit set, which is no key's.
        let slot = |seat: &Option<usize>| seat.map_or([u8::MAX; SLOT], |key| keys[key].1);
        Some(Self {
            turns: turns.iter().flat_map(|turn| turn.to_le_bytes()).collect(),
            slots: seats.iter().flat_map(slot).collect(),
        })
    }
}

/// The turn and the marks of each of so many buckets, and the key in each of so many slots, both
/// powers of two; or nothing, where some bucket has no turn that gives its keys slots of their own.
fn seated<const SLOT: usize>(
    keys: &[(u64, [u8; SLOT])],
    buckets: u32,
    bits: u32,
) -> Option<(Vec<u16>, Vec<Option<usize>>)> {
    let mut within: Vec<Vec<usize>> = vec![Vec::new(); 1 << buckets];
    for (key, (mixed, _)) in keys.iter().enumerate() {
        within[keyed::Once::<SLOT>::bucket(*mixed, buckets)].push(key);
    }
    let mut order: Vec<usize> = (0..within.len()).collect();
    order.sort_by_key(|bucket| Reverse(within[*bucket].len()));
    let mut seats = vec![None; 1 << bits];
    let mut turns = vec![0u16; 1 << buckets];
    let mut places = Vec::new();
    for bucket in order {
        let turn = (0..=u8::MAX).find(|turn| {
            places.clear();
            within[bucket].iter().all(|key| {
                let place = keyed::Once::<SLOT>::slot(keys[*key].0, *turn, bits);
                let free = seats[place].is_none() && !places.contains(&place);
                places.push(place);
                free
            })
        })?;
        turns[bucket] = turn as u16;
        for (key, place) in within[bucket].iter().zip(&places) {
            seats[*place] = Some(*key);
            turns[bucket] |= 1 << (8 + keyed::Once::<SLOT>::mark(keys[*key].0, buckets));
        }
    }
    Some((turns, seats))
}

/// The bytes of a word eight at a time, with zeros after its last.
fn eights(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes.chunks(8).map(|chunk| {
        let mut eight = [0u8; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        u64::from_le_bytes(eight)
    })
}

/// What a word mixes to, as the model works it out.
fn mixed(word: &[u8], by: u64) -> u64 {
    let mut eights = eights(word);
    let (first, second) = (eights.next().unwrap_or(0), eights.next().unwrap_or(0));
    (eights.zip((16..).step_by(8))).fold(
        mix(first, second, by) ^ word.len() as u64,
        |mixed, (eight, at)| mix_more(mixed, eight, at),
    )
}

/// A token as [`Words`] has it.
pub struct Word<'p> {
    pub id: TokenId,
    pub piece: &'p [u8],
    /// Only a whole word is it: its own text does not merge into it.
    pub whole: bool,
}

/// [`keyed::Words`], as the tables it reads.
pub struct Words {
    /// The constants [`keyed::Words::of`] takes.
    pub by: Turn,
    pub longest: Length,
    pub short: Once,
    pub long: Once,
    pub pool: Vec<u8>,
}

impl Words {
    /// The tables of `words`; or nothing, where two are of one text.
    pub fn of(words: &[Word<'_>]) -> Option<Self> {
        let apart = |by: &u64| {
            let mut all: Vec<u64> = words.iter().map(|word| mixed(word.piece, *by)).collect();
            all.sort_unstable();
            all.windows(2).all(|two| two[0] != two[1])
        };
        let turns = 1..u64::from(u64::BITS);
        let multipliers = (3..64).step_by(2).map(|odd| MIX.wrapping_mul(odd));
        let by = turns.chain(multipliers).find(apart)?;
        let (mut short, mut long) = (Vec::new(), Vec::new());
        let (mut pool, mut longest) = (Vec::new(), 0);
        for Word { id, piece, whole } in words {
            let id = u32::from(*id) | if *whole { keyed::Words::WHOLE } else { 0 };
            let (mixed, length) = (mixed(piece, by), piece.len() as u32);
            if piece.len() <= 16 {
                let mut slot = [0u8; keyed::Words::SHORT];
                slot[..piece.len()].copy_from_slice(piece);
                let kept = id | length << keyed::Words::LENGTH;
                slot[16..].copy_from_slice(&kept.to_le_bytes());
                short.push((mixed, slot));
            } else {
                let mut slot = [0u8; keyed::Words::LONG];
                slot[..8].copy_from_slice(&mixed.to_le_bytes());
                let kept = [length, id, pool.len() as u32].map(u32::to_le_bytes);
                slot[8..].copy_from_slice(kept.as_flattened());
                pool.extend_from_slice(piece);
                longest = longest.max(piece.len());
                long.push((mixed, slot));
            }
        }
        Some(Self {
            by: by.into(),
            longest: longest.into(),
            short: Once::of(&short)?,
            long: Once::of(&long)?,
            pool,
        })
    }
}

/// [`keyed::Pairs`], as the tables it reads.
pub struct Pairs {
    pub grid: Vec<u32>,
    pub slots: Once,
}

impl Pairs {
    /// The tables of `made`: the numbers of two tokens and of what they make, each; or nothing,
    /// where two are of one pair.
    pub fn of(made: &[[Number; 3]]) -> Option<Self> {
        const SIDE: u32 = keyed::Pairs::SIDE;
        let mut grid = vec![EMPTY; (SIDE * SIDE) as usize];
        let mut apart = Vec::new();
        for [left, right, made] in made.iter().map(|made| made.map(u32::from)) {
            if (left | right) < SIDE {
                grid[(left * SIDE + right) as usize] = made;
            } else {
                let slot = keyed::Pairs::pair(left, right) | (made as u64) << (2 * NUMBER);
                apart.push((keyed::Pairs::mixed(left, right), slot.to_le_bytes()));
            }
        }
        Some(Self {
            grid,
            slots: Once::of(&apart)?,
        })
    }
}

/// A character of more than one byte that is a token from the start.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct Character {
    pub character: char,
    pub token: Number,
    /// The bytes it is not that token after, a bit each.
    pub not_after: [u64; 4],
}

/// [`keyed::Characters`], as the tables it reads.
pub struct Characters {
    pub blocks: Vec<u32>,
    pub tokens: Vec<u32>,
    pub after: Vec<u8>,
}

impl Characters {
    /// The tables of `characters`, which are in order.
    pub fn of(characters: &[Character]) -> Self {
        const SIZE: usize = 1 << keyed::Characters::BLOCK;
        let highest = characters.last().map_or(0, |last| last.character as usize);
        let mut blocks = vec![0u32; highest / SIZE + 1];
        let mut tokens = vec![EMPTY; SIZE];
        let mut sets = vec![[0u64; 4]];
        for one in characters {
            let set = match sets.iter().position(|set| *set == one.not_after) {
                Some(set) => set,
                // A character for which there is no set left is its bytes, as any may be.
                None if sets.len() == (1 << (u32::BITS - NUMBER)) - 1 => continue,
                None => {
                    sets.push(one.not_after);
                    sets.len() - 1
                }
            };
            let character = one.character as usize;
            let block = &mut blocks[character / SIZE];
            if *block == 0 {
                *block = (tokens.len() / SIZE) as u32;
                tokens.resize(tokens.len() + SIZE, EMPTY);
            }
            tokens[*block as usize * SIZE + character % SIZE] =
                u32::from(one.token) | (set as u32) << NUMBER;
        }
        let after = sets.iter().flatten().flat_map(|bits| bits.to_le_bytes());
        Self {
            blocks,
            tokens,
            after: after.collect(),
        }
    }
}

/// The bits [`keyed::Joins::pairs`] is of `pairs`, each two characters as their bytes, the first
/// the lowest.
pub fn joined(pairs: &[(u32, u32)]) -> Vec<u8> {
    /// How many bits there are for each pair, at least: a sixteenth of the pairs that do not
    /// join are then read as ones that do.
    const APART: usize = 16;
    let bits = (pairs.len() * APART).next_power_of_two().max(8);
    let mut joined = vec![0u8; bits / 8];
    for (before, after) in pairs {
        let bit = keyed::Joins::spread(*before, *after, bits);
        joined[bit as usize >> 3] |= 1 << (bit & 7);
    }
    joined
}
