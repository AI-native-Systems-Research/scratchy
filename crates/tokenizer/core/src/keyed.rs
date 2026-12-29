// SPDX-License-Identifier: Apache-2.0
//! The tables of a grammar that are read by a key: which token a word is, what two tokens
//! make, which token a character is, and where a word can be cut.
//!
//! [`crate::layout`] writes them, by the same functions that say here where a key is kept. Each
//! is a constant of the grammar's type, so how large it is and how far a key is shifted to
//! read it are constants of the code that reads it.

use crate::data::{Bits, EMPTY, U32s};
use crate::kind::Kind;
use crate::units::Marked;

/// What keys are multiplied by.
pub(crate) const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// How many bits a token's number is, at most: two of them and what they make are one entry
/// of [`Pairs`].
pub const NUMBER: u32 = 21;

/// What two eights mix to, the second turned by `by`, or multiplied by it where it is more than a
/// turn can be. A turn is the quicker, and with one or another of them no two of most
/// vocabularies' tokens mix to one; a multiplier parts those of any.
#[inline(always)]
pub(crate) const fn mix(first: u64, second: u64, by: u64) -> u64 {
    let second = match by {
        0..64 => second.rotate_left(by as u32),
        _ => second.wrapping_mul(by),
    };
    (first ^ second).wrapping_mul(MIX)
}

/// What a word that mixes to `mixed` by its first `at` bytes mixes to with the eight there.
#[inline(always)]
pub(crate) const fn mix_more(mixed: u64, eight: u64, at: usize) -> u64 {
    mixed ^ eight.wrapping_mul(MIX.wrapping_add((at as u64) << 1))
}

/// The eight bytes from the one at `at` of a slot, and the four.
#[inline(always)]
fn eight_of<const SLOT: usize>(slot: &[u8; SLOT], at: usize) -> u64 {
    slot[at..]
        .first_chunk()
        .map_or(0, |eight| u64::from_le_bytes(*eight))
}

#[inline(always)]
fn four_of<const SLOT: usize>(slot: &[u8; SLOT], at: usize) -> u32 {
    slot[at..]
        .first_chunk()
        .map_or(0, |four| u32::from_le_bytes(*four))
}

/// A table of keys, each kept at the one place that is its alone.
///
/// The keys are parted into buckets by the highest bits of what they mix to, and each bucket
/// has a turn, found when the table is written, with which every one of its keys mixes to a
/// slot no other key has. A key is so found, or found not to be there, in one read of the
/// turns, which are few, and one read of the slots. Beside its turn a bucket has eight marks,
/// one for every eighth of what its keys mix to: a key that is not marked is not there, which
/// is known before the slots are read.
///
/// A slot is `SLOT` bytes.
#[derive(Clone, Copy)]
pub struct Once<const SLOT: usize> {
    /// The turn of each bucket in the low byte of a `u16`, and its marks in the high one.
    turns: &'static [u8],
    slots: &'static [u8],
    /// How many buckets and how many slots there are, each as a power of two.
    buckets: u32,
    bits: u32,
}

impl<const SLOT: usize> Once<SLOT> {
    /// The table [`crate::layout::Once`] is, of which there are as many turns and as many slots as
    /// a power of two.
    pub const fn of(turns: &'static [u8], slots: &'static [u8]) -> Self {
        Self {
            turns,
            slots,
            buckets: (turns.len() / 2).trailing_zeros(),
            bits: (slots.len() / SLOT).trailing_zeros(),
        }
    }

    #[inline(always)]
    pub(crate) const fn bucket(mixed: u64, buckets: u32) -> usize {
        (mixed >> (64 - buckets)) as usize
    }

    #[inline(always)]
    pub(crate) const fn mark(mixed: u64, buckets: u32) -> u32 {
        (mixed >> (61 - buckets)) as u32 & 7
    }

    #[inline(always)]
    pub(crate) const fn slot(mixed: u64, turn: u8, bits: u32) -> usize {
        let by = MIX.wrapping_add((turn as u64) << 40);
        ((mixed ^ (mixed >> 32)).wrapping_mul(by) >> (64 - bits)) as usize
    }

    /// The turn of the bucket of a key, and its marks, that of the key the lowest bit.
    #[inline(always)]
    fn turn(&self, mixed: u64) -> (u8, u32) {
        let at = Self::bucket(mixed, self.buckets) * 2;
        match self.turns.get(at..).and_then(|rest| rest.first_chunk()) {
            Some(both) => {
                let both = u16::from_le_bytes(*both) as u32;
                (both as u8, both >> (8 + Self::mark(mixed, self.buckets)))
            }
            None => (0, 0),
        }
    }

    /// The slot a key is in if it is in the table; or, where the key's mark says it is not, the
    /// first slot, which is not the key's either and is at hand, as the key's own seldom is.
    #[inline(always)]
    fn find(&self, mixed: u64) -> usize {
        let (turn, marks) = self.turn(mixed);
        let slot = Self::slot(mixed, turn, self.bits);
        slot & (marks as usize & 1).wrapping_neg()
    }

    /// [`Self::find`], or nothing where the key's mark says it is not there.
    #[inline(always)]
    fn find_marked(&self, mixed: u64) -> Option<usize> {
        let (turn, marks) = self.turn(mixed);
        (marks & 1 == 1).then(|| Self::slot(mixed, turn, self.bits))
    }

    /// What the slot numbered `slot` holds.
    #[inline(always)]
    fn held(&self, slot: usize) -> Option<&'static [u8; SLOT]> {
        self.slots.get(slot * SLOT..)?.first_chunk()
    }
}

/// Which token a word is, by its bytes.
///
/// A token of sixteen bytes at most is a slot of its bytes, with zeros after them, and then
/// its id with how long it is above it ([`Self::LENGTH`]). A longer one is a slot of what all
/// its bytes mix to, how long it is, its id, and where its bytes are kept, and is the word if
/// those are the word's.
#[derive(Clone, Copy)]
pub struct Words {
    /// How far the second eight bytes are turned, for which no two tokens mix alike.
    pub(crate) by: u64,
    short: Once<{ Self::SHORT }>,
    long: Once<{ Self::LONG }>,
    /// How long the longest token is.
    pub(crate) longest: usize,
    /// The bytes of the long tokens.
    pool: &'static [u8],
}

impl Words {
    /// The words of two tables whose keys are turned by `BY`, the longest of them `LONGEST` bytes.
    pub const fn of<const BY: u64, const LONGEST: usize>(
        short: Once<{ Self::SHORT }>,
        long: Once<{ Self::LONG }>,
        pool: &'static [u8],
    ) -> Self {
        Self {
            by: BY,
            short,
            long,
            longest: LONGEST,
            pool,
        }
    }

    /// The bit of a kept id that says the token is one only a whole word is: its own text
    /// does not merge into it, and a part of a word that is its text is not it.
    pub const WHOLE: u32 = 1 << 31;

    /// Where above the id of a short token how long it is is, and its bits there.
    pub(crate) const LENGTH: u32 = NUMBER;
    const LENGTHS: u32 = 0x1F;

    /// How many bytes the slot of a short token is, and that of a long one.
    pub(crate) const SHORT: usize = 20;
    pub(crate) const LONG: usize = 20;

    /// What is kept of the token that is the `len` bytes `first` and `second`, sixteen at
    /// most, which mix to `mixed`; or [`EMPTY`].
    #[inline(always)]
    pub(crate) fn short(&self, mixed: u64, (first, second): (u64, u64), len: usize) -> u32 {
        let found = self.short.find_marked(mixed);
        let Some(slot) = found.and_then(|at| self.short.held(at)) else {
            return EMPTY;
        };
        let kept = four_of(slot, 16);
        let length = kept >> Self::LENGTH & Self::LENGTHS;
        let other = (eight_of(slot, 0) ^ first)
            | (eight_of(slot, 8) ^ second)
            | (length as u64 ^ len as u64);
        if other == 0 {
            kept & !(Self::LENGTHS << Self::LENGTH)
        } else {
            EMPTY
        }
    }

    /// The same of a longer word.
    #[inline(always)]
    pub(crate) fn long(&self, mixed: u64, word: &[u8]) -> u32 {
        let found = self.long.find_marked(mixed);
        let Some(slot) = found.and_then(|at| self.long.held(at)) else {
            return EMPTY;
        };
        if eight_of(slot, 0) != mixed || four_of(slot, 8) as usize != word.len() {
            return EMPTY;
        }
        let (id, start) = (four_of(slot, 12), four_of(slot, 16) as usize);
        match self.pool.get(start..start + word.len()) {
            Some(token) if token == word => id,
            _ => EMPTY,
        }
    }
}

/// What two tokens make, by their numbers.
///
/// A pair of two numbers below [`Self::SIDE`] is an entry of a grid. Every other pair is a
/// slot of eight bytes: the left number, the right one, and what they make.
#[derive(Clone, Copy)]
pub struct Pairs {
    pub grid: U32s,
    pub slots: Once<8>,
}

impl Pairs {
    /// The bytes are the first tokens a grammar of them numbers, and there are as many.
    pub(crate) const SIDE: u32 = 256;

    /// The pair, as a slot holds it.
    #[inline(always)]
    pub(crate) const fn pair(left: u32, right: u32) -> u64 {
        left as u64 | (right as u64) << NUMBER
    }

    #[inline(always)]
    pub(crate) const fn mixed(left: u32, right: u32) -> u64 {
        ((left as u64) << 32 | right as u64).wrapping_mul(MIX)
    }

    /// The number of what `left` and `right` make, or [`EMPTY`].
    #[inline(always)]
    pub(crate) fn make(&self, left: u32, right: u32) -> u32 {
        if (left | right) < Self::SIDE {
            self.grid.get((left * Self::SIDE + right) as usize)
        } else {
            let slot = self.slots.held(self.slots.find(Self::mixed(left, right)));
            let slot = slot.map_or(u64::MAX, |slot| u64::from_le_bytes(*slot));
            if slot & ((1 << (2 * NUMBER)) - 1) == Self::pair(left, right) {
                (slot >> (2 * NUMBER)) as u32
            } else {
                EMPTY
            }
        }
    }
}

/// Which token a character of more than one byte is from the start, by its number among the
/// characters: for each block of them which of the blocks of tokens is its, the first being
/// that of the blocks that hold none.
#[derive(Clone, Copy)]
pub struct Characters {
    pub blocks: U32s,
    /// The number of a character's token, and above it which of `after` is the character's.
    pub tokens: U32s,
    /// Sets of 256 bits: the bytes a character is not its token after. The first is empty.
    pub after: &'static [u8],
}

impl Characters {
    /// How many characters a block holds, as a power of two.
    pub(crate) const BLOCK: u32 = 6;

    /// The number of the token `character` is after the byte `before`, or [`EMPTY`].
    #[inline(always)]
    pub(crate) fn get(&self, character: u32, before: Option<u8>) -> u32 {
        let block = (character >> Self::BLOCK) as usize;
        if block >= self.blocks.len() {
            return EMPTY;
        }
        let place = self.blocks.get(block) << Self::BLOCK | character & ((1 << Self::BLOCK) - 1);
        let token = self.tokens.get(place as usize);
        if token == EMPTY {
            return EMPTY;
        }
        // Where the one set there is is the empty one, there is nothing to ask.
        if self.after.len() > 32
            && let Some(before) = before
        {
            let set = Bits::of(self.after);
            if set.get((token >> NUMBER) << 8 | before as u32) {
                return EMPTY;
            }
        }
        token & ((1 << NUMBER) - 1)
    }
}

/// Between which characters a merge may reach across: a word is two words anywhere else.
#[derive(Clone, Copy)]
pub struct Joins {
    /// For two characters of one byte each, by the two as fourteen bits.
    pub ascii: Bits,
    /// For any others, by the last byte of the one and the first of the other.
    pub bytes: Bits,
    /// For any others, by [`Self::spread`] of the two: a power of two of bits, of which two
    /// pairs may share one. A merge that does not reach across may be read as one that does,
    /// and never the reverse.
    pub pairs: Bits,
}

impl Joins {
    /// The bit of `pairs`, of which there are `bits`, for two characters, each as its bytes,
    /// the first the lowest.
    #[inline(always)]
    pub(crate) const fn spread(before: u32, after: u32, bits: usize) -> u32 {
        let mixed = ((before as u64) << 32 | after as u64).wrapping_mul(MIX);
        ((mixed ^ (mixed >> 32)).wrapping_mul(MIX) >> (64 - bits.trailing_zeros())) as u32
    }

    /// Which of the bytes of `text` from `base` on, 64 at most, no merge reaches across to
    /// from the byte before. `base` is not zero.
    #[inline(always)]
    pub(crate) fn cuts<K: Kind>(&self, text: &[u8], base: usize) -> Marked {
        // The byte before the block, and the block.
        let block = &text[base - 1..text.len().min(base + 64)];
        let mut cuts = 0u64;
        if K::ASCII || block.is_ascii() {
            for (at, two) in block.windows(2).enumerate() {
                let pair = (two[0] as u32 & 0x7F) << 7 | two[1] as u32 & 0x7F;
                cuts |= (!self.ascii.get(pair) as u64) << at;
            }
            return cuts.into();
        }
        for (at, two) in block.windows(2).enumerate() {
            let joined = match (two[0], two[1]) {
                (_, 0x80..0xC0) => true,
                (..0x80, ..0x80) => self.ascii.get((two[0] as u32) << 7 | two[1] as u32),
                (last, first) => {
                    self.bytes.get((last as u32) << 8 | first as u32) || {
                        let (before, after) =
                            (ends(&text[..base + at]), starts(&text[base + at..]));
                        self.pairs
                            .get(Self::spread(before, after, self.pairs.len()))
                    }
                }
            };
            cuts |= (!joined as u64) << at;
        }
        cuts.into()
    }
}

/// How many bytes the character that starts with `lead` is.
#[inline(always)]
const fn width(lead: u8) -> usize {
    match lead {
        0xF0.. => 4,
        0xE0..0xF0 => 3,
        0xC0..0xE0 => 2,
        ..0xC0 => 1,
    }
}

/// The character `text` starts with, as its bytes, the first the lowest.
#[inline(always)]
fn starts(text: &[u8]) -> u32 {
    let wide = width(text[0]);
    let four = match text.first_chunk() {
        Some(four) => u32::from_le_bytes(*four),
        None => text
            .iter()
            .rev()
            .fold(0, |all, byte| all << 8 | *byte as u32),
    };
    four & (u32::MAX >> (32 - 8 * wide))
}

/// The character `text` ends in, the same.
#[inline(always)]
fn ends(text: &[u8]) -> u32 {
    let mut character = 0;
    for byte in text.iter().rev().take(4) {
        character = character << 8 | *byte as u32;
        if byte & 0xC0 != 0x80 {
            break;
        }
    }
    character
}

/// The number, among the characters, of the one of more than one byte that `text` starts
/// with, and how many bytes it is.
#[inline(always)]
pub(crate) fn character(text: &[u8]) -> (u32, usize) {
    let wide = width(text[0]);
    let lead = text[0] as u32 & (0x7F >> wide);
    let character =
        (text.iter().take(wide).skip(1)).fold(lead, |all, byte| all << 6 | *byte as u32 & 0x3F);
    (character, wide)
}
