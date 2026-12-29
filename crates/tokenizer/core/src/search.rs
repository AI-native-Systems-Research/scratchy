// SPDX-License-Identifier: Apache-2.0
//! Finding a word's tokens without merging it.
//!
//! A token a word holds is what its own text merges into. The merges of a word are those of
//! each such token alone for as long as no merge reaches across where two of them meet, and
//! the first that did would reach across there with the two standing alone as well. So a row
//! of such tokens that spells the word, with no two neighbours that merge across where they
//! meet, is the word's tokens.
//!
//! Whether two tokens merge across where they meet is read from how each is made, without
//! their text, where every merge in it is named after the merges of its two halves. The
//! merges of two such tokens side by side then go in that one order, so a token on the left
//! ends, at any time, in a right half of what it is made of, one on the right starts with a
//! left half, and the pair of those merges across if its merge is named before the one that
//! makes the half's whole. A grammar names a few merges before a half of theirs: a token made
//! by one, or of one, is marked, and a word that comes to it is merged.

use crate::data::{EMPTY, U32s};
use crate::keyed::Pairs;

/// The tokens a word can hold, by their numbers, laid out by what each starts with.
#[derive(Clone, Copy)]
pub struct Tokens {
    /// A step is a start of a token and the byte that goes on to a longer one, and is one
    /// `u64`, at that byte from where the start's steps are counted from: the byte, [`Self::STEP`],
    /// where the longer start's are counted from, and the longest token that one starts with.
    pub steps: &'static [u8],
    /// How many bytes each token is, above [`Self::ODD`].
    pub sizes: U32s,
    /// The longest token each starts with that is not it, or itself where there is none.
    pub shorter: U32s,
    /// The two tokens each is made of, which for one of one byte are itself.
    pub halves: U32s,
}

impl Tokens {
    /// The bit every step has set.
    pub const STEP: u64 = 1 << 8;
    /// Where in a step the place the next are counted from is, and how many bits it has.
    pub const NEXT: u32 = 9;
    pub const NEXT_BITS: u32 = 23;
    /// The bit of a size that says that how the token is made does not say what it merges with.
    pub const ODD: u32 = 1;

    #[inline(always)]
    fn step(&self, at: usize) -> u64 {
        match self.steps.get(at * 8..).and_then(|rest| rest.first_chunk()) {
            Some(step) => u64::from_le_bytes(*step),
            None => 0,
        }
    }

    /// The longest token `text` starts with, or [`EMPTY`].
    #[inline(always)]
    fn longest(&self, text: &[u8]) -> u32 {
        let (mut from, mut longest) = (0, EMPTY);
        for byte in text {
            let step = self.step(from + *byte as usize);
            if step & (Self::STEP | 0xFF) != Self::STEP | *byte as u64 {
                break;
            }
            from = (step >> Self::NEXT) as usize & ((1 << Self::NEXT_BITS) - 1);
            longest = (step >> 32) as u32;
        }
        longest
    }

    /// The longest token `token` starts with that is not it, or [`EMPTY`].
    #[inline(always)]
    fn shorter(&self, token: u32) -> u32 {
        match self.shorter.get(token as usize) {
            none if none == token => EMPTY,
            shorter => shorter,
        }
    }

    #[inline(always)]
    fn left_half(&self, token: u32) -> u32 {
        self.halves.get(token as usize * 2)
    }

    #[inline(always)]
    fn right_half(&self, token: u32) -> u32 {
        self.halves.get(token as usize * 2 + 1)
    }

    /// Whether no merge reaches across where `left` and `right` meet.
    #[inline(always)]
    fn apart(&self, pairs: &Pairs, mut left: u32, mut right: u32) -> bool {
        // A pair merges across if what it makes is made before this.
        let mut before = EMPTY;
        loop {
            if pairs.make(left, right) < before {
                return false;
            }
            // The one made later is taken apart, the left into its right half and the right
            // into its left; and where that is one byte, the other. Of two merges of one rank
            // the leftmost is made first.
            let (whole_left, whole_right) = (left, right);
            if right < left {
                (before, left) = (left, self.right_half(left));
                if left == whole_left {
                    (before, right) = (right + 1, self.left_half(right));
                }
            } else {
                (before, right) = (right + 1, self.left_half(right));
                if right == whole_right {
                    (before, left) = (left, self.right_half(left));
                }
            }
            if (left, right) == (whole_left, whole_right) {
                return true;
            }
        }
    }

    /// Writes the numbers of the tokens of `word` to `found`, and says how many they are; or
    /// nothing, where the search does not say: the word is longer than 127 bytes, a token it
    /// comes to is odd, or it has tried four tokens for every byte.
    #[inline(always)]
    pub(crate) fn search(&self, pairs: &Pairs, word: &[u8], found: &mut [u32]) -> Option<usize> {
        if word.len() > 127 || found.len() < word.len() {
            return None;
        }
        let (mut at, mut count) = (0, 0);
        // A bit for each place in the word no row of tokens goes on from.
        let mut ends = 0u128;
        let mut token = self.longest(word);
        for _ in 0..4 * word.len() {
            if token == EMPTY {
                return None;
            }
            let size = self.sizes.get(token as usize);
            if size & Self::ODD != 0 {
                return None;
            }
            let end = at + (size >> 1) as usize;
            let fits = ends >> (end & 127) & 1 == 0
                && (count == 0 || self.apart(pairs, found[count - 1], token));
            if fits {
                found[count] = token;
                (count, at) = (count + 1, end);
                if at >= word.len() {
                    return Some(count);
                }
                token = self.longest(&word[at..]);
                continue;
            }
            token = self.shorter(token);
            if token == EMPTY {
                // Nothing goes on from here: the token before is taken back, for a shorter.
                ends |= 1 << at;
                count = count.checked_sub(1)?;
                let last = found[count];
                at -= (self.sizes.get(last as usize) >> 1) as usize;
                token = self.shorter(last);
                // One with none shorter is taken back as well, by the next turn.
                while token == EMPTY {
                    ends |= 1 << at;
                    count = count.checked_sub(1)?;
                    let last = found[count];
                    at -= (self.sizes.get(last as usize) >> 1) as usize;
                    token = self.shorter(last);
                }
            }
        }
        None
    }
}
