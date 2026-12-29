// SPDX-License-Identifier: Apache-2.0
//! Kinds of words, each a type, and the ways their tokens are found, each a type as well.
//!
//! The macro writes a grammar's kinds: one for each script it has tokens of, naming the ways
//! that are that script's. The model is generic over the kind, so each has code of its own:
//! what is chosen for one script is in no other's code.

use std::marker::PhantomData;

use crate::bpe::{Lanes, Merge, give};

/// A kind of word.
pub trait Kind: 'static {
    /// Its words are ASCII, every byte.
    const ASCII: bool = false;
    /// Its words are parts of longer ones, which no merge reaches out of.
    const IS_PART: bool = false;
    /// Its words are texts of any scripts: a part of one is of the kind its own script is.
    const MIXED: bool = false;
    /// The tokens of each of its characters, where no merge reaches from one to the next.
    const ALONE: Option<Alone> = None;
    /// What a word is asked after first.
    type Ask: Ask;
    /// How the tokens of a word that is none, and is not kept, are found.
    type Merge: Merge;
    /// What a part of a word is. A part of a part is one.
    type Part: Kind;
}

/// The tokens of a script's characters, in a grammar none of whose merges reaches from one of
/// them to the next: a word of them is the tokens of each, one after another. It is so read
/// off the word: it is merged when the grammar is compiled, and never looked up or kept.
#[derive(Clone, Copy)]
pub struct Alone {
    /// The first of the characters, by its number, and how many bytes each is: two or three.
    first: u32,
    wide: usize,
    /// [`Self::MOST`] for each character, and then as many for each after a space. The first
    /// of them has how many there are above it. Each is a `u32`.
    tokens: &'static [u8],
}

impl Alone {
    /// The tokens of the characters from the one numbered `FIRST` on, `WIDE` bytes each.
    pub const fn of<const FIRST: u32, const WIDE: usize>(tokens: &'static [u8]) -> Self {
        Self {
            first: FIRST,
            wide: WIDE,
            tokens,
        }
    }

    /// A space and a character are four bytes at most, and so four tokens.
    pub const MOST: usize = 4;
    /// How many bytes they are kept in.
    const EACH: usize = Self::MOST * size_of::<u32>();
    /// Where in the first token how many there are is, and the bits of its id.
    pub const COUNT: u32 = 24;
    pub const ID: u32 = (1 << Self::COUNT) - 1;

    /// Writes the tokens of `word` at `at` of `ids`, and says how far they are then written; or
    /// nothing, where the word is not a space, if that, and characters of the script.
    #[inline(always)]
    pub(crate) fn write(&self, word: &[u8], ids: &mut [u32], at: usize) -> Option<usize> {
        match self.wide {
            2 => self.write_wide::<2>(word, ids, at),
            _ => self.write_wide::<3>(word, ids, at),
        }
    }

    #[inline(always)]
    fn write_wide<const WIDE: usize>(
        &self,
        word: &[u8],
        ids: &mut [u32],
        mut at: usize,
    ) -> Option<usize> {
        let spaced = *word.first()? == b' ';
        let (characters, rest) = word[spaced as usize..].as_chunks::<WIDE>();
        if characters.is_empty() || !rest.is_empty() {
            return None;
        }
        let each = self.tokens.len() / (2 * Self::EACH);
        let mut after = if spaced { each } else { 0 };
        for character in characters {
            // The lead of a character says how many bytes it is, and a word is whole
            // characters: where each lead is one of so many, so is each character.
            let lead = character[0] as u32;
            let (bits, is) = match WIDE {
                2 => (lead & 0x1F, lead >> 5 == 0b110),
                _ => (lead & 0x0F, lead >> 4 == 0b1110),
            };
            let number = (character[1..].iter())
                .fold(bits, |number, byte| number << 6 | *byte as u32 & 0x3F)
                .wrapping_sub(self.first) as usize;
            if !is || number >= each {
                return None;
            }
            let four = self.tokens.get((after + number) * Self::EACH..)?;
            let four = u128::from_le_bytes(*four.first_chunk()?);
            let count = (four as u32 >> Self::COUNT) as usize;
            let four = [
                four as u32 & Self::ID,
                (four >> 32) as u32,
                (four >> 64) as u32,
                (four >> 96) as u32,
            ];
            at = give(ids, at, four, count);
            after = 0;
        }
        Some(at)
    }
}

/// Where a word is asked after first.
pub trait Ask: 'static {
    const KEPT_FIRST: bool;
}

/// Among the tokens, for words that mostly are one: only those of more are then kept.
pub struct TokensFirst;

impl Ask for TokensFirst {
    const KEPT_FIRST: bool = false;
}

/// Where words are kept, for words that are as often one token as more, which is not foretold
/// by the words before them: both are then found in one place.
pub struct KeptFirst;

impl Ask for KeptFirst {
    const KEPT_FIRST: bool = true;
}

/// A part of a word of kind `K`.
pub struct Part<K>(PhantomData<K>);

impl<K: Kind> Kind for Part<K> {
    const ASCII: bool = K::ASCII;
    const IS_PART: bool = true;
    type Ask = TokensFirst;
    type Merge = K::Merge;
    type Part = Self;
}

/// A word found where the text is ASCII.
pub struct Ascii;

impl Kind for Ascii {
    const ASCII: bool = true;
    type Ask = TokensFirst;
    type Merge = Lanes;
    type Part = Part<Self>;
}

/// A word of a script the grammar has no kind for.
pub struct Other;

impl Kind for Other {
    type Ask = KeptFirst;
    type Merge = Lanes;
    type Part = Part<Self>;
}

/// A text that is one word.
pub struct Whole;

impl Kind for Whole {
    const MIXED: bool = true;
    type Ask = TokensFirst;
    type Merge = Lanes;
    type Part = Part<Self>;
}

/// What is done with a word once its kind is known: compiled once for each kind.
pub trait Each {
    type Out;
    fn of<K: Kind>(self) -> Self::Out;
}
