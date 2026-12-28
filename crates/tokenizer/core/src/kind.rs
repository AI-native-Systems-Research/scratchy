// SPDX-License-Identifier: Apache-2.0
//! Kinds of words, each a type, and the ways their tokens are found, each a type as well.
//!
//! The macro writes a grammar's kinds: one for each script it has tokens of, naming the ways
//! that are that script's. The model is generic over the kind, so each has code of its own:
//! what is chosen for one script is in no other's code.

use std::marker::PhantomData;

use crate::bpe::{Lanes, Merge};

/// A kind of word.
pub trait Kind: 'static {
    /// Its words are ASCII, every byte.
    const ASCII: bool = false;
    /// Its words are parts of longer ones, which no merge reaches out of.
    const IS_PART: bool = false;
    /// Its words are texts of any scripts: a part of one is of the kind its own script is.
    const MIXED: bool = false;
    /// What a word is asked after first.
    type Ask: Ask;
    /// How the tokens of a word that is none, and is not kept, are found.
    type Merge: Merge;
    /// What a part of a word is. A part of a part is one.
    type Part: Kind;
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
