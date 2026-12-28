// SPDX-License-Identifier: Apache-2.0
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub use scratchy_tokenizer_core::added::AddedToken;
pub use scratchy_tokenizer_core::decode::Stream;
pub use scratchy_tokenizer_core::units::{Length, TokenId};
pub use scratchy_tokenizer_core::{Pipeline, Scratch, Specials, Tokenizer};
pub use scratchy_tokenizer_macros::tokenizer;

// One module per stanza of a `tokenizer.json`, holding the stages that stanza can name. The
// macro writes a stanza's `"type"` as a path into its module, so a stage this crate does not
// have is a type the compiler does not find.

/// `"normalizer"`.
pub mod normalizer {
    #[cfg(feature = "nfc")]
    pub use scratchy_tokenizer_core::normalizer::NFC;
    pub use scratchy_tokenizer_core::normalizer::{
        Before, Identity, Normalize, Place, Replace, Replacement,
    };
}

/// `"pre_tokenizer"`.
pub mod pre_tokenizer {
    pub use scratchy_tokenizer_core::pre::{
        Any, Ascii, ByteLevel, Cl100k, Gpt2, IndividualDigits, Isolated, Kimi, Known, Literal,
        MergedWithPrevious, O200k, Pattern, PreTokenize, Program, Qwen, Qwen35, SplitLiteral,
        SplitRegex, Tekken, Then, Walked, Whole, Words, among, before, bits,
    };
    pub use scratchy_tokenizer_core::units::{At, Marked};
}

/// `"model"`.
pub mod model {
    pub use scratchy_tokenizer_core::Model;
    pub use scratchy_tokenizer_core::bpe::{Bpe, Grammar, Lanes, Others, Searched};
    pub use scratchy_tokenizer_core::kind::{
        Alone, Each, KeptFirst, Kind, Other, Part, TokensFirst,
    };
    pub use scratchy_tokenizer_core::pre::{Bytes, Text};
}

/// `"post_processor"`.
pub mod post_processor {
    pub use scratchy_tokenizer_core::Vocabulary;
    pub use scratchy_tokenizer_core::names::{Named, Names};
}

/// `"decoder"`.
pub mod decoder {
    pub use scratchy_tokenizer_core::decode::{ByteFallback, ByteLevel, Decode, SpaceStripped};
}

/// `"added_tokens"`.
pub mod added_tokens {
    pub use scratchy_tokenizer_core::added::{Added, AddedToken, AddedTokens, NoTokens};
}

/// The quantities the stages pass to each other.
pub mod units {
    pub use scratchy_tokenizer_core::units::{At, Length, Marked, TokenId, Written};
}

/// The tables the macro writes.
#[doc(hidden)]
pub mod tables {
    pub use scratchy_tokenizer_core::data::{Bits, Lined, Pieces, U32s};
    pub use scratchy_tokenizer_core::dfa::Dfa;
    pub use scratchy_tokenizer_core::keyed::{Characters, Joins, Once, Pairs, Words};
    pub use scratchy_tokenizer_core::search::Tokens;
}

/// What does not compile, and why it should not.
///
/// A file whose model this crate does not have: the compiler cannot find
/// `scratchy_tokenizer::model::Unigram`.
/// ```compile_fail,E0425
/// scratchy_tokenizer::tokenizer!(static UNIGRAM = file("tests/data/unigram.json"));
/// ```
///
/// A file whose normalizer this crate does not have: `scratchy_tokenizer::normalizer::Lowercase`.
/// ```compile_fail,E0425
/// scratchy_tokenizer::tokenizer!(static LOWERCASE = file("tests/data/lowercase.json"));
/// ```
///
/// The same invocation of a file this crate can read compiles, so the two above fail for the
/// reasons given and not for their form.
/// ```
/// scratchy_tokenizer::tokenizer!(static BYTES = file("tests/data/bytes.json"));
/// ```
#[cfg(doctest)]
struct Refusals;
