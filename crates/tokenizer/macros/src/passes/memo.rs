// SPDX-License-Identifier: Apache-2.0
//! What the model keeps of the words it has worked out, planned for the machine.
//!
//! Working a word out is a chain of steps, each waiting on the last: its symbols, the pair
//! that merges first, what that makes, the pairs either side of it, and again. Asking whether
//! the word was worked out before is one multiplication and one fetch. So the model asks
//! first, for every word, and what it works out it keeps: a word seen again costs the fetch,
//! whatever it is, and no step is taken or not by which kind of word it is.
//!
//! A place is a line of the cache or two, and the places are megabytes ([`KEPT`]): the place
//! of a word not seen before is seldom at hand, and waiting for it only to learn that the
//! word is not there would cost more than asking saves. So each place has a mark, one byte,
//! and the marks of all the places are few enough to stay at hand: a word not seen before is
//! told so by a byte, and its place is written without being waited for.

use crate::grammar::Grammar;
use crate::machine::{ID, KEPT, LINE, NEAR, REGISTER};

/// The plan: two kinds of place for the words that are read as registers, and one place for
/// the longer ones.
pub struct Memo {
    /// The bytes of a word kept in a near place: two registers, in one line with its tokens.
    pub near_key: usize,
    /// The bytes of a word kept in a far place: four registers, in two lines with its tokens.
    pub far_key: usize,
    /// How many tokens a near place holds, and a far one: what is left of its lines, less
    /// the half register that says how many there are and how long the word is.
    pub near_ids: usize,
    pub far_ids: usize,
    /// How many near places there are, and far ones: powers of two.
    pub near: usize,
    pub far: usize,
    /// How many longer words are kept, and in how many bytes of text between them.
    pub places: usize,
    pub arena: usize,
    /// Whether a whole word longer than a far place holds is kept. Where a pre-tokenizer
    /// splits the text it is: a long word comes again as any word does. Where the text is
    /// one word it is not, and what is kept of it is its parts, the words no merge joins.
    pub whole_words: bool,
    /// Whether the model's code has the unknown token to fuse: a run of unknown characters
    /// is one token, also where two parts of a word share the run.
    pub fuses: bool,
    /// Whether a word that is a token is that token whatever its text merges into: a part
    /// of a longer word, which is merged, is then kept apart from the same text as a word.
    pub tagged: bool,
}

pub fn memo(grammar: &Grammar) -> Memo {
    let (near_key, far_key) = (2 * REGISTER, 4 * REGISTER);
    Memo {
        near_key,
        far_key,
        near_ids: (LINE - near_key) / ID - 1,
        far_ids: (2 * LINE - far_key) / ID - 1,
        near: KEPT / LINE,
        far: KEPT / (2 * LINE),
        places: NEAR / (16 * LINE),
        arena: NEAR,
        whole_words: grammar.splits,
        fuses: !grammar.byte_level && grammar.fuse_unk,
        tagged: grammar.ignore_merges,
    }
}
