// SPDX-License-Identifier: Apache-2.0
//! What is worked out of a grammar before it is written out, and proved of it.
//!
//! - [`derive`]: how each token is made, by running the merge list on its text: which merges
//!   a word can make at all.
//! - [`number`]: the numbers the model knows its tokens by, in the order they are made.
//! - [`prove`]: between which characters no merge reaches.
//! - [`whole`]: which characters of a word of bytes are one token from the start.

pub(crate) mod derive;
pub(crate) mod number;
pub(crate) mod prove;
pub(crate) mod whole;
