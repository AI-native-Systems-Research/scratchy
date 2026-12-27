// SPDX-License-Identifier: Apache-2.0
//! The passes between a grammar and the code that is its tokenizer: each reads the grammar,
//! and what the passes before it found, and decides one thing.
//!
//! - [`derive`]: how each token is made, by running the merge list on its text: which merges
//!   a word can make at all.
//! - [`number`]: the numbers the model knows its tokens by, in the order they are made.
//! - [`layout`]: the merges a word can make and the vocabulary as tables, by those numbers.
//! - [`prove`]: what holds of every word, proved here once and never asked when a text is
//!   read: where no merge joins two symbols, the characters a byte-level word may start from.
//! - [`memo`]: what the model keeps of the words it has worked out, for the machine.

pub mod derive;
pub mod layout;
pub mod memo;
pub mod number;
pub mod prove;
