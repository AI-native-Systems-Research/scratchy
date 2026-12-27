// SPDX-License-Identifier: Apache-2.0
//! The passes between a grammar and the code that is its tokenizer: each reads the grammar,
//! and what the passes before it found, and decides one thing.
//!
//! - [`number`]: the numbers the model merges in, by when the merge list first uses a token.
//! - [`layout`]: the merge list and the vocabulary as tables, by those numbers.
//! - [`prove`]: what holds of every word, proved here once and never asked when a text is
//!   read: the tokens that are what their own text merges into, where no merge joins two
//!   symbols, the characters a byte-level word may start from.
//! - [`memo`]: what the model keeps of the words it has worked out, for the machine.

pub mod layout;
pub mod memo;
pub mod number;
pub mod prove;
