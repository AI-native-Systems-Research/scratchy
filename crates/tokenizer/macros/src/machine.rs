// SPDX-License-Identifier: Apache-2.0
//! The machine a tokenizer is compiled for: what the passes that lay tables out and plan the
//! model's memory reason from. Every size a pass chooses is worked out from these, and none
//! is written anywhere else.

/// The bytes a register holds: what a word of text is read and compared in.
pub const REGISTER: usize = 8;

/// The bytes the cache fetches and holds as one: a place that is one of these is read with
/// one fetch.
pub const LINE: usize = 64;

/// The bytes of an id.
pub const ID: usize = 4;

/// The bytes one table may be and still be read mostly from the cache nearest the core but
/// one: a table that is asked for every pair of a word being merged is kept to this.
pub const NEAR: usize = 1 << 20;

/// The bytes one kind of place in the model's memory may take between them: beyond the near
/// cache, within the one after it, so that a word seen again is one fetch away.
pub const KEPT: usize = 4 << 20;
