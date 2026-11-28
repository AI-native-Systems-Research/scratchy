// SPDX-License-Identifier: Apache-2.0
//! The serving tokenizer's tokens, as guided grammars read them.
//!
//! A grammar's token trie is built over the one tokenizer that serves the model: each token's
//! bytes are the ones its decode produces (the piece table the build bakes beside a compiled-in
//! tokenizer, `scratchy_core_model::baked_tokenizer::pieces`), and the text the trie cannot split
//! by itself is encoded by that same tokenizer. Defined here, outside the `guided-decoding`
//! feature, so every worker and executor hands it over by one signature, built with the feature
//! or without.

use std::borrow::Cow;
use std::sync::Arc;

/// One token, as a guided grammar sees it.
#[derive(Debug, PartialEq, Eq)]
pub enum GrammarToken<'a> {
    /// A token of the vocabulary: the bytes it decodes to.
    Text(&'a [u8]),
    /// An added token (`tokenizer.json`'s `added_tokens`): its name, whether the tokenizer marks
    /// it special, and the bytes it decodes to.
    Added {
        name: Cow<'a, str>,
        special: bool,
        text: &'a [u8],
    },
    /// An id that names no token.
    Absent,
}

/// A tokenizer's vocabulary, as guided grammars read it.
pub trait GrammarTokens: Send + Sync {
    /// Ids `0..vocab_size()` are the tokens a grammar can allow.
    fn vocab_size(&self) -> u32;
    /// Token `id`, of `0..vocab_size()`.
    fn token(&self, id: u32) -> GrammarToken<'_>;
    /// `text` encoded without special tokens: what the trie falls back on for text its own
    /// greedy split cannot take.
    fn encode(&self, text: &str) -> Vec<u32>;
}

/// What a worker builds its guided grammars from, handed over once, as the engine is built
/// (`EngineCore::new`).
#[derive(Clone, Default)]
pub struct GrammarVocab {
    /// The tokenizer serving the model; `None` when it has none to give (no tokenizer, or one
    /// whose decoder has no piece table), and a grammar request then decodes unconstrained.
    pub tokens: Option<Arc<dyn GrammarTokens>>,
    /// The tokens the engine stops a request on (`EngineCoreConfig::eos_token_ids`): a finished
    /// grammar allows exactly these, so it ends where the request stops.
    pub stop_token_ids: Vec<u32>,
}
