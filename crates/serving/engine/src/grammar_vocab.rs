// SPDX-License-Identifier: Apache-2.0
//! The serving tokenizer's tokens, as guided grammars read it.
//!
//! A grammar's token trie is built over the one tokenizer that serves the model: each token's
//! bytes are the ones its decoder spells it as (the piece table the build bakes beside a
//! compiled-in tokenizer, `scratchy_core_model::baked_tokenizer::pieces`), and the text the trie
//! cannot split by itself is encoded by that same tokenizer. Defined here, outside the
//! `guided-decoding` feature, so every worker and executor hands it over by one signature, built
//! with the feature or without.

use std::borrow::Cow;
use std::sync::Arc;

/// One token, as a guided grammar sees it.
#[derive(Debug, PartialEq, Eq)]
pub enum GrammarToken<'a> {
    /// A token of the vocabulary: the bytes it spells.
    Text(&'a [u8]),
    /// An added token (`tokenizer.json`'s `added_tokens`): its name, whether the tokenizer marks
    /// it special, and the bytes it spells.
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

/// The tokens a finished grammar allows: the engine's stop tokens that are in the tokenizer's
/// vocabulary, at least one. Minted by [`GrammarVocab::new`] alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarStops(Vec<u32>);

impl GrammarStops {
    /// The first stop token: the trie's end of sequence.
    pub fn first(&self) -> u32 {
        self.0[0]
    }

    /// Every stop token, the first first.
    pub fn all(&self) -> &[u32] {
        &self.0
    }
}

/// What a worker builds its guided grammars from, handed over once, as the engine is built
/// (`EngineCore::new`): the tokenizer serving the model, and the stop tokens its grammars end on.
#[derive(Clone)]
pub struct GrammarVocab {
    tokens: Arc<dyn GrammarTokens>,
    stops: GrammarStops,
}

impl GrammarVocab {
    /// `tokens`, its grammars ending on the tokens of `stop_token_ids` (the engine's,
    /// `EngineCoreConfig::eos_token_ids`) in its vocabulary.
    ///
    /// ⛔ A FINISHED GRAMMAR ALLOWS ONLY WHAT ENDS IT, SO THAT MUST BE WHAT STOPS THE REQUEST:
    /// a grammar ending anywhere else leaves the model emitting it, unstopped, until
    /// `max_tokens`. So with no stop token in the vocabulary there is no grammar vocabulary, with a
    /// warning, never an end of sequence guessed from the tokenizer's token names. A stop token
    /// past the vocabulary is left out, with a warning.
    pub fn new(tokens: Arc<dyn GrammarTokens>, stop_token_ids: &[u32]) -> Option<Self> {
        let vocab_size = tokens.vocab_size();
        let (stops, past): (Vec<u32>, Vec<u32>) =
            (stop_token_ids.iter()).partition(|&&id| id < vocab_size);
        if !past.is_empty() {
            tracing::warn!(
                "guided-decoding: stop tokens {past:?} are past the tokenizer's vocab of \
                 {vocab_size}, so no grammar ends on them"
            );
        }
        if stops.is_empty() {
            tracing::warn!(
                "guided-decoding: no stop token in the tokenizer's vocab (of {stop_token_ids:?}), \
                 so a grammar could end nowhere the request stops; grammar requests will be \
                 unconstrained"
            );
            return None;
        }
        Some(Self {
            tokens,
            stops: GrammarStops(stops),
        })
    }

    /// The tokenizer serving the model.
    pub fn tokens(&self) -> &Arc<dyn GrammarTokens> {
        &self.tokens
    }

    /// The stop tokens its grammars end on.
    pub fn stops(&self) -> &GrammarStops {
        &self.stops
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten tokens, each the letter `a`.
    struct Ten;

    impl GrammarTokens for Ten {
        fn vocab_size(&self) -> u32 {
            10
        }
        fn token(&self, _id: u32) -> GrammarToken<'_> {
            GrammarToken::Text(b"a")
        }
        fn encode(&self, text: &str) -> Vec<u32> {
            vec![0; text.len()]
        }
    }

    /// The stop tokens in the vocabulary are the grammars' ends, in the engine's order; one past
    /// it is left out, and with none in it there is no grammar vocabulary.
    #[test]
    fn a_grammar_ends_only_on_stop_tokens_of_its_vocabulary() {
        let vocab = GrammarVocab::new(Arc::new(Ten), &[7, 12, 2]).unwrap();
        assert_eq!(vocab.stops().all(), [7, 2]);
        assert_eq!(vocab.stops().first(), 7);
        assert!(GrammarVocab::new(Arc::new(Ten), &[]).is_none());
        assert!(GrammarVocab::new(Arc::new(Ten), &[10, 11]).is_none());
    }
}
