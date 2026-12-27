// SPDX-License-Identifier: Apache-2.0
//! What the cost model takes of the text a tokenizer will be given: how long a word is, how
//! many tokens it has, how often it is a word that came before.
//!
//! [`Text::assumed`] is what is taken when nothing is known but the grammar: a merge list
//! names first what the text it was learned from had most of, so a token is taken to be as
//! frequent as its merge is early, and a word to be as a token is. The rest is Zipf's law.

use crate::grammar::Grammar;
use crate::passes::derive::Derived;

pub struct Text {
    /// How many words a text is.
    pub words: f64,
    /// How many different words there are to meet, the one at place `r` among them met
    /// `1 / r` as often as the first.
    pub kinds: f64,
    /// How many bytes a word is, and how many what the model is handed as one is: the text,
    /// where nothing splits it.
    pub len: f64,
    pub span: f64,
    /// How many tokens a word has.
    pub tokens: f64,
    /// How likely a word is a token of the vocabulary.
    pub whole: f64,
}

impl Text {
    pub fn assumed(grammar: &Grammar, derived: &Derived) -> Self {
        let weighed = (0..grammar.ids).filter_map(|id| {
            let (_, _, rank) = derived.split[id]?;
            Some((grammar.pieces[id].len() as f64, 1.0 / (1.0 + rank as f64)))
        });
        let (long, weight) = weighed.fold((0.0, 0.0), |(long, weight), (len, by)| {
            (long + len * by, weight + by)
        });
        let words = (1u64 << 18) as f64;
        let len = if weight > 0.0 { long / weight } else { 4.0 };
        Text {
            words,
            kinds: (1u64 << 22) as f64,
            len,
            span: if grammar.splits { len } else { len * words },
            tokens: 1.5,
            whole: 0.5,
        }
    }

    /// The sum of `1 / r` for `r` up to `n`.
    fn harmonic(n: f64) -> f64 {
        n.max(1.0).ln() + 0.577
    }

    /// How likely a word is one of the `kept` most frequent, met before in this text.
    pub fn reuse(&self, kept: f64) -> f64 {
        let all = Self::harmonic(self.kinds);
        // The word at place `r` is met `words / (r * all)` times, and is new the first.
        let met = (self.words / all).min(kept).max(1.0);
        let often = Self::harmonic(kept.min(self.kinds)) / all;
        (often - met.min(kept) / self.words).clamp(0.0, 1.0)
    }

    /// How many of `places` are written in a text, a word being written where its bytes
    /// say.
    pub fn written(&self, places: f64) -> f64 {
        let all = Self::harmonic(self.kinds);
        // The words met at least once: those at a place up to `words / all`, and of the
        // rest as many as are met at all.
        let often = (self.words / all).min(self.kinds);
        let seldom = (self.words / all) * (self.kinds / often).ln().max(0.0);
        let met = often + seldom;
        places * (1.0 - (-met / places).exp())
    }

    /// How likely a count that is `mean` on average is `bound` or less.
    pub fn within(mean: f64, bound: f64) -> f64 {
        1.0 - (-bound / mean.max(0.01)).exp()
    }
}
