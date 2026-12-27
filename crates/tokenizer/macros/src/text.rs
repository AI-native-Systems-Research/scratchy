// SPDX-License-Identifier: Apache-2.0
//! What the cost model takes of the text a tokenizer will be given: how long a word is, how
//! many tokens it has, how often it is a word that came before.
//!
//! [`Text::measured`] reads it off a sample of such text, the profile a `tokenizer!` names.
//! [`Text::assumed`] is what is taken when there is none and nothing is known but the
//! grammar: a merge list names first what the text it was learned from had most of, so a
//! token is taken to be as frequent as its merge is early, and a word to be as a token is.
//! The rest is Zipf's law.

use std::collections::HashMap;

use crate::grammar::Grammar;
use crate::passes::derive::{self, Derived};
use crate::passes::prove::Joins;

/// The longest and the most tokens a unit is told apart by: all beyond are as one.
const LENS: usize = 128;
const TOKENS: usize = 64;
/// The most places, as a power of two, a unit is looked for among.
const BITS: u32 = 24;

/// What a model is run on, one after another: the words of a text, or the stretches of its
/// words.
pub struct Units {
    /// How many a text has.
    pub count: f64,
    /// How many bytes one is, and how many tokens it has.
    pub len: f64,
    pub tokens: f64,
    /// How many of them, of all, have each number of bytes and of tokens.
    shape: Vec<f64>,
    /// For each power of two of places: how likely one is found at the place its bytes say,
    /// having been put there before, and how many of the places are written in a text.
    reuse: Vec<(f64, f64)>,
}

impl Units {
    /// How likely one has `bytes` bytes or fewer and `tokens` tokens or fewer.
    pub fn covered(&self, bytes: usize, tokens: usize) -> f64 {
        let (bytes, tokens) = (bytes.min(LENS), tokens.min(TOKENS));
        (0..=bytes)
            .flat_map(|len| (0..=tokens).map(move |count| len * (TOKENS + 1) + count))
            .map(|at| self.shape[at])
            .sum()
    }

    /// How likely one has `bytes` bytes or fewer.
    pub fn fits(&self, bytes: usize) -> f64 {
        self.covered(bytes, TOKENS)
    }

    /// How likely one is found among `1 << bits` places.
    pub fn found(&self, bits: u32) -> f64 {
        self.reuse[bits.min(BITS) as usize].0
    }

    /// How many of `1 << bits` places a text writes.
    pub fn written(&self, bits: u32) -> f64 {
        self.reuse[bits.min(BITS) as usize].1
    }

    /// `count` units of `len` bytes and `tokens` tokens on average, of which nothing else
    /// is known: as many of each length as fall off evenly, and as frequent as Zipf's law
    /// has the words of a language.
    fn assumed(count: f64, len: f64, tokens: f64) -> Self {
        let share = |mean: f64, at: usize, last: usize| {
            let below = |bound: f64| 1.0 - (-bound / mean.max(0.01)).exp();
            match at {
                0 => 0.0,
                at if at == last => 1.0 - below(at as f64 - 1.0),
                at => below(at as f64) - below(at as f64 - 1.0),
            }
        };
        let shape = (0..=LENS)
            .flat_map(|at| {
                (0..=TOKENS).map(move |many| share(len, at, LENS) * share(tokens, many, TOKENS))
            })
            .collect();
        // How many different ones there are to meet, the one at place `r` among them met
        // `1 / r` as often as the first.
        let kinds = (1u64 << 22) as f64;
        let harmonic = |n: f64| n.max(1.0).ln() + 0.577;
        let all = harmonic(kinds);
        // Those met at least once: the ones at a place up to `count / all`, and of the rest
        // as many as are met at all.
        let often = (count / all).min(kinds).max(1.0);
        let met = often + (count / all) * (kinds / often).ln().max(0.0);
        let reuse = (0..=BITS)
            .map(|bits| {
                let places = (1u64 << bits) as f64;
                let again = harmonic(places.min(kinds)) / all - often.min(places) / count;
                (
                    again.clamp(0.0, 1.0),
                    places * (1.0 - (-met / places).exp()),
                )
            })
            .collect();
        Units {
            count,
            len,
            tokens,
            shape,
            reuse,
        }
    }

    /// The units of a sample, each with how many tokens it has.
    fn measured<'s>(units: &[&'s [u8]], tokens: &mut dyn FnMut(&'s [u8]) -> usize) -> Self {
        let count = units.len().max(1) as f64;
        let mut counted: HashMap<&[u8], usize> = HashMap::new();
        let mut shape = vec![0.0; (LENS + 1) * (TOKENS + 1)];
        let (mut bytes, mut all) = (0.0, 0.0);
        let mut hashes = Vec::with_capacity(units.len());
        for unit in units {
            let many = *counted.entry(unit).or_insert_with(|| tokens(unit));
            shape[unit.len().min(LENS) * (TOKENS + 1) + many.min(TOKENS)] += 1.0 / count;
            bytes += unit.len() as f64;
            all += many as f64;
            let hash = unit.iter().fold(0x9E37_79B9_7F4A_7C15u64, |hash, byte| {
                (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01B3)
            });
            hashes.push(hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        }
        // Each unit looked for at the place its bytes say, and put there if it is not.
        let reuse = (0..=BITS)
            .map(|bits| {
                let mut places = vec![0u64; 1 << bits];
                let (mut found, mut written) = (0.0, 0.0);
                for hash in &hashes {
                    let place = &mut places[(*hash >> (63 - bits) >> 1) as usize];
                    found += (*place == *hash) as u8 as f64;
                    written += (*place == 0) as u8 as f64;
                    *place = *hash;
                }
                (found / count, written)
            })
            .collect();
        Units {
            count,
            len: bytes / count,
            tokens: all / count,
            shape,
            reuse,
        }
    }
}

pub struct Text {
    /// What the model is handed as words: the text itself, where nothing splits it.
    pub words: Units,
    /// The stretches of those words between the places no merge reaches across, where
    /// that is known.
    pub stretches: Option<Units>,
    /// How likely a word is a token of the vocabulary.
    pub whole: f64,
}

impl Text {
    /// What a model is run on when a word is cut into its stretches.
    pub fn pieces(&self) -> &Units {
        self.stretches.as_ref().unwrap_or(&self.words)
    }

    pub fn assumed(grammar: &Grammar, derived: &Derived) -> Self {
        let weighed = (0..grammar.ids).filter_map(|id| {
            let (_, _, rank) = derived.split[id]?;
            Some((grammar.pieces[id].len() as f64, 1.0 / (1.0 + rank as f64)))
        });
        let (long, weight) = weighed.fold((0.0, 0.0), |(long, weight), (len, by)| {
            (long + len * by, weight + by)
        });
        let len = if weight > 0.0 { long / weight } else { 4.0 };
        let count = (1u64 << 18) as f64;
        let words = match grammar.splits {
            true => Units::assumed(count, len, 1.5),
            false => Units::assumed(1.0, len * count, 1.5 * count),
        };
        Text {
            words,
            stretches: (!grammar.splits).then(|| Units::assumed(count, len, 1.5)),
            whole: 0.5,
        }
    }

    /// What `words`, the words of a sample in the order they came, say of a text.
    pub fn measured(
        words: &[&str],
        (grammar, derived): (&Grammar, &Derived),
        joins: Option<&Joins>,
    ) -> Self {
        let merges = derive::Merges::of(grammar, derived);
        let words: Vec<&[u8]> = words.iter().map(|word| word.as_bytes()).collect();
        let stretches: Option<Vec<&[u8]>> = joins.map(|joins| {
            (words.iter())
                .flat_map(|word| joins.stretches(word, grammar.byte_level))
                .collect()
        });
        let mut tokens = |unit: &[u8]| merges.tokens(unit);
        let stretches = stretches.map(|stretches| Units::measured(&stretches, &mut tokens));
        // The tokens of a word are those of its stretches, where it has them.
        let words = match (&stretches, grammar.splits) {
            (Some(pieces), false) => {
                let count = words.len().max(1) as f64;
                let mut whole = Units::assumed(count, 1.0, 1.0);
                whole.len = pieces.len * pieces.count / count;
                whole.tokens = pieces.tokens * pieces.count / count;
                whole
            }
            _ => Units::measured(&words, &mut tokens),
        };
        let whole = words.covered(LENS, 1);
        Text {
            words,
            stretches,
            whole,
        }
    }
}
