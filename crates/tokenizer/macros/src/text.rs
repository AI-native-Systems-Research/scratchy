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
use crate::passes::number::Numbers;
use crate::passes::prove::Joins;

/// The longest and the most tokens a unit is told apart by: all beyond are as one.
const LENS: usize = 128;
const TOKENS: usize = 64;
/// The most places, as a power of two, a unit is looked for among.
const BITS: u32 = 24;
/// The part of a sample, as one in so many, that is looked for among what the rest put in
/// those places.
const SETTLED: usize = 4;

/// What is known of the units a block is run on: how many bytes one is, how many tokens it
/// has, and how likely it has just the one.
#[derive(Clone, Copy)]
pub struct Kind {
    pub len: f64,
    pub tokens: f64,
    pub one: f64,
}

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
    /// For each power of two of places: what those that are not found there are.
    fresh: Vec<Kind>,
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

    /// All of them.
    pub fn all(&self) -> Kind {
        Kind {
            len: self.len,
            tokens: self.tokens,
            one: self.covered(LENS, 1),
        }
    }

    /// Those that are not found among `1 << bits` places.
    pub fn fresh(&self, bits: u32) -> Kind {
        self.fresh[bits.min(BITS) as usize]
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
        let mut units = Units {
            count,
            len,
            tokens,
            shape,
            reuse,
            fresh: Vec::new(),
        };
        // One that is not found is taken to be as any other.
        units.fresh = vec![units.all(); BITS as usize + 1];
        units
    }

    /// The units of a sample, each with how many tokens it has.
    fn measured<'s>(units: &[&'s [u8]], tokens: &mut dyn FnMut(&'s [u8]) -> usize) -> Self {
        let count = units.len().max(1) as f64;
        let mut counted: HashMap<&[u8], usize> = HashMap::new();
        let mut shape = vec![0.0; (LENS + 1) * (TOKENS + 1)];
        let (mut bytes, mut all) = (0.0, 0.0);
        let mut hashes = Vec::with_capacity(units.len());
        let mut sizes = Vec::with_capacity(units.len());
        for unit in units {
            let many = *counted.entry(unit).or_insert_with(|| tokens(unit));
            sizes.push((unit.len() as f64, many as f64));
            shape[unit.len().min(LENS) * (TOKENS + 1) + many.min(TOKENS)] += 1.0 / count;
            bytes += unit.len() as f64;
            all += many as f64;
            let hash = unit.iter().fold(0x9E37_79B9_7F4A_7C15u64, |hash, byte| {
                (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01B3)
            });
            hashes.push(hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        }
        // Each unit looked for at the place its bytes say, and put there if it is not. A
        // tokenizer is given more text than a sample has, so what it finds is counted
        // once the places hold what most of the sample put in them.
        let settled = units.len() - units.len().div_ceil(SETTLED);
        let (mut reuse, mut fresh) = (Vec::new(), Vec::new());
        for bits in 0..=BITS {
            let mut places = vec![0u64; 1 << bits];
            let (mut found, mut written) = (0.0, 0.0);
            let (mut missed, mut len, mut many, mut one) = (0.0f64, 0.0, 0.0, 0.0);
            for (at, (hash, size)) in hashes.iter().zip(&sizes).enumerate() {
                let place = &mut places[(*hash >> (63 - bits) >> 1) as usize];
                written += (*place == 0) as u8 as f64;
                if at < settled {
                } else if *place == *hash {
                    found += 1.0;
                } else {
                    missed += 1.0;
                    len += size.0;
                    many += size.1;
                    one += (size.1 <= 1.0) as u8 as f64;
                }
                *place = *hash;
            }
            let (looked, missed) = ((found + missed).max(1.0), missed.max(1.0));
            reuse.push((found / looked, written));
            fresh.push(Kind {
                len: len / missed,
                tokens: many / missed,
                one: one / missed,
            });
        }
        Units {
            count,
            len: bytes / count,
            tokens: all / count,
            shape,
            reuse,
            fresh,
        }
    }
}

/// What is known of two symbols of a word that are neighbours while it merges.
#[derive(Clone)]
pub struct Pairs {
    /// For each power of two: how likely both have a number below it, and how likely two
    /// that do not both have one merge.
    sides: Vec<(f64, f64)>,
}

impl Pairs {
    fn side(&self, side: u32) -> (f64, f64) {
        self.sides[(side.max(1).ilog2() as usize).min(self.sides.len() - 1)]
    }

    /// How likely two both have a number below `side`.
    pub fn near(&self, side: u32) -> f64 {
        self.side(side).0
    }

    /// How likely two that do not both have a number below `side` merge.
    pub fn apart(&self, side: u32) -> f64 {
        self.side(side).1
    }

    /// Where nothing is known but the grammar: a token is taken to be as frequent as its
    /// number is low, two neighbours to be what each is on its own, and to merge as often
    /// as not.
    fn assumed(grammar: &Grammar) -> Self {
        let all = (grammar.ids.max(2) as f64).log2();
        let sides = (0..=32).map(|power| {
            let one = (power as f64 / all).min(1.0);
            (one * one, 0.5)
        });
        Pairs {
            sides: sides.collect(),
        }
    }
}

pub struct Text {
    /// What the model is handed as words: the text itself, where nothing splits it.
    pub words: Units,
    /// The stretches of those words between the places no merge reaches across, where
    /// that is known.
    pub stretches: Option<Units>,
    pub pairs: Pairs,
}

impl Text {
    /// A text of which every word is `len` bytes and `tokens` tokens, and is else as this
    /// one: what a program costs for such a word is what it costs for that text.
    pub fn of_words(&self, len: f64, tokens: f64) -> Self {
        let mut words = Units::assumed(self.words.count, len, tokens);
        words.fresh = vec![
            Kind {
                len,
                tokens,
                one: 0.0
            };
            BITS as usize + 1
        ];
        Text {
            words,
            stretches: None,
            pairs: self.pairs.clone(),
        }
    }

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
            pairs: Pairs::assumed(grammar),
        }
    }

    /// What `words`, the words of a sample in the order they came, say of a text.
    pub fn measured(
        words: &[&str],
        (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
        joins: Option<&Joins>,
    ) -> Self {
        let merges = derive::Merges::of(grammar, derived);
        // Each pair of neighbours merging asks after, of every different unit: how many,
        // and for each power of two, how many are below it and how many of the rest merge.
        let mut asked = 0.0f64;
        let mut sides = vec![(0.0f64, 0.0f64); 33];
        let mut pair = |left: u32, right: u32, merges: bool| {
            let number = |id: u32| match (id as usize) < grammar.ids {
                true => numbers.of(id) as u64,
                false => u64::MAX,
            };
            let highest = number(left).max(number(right));
            asked += 1.0;
            for (power, (near, apart)) in sides.iter_mut().enumerate() {
                match highest < 1 << power {
                    true => *near += 1.0,
                    false => *apart += merges as u8 as f64,
                }
            }
        };
        let words: Vec<&[u8]> = words.iter().map(|word| word.as_bytes()).collect();
        let stretches: Option<Vec<&[u8]>> = joins.map(|joins| {
            (words.iter())
                .flat_map(|word| joins.stretches(word, grammar.byte_level))
                .collect()
        });
        let mut tokens = |unit: &[u8]| merges.tokens(unit, &mut pair);
        let stretches = stretches.map(|stretches| Units::measured(&stretches, &mut tokens));
        let words = Units::measured(&words, &mut tokens);
        let sides = sides
            .iter()
            .map(|(near, apart)| (near / asked.max(1.0), apart / (asked - near).max(1.0)));
        let pairs = Pairs {
            sides: sides.collect(),
        };
        Text {
            words,
            stretches,
            pairs,
        }
    }
}
