// SPDX-License-Identifier: Apache-2.0
//! What the cost model takes of the text a tokenizer will be given: how long a word is, how
//! many tokens it has, how often it is a word that came before.
//!
//! [`Text::measured`] reads it off a sample of such text, the profile a `tokenizer!` names.
//! [`Text::assumed`] is what is taken when there is none and nothing is known but the
//! grammar: a merge list names first what the text it was learned from had most of, so a
//! token is taken to be as frequent as its merge is early, and a word to be as a token is.
//! The rest is Zipf's law.

use std::cell::{self, OnceCell, RefCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

use crate::grammar::Grammar;
use crate::ir::{Given, Kept, Keys, Sought};
use crate::mix::Turns;
use crate::passes::derive::{self, Derived};
use crate::passes::number::Numbers;
use crate::passes::prove::{Joins, character, wide};

/// The longest and the most tokens a unit is told apart by: all beyond are as one.
const LENS: u32 = 512;
const TOKENS: u32 = 64;
/// The most places, as a power of two, a unit is looked for among.
const BITS: u32 = 24;
/// The part of a sample, as one in so many, that is looked for among what the rest put in
/// those places.
const SETTLED: usize = 4;
/// How many bytes a word is more than that is long, and how many of them a sample has at
/// least that says anything of such.
const LONG: usize = 16;
const FEW: usize = 100;

/// How many bytes of text a tokenizer that has only just started has been given, and from
/// how many places in a sample such a text is taken.
const START: usize = 1 << 18;
const STARTS: usize = 4;
/// The lengths a text's units are parted at for a program to be costed for each part: a
/// part is the units no longer than one of these and longer than the one before it.
const PARTED: [u32; 7] = [4, 8, 16, 32, 64, 128, 256];

/// What is known of the units a block is run on: how many bytes one is, how many tokens it
/// has, how likely it has just the one, how many characters it is, and how many of those
/// are one byte.
#[derive(Clone, Copy)]
pub struct Kind {
    pub len: f64,
    pub tokens: f64,
    pub one: f64,
    pub chars: f64,
    pub plain: f64,
    /// How many of the others are of two bytes, and how many of three.
    pub wide: [f64; 2],
}

/// The units of one number of bytes and one of tokens.
#[derive(Clone, Copy)]
struct Cell {
    /// Which of its text's such this is.
    at: u32,
    /// How many bytes and tokens, and no more than are told apart.
    long: u32,
    many: u32,
    /// How many of all the units these are, and how many bytes and tokens one of them is.
    share: f64,
    len: f64,
    tokens: f64,
    /// How many characters one of them is, and how many of more than one byte.
    chars: f64,
    wide: f64,
    /// How many of two bytes, and of three.
    of: [f64; 2],
    /// Whether none in their first eight bytes is of more than one.
    starts: bool,
}

/// Some of the units of a text: so many of each number of bytes and of tokens.
#[derive(Clone, Default)]
pub struct Part(Vec<Cell>);

impl Part {
    /// How many of all the units of the text these are.
    pub fn share(&self) -> f64 {
        self.0.iter().map(|cell| cell.share).sum()
    }

    pub fn kind(&self) -> Kind {
        let share = self.share();
        if share <= 0.0 {
            return Kind {
                len: 1.0,
                tokens: 1.0,
                one: 1.0,
                chars: 1.0,
                plain: 1.0,
                wide: [0.5; 2],
            };
        }
        let mean = |of: &dyn Fn(&Cell) -> f64| {
            self.0.iter().map(|cell| cell.share * of(cell)).sum::<f64>() / share
        };
        let chars = mean(&|cell| cell.chars).max(1.0);
        Kind {
            len: mean(&|cell| cell.len),
            tokens: mean(&|cell| cell.tokens),
            one: mean(&|cell| (cell.many <= 1) as u8 as f64),
            chars,
            plain: (1.0 - mean(&|cell| cell.wide) / chars).clamp(0.0, 1.0),
            wide: [0, 1].map(|at| match mean(&|cell| cell.wide) {
                wide if wide > 0.0 => mean(&|cell| cell.of[at]) / wide,
                _ => 0.5,
            }),
        }
    }

    fn only(&self, keep: impl Fn(&Cell) -> bool) -> Part {
        Part(self.0.iter().filter(|cell| keep(cell)).copied().collect())
    }

    /// Those of `bytes` bytes or more.
    pub fn longer(&self, bytes: u32) -> Part {
        self.only(|cell| cell.long >= bytes)
    }

    /// Those of fewer than `bytes` bytes.
    pub fn shorter(&self, bytes: u32) -> Part {
        self.only(|cell| cell.long < bytes)
    }

    /// How likely one of them has `bytes` bytes or fewer.
    pub fn within(&self, bytes: u32) -> f64 {
        match self.share() {
            share if share > 0.0 => self.shorter(bytes.saturating_add(1)).share() / share,
            _ => 1.0,
        }
    }

    /// Those of more than one token.
    pub fn several(&self) -> Part {
        self.only(|cell| cell.many > 1)
    }

    /// Those that have a character of more than one byte in their first eight bytes, and how
    /// likely one of them has none.
    pub fn wide(&self) -> Part {
        self.only(|cell| !cell.starts)
    }

    pub fn starts(&self) -> f64 {
        match self.share() {
            share if share > 0.0 => 1.0 - self.wide().share() / share,
            _ => 1.0,
        }
    }

    /// How likely one of them that has `tokens` tokens or more has more.
    pub fn more(&self, tokens: u32) -> f64 {
        let of = |from: u32| self.only(|cell| cell.many >= from).share();
        match of(tokens) {
            share if share > 0.0 => of(tokens + 1) / share,
            _ => 0.0,
        }
    }
}

/// What looking for each unit at the place its bytes say finds, where it is put if it is
/// not there.
struct Looked {
    /// For the units of each number of bytes and of tokens: how many of them are found.
    found: Vec<f64>,
    /// How many of the places a text writes.
    written: f64,
}

/// What a model is run on, one after another: the words of a text, or the stretches of its
/// words.
pub struct Units {
    /// How many a text has.
    pub count: f64,
    all: Part,
    /// A sample's units in the order they came: what the bytes of each mix to, which of
    /// the numbers of bytes and tokens it has, and how many bytes. None where there is no
    /// sample.
    order: Vec<(u64, u32, u32)>,
    /// Where in that order a text starts, of which there was nothing before: none where
    /// the sample is the one text, of a tokenizer that has run a while.
    runs: Vec<usize>,
    /// What was found looking for those of more than so many bytes and of so many tokens
    /// or more among so many places.
    looked: RefCell<HashMap<(u32, u32, u32), Rc<Looked>>>,
}

impl Units {
    /// All of them.
    pub fn all(&self) -> &Part {
        &self.all
    }

    /// All of them, parted by how long they are.
    pub fn parted(&self) -> Vec<Part> {
        let bounds = std::iter::once(0)
            .chain(PARTED)
            .zip(PARTED.into_iter().chain([u32::MAX]));
        bounds
            .map(|(above, up_to)| {
                self.all
                    .only(|cell| cell.long > above && cell.long <= up_to)
            })
            .filter(|part| part.share() > 0.0)
            .collect()
    }

    fn looked(&self, kept: Kept) -> Rc<Looked> {
        let key = (kept.above, kept.bits.min(BITS), kept.least);
        if let Some(looked) = self.looked.borrow().get(&key) {
            return looked.clone();
        }
        let looked = Rc::new(match self.order.is_empty() {
            true => self.assumed_looked(key),
            false => self.measured_looked(key),
        });
        self.looked.borrow_mut().insert(key, looked.clone());
        looked
    }

    /// Each unit of a sample looked for at the place its bytes say, and put there if it is
    /// not. Where the sample is one text, a tokenizer is given more than it has, so what
    /// it finds is counted once the places hold what most of the sample put in them. Where
    /// it is texts that each start with nothing, all of each is counted.
    fn measured_looked(&self, (above, bits, least): (u32, u32, u32)) -> Looked {
        let settled = match self.runs.is_empty() {
            true => self.order.len() - self.order.len().div_ceil(SETTLED),
            false => 0,
        };
        let mut places = vec![0u64; 1 << bits];
        let mut found = vec![0.0f64; self.all.0.len()];
        let mut asked = vec![0.0f64; self.all.0.len()];
        let (mut written, mut run) = (0.0, 0);
        for (at, (hash, cell, long)) in self.order.iter().enumerate() {
            run += self.runs.get(run).is_some_and(|start| *start <= at) as usize;
            if *long <= above || self.all.0[*cell as usize].many < least {
                continue;
            }
            // What a place holds says which text put it there.
            let unit = (*hash >> 8) | ((run as u64) << 56);
            let place = &mut places[(*hash >> (63 - bits) >> 1) as usize];
            written += (*place == 0 || *place >> 56 != run as u64) as u8 as f64;
            if at >= settled {
                asked[*cell as usize] += 1.0;
                found[*cell as usize] += (*place == unit) as u8 as f64;
            }
            *place = unit;
        }
        // A sample that has few of some length and number of tokens says little of how
        // often such a one is found: as often as it was, with one more found and one more
        // not, which is nothing to those the sample has many of.
        for (found, asked) in found.iter_mut().zip(&asked) {
            *found = (*found + 1.0) / (asked + 2.0);
        }
        Looked {
            found,
            written: written / self.runs.len().max(1) as f64,
        }
    }

    /// Where there is no sample: as frequent as Zipf's law has the words of a language.
    fn assumed_looked(&self, (above, bits, least): (u32, u32, u32)) -> Looked {
        // How many different ones there are to meet, the one at place `r` among them met
        // `1 / r` as often as the first.
        let kinds = (1u64 << 22) as f64;
        let harmonic = |n: f64| n.max(1.0).ln() + 0.577;
        let all = harmonic(kinds);
        let looked = (self.all).only(|cell| cell.long > above && cell.many >= least);
        let count = (self.count * looked.share()).max(1.0);
        // Those met at least once: the ones at a place up to `count / all`, and of the rest
        // as many as are met at all.
        let often = (count / all).min(kinds).max(1.0);
        let met = often + (count / all) * (kinds / often).ln().max(0.0);
        let places = (1u64 << bits) as f64;
        let again = harmonic(places.min(kinds)) / all - often.min(places) / count;
        Looked {
            found: vec![again.clamp(0.0, 1.0); self.all.0.len()],
            written: places * (1.0 - (-met / places).exp()),
        }
    }

    /// How likely one of `part` that `kept` has room for is found there.
    pub fn found(&self, part: &Part, kept: Kept) -> f64 {
        let looked = self.looked(kept);
        let (mut all, mut found) = (0.0, 0.0);
        for cell in &part.0 {
            if cell.long > kept.above && cell.long <= kept.bytes && cell.many >= kept.least {
                all += cell.share;
                if cell.many <= kept.tokens {
                    found += cell.share * looked.found[cell.at as usize];
                }
            }
        }
        if all > 0.0 { found / all } else { 0.0 }
    }

    /// Those of `part` that are not found where `kept` keeps them.
    pub fn fresh(&self, part: &Part, kept: Kept) -> Part {
        self.sorted(part, kept).1
    }

    /// Those of `part` that are found where `kept` keeps them, and those that are not.
    pub fn sorted(&self, part: &Part, kept: Kept) -> (Part, Part) {
        let looked = self.looked(kept);
        let found = |cell: &Cell| {
            let kept = cell.long > kept.above
                && cell.long <= kept.bytes
                && (kept.least..=kept.tokens).contains(&cell.many);
            if kept {
                looked.found[cell.at as usize]
            } else {
                0.0
            }
        };
        let of = |odds: &dyn Fn(f64) -> f64| {
            let cells = part.0.iter().map(|cell| Cell {
                share: cell.share * odds(found(cell)),
                ..*cell
            });
            Part(cells.filter(|cell| cell.share > 0.0).collect())
        };
        (of(&|found| found), of(&|found| 1.0 - found))
    }

    /// How many of its places a text writes where `kept` keeps units.
    pub fn written(&self, kept: Kept) -> f64 {
        self.looked(kept).written
    }

    fn of(count: f64, cells: Vec<Cell>, order: Vec<(u64, u32, u32)>, runs: Vec<usize>) -> Self {
        Units {
            count,
            all: Part(cells),
            order,
            runs,
            looked: RefCell::new(HashMap::new()),
        }
    }

    /// `count` units of `len` bytes and `tokens` tokens each.
    fn alike(count: f64, len: f64, tokens: f64) -> Self {
        let cell = Cell {
            at: 0,
            long: (len as u32).min(LENS),
            many: (tokens as u32).min(TOKENS),
            share: 1.0,
            len,
            tokens,
            chars: len,
            wide: 0.0,
            of: [0.0; 2],
            starts: true,
        };
        Units::of(count, vec![cell], Vec::new(), Vec::new())
    }

    /// `count` units of `len` bytes and `tokens` tokens on average, of which nothing else
    /// is known: as many of each length as fall off evenly.
    fn assumed(count: f64, len: f64, tokens: f64) -> Self {
        // How many are `at`, and what those are on average: all beyond `last` are as it.
        let share = |mean: f64, at: u32, last: u32| {
            let below = |bound: f64| 1.0 - (-bound / mean.max(0.01)).exp();
            match at {
                at if at == last => (1.0 - below(at as f64 - 1.0), at as f64 - 1.0 + mean),
                at => (below(at as f64) - below(at as f64 - 1.0), at as f64),
            }
        };
        let mut cells = Vec::new();
        for long in 1..=LENS {
            for many in 1..=TOKENS {
                let ((of_len, len), (of_tokens, tokens)) =
                    (share(len, long, LENS), share(tokens, many, TOKENS));
                if of_len * of_tokens > 1e-9 {
                    cells.push(Cell {
                        at: cells.len() as u32,
                        long,
                        many,
                        share: of_len * of_tokens,
                        len,
                        tokens,
                        chars: len,
                        wide: 0.0,
                        of: [0.0; 2],
                        starts: true,
                    });
                }
            }
        }
        let all: f64 = cells.iter().map(|cell| cell.share).sum();
        for cell in &mut cells {
            cell.share /= all;
        }
        Units::of(count, cells, Vec::new(), Vec::new())
    }

    /// The units of a sample, each with how many tokens it has: one text, or as many as
    /// `runs` says where each starts.
    fn measured<'s>(
        units: &[&'s [u8]],
        runs: Vec<usize>,
        tokens: &mut dyn FnMut(&'s [u8]) -> usize,
    ) -> Self {
        let count = units.len().max(1) as f64;
        let mut counted: HashMap<&[u8], (usize, u64)> = HashMap::new();
        let mut cells: Vec<Cell> = Vec::new();
        let mut places: HashMap<(u32, u32, bool), u32> = HashMap::new();
        let mut order = Vec::with_capacity(units.len());
        for unit in units {
            let (many, hash) = *counted.entry(unit).or_insert_with(|| {
                let hash = unit.iter().fold(0x9E37_79B9_7F4A_7C15u64, |hash, byte| {
                    (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01B3)
                });
                (tokens(unit), hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
            });
            let starts = unit[..unit.len().min(8)].is_ascii();
            let key = (
                (unit.len() as u32).min(LENS),
                (many as u32).min(TOKENS),
                starts,
            );
            let at = *places.entry(key).or_insert_with(|| {
                cells.push(Cell {
                    at: cells.len() as u32,
                    long: key.0,
                    many: key.1,
                    share: 0.0,
                    len: 0.0,
                    tokens: 0.0,
                    chars: 0.0,
                    wide: 0.0,
                    of: [0.0; 2],
                    starts,
                });
                cells.len() as u32 - 1
            });
            let cell = &mut cells[at as usize];
            cell.share += 1.0;
            cell.len += unit.len() as f64;
            cell.tokens += many as f64;
            // A character is as many bytes as are not one that goes on with it.
            let leads = unit.iter().filter(|byte| !(0x80..0xC0).contains(*byte));
            cell.chars += leads.clone().count() as f64;
            cell.wide += leads.clone().filter(|byte| **byte >= 0x80).count() as f64;
            cell.of[0] += leads.clone().filter(|byte| **byte >> 5 == 6).count() as f64;
            cell.of[1] += leads.filter(|byte| **byte >> 4 == 14).count() as f64;
            order.push((hash, at, key.0));
        }
        for cell in &mut cells {
            cell.len /= cell.share;
            cell.tokens /= cell.share;
            cell.chars /= cell.share;
            cell.wide /= cell.share;
            cell.of = cell.of.map(|of| of / cell.share);
            cell.share /= count;
        }
        Units::of(count / runs.len().max(1) as f64, cells, order, runs)
    }
}

/// How often a read of a table is of what was read before, of the reads a text makes in
/// the order it makes them: for each power of two, how many of them are of what was read
/// within so many reads before.
#[derive(Clone)]
pub struct Reuse {
    again: Vec<f64>,
}

impl Reuse {
    /// How many of the reads are of what was read within `reads` reads before.
    pub fn again(&self, reads: f64) -> f64 {
        if reads < 1.0 {
            return self.again[0] * reads.max(0.0);
        }
        let (at, last) = (reads.log2(), self.again.len() - 1);
        let (low, high) = ((at as usize).min(last), (at as usize + 1).min(last));
        self.again[low] + (self.again[high] - self.again[low]) * at.fract()
    }

    /// How many different things `reads` reads in a row are of: the first, and each after
    /// it that is not of what was read within as many reads as came before it.
    pub fn window(&self, reads: f64) -> f64 {
        let mut different = reads.min(1.0);
        for power in 1..self.again.len() {
            let (from, to) = ((1u64 << (power - 1)) as f64, (1u64 << power) as f64);
            let within = reads.min(to) - from;
            if within <= 0.0 {
                break;
            }
            different += within * (1.0 - (self.again[power - 1] + self.again[power]) / 2.0);
        }
        different
    }
}

/// A hash of one number, for a table of numbers that are well mixed already or are few.
#[derive(Default)]
struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(self.0 ^ *byte as u64);
        }
    }

    fn write_u64(&mut self, value: u64) {
        let mixed = value.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 29);
    }
}

/// The reads of a table as they come: what each is of.
#[derive(Default)]
struct Stream {
    /// The last read of each thing: how many reads there were before it.
    last: HashMap<u64, u32, BuildHasherDefault<Mixed>>,
    /// How many reads there have been of anything, and how many are counted here.
    clock: u32,
    reads: u32,
    /// For each power of two: the reads of what was read within so many reads before,
    /// and not within half as many.
    within: Vec<f64>,
}

impl Stream {
    /// Reads `key`: within which power of two of reads it was read before, if it was.
    fn ago(&mut self, key: u64) -> Option<usize> {
        let before = self.last.insert(key, self.clock);
        self.clock += 1;
        before.map(|before| (32 - (self.clock - before - 2).leading_zeros()) as usize)
    }

    /// Counts a read of what was read so long `ago`.
    fn count(&mut self, ago: Option<usize>) {
        if let Some(power) = ago {
            self.within.resize(self.within.len().max(power + 1), 0.0);
            self.within[power] += 1.0;
        }
        self.reads += 1;
    }

    fn read(&mut self, key: u64) {
        let ago = self.ago(key);
        self.count(ago);
    }

    fn reuse(&self) -> Reuse {
        let mut sum = 0.0;
        let again = (0..33).map(|power| {
            sum += self.within.get(power).copied().unwrap_or(0.0);
            sum / (self.reads as f64).max(1.0)
        });
        Reuse {
            again: again.collect(),
        }
    }
}

/// How likely two neighbours are a merge's, where nothing is known but the grammar.
const MAKES: f64 = 0.3;

/// What is known of two symbols of a word that are neighbours while it merges.
#[derive(Clone)]
pub struct Pairs {
    /// For each power of two: how likely both have a number below it.
    sides: Vec<f64>,
    /// And how likely two that do not are a merge's.
    makes: Vec<f64>,
}

impl Pairs {
    /// How likely two both have a number below `side`.
    pub fn near(&self, side: u32) -> f64 {
        self.sides[(side.max(1).ilog2() as usize).min(self.sides.len() - 1)]
    }

    /// How likely two that do not both have a number below `side` are a merge's.
    pub fn makes(&self, side: u32) -> f64 {
        self.makes[(side.max(1).ilog2() as usize).min(self.makes.len() - 1)]
    }

    /// Where nothing is known but the grammar: a token is taken to be as frequent as its
    /// number is low, and two neighbours to be what each is on its own.
    fn assumed(grammar: &Grammar) -> Self {
        let all = (grammar.ids.max(2) as f64).log2();
        let sides = (0..=32).map(|power| {
            let one = (power as f64 / all).min(1.0);
            one * one
        });
        Pairs {
            sides: sides.collect(),
            makes: vec![MAKES; 33],
        }
    }
}

/// Of the words of a sample that reach a block: how many they are, how many characters and
/// how many stretches they have between them, and how many of them are one stretch.
#[derive(Clone, Copy, Default)]
pub struct Cuts {
    pub words: f64,
    pub chars: f64,
    pub stretches: f64,
    pub whole: f64,
}

/// The words of a sample that reach a block: their stretches, in the order they came, and
/// how those of each length [`PARTED`] tells apart are cut.
struct Reached {
    units: Rc<Units>,
    cuts: Vec<Cuts>,
}

#[derive(Clone)]
pub struct Text {
    /// What the model is handed as words: the text itself, where nothing splits it.
    pub words: Rc<Units>,
    /// The stretches of those words between the places no merge reaches across, where
    /// that is known.
    pub stretches: Option<Rc<Units>>,
    /// Where among a sample's stretches those of each of its words start, and after them
    /// where the last one's end.
    spans: Vec<u32>,
    /// The words that reach a block, for each such block there was.
    reached: RefCell<HashMap<Vec<Given>, Rc<Reached>>>,
    pub pairs: Pairs,
    /// The same of a tokenizer that has only just started, where a sample says.
    pub start: Option<Box<Text>>,
    /// The long words of a sample alone, in the order they came.
    pub long: Option<Box<Text>>,
    /// How often a read comes again, of the reads the new words of a sample make of what
    /// is read at each kind of thing: a word that came before is not worked out again.
    /// Of what is read at a word, of the reads every word of the sample makes.
    reuses: Vec<(Keys, Reuse)>,
    /// The same of what is read at a word, of the words of each length [`PARTED`] tells
    /// apart: none where the sample has no word that long.
    met: Vec<Option<Reuse>>,
    steps: OnceCell<Reuse>,
    /// The same of the steps a search takes, of the words of each such length.
    stepped: OnceCell<Vec<Option<Reuse>>>,
    /// How often a search of the new words of a sample decided each thing it decides, and
    /// how often it had it to decide: for the words of each length [`PARTED`] tells apart,
    /// and last for them all.
    sought: OnceCell<Vec<[(f64, f64); Sought::COUNT]>>,
    /// The words of a sample that are new, each as it first came.
    fresh: Vec<Box<[u8]>>,
    /// What mixes fewest of those alike.
    pub turns: Turns,
    /// The pairs of neighbouring characters, not both of one byte, that no merge joins, and
    /// how often each comes: of a sample, or of what the grammar joins others of.
    pub parted: Vec<((u32, u32), f64)>,
}

impl Text {
    /// A text of which every word is `len` bytes and `tokens` tokens, and is else as this
    /// one: what a program costs for such a word is what it costs for that text.
    pub fn of_words(&self, len: f64, tokens: f64) -> Self {
        Text {
            words: Rc::new(Units::alike(self.words.count, len, tokens)),
            stretches: None,
            spans: Vec::new(),
            reached: RefCell::new(HashMap::new()),
            pairs: self.pairs.clone(),
            start: None,
            long: None,
            reuses: Vec::new(),
            met: Vec::new(),
            steps: OnceCell::new(),
            stepped: OnceCell::new(),
            sought: OnceCell::new(),
            fresh: Vec::new(),
            turns: self.turns,
            parted: Vec::new(),
        }
    }

    /// This text, of which `words` are the words, where every pair of `missed` is taken to
    /// be joined as well: with longer stretches.
    pub fn missing(
        &self,
        words: &[&str],
        (grammar, derived): (&Grammar, &Derived),
        joins: &Joins,
        missed: &[(u32, u32)],
    ) -> Self {
        let mut joins = joins.clone();
        joins.pairs.extend(missed);
        let merges = derive::Merges::of(grammar, derived);
        let (mut spans, mut stretches) = (Vec::new(), Vec::new());
        for word in words {
            spans.push(stretches.len() as u32);
            stretches.extend(joins.stretches(word.as_bytes()));
        }
        spans.push(stretches.len() as u32);
        let mut tokens = |unit: &[u8]| merges.merged(unit, &mut |_, _, _| ()).0;
        Text {
            stretches: Some(Rc::new(Units::measured(
                &stretches,
                Vec::new(),
                &mut tokens,
            ))),
            spans,
            reached: RefCell::new(HashMap::new()),
            ..self.clone()
        }
    }

    /// How often a read of what is read at `keys` comes again, of the reads made for the
    /// words of `len` bytes, where that is known apart from the reads made for every
    /// word: of what is read at a word, and of the steps a search takes.
    pub fn met(&self, keys: Keys, len: f64) -> Option<&Reuse> {
        let class = PARTED.iter().filter(|bound| len > **bound as f64).count();
        match keys {
            Keys::Units => self.met.get(class)?.as_ref(),
            Keys::Steps => self.stepped.get()?.get(class)?.as_ref(),
            _ => None,
        }
    }

    /// How often a read comes again of what is read at `keys`, where a sample says.
    pub fn reuse(&self, keys: Keys) -> Option<&Reuse> {
        match keys {
            Keys::Steps => self.steps.get(),
            keys => (self.reuses.iter())
                .find(|(of, _)| *of == keys)
                .map(|(_, reuse)| reuse),
        }
    }

    /// The words of a sample that are new where they come, each once.
    pub fn fresh(&self) -> impl Iterator<Item = &[u8]> {
        self.fresh.iter().map(|word| &word[..])
    }

    /// Takes what a search does from `search`, which is given each new word of the sample,
    /// and says each step it takes for it and each thing it decides.
    pub fn searched(
        &self,
        search: impl Fn(&[u8], &mut dyn FnMut(u64), &mut dyn FnMut(Sought, bool)),
    ) {
        if self.fresh.is_empty() {
            return;
        }
        let mut stream = Stream::default();
        let mut classes: Vec<Stream> = (0..=PARTED.len()).map(|_| Stream::default()).collect();
        let mut sought = vec![[(0.0, 0.0); Sought::COUNT]; PARTED.len() + 2];
        let all = sought.len() - 1;
        for word in &self.fresh {
            let class = PARTED
                .iter()
                .filter(|bound| word.len() > **bound as usize)
                .count();
            let mut step = |step: u64| {
                let ago = stream.ago(step);
                stream.count(ago);
                classes[class].count(ago);
            };
            search(word, &mut step, &mut |which, so| {
                for row in [class, all] {
                    let (times, of) = &mut sought[row][which as usize];
                    *times += so as u8 as f64;
                    *of += 1.0;
                }
            });
        }
        let classes = (classes.iter())
            .map(|class| (class.reads > 0).then(|| class.reuse()))
            .collect();
        let _ = self.stepped.set(classes);
        let _ = self.steps.set(stream.reuse());
        let _ = self.sought.set(sought);
    }

    /// How often a search of a word of `len` bytes decides `which`, where a sample says:
    /// of its words that long, or of all of them where it has none that long that had it
    /// to decide.
    pub fn sought(&self, len: f64, which: Sought) -> Option<f64> {
        let sought = self.sought.get()?;
        let class = PARTED.iter().filter(|bound| len > **bound as f64).count();
        [class, sought.len() - 1].into_iter().find_map(|row| {
            let (times, of) = sought[row][which as usize];
            (of > 0.0).then(|| times / of)
        })
    }

    /// What a block is run on that is run on each stretch of a word, where it is reached
    /// for the words `given` says, each in turn of those the one before it leaves: the
    /// stretches of the words of a sample that reach it, in the order they came. Where
    /// there is no sample, or nothing is known of where a word is cut, the stretches of
    /// every word, or the words.
    pub fn reaching(&self, given: &[Given]) -> Rc<Units> {
        match (self.reached(given), &self.stretches) {
            (Some(reached), _) => reached.units.clone(),
            (None, Some(stretches)) => stretches.clone(),
            (None, None) => self.words.clone(),
        }
    }

    /// How the words of `len` bytes that reach a block for the words `given` says are
    /// cut, where a sample has such words.
    pub fn cuts(&self, given: &[Given], len: f64) -> Option<Cuts> {
        let class = PARTED.iter().filter(|bound| len > **bound as f64).count();
        let cuts = *self.reached(given)?.cuts.get(class)?;
        (cuts.words > 0.0).then_some(cuts)
    }

    fn reached(&self, given: &[Given]) -> Option<Rc<Reached>> {
        let stretches = self.stretches.as_ref().filter(|_| !self.spans.is_empty())?;
        if let Some(reached) = self.reached.borrow().get(given) {
            return Some(reached.clone());
        }
        let reached = Rc::new(self.reach(stretches, given));
        (self.reached.borrow_mut()).insert(given.to_vec(), reached.clone());
        Some(reached)
    }

    /// Each word of the sample taken through `given`: a word that is found where words
    /// are kept goes no further, and one that is not is put there.
    fn reach(&self, stretches: &Units, given: &[Given]) -> Reached {
        let words = &self.words;
        let mut places: Vec<Vec<u64>> = (given.iter())
            .map(|given| match given {
                Given::Fresh(kept) | Given::Found(kept) => vec![0; 1 << kept.bits.min(BITS)],
                _ => Vec::new(),
            })
            .collect();
        let mut counts = vec![0.0f64; stretches.all.0.len()];
        let mut cuts = vec![Cuts::default(); PARTED.len() + 1];
        let (mut order, mut runs, mut run) = (Vec::new(), Vec::new(), 0u64);
        for (at, (hash, cell, long)) in words.order.iter().enumerate() {
            if words
                .runs
                .get(run as usize)
                .is_some_and(|start| *start <= at)
            {
                run += 1;
                runs.push(order.len());
            }
            let cell = &words.all.0[*cell as usize];
            let many = cell.many;
            let (from, to) = (self.spans[at] as usize, self.spans[at + 1] as usize);
            let reaches = given.iter().zip(&mut places).all(|(given, places)| {
                let (kept, fresh) = match *given {
                    Given::Longer(bytes) => return *long >= bytes,
                    Given::Shorter(bytes) => return *long < bytes,
                    Given::Several => return many > 1,
                    Given::Parts => return to - from > 1,
                    Given::Wide => return !cell.starts,
                    Given::Fresh(kept) => (kept, true),
                    Given::Found(kept) => (kept, false),
                };
                if *long <= kept.above || *long > kept.bytes || many < kept.least {
                    return fresh;
                }
                // What a place holds says which text put it there.
                let unit = (*hash >> 8) | (run << 56);
                let place = &mut places[(*hash >> (63 - kept.bits.min(BITS)) >> 1) as usize];
                let found = *place == unit && many <= kept.tokens;
                *place = if many <= kept.tokens { unit } else { 0 };
                found != fresh
            });
            if reaches {
                let class = PARTED.iter().filter(|bound| *long > **bound).count();
                let cuts = &mut cuts[class];
                cuts.words += 1.0;
                cuts.chars += cell.chars;
                cuts.stretches += (to - from) as f64;
                cuts.whole += (to - from <= 1) as u8 as f64;
                for stretch in &stretches.order[from..to] {
                    counts[stretch.1 as usize] += 1.0;
                    order.push(*stretch);
                }
            }
        }
        let all = order.len().max(1) as f64;
        let cells = (stretches.all.0.iter().zip(&counts))
            .map(|(cell, count)| Cell {
                share: count / all,
                ..*cell
            })
            .collect();
        Reached {
            units: Rc::new(Units::of(
                all / runs.len().max(1) as f64,
                cells,
                order,
                runs,
            )),
            cuts,
        }
    }

    pub fn assumed(grammar: &Grammar, derived: &Derived, joins: Option<&Joins>) -> Self {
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
            words: Rc::new(words),
            stretches: (!grammar.splits).then(|| Rc::new(Units::assumed(count, len, 1.5))),
            spans: Vec::new(),
            reached: RefCell::new(HashMap::new()),
            pairs: Pairs::assumed(grammar),
            start: None,
            long: None,
            reuses: Vec::new(),
            met: Vec::new(),
            steps: OnceCell::new(),
            stepped: OnceCell::new(),
            sought: OnceCell::new(),
            fresh: Vec::new(),
            turns: Turns::of(grammar.pieces.iter().map(|piece| &piece[..])),
            parted: joins.map_or(Vec::new(), others),
        }
    }

    /// What `words`, the words of a sample in the order they came, say of a text.
    pub fn measured(
        words: &[&str],
        grammar: (&Grammar, &Derived, &Numbers),
        joins: Option<&Joins>,
    ) -> Self {
        let mut text = Self::run(words, &[], grammar, joins);
        if let Some((words, runs)) = starts(words) {
            text.start = Some(Box::new(Self::run(&words, &runs, grammar, joins)));
        }
        let long = words.iter().filter(|word| word.len() > LONG);
        let long: Vec<&str> = long.copied().collect();
        if long.len() >= FEW {
            text.long = Some(Box::new(Self::run(&long, &[], grammar, joins)));
        }
        text
    }

    /// What `words` say of a text: one text, or as many as `runs` says where each starts.
    fn run(
        words: &[&str],
        runs: &[usize],
        (grammar, derived, numbers): (&Grammar, &Derived, &Numbers),
        joins: Option<&Joins>,
    ) -> Self {
        let merges = derive::Merges::of(grammar, derived);
        // Each pair of neighbours merging asks after, of every different unit: how many,
        // and for each power of two, how many are below it.
        let mut asked = 0.0f64;
        let mut sides = vec![0.0f64; 33];
        // And of those that are not, how many are a merge's.
        let mut makes = vec![0.0f64; 33];
        // Whether the units being read are those a word that is new is worked out as.
        let counted = cell::Cell::new(false);
        let (mut paired, mut tokened) = (Stream::default(), Stream::default());
        let mut fresh: Vec<Box<[u8]>> = Vec::new();
        let mut pair = |left: u32, right: u32, made: bool| {
            if counted.get() {
                paired.read((left as u64) << 32 | right as u64);
            }
            let number = |id: u32| match (id as usize) < grammar.ids {
                true => numbers.of(id) as u64,
                false => u64::MAX,
            };
            let highest = number(left).max(number(right));
            asked += 1.0;
            for (power, (near, makes)) in sides.iter_mut().zip(&mut makes).enumerate() {
                let both = highest < 1 << power;
                *near += both as u8 as f64;
                *makes += (made && !both) as u8 as f64;
            }
        };
        let words: Vec<&[u8]> = words.iter().map(|word| word.as_bytes()).collect();
        let parted = joins.map_or(Vec::new(), |joins| parted(&words, joins));
        // A text that starts with nothing has read nothing yet.
        let mut met = Stream::default();
        let mut classes: Vec<Stream> = (0..=PARTED.len()).map(|_| Stream::default()).collect();
        for (at, word) in words.iter().enumerate() {
            if runs.contains(&at) {
                met.last.clear();
            }
            let mut mixed = Mixed::default();
            mixed.write(word);
            let ago = met.ago(mixed.finish() ^ word.len() as u64);
            met.count(ago);
            let class = PARTED
                .iter()
                .filter(|bound| word.len() > **bound as usize)
                .count();
            classes[class].count(ago);
        }
        let classes = (classes.iter())
            .map(|class| (class.reads > 0).then(|| class.reuse()))
            .collect();
        let (mut starts, mut spans) = (Vec::new(), Vec::new());
        let stretches: Option<Vec<&[u8]>> = joins.map(|joins| {
            let mut stretches = Vec::new();
            for (at, word) in words.iter().enumerate() {
                if runs.contains(&at) {
                    starts.push(stretches.len());
                }
                spans.push(stretches.len() as u32);
                stretches.extend(joins.stretches(word));
            }
            spans.push(stretches.len() as u32);
            stretches
        });
        let mut tokens = |unit: &[u8]| {
            let (count, tokens) = merges.merged(unit, &mut pair);
            if counted.get() && !tokens.is_empty() {
                for (token, _) in &tokens {
                    tokened.read(*token as u64);
                }
                fresh.push(unit.into());
            }
            count
        };
        // What is worked out is a stretch where the text is not split into words, and a
        // word where it is.
        let cut = stretches.is_some() && !grammar.splits;
        counted.set(cut);
        let stretches = stretches.map(|stretches| Units::measured(&stretches, starts, &mut tokens));
        counted.set(!cut);
        let words = Units::measured(&words, runs.to_vec(), &mut tokens);
        let makes = (makes.iter().zip(&sides)).map(|(makes, near)| match asked - near {
            others if others > 0.0 => makes / others,
            _ => MAKES,
        });
        let pairs = Pairs {
            makes: makes.collect(),
            sides: sides.iter().map(|near| near / asked.max(1.0)).collect(),
        };
        let reuses = vec![
            (Keys::Pairs, paired.reuse()),
            (Keys::Tokens, tokened.reuse()),
            (Keys::Units, met.reuse()),
        ];
        Text {
            words: Rc::new(words),
            stretches: stretches.map(Rc::new),
            spans,
            reached: RefCell::new(HashMap::new()),
            pairs,
            start: None,
            long: None,
            reuses,
            met: classes,
            steps: OnceCell::new(),
            stepped: OnceCell::new(),
            sought: OnceCell::new(),
            turns: Turns::of(fresh.iter().map(|word| &word[..])),
            fresh,
            parted,
        }
    }
}

/// The pairs of neighbouring characters in `words`, not both of one byte, that no merge
/// joins, and how often each comes.
fn parted(words: &[&[u8]], joins: &Joins) -> Vec<((u32, u32), f64)> {
    let mut counted: HashMap<(u32, u32), f64> = HashMap::new();
    for word in words.iter().filter(|word| !word.is_ascii()) {
        let mut at = wide(word[0]).min(word.len());
        let mut before = &word[..at];
        while at < word.len() {
            let next = (at + wide(word[at])).min(word.len());
            let after = &word[at..next];
            if before.len().max(after.len()) > 1 {
                *counted
                    .entry((character(before), character(after)))
                    .or_default() += 1.0;
            }
            (before, at) = (after, next);
        }
    }
    let bytes = |character: u32| character.to_le_bytes();
    let mut parted: Vec<_> = (counted.into_iter())
        .filter(|((before, after), _)| {
            let (before, after) = (bytes(*before), bytes(*after));
            let of = |four: &[u8; 4]| wide(four[0]);
            !joins.joined(&before[..of(&before)], &after[..of(&after)])
        })
        .collect();
    parted.sort_unstable_by_key(|(pair, _)| *pair);
    parted
}

/// Where there is no sample: a character some merge joins to another, beside one that some
/// other merge does, as often as each other.
fn others(joins: &Joins) -> Vec<((u32, u32), f64)> {
    const MANY: usize = 1 << 14;
    let mut pairs: Vec<(u32, u32)> = joins.pairs.iter().copied().collect();
    pairs.sort_unstable();
    let (count, step) = (pairs.len(), pairs.len().div_ceil(MANY).max(1));
    (0..count)
        .step_by(step)
        .map(|at| (pairs[at].0, pairs[(at + count / 2) % count].1))
        .filter(|pair| (pair.0 | pair.1) >= 0x80 && !joins.pairs.contains(pair))
        .map(|pair| (pair, 1.0))
        .collect()
}

/// The texts a tokenizer that has only just started is given, taken from `words`: their
/// words, and where each starts among them. None where the sample is too short to tell
/// such a text from itself.
fn starts<'w>(words: &[&'w str]) -> Option<(Vec<&'w str>, Vec<usize>)> {
    let all: usize = words.iter().map(|word| word.len()).sum();
    let many = (all / START).min(STARTS);
    if many < 2 {
        return None;
    }
    let (mut picked, mut runs) = (Vec::new(), Vec::new());
    // The word the next text starts in, and how many bytes come before it.
    let (mut word, mut before) = (0, 0);
    for start in 0..many {
        let from = start * (all / many);
        while word < words.len() && before + words[word].len() <= from {
            before += words[word].len();
            word += 1;
        }
        runs.push(picked.len());
        // A word that is longer than such a text is cut to be one.
        let boundary = |word: &str, mut at: usize| {
            while !word.is_char_boundary(at) {
                at += 1;
            }
            at
        };
        let (mut left, mut next) = (START, word);
        while left > 0 && next < words.len() {
            let whole = words[next];
            let skip = if next == word && whole.len() > START {
                from - before
            } else {
                0
            };
            let begin = boundary(whole, skip.min(whole.len()));
            let end = boundary(whole, (begin + left).min(whole.len()));
            if end > begin {
                picked.push(&whole[begin..end]);
            }
            left = left.saturating_sub((end - begin).max(1));
            next += 1;
        }
    }
    Some((picked, runs))
}
