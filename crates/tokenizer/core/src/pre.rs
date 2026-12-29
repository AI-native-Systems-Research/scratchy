// SPDX-License-Identifier: Apache-2.0
//! How text is split into the words a model merges: a `tokenizer.json`'s `pre_tokenizer`.

use std::marker::PhantomData;

use bitcannon::Span;

use crate::data::{self, U32s};
use crate::units::{At, Marked};

/// The alphabet of a model whose tokens are text.
pub struct Text;
/// The alphabet of a byte-level model, whose tokens are bytes.
pub struct Bytes;

/// What is known of a word by where in the code it was found. What takes words is compiled
/// for each, so nothing is asked of a word to know it.
pub trait Known {
    /// It is ASCII.
    const ASCII: bool;
}

/// A word found where the text is ASCII.
pub struct Ascii;

impl Known for Ascii {
    const ASCII: bool = true;
}

/// A word of any text.
pub struct Any;

impl Known for Any {
    const ASCII: bool = false;
}

/// What takes the words of a text, one after another. A closure does; what is called for
/// every word of a long text is better a type of its own, whose `word` can be marked to be
/// compiled into the walk that finds the words.
pub trait Words<'a> {
    fn word(&mut self, word: &'a str);

    /// The word that is `text[from..to]`, for what would rather know where in the text a word
    /// lies than be handed it cut out.
    #[inline(always)]
    fn part(&mut self, text: &'a str, from: At, to: At) {
        self.word(&text[from.into()..to.into()])
    }

    /// The words of `text`, of which `K` is known, that end at each of the bytes from `base` on
    /// that `starts` marks, the first of them starting at `from`.
    #[inline(always)]
    fn between<K: Known>(&mut self, text: &'a str, from: At, base: At, starts: Marked) {
        let mut word = from;
        for start in starts {
            let end = At::from(usize::from(base) + start);
            self.part(text, word, end);
            word = end;
        }
    }

    /// The words of `text` that start at `from` and end, one after another, `from` and each
    /// of `ends`.
    #[inline(always)]
    fn parts(&mut self, text: &'a str, from: At, ends: &[Span]) {
        let mut word = from;
        for span in ends {
            let end = At::from(usize::from(from) + span.end as usize);
            self.part(text, word, end);
            word = end;
        }
    }
}

impl<'a, F: FnMut(&'a str)> Words<'a> for F {
    #[inline]
    fn word(&mut self, word: &'a str) {
        self(word)
    }
}

/// A pre-tokenizer: `each` is handed the words of `text`, in order.
pub trait PreTokenize {
    /// What the words are made of, which the model and the decoder have to agree on.
    type Alphabet;
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F);

    /// [`Self::split`] the part of a text that is `text[from..to]`.
    #[inline(always)]
    fn split_part<'a, F: Words<'a>>(&self, text: &'a str, from: At, to: At, each: &mut F) {
        self.split(&text[from.into()..to.into()], each)
    }

    /// [`Self::split`] the parts of a text that end at each of the bytes from `base` on that
    /// `starts` marks, the first of them starting at `from`.
    #[inline(always)]
    fn split_between<'a, K: Known, F: Words<'a>>(
        &self,
        text: &'a str,
        from: At,
        base: At,
        starts: Marked,
        each: &mut F,
    ) {
        let mut part = from;
        for start in starts {
            let end = At::from(usize::from(base) + start);
            self.split_part(text, part, end, each);
            part = end;
        }
    }

    /// [`Self::split`] the parts of a text that start at `from` and end, one after another,
    /// `from` and each of `ends`.
    #[inline(always)]
    fn split_parts<'a, F: Words<'a>>(&self, text: &'a str, from: At, ends: &[Span], each: &mut F) {
        let mut part = from;
        for span in ends {
            let end = At::from(usize::from(from) + span.end as usize);
            self.split_part(text, part, end, each);
            part = end;
        }
    }
}

/// No pre-tokenizer: `"pre_tokenizer": null`. The text is one word.
pub struct Whole;

impl PreTokenize for Whole {
    type Alphabet = Text;
    #[inline(always)]
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        each.word(text)
    }
}

/// `"behavior": "Isolated"`: a match is a word, and so is what lies between two.
pub struct Isolated;
/// `"behavior": "MergedWithPrevious"`: a match ends the word before it.
pub struct MergedWithPrevious;

/// `{"type": "Split", "pattern": {"String": on}}`.
pub struct SplitLiteral<L, B>(PhantomData<fn() -> (L, B)>);

impl<L, B> SplitLiteral<L, B> {
    pub const NEW: Self = Self(PhantomData);
}

/// What one [`SplitLiteral`] splits on, as the macro writes it out.
pub trait Literal {
    const ON: &'static str;
}

impl<L: Literal> PreTokenize for SplitLiteral<L, MergedWithPrevious> {
    type Alphabet = Text;
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        // A match joins the word before it, unless that word is itself a match: of two matches
        // in a row, the second is a word of its own.
        let mut word: Option<(usize, usize)> = None;
        let mut after_match = false;
        let mut at = 0;
        let mut close = |word: &mut Option<(usize, usize)>| {
            if let Some((start, end)) = word.take() {
                each.word(&text[start..end]);
            }
        };
        for (start, found) in text.match_indices(L::ON) {
            if start > at {
                close(&mut word);
                word = Some((at, start));
                after_match = false;
            }
            let end = start + found.len();
            match &mut word {
                Some(open) if !after_match => open.1 = end,
                _ => {
                    close(&mut word);
                    word = Some((start, end));
                }
            }
            after_match = true;
            at = end;
        }
        if at < text.len() {
            close(&mut word);
            word = Some((at, text.len()));
        }
        close(&mut word);
    }
}

/// One split pattern, as the macro writes it out for the tokenizer that names it: what the
/// pattern is, in constants, and as code where it can be. [`SplitRegex`] is written once, over
/// any pattern, and compiled once for each.
pub trait Pattern {
    /// How the pattern's matches are found in a long text.
    type Program: Program;
    /// The pattern is written out as code that finds every start in a block at once, and
    /// [`Self::stream`] is that code.
    const STARTS: bool;
    /// The matches from `from` of `text`, where one starts, for as long as the text is ASCII,
    /// and the start of the last one found, whose end is not: `from` if none is.
    /// They are handed to `each` a block at a time ([`Words::between`]), as the kind of word
    /// that block has.
    fn stream<'a, F: Words<'a>>(text: &'a str, from: At, each: &mut F) -> At;
    /// The pattern is written out as code, and [`Self::scan`] is that code.
    const SCANS: bool;
    /// Where the match that starts at `at` of `text` ends, if one does.
    fn scan(text: &[u8], at: At) -> Option<At>;
    /// The pattern's automaton, as the table a text is walked by match after match without stopping: the walk never ends.
    /// Where a match ends or the automaton dies, the next state is a copy of the one the start goes
    /// to on the byte read, and which copy says what happened. The last column is what the end of the text leads to: a match
    /// state, if a match ends there.
    const ROWS: U32s;
    /// How many columns a row has.
    const STRIDE: u32;
    /// Which column of a row each byte reads.
    const CLASSES: &'static [u8; 256];
    /// The state the start is, and the last match state.
    const START: u32;
    const LAST_MATCH: u32;
    /// By the row of a match state: its match gives back its last character. This is how
    /// `\s+(?!\S)` is matched without a look-ahead: as `\s+\s`, less the character that looked.
    const GIVES_BACK: data::Bits;
    /// The rows from this offset on: a match ended before the byte read.
    const STARTS_FROM: u32;
    /// From this one on: a match ended one byte before the byte read: it gave back its last
    /// character, which is that byte, and the row is the one the next match is in after both.
    const ONE_BACK_FROM: u32;
    /// From this one on: a match ended before the byte read, and gives back its last character.
    const BACK_FROM: u32;
    /// From this one on: a match ended before the byte read, which starts none.
    const ENDED_FROM: u32;
    /// From this one on: the automaton died. The match ended where a match state was last
    /// entered, or there is none.
    const CAREFUL_FROM: u32;
}

/// The state of [`Pattern::ROWS`] after `state` reads `byte`.
#[inline(always)]
fn next<P: Pattern>(state: u32, byte: u8) -> u32 {
    let class = const { P::CLASSES }[byte as usize];
    const { P::ROWS }.get(state as usize + class as usize)
}

/// How a pattern's matches are found in a long text: by its automaton ([`Walked`]), or by a
/// program over the classes of the text's bytes, which finds where every match of a stretch of
/// text starts at once, 64 bytes to a word.
pub trait Program {
    /// There is a program, and [`Self::spans`] runs it.
    const RUNS: bool;
    /// The matches in `text`, which starts where a match does, as they are written to `out`. `tags`
    /// is the class of each byte; `starts` and `flag` hold a bit a byte, and `later` two.
    fn spans<'o>(text: &[u8], tags: &[u8], bits: Bits<'_>, out: &'o mut [Span]) -> &'o [Span];
}

/// The bits a [`Program`] works in: one a byte of text in `starts` and `flag`, two in `later`.
pub struct Bits<'a> {
    pub starts: &'a mut [u64],
    pub flag: &'a mut [u64],
    pub later: &'a mut [u64],
}

/// The pattern's automaton finds its matches.
pub struct Walked;

impl Program for Walked {
    const RUNS: bool = false;
    fn spans<'o>(_: &[u8], _: &[u8], _: Bits<'_>, _: &'o mut [Span]) -> &'o [Span] {
        &[]
    }
}

macro_rules! programs {
    ($($(#[$doc:meta])* $name:ident => |$text:ident, $tags:ident, $bits:ident, $out:ident| $run:expr;)*) => {$(
        $(#[$doc])*
        pub struct $name;

        impl Program for $name {
            const RUNS: bool = true;
            #[inline]
            fn spans<'o>($text: &[u8], $tags: &[u8], $bits: Bits<'_>, $out: &'o mut [Span]) -> &'o [Span] {
                let found = $run;
                &$out[..found]
            }
        }
    )*};
}

programs! {
    /// [`bitcannon::regexes::GPT2`].
    Gpt2 => |text, tags, bits, out| bitcannon::bitcannon_byte_level(text, tags, bits.starts, bits.flag, out);
    /// [`bitcannon::regexes::CL100K`].
    Cl100k => |text, tags, bits, out| bitcannon::bitcannon_cl100k(text, tags, bits.starts, bits.flag, out);
    /// [`bitcannon::regexes::CL100K`] with one digit to a match.
    Qwen => |text, tags, bits, out| bitcannon::bitcannon_qwen(text, tags, bits.starts, bits.flag, out);
    /// [`bitcannon::regexes::QWEN35`].
    Qwen35 => |text, tags, bits, out| bitcannon::bitcannon_qwen35(text, tags, bits.starts, out);
    /// [`bitcannon::regexes::O200K`].
    O200k => |text, tags, bits, out| bitcannon::bitcannon_o200k(text, tags, bits.starts, bits.flag, bits.later, out);
    /// [`bitcannon::regexes::TEKKEN`].
    Tekken => |text, tags, bits, out| bitcannon::bitcannon_tekken(text, tags, bits.starts, bits.flag, bits.later, out);
    /// [`bitcannon::regexes::KIMI_K2`].
    Kimi => |text, tags, bits, out| bitcannon::bitcannon_kimi(text, tags, bits.starts, bits.flag, bits.later, out);
}

/// `{"type": "Split", "pattern": {"Regex": …}}`, for the pattern `P`.
pub struct SplitRegex<P, B>(PhantomData<fn() -> (P, B)>);

impl<P, B> SplitRegex<P, B> {
    pub const NEW: Self = Self(PhantomData);
}

/// How many bytes are walked at once.
const BLOCK: usize = 1024;
/// How many walks share a block. One walk reads a byte only when it knows the state the byte
/// before left it in; four walks, each on its own quarter, wait on four states at once.
const LANES: usize = 4;
/// A text shorter than this is walked once, from its start.
const SHARED: usize = 32;
/// A text shorter than this is one small block.
const SMALL: usize = 160;

/// How many 64s of bytes a lane may walk.
const EVENTS: usize = BLOCK / 64;

/// The match a walk last saw end, if no later byte ends a later one: where, and in which state.
#[derive(Clone, Copy)]
struct Seen {
    end: usize,
    state: u32,
}

impl Seen {
    /// Where the match ends that is `self`, less the character it gives back if it does.
    fn end<P: Pattern>(self, text: &str) -> usize {
        match const { P::GIVES_BACK }.get(self.state / P::STRIDE) {
            true => before_in(text, self.end),
            false => self.end,
        }
    }

    /// Where the match ended, when the walk at `here` entered `entry`, one of the copied rows,
    /// and this was the last match state it entered.
    fn ended<P: Pattern>(self, text: &str, here: usize, entry: u32) -> usize {
        match entry {
            _ if entry < P::ONE_BACK_FROM => here,
            _ if entry < P::BACK_FROM => here - 1,
            _ if entry < P::ENDED_FROM => before_in(text, here),
            _ if entry < P::CAREFUL_FROM => here,
            _ => self.end::<P>(text),
        }
    }
}

/// Where the match that starts at `at` of `text` ends, or `at` if none does.
fn match_at<P: Pattern>(text: &str, at: usize) -> usize {
    let bytes = text.as_bytes();
    let mut state = P::START;
    let mut seen = Seen { end: at, state: 0 };
    for (here, byte) in bytes.iter().enumerate().skip(at) {
        let entry = next::<P>(state, *byte);
        if entry >= P::STARTS_FROM {
            return seen.ended::<P>(text, here, entry);
        }
        if entry <= P::LAST_MATCH {
            seen = Seen {
                end: here,
                state: entry,
            };
        }
        state = entry;
    }
    let last = const { P::ROWS }.get((state + P::STRIDE - 1) as usize);
    if (1..=P::LAST_MATCH).contains(&last) {
        seen = Seen {
            end: bytes.len(),
            state: last,
        };
    }
    seen.end::<P>(text)
}

impl<P: Pattern> SplitRegex<P, Isolated> {
    /// The match at or after `from`, a match at a time: what lies before it and then the match
    /// are words, and so is the rest of the text if there is none. Where the next match can
    /// start.
    fn carefully<'a, F: Words<'a>>(&self, text: &'a str, from: usize, each: &mut F) -> usize {
        let bytes = text.as_bytes();
        let mut at = from;
        while at < bytes.len() {
            let end = match_at::<P>(text, at);
            if end > at {
                if from < at {
                    each.word(&text[from..at]);
                }
                each.word(&text[at..end]);
                return end;
            }
            at += 1;
            while !text.is_char_boundary(at) {
                at += 1;
            }
        }
        if from < bytes.len() {
            each.word(&text[from..]);
        }
        bytes.len()
    }

    /// The word that starts at `word`, when the walk at `here` entered `entry`, one of the
    /// copied rows from `back_from` on. Where the next match can start.
    #[cold]
    #[inline(never)]
    fn settle<'a, F: Words<'a>>(
        &self,
        text: &'a str,
        word: usize,
        here: usize,
        entry: u32,
        seen: Seen,
        each: &mut F,
    ) -> usize {
        // A match seen to end before this word starts is an earlier one.
        let seen = match seen.end > word {
            true => seen,
            false => Seen {
                end: word,
                state: 0,
            },
        };
        let end = seen.ended::<P>(text, here, entry);
        if end > word {
            each.part(text, word.into(), end.into());
            end
        } else {
            self.carefully(text, word, each)
        }
    }

    /// [`PreTokenize::split`] for a short text: one walk.
    fn split_short<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        let bytes = text.as_bytes();
        let (mut word, mut here, mut state) = (0, 0, P::START);
        let mut seen = Seen { end: 0, state: 0 };
        while here < bytes.len() {
            let entry = next::<P>(state, bytes[here]);
            if entry >= P::BACK_FROM {
                word = self.settle(text, word, here, entry, seen, each);
                (here, state) = (word, P::START);
                continue;
            }
            if entry >= P::STARTS_FROM {
                let end = here - (entry >= P::ONE_BACK_FROM) as usize;
                each.part(text, word.into(), end.into());
                word = end;
            } else if entry <= P::LAST_MATCH {
                seen = Seen {
                    end: here,
                    state: entry,
                };
            }
            state = entry;
            here += 1;
        }
        // The last match ends with the text, which only the careful walk sees.
        while word < bytes.len() {
            word = self.carefully(text, word, each);
        }
    }
}

/// Where the character before `at` starts.
#[inline]
fn before_in(text: &str, at: usize) -> usize {
    let mut start = at - 1;
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    start
}

impl<P: Pattern> SplitRegex<P, Isolated> {
    /// The match state the lane entered last in `walked[from..to]`, as [`Seen`], or `seen`.
    fn seen_in(&self, walked: &[u32], base: usize, from: usize, to: usize, seen: Seen) -> Seen {
        (from..to)
            .rev()
            .find(|at| walked[*at] <= P::LAST_MATCH)
            .map_or(seen, |at| Seen {
                end: base + at,
                state: walked[at],
            })
    }
}

impl<P: Pattern> PreTokenize for SplitRegex<P, Isolated> {
    type Alphabet = Text;
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        let bytes = text.as_bytes();
        // The lanes keep a block's worth of notes, which a short text should not pay to set up.
        match bytes.len() {
            ..SHARED => self.split_short(text, each),
            ..TAGGED_SMALL if P::Program::RUNS => {
                self.split_tagged::<TAGGED_SMALL, 4, F>(text, each)
            }
            ..TAGGED_MID if P::Program::RUNS => self.split_tagged::<TAGGED_MID, 16, F>(text, each),
            _ if P::Program::RUNS => self.split_tagged::<TAGGED, 64, F>(text, each),
            SHARED..SMALL => self.split_blocks::<SMALL, LANES, F>(text, each),
            _ => self.split_blocks::<BLOCK, 4, F>(text, each),
        }
    }
}

/// Those of sixty-four bytes that are not zero.
#[inline(always)]
pub fn bits(bytes: &[u8; 64]) -> Marked {
    let mut bits = 0u64;
    for (at, eight) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let packed = u64::from_le_bytes(*eight).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        bits |= packed << (at * 8);
    }
    bits.into()
}

/// How many bytes the character at `p` of `text`, which is text, is, if it is in one of `ranges`,
/// which are in order.
#[inline(always)]
pub fn among(text: &[u8], p: At, ranges: &[(u32, u32)]) -> Option<usize> {
    let (character, wide) = character(text, p.into());
    let after = ranges.partition_point(|(_, end)| *end < character);
    let range = ranges.get(after)?;
    (range.0 <= character).then_some(wide)
}

/// The character at `p` of `text`, and how many bytes it is.
#[inline(always)]
fn character(text: &[u8], p: usize) -> (u32, usize) {
    let next = |at: usize| text.get(p + at).map_or(0, |byte| *byte as u32 & 0x3F);
    match text[p] as u32 {
        lead @ 0xF0.. => (
            (lead & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3),
            4,
        ),
        lead @ 0xE0.. => ((lead & 0x0F) << 12 | next(1) << 6 | next(2), 3),
        lead @ 0xC0.. => ((lead & 0x1F) << 6 | next(1), 2),
        lead => (lead, 1),
    }
}

/// Where the character before `p` of `text` starts.
#[inline(always)]
pub fn before(text: &[u8], p: At) -> At {
    let mut start = usize::from(p).saturating_sub(1);
    while start > 0 && text[start] & 0xC0 == 0x80 {
        start -= 1;
    }
    start.into()
}

/// How many bytes a [`Program`] is run on at once, by how long the text is: what it works in
/// is on the stack, and a short text should not pay to clear a long one's.
const TAGGED: usize = 4096;
const TAGGED_MID: usize = 1024;
const TAGGED_SMALL: usize = 256;
/// A match that ends this far before where a stretch of text was cut off, and not in white
/// space that runs up to there, is a match of the whole text: no pattern with a program looks
/// further ahead than a contraction, or counts more than three digits.
const MARGIN: usize = 16;

impl<P: Pattern> SplitRegex<P, Isolated> {
    /// [`PreTokenize::split`] by the pattern's [`Program`], `N` bytes at a time, in `W` words
    /// of 64 bits.
    fn split_tagged<'a, const N: usize, const W: usize, F: Words<'a>>(
        &self,
        text: &'a str,
        each: &mut F,
    ) {
        let bytes = text.as_bytes();
        // How many bytes the pattern's [`Program`] is next run on: few after blocks of ASCII,
        // which a stretch of other text interrupts, and more while it goes on.
        let mut step = N;
        let mut from = 0;
        while from < bytes.len() {
            // The pattern's own code, from where a match starts, for as long as the text is
            // ASCII: every start in a block at once. Where that finds none (the match is
            // long, or is not ASCII), the match is found alone, and after a few of those in a
            // row the text is taken not to be ASCII.
            let mut alone = 0;
            while P::STARTS && alone < 4 && from < bytes.len() {
                let word = usize::from(P::stream(text, from.into(), each));
                if word > from {
                    (from, alone, step) = (word, 0, TAGGED_SMALL);
                } else if let Some(end) =
                    P::scan(bytes, from.into()).filter(|end| *end > from.into())
                {
                    each.part(text, from.into(), end);
                    from = end.into();
                    alone += (bytes.len() - from >= 64) as usize;
                } else {
                    break;
                }
            }
            if from == bytes.len() {
                break;
            }
            // The stretch is no longer than is asked for, and neither is what it is worked out
            // in, which is made anew for each.
            let stretch = N.min(step).min(bytes.len() - from);
            step *= 4;
            from = match stretch {
                ..=TAGGED_SMALL => self.stretch::<TAGGED_SMALL, 4, F>(text, from, each),
                _ if stretch <= TAGGED_MID => self.stretch::<TAGGED_MID, 16, F>(text, from, each),
                _ => self.stretch::<TAGGED, 64, F>(text, from, each),
            };
        }
    }

    /// The matches of the `N` bytes of `text` from `from`, or of what there is, by the
    /// pattern's [`Program`], to where they are sure; and where that is.
    #[inline(never)]
    fn stretch<'a, const N: usize, const W: usize, F: Words<'a>>(
        &self,
        text: &'a str,
        from: usize,
        each: &mut F,
    ) -> usize {
        let bytes = text.as_bytes();
        let (mut tags, mut out) = ([0u8; N], [Span::new(0, 0); N]);
        let (mut starts, mut flag, mut later) = ([0u64; W], [0u64; W], [[0u64; W]; 2]);
        {
            let mut to = (from + N).min(bytes.len());
            let last = to == bytes.len();
            while !text.is_char_boundary(to) {
                to -= 1;
            }
            let tags = &mut tags[..to - from];
            bitcannon::classify::classify(&bytes[from..to], tags);
            let bits = Bits {
                starts: &mut starts,
                flag: &mut flag,
                later: later.as_flattened_mut(),
            };
            let found = P::Program::spans(&bytes[from..to], tags, bits, &mut out);
            let mut sure = to;
            if !last {
                sure = to.saturating_sub(MARGIN).max(from);
                while !text.is_char_boundary(sure) {
                    sure -= 1;
                }
                while let Some(space) = text[from..sure].chars().next_back()
                    && space.is_whitespace()
                {
                    sure -= space.len_utf8();
                }
            }
            let sure = found.partition_point(|span| from + span.end as usize <= sure);
            let sure = &found[..sure];
            each.parts(text, from.into(), sure);
            let word = sure.last().map_or(from, |last| from + last.end as usize);
            // Nothing sure: one match is longer than a stretch, or white space runs to its end.
            if word == from {
                self.carefully(text, from, each)
            } else {
                word
            }
        }
    }
}

impl<P: Pattern> SplitRegex<P, Isolated> {
    /// [`PreTokenize::split`], `N` bytes at a time.
    fn split_blocks<'a, const N: usize, const L: usize, F: Words<'a>>(
        &self,
        text: &'a str,
        each: &mut F,
    ) {
        let bytes = text.as_bytes();
        let start = P::START;
        // The word being walked starts at `word` and has left the walk in `state` at `at`.
        let (mut word, mut at, mut state) = (0, 0, start);
        let mut seen = Seen { end: 0, state: 0 };
        // What each lane entered at each byte, and where it entered a copied row: the bytes
        // at which something happened. Both are kept a lane after a lane.
        let mut walked = [0u32; N];
        'blocks: while at < bytes.len() {
            let base = at;
            let block = &bytes[base..(base + N).min(bytes.len())];
            // Each lane walks its part of the block. The first is in the state the text before
            // left; the others guess that a match starts where they do. A guess is seldom
            // right and seldom wrong for long: once a lane is in the state the true walk is in
            // at the same byte, it stays so.
            let lane = block.len() / L;
            // Per lane, a bit for each byte at which it entered a copied row: the bytes at
            // which something happened.
            let mut events = [[0u64; EVENTS]; L];
            {
                let (mut from_rest, mut to_rest) = (block, &mut walked[..]);
                let from: [&[u8]; L] = std::array::from_fn(|_| {
                    let (lane, rest) = from_rest.split_at(lane);
                    from_rest = rest;
                    lane
                });
                let to: [&mut [u32]; L] = std::array::from_fn(|_| {
                    let (lane, rest) = std::mem::take(&mut to_rest).split_at_mut(lane);
                    to_rest = rest;
                    lane
                });
                let mut states = [start; L];
                states[0] = state;
                let mut done = 0;
                while done < lane {
                    let upto = (done + 64).min(lane);
                    // The bits of these bytes, the first byte's bit the highest: a bit is
                    // shifted in whether or not something happened, so that nothing is asked
                    // of what is as hard to predict as the text.
                    let mut bits = [0u64; L];
                    for step in done..upto {
                        for (which, state) in states.iter_mut().enumerate() {
                            *state = next::<P>(*state, from[which][step]);
                            to[which][step] = *state;
                            bits[which] = bits[which] << 1 | (*state >= P::STARTS_FROM) as u64;
                        }
                    }
                    for (events, bits) in events.iter_mut().zip(bits) {
                        events[done / 64] = bits.reverse_bits() >> (64 - (upto - done));
                    }
                    done = upto;
                }
            }
            // The true walk goes over the lanes in turn, and then over what is left of the
            // block, which no lane walked. In a lane it walks for itself until it is in step
            // with the lane, and from there reads only the lane's marks.
            let mut here = 0;
            for which in 0..=L {
                let (from, to) = if which == L {
                    (L * lane, block.len())
                } else {
                    (which * lane, (which + 1) * lane)
                };
                while here < to {
                    let mut in_step = false;
                    while here < to {
                        let entry = next::<P>(state, block[here]);
                        if which < L && here >= from && entry == walked[here] {
                            in_step = true;
                            break;
                        }
                        if entry >= P::BACK_FROM {
                            word = self.settle(text, word, base + here, entry, seen, each);
                            state = start;
                            if word < base || word >= base + block.len() {
                                at = word;
                                continue 'blocks;
                            }
                            here = word - base;
                            continue;
                        }
                        if entry >= P::STARTS_FROM {
                            let end = base + here - (entry >= P::ONE_BACK_FROM) as usize;
                            each.part(text, word.into(), end.into());
                            word = end;
                        } else if entry <= P::LAST_MATCH {
                            seen = Seen {
                                end: base + here,
                                state: entry,
                            };
                        }
                        state = entry;
                        here += 1;
                    }
                    if !in_step {
                        break;
                    }
                    let in_step_from = here;
                    // The lane's events from here on: those left of the 64 bytes that are
                    // being read, which is all the next one waits for.
                    let events = &events[which];
                    let mut sixty_four = (here - from) / 64;
                    let mut left =
                        events[sixty_four] >> ((here - from) % 64) << ((here - from) % 64);
                    loop {
                        while left == 0 && (sixty_four + 1) * 64 < lane {
                            sixty_four += 1;
                            left = events[sixty_four];
                        }
                        // What the lane walked since the word began, or since the two fell in
                        // step if that was later.
                        let since = |word: usize| in_step_from.max(word.saturating_sub(base));
                        if left == 0 {
                            seen = self.seen_in(&walked, base, since(word), to, seen);
                            state = walked[to - 1];
                            here = to;
                            break;
                        }
                        let place = from + sixty_four * 64 + left.trailing_zeros() as usize;
                        left &= left - 1;
                        let entry = walked[place];
                        if entry < P::BACK_FROM {
                            // Which of the two it is, is not asked: it is as hard to predict
                            // as the text.
                            let end = base + place - (entry >= P::ONE_BACK_FROM) as usize;
                            each.part(text, word.into(), end.into());
                            word = end;
                            continue;
                        }
                        seen = self.seen_in(&walked, base, since(word), place, seen);
                        word = self.settle(text, word, base + place, entry, seen, each);
                        state = start;
                        if word < base || word >= base + block.len() {
                            at = word;
                            continue 'blocks;
                        }
                        here = word - base;
                        break;
                    }
                }
            }
            at = base + block.len();
        }
        // The last match ends with the text, which only the careful walk sees.
        while word < bytes.len() {
            word = self.carefully(text, word, each);
        }
    }
}

/// `{"type": "Digits", "individual_digits": true}`: every digit is a word.
pub struct IndividualDigits;

impl PreTokenize for IndividualDigits {
    type Alphabet = Text;
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        let mut from = 0;
        for (at, character) in text.char_indices() {
            if character.is_numeric() {
                if from < at {
                    each.word(&text[from..at]);
                }
                from = at + character.len_utf8();
                each.word(&text[at..from]);
            }
        }
        if from < text.len() {
            each.word(&text[from..]);
        }
    }
}

/// `{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}`: the words are read as
/// bytes. It splits nothing; a `ByteLevel` that splits is a [`SplitRegex`] before this.
pub struct ByteLevel;

impl PreTokenize for ByteLevel {
    type Alphabet = Bytes;
    #[inline(always)]
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        each.word(text)
    }

    #[inline(always)]
    fn split_part<'a, F: Words<'a>>(&self, text: &'a str, from: At, to: At, each: &mut F) {
        each.part(text, from, to)
    }

    #[inline(always)]
    fn split_between<'a, K: Known, F: Words<'a>>(
        &self,
        text: &'a str,
        from: At,
        base: At,
        starts: Marked,
        each: &mut F,
    ) {
        each.between::<K>(text, from, base, starts)
    }

    #[inline(always)]
    fn split_parts<'a, F: Words<'a>>(&self, text: &'a str, from: At, ends: &[Span], each: &mut F) {
        each.parts(text, from, ends)
    }
}

/// `{"type": "Sequence", "pretokenizers": [first, then]}`: each word of the first, split by the
/// second.
pub struct Then<A, B>(pub A, pub B);

impl<A: PreTokenize, B: PreTokenize> PreTokenize for Then<A, B> {
    type Alphabet = B::Alphabet;
    #[inline]
    fn split<'a, F: Words<'a>>(&self, text: &'a str, each: &mut F) {
        self.0.split(text, &mut Each(&self.1, each));
    }
}

/// The words of [`Then`]'s first, each split by its second.
struct Each<'s, B, W>(&'s B, &'s mut W);

impl<'a, B: PreTokenize, W: Words<'a>> Words<'a> for Each<'_, B, W> {
    #[inline(always)]
    fn word(&mut self, word: &'a str) {
        self.0.split(word, self.1)
    }

    #[inline(always)]
    fn part(&mut self, text: &'a str, from: At, to: At) {
        self.0.split_part(text, from, to, self.1)
    }

    #[inline(always)]
    fn between<K: Known>(&mut self, text: &'a str, from: At, base: At, starts: Marked) {
        self.0
            .split_between::<K, _>(text, from, base, starts, self.1)
    }

    #[inline(always)]
    fn parts(&mut self, text: &'a str, from: At, ends: &[Span]) {
        self.0.split_parts(text, from, ends, self.1)
    }
}
