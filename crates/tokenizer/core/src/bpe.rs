// SPDX-License-Identifier: Apache-2.0
//! Byte-pair encoding: a `tokenizer.json`'s `"model": {"type": "BPE"}`.
//!
//! A word starts as its atoms (its bytes, or its characters) and is merged pair by pair: of all
//! the adjacent pairs the merge list names, the one named first is merged, leftmost first, until
//! none is left. That is the whole algorithm.
//!
//! Nothing here is a model. `tokenizer!` compiles one grammar into the code that is its model:
//! which words are looked for where, in what order, in tables laid out for that grammar. This
//! is what that code is written in terms of: how a word is read as registers, how the symbols
//! of a word are merged once the code has found it must be, and where ids are written.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::data::{Bits, EMPTY, Lookup, U32s, hash_bytes};
use crate::pre;

/// What a word is made of before any merge. Its symbols are tokens by the numbers the model
/// merges in ([`Merges`]), which are not the vocabulary's ids.
pub trait Atoms {
    type Alphabet;
    fn symbols(&self, vocab: &Lookup, word: &[u8], push: &mut impl FnMut(u32));
    /// Where `word` can be cut from `at` on: the places no merge can join what ends there to
    /// what starts there ([`Bpe::seams`]), so that the word is two words. As many as `cuts`
    /// holds at the most, each as its distance from where `at` was; `at` is left where the
    /// looking stopped, and how many were found is returned.
    fn cuts(&self, seams: &Bits, word: &[u8], at: &mut usize, cuts: &mut [u32]) -> usize;
    /// The token that a run of is one (`fuse_unk`), or [`EMPTY`].
    fn fused(&self) -> u32;
}

/// How many bytes the character that starts with `lead` is.
#[inline(always)]
fn width(lead: u8) -> usize {
    match lead {
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    }
}

/// The character that `bytes`, which are text, start with.
#[inline(always)]
fn character(bytes: &[u8]) -> u32 {
    let lead = bytes[0] as u32;
    let next = |at: usize| bytes.get(at).map_or(0, |byte| *byte as u32 & 0x3F);
    match lead {
        0xF0.. => (lead & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3),
        0xE0.. => (lead & 0x0F) << 12 | next(1) << 6 | next(2),
        0xC0.. => (lead & 0x1F) << 6 | next(1),
        _ => lead,
    }
}

/// The bit of [`Bpe::seams`] for a byte that ends one token and a byte that starts another.
#[inline(always)]
pub fn byte_seam(before: u8, after: u8) -> u32 {
    (before as u32) << 8 | after as u32
}

/// The bit of [`Bpe::seams`], of `bits` (a power of two, [`ASCII_SEAMS`] at the least), for a
/// character that ends one token and a character that starts another. Two ASCII characters
/// have a bit of their own, in the table's first bits. Other pairs are spread over its second
/// half, where two may share a bit: a seam that is not there may be read as there, never the
/// reverse.
#[inline(always)]
pub fn char_seam(before: u32, after: u32, bits: usize) -> u32 {
    if before < 0x80 && after < 0x80 {
        return before << 7 | after;
    }
    let bits = bits / 2;
    bits as u32 + spread(before, after, bits)
}

/// The bits two ASCII characters need between them.
pub const ASCII_SEAMS: usize = 1 << 14;

#[inline(always)]
fn spread(before: u32, after: u32, bits: usize) -> u32 {
    let hash = ((before as u64) << 32 | after as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((hash ^ (hash >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> (64 - bits.trailing_zeros()))
        as u32
}

/// A byte-level model: a word is its bytes, and every byte is a token.
pub struct Bytes {
    /// The token of each byte, or [`EMPTY`] for a byte no text holds.
    pub ids: [u32; 256],
    /// For a character whose bytes alone merge into one token that no merge has for a side
    /// until then: the token, and one more than the rank of the last of those merges. By the
    /// character's high bits, where its row of 256 such pairs starts; [`EMPTY`] for the rest.
    pub chars: U32s,
    /// By the last byte of one character and the first byte of the next: the lowest merge that
    /// has a right side starting there and ending inside a character, and the lowest that has
    /// a left side ending there and starting inside one.
    pub ragged: U32s,
}

/// How many rows of 256 characters there are.
pub const CHAR_ROWS: usize = 0x1100;

impl Bytes {
    /// The token the character at the start of `bytes` is sure to become before any of its
    /// bytes is merged with what is beside it: it has one in [`Self::chars`], and each merge
    /// that would join part of it to the byte `before` it or the byte after it made later
    /// than the character is whole.
    #[inline(always)]
    fn character(&self, before: Option<u8>, bytes: &[u8]) -> Option<(u32, usize)> {
        let wide = width(bytes[0]);
        let whole = bytes.get(..wide)?;
        if wide == 1 || whole[1..].iter().any(|byte| byte & 0xC0 != 0x80) {
            return None;
        }
        let character = character(whole) as usize;
        let entry = self.chars.get(character >> 8) as usize + 2 * (character & 0xFF);
        let (id, made) = (self.chars.get(entry), self.chars.get(entry + 1));
        let left = before.map_or(EMPTY, |before| {
            self.ragged
                .get(2 * ((before as usize) << 8 | bytes[0] as usize))
        });
        let right = bytes.get(wide).map_or(EMPTY, |after| {
            self.ragged
                .get(2 * ((whole[wide - 1] as usize) << 8 | *after as usize) + 1)
        });
        (id != EMPTY && left >= made && right >= made).then_some((id, wide))
    }
}

impl Atoms for Bytes {
    type Alphabet = pre::Bytes;
    #[inline]
    fn symbols(&self, _: &Lookup, word: &[u8], push: &mut impl FnMut(u32)) {
        let (mut at, mut before) = (0, None);
        while let Some(byte) = word.get(at).copied() {
            let (id, wide) = (byte >= 0x80)
                .then(|| self.character(before, &word[at..]))
                .flatten()
                .unwrap_or((self.ids[byte as usize], 1));
            if id != EMPTY {
                push(id);
            }
            before = Some(word[at + wide - 1]);
            at += wide;
        }
    }

    fn cuts(&self, seams: &Bits, word: &[u8], at: &mut usize, cuts: &mut [u32]) -> usize {
        let from = *at;
        let to = word.len().min(from + cuts.len());
        let mut found = 0;
        for place in from.max(1)..to {
            // Kept whether or not this is a cut, and counted only if it is.
            cuts[found] = (place - from) as u32;
            found += !seams.get(byte_seam(word[place - 1], word[place])) as usize;
        }
        *at = to;
        found
    }

    #[inline(always)]
    fn fused(&self) -> u32 {
        EMPTY
    }
}

/// A model of characters: a word is its characters, and one that is no token is spelled by its
/// bytes (`byte_fallback`), or is the unknown token, or is dropped.
pub struct Chars {
    /// The token of each ASCII character, or [`EMPTY`].
    pub ascii: [u32; 128],
    /// `byte_fallback`: the token `<0xNN>` of each byte, or [`EMPTY`].
    pub bytes: Option<&'static [u32; 256]>,
    /// `unk_token` as the vocabulary numbers it, or [`EMPTY`].
    pub unk: u32,
    /// `unk_token` as the model numbers it, or [`EMPTY`].
    pub unk_in: u32,
    /// `fuse_unk`: a run of unknown characters is one unknown token.
    pub fuse_unk: bool,
    /// The model's number for each of the vocabulary's ids.
    pub intern: U32s,
}

/// For each eight bits, which of them are set, the lowest first.
const SET: [[u8; 8]; 256] = {
    let mut set = [[0; 8]; 256];
    let mut bits = 0;
    while bits < 256 {
        let (mut bit, mut found) = (0, 0);
        while bit < 8 {
            if bits >> bit & 1 == 1 {
                set[bits][found] = bit as u8;
                found += 1;
            }
            bit += 1;
        }
        bits += 1;
    }
    set
};

impl Atoms for Chars {
    type Alphabet = pre::Text;
    fn symbols(&self, vocab: &Lookup, bytes: &[u8], push: &mut impl FnMut(u32)) {
        let mut after_unk = false;
        let mut at = 0;
        while at < bytes.len() {
            let lead = bytes[at];
            let (id, len) = if lead < 0x80 {
                (self.ascii[lead as usize], 1)
            } else {
                let len = match lead {
                    0xF0.. => 4,
                    0xE0.. => 3,
                    _ => 2,
                };
                let id = vocab
                    .find(&bytes[at..at + len])
                    .map_or(EMPTY, |id| self.intern.get(id as usize));
                (id, len)
            };
            let character = &bytes[at..at + len];
            at += len;
            if id != EMPTY {
                push(id);
                after_unk = false;
                continue;
            }
            let spelled = self
                .bytes
                .filter(|ids| character.iter().all(|byte| ids[*byte as usize] != EMPTY));
            if let Some(ids) = spelled {
                for byte in character {
                    push(ids[*byte as usize]);
                }
                after_unk = false;
            } else if self.unk_in != EMPTY {
                if !(self.fuse_unk && after_unk) {
                    push(self.unk_in);
                }
                after_unk = true;
            }
        }
    }

    fn cuts(&self, seams: &Bits, word: &[u8], at: &mut usize, cuts: &mut [u32]) -> usize {
        let from = *at;
        // The character before, which the first one here may be joined to.
        let (mut before, mut place) = match from {
            0 => (character(word), width(word[0])),
            _ => {
                let mut start = from - 1;
                while start > 0 && word[start] & 0xC0 == 0x80 {
                    start -= 1;
                }
                (character(&word[start..]), from)
            }
        };
        let mut found = 0;
        while place < word.len() && found < cuts.len() {
            // Eight bytes that are eight characters, after one that is a byte: each is asked
            // after on its own, and where the next one starts waits on none of them.
            if before < 0x80
                && found + 8 <= cuts.len()
                && let Some(eight) = word[place..].first_chunk::<8>()
                && u64::from_le_bytes(*eight) & 0x8080_8080_8080_8080 == 0
            {
                // Which of the eight a word ends before, a bit each, and then where those are:
                // no byte waits on how many came before it.
                let mut ends = 0;
                for (ahead, after) in eight.iter().enumerate() {
                    ends |= (!seams.get(before << 7 | *after as u32) as usize) << ahead;
                    before = *after as u32;
                }
                let base = (place - from) as u32;
                let spots: [u32; 8] = std::array::from_fn(|spot| base + SET[ends][spot] as u32);
                cuts[found..found + 8].copy_from_slice(&spots);
                found += ends.count_ones() as usize;
                place += 8;
                continue;
            }
            let lead = word[place];
            let (after, wide) = match lead {
                ..0x80 => (lead as u32, 1),
                _ => (character(&word[place..]), width(lead)),
            };
            let seam = match before | after {
                ..0x80 => seams.get(before << 7 | after),
                _ => seams.get(char_seam(before, after, seams.len())),
            };
            // Kept whether or not this is a cut, and counted only if it is.
            cuts[found] = (place - from) as u32;
            found += !seam as usize;
            (before, place) = (after, place + wide);
        }
        *at = place.min(word.len());
        found
    }

    #[inline(always)]
    fn fused(&self) -> u32 {
        if self.fuse_unk { self.unk } else { EMPTY }
    }
}

/// The merges of one grammar that a word can make, as the code the compiler wrote for it
/// answers. Tokens are the model's own numbers, which the compiler chose so that a number
/// says when its token is made: of two merges, the one that makes the lower number is the
/// one the merge list names first.
pub trait Pairs {
    /// The token the merge of `left` and `right` makes, or [`EMPTY`] if they do not merge.
    fn pair(&self, left: u32, right: u32) -> u32;
    /// The vocabulary's id of a token.
    fn unmap(&self, number: u32) -> u32;
}

#[inline(always)]
fn eight(bytes: &[u8], at: usize) -> u64 {
    let b = &bytes[at..at + 8];
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// How many bytes of a word are read as registers, at the most: a longer word is read a byte
/// at a time.
pub const KEYED: usize = 32;

/// For a word of each length up to [`KEYED`], what of four registers is the word: read from a
/// table, so that no step is taken or not by how long a word is.
const MASKS: [[u64; 4]; 64] = {
    let mut masks = [[u64::MAX; 4]; 64];
    let mut len = 0;
    while len <= KEYED {
        let mut register = 0;
        while register < 4 {
            let bytes = len.saturating_sub(8 * register);
            masks[len][register] = match bytes {
                0 => 0,
                1..8 => u64::MAX >> (64 - 8 * bytes),
                _ => u64::MAX,
            };
            register += 1;
        }
        len += 1;
    }
    masks
};

/// The word that is the first `len` bytes of `window`, [`KEYED`] at the most, as four
/// registers: its bytes, and zeros after them. Two words of one length with one key are one
/// word.
#[inline(always)]
pub fn key(window: &[u8; KEYED], len: usize) -> [u64; 4] {
    let masks = &MASKS[len & 63];
    [
        eight(window, 0) & masks[0],
        eight(window, 8) & masks[1],
        eight(window, 16) & masks[2],
        eight(window, 24) & masks[3],
    ]
}

/// [`key`] for a word of 16 bytes at the most, as two registers: the first two of its [`key`],
/// of which the other two are zero.
#[inline(always)]
pub fn key_near(window: &[u8; 16], len: usize) -> [u64; 2] {
    let masks = &MASKS[len & 63];
    [eight(window, 0) & masks[0], eight(window, 8) & masks[1]]
}

/// A word of no more than [`KEYED`] bytes with zeros after it, for [`key`] to read where the
/// text it is in ends too soon after it.
#[inline]
pub fn padded(word: &[u8]) -> [u8; KEYED] {
    let mut bytes = [0u8; KEYED];
    if let Some(to) = bytes.get_mut(..word.len()) {
        to.copy_from_slice(word);
    }
    bytes
}

/// Where a key is looked for, before that is cut to a table: the high bits say most. A word
/// is found by its bytes, so two words that land in one place cost a merge and never an answer.
#[inline(always)]
pub fn hash(key: &[u64; 4]) -> u64 {
    let far = (key[2] ^ key[3].rotate_left(29)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    hash_near(&[key[0], key[1]]) ^ far
}

/// [`hash`] of the key whose first two registers are `key` and whose others are zero.
#[inline(always)]
pub fn hash_near(key: &[u64; 2]) -> u64 {
    (key[0] ^ key[1].rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// As many zeros as a memory is: asked of the system as zeros, which hands such memory out a
/// page at a time as each page is first written, so a text of ten words pays for ten places.
pub fn zeroed<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    match vec![T::default(); N].into_boxed_slice().try_into() {
        Ok(zeros) => zeros,
        Err(_) => unreachable!("a vector of N is N long"),
    }
}

/// Where ids are written: a `Vec` whose length is kept ahead of what has been written to it,
/// so that the ids of a word are stored where they belong with nothing asked of the `Vec`, and
/// how many there are is counted in a register. [`Self::finish`] cuts it to what was written.
pub struct Out<'v> {
    ids: &'v mut Vec<u32>,
    at: usize,
}

impl<'v> Out<'v> {
    pub fn new(ids: &'v mut Vec<u32>) -> Self {
        let at = ids.len();
        Out { ids, at }
    }

    /// How many ids have been written.
    #[inline(always)]
    pub fn at(&self) -> usize {
        self.at
    }

    /// `at` ids have been written: what [`Self::room`] gave has been written to that far.
    #[inline(always)]
    pub fn set(&mut self, at: usize) {
        self.at = at;
    }

    /// Room for `N` ids after the first `at`: more than the ids of one word may be written
    /// there, and those past its last are written over by the next.
    #[inline(always)]
    pub fn room<const N: usize>(&mut self, at: usize) -> Option<&mut [u32; N]> {
        if self.ids.len() < at + N {
            self.grow(at + N);
        }
        self.ids.get_mut(at..)?.first_chunk_mut::<N>()
    }

    /// Makes the `Vec` at least `to` long, and as much longer as it has been written to: it
    /// is seldom asked. A `Vec` that has the room already is not made to find more.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, to: usize) {
        let more = to + to.max(1024);
        let room = self.ids.capacity();
        self.ids
            .resize(if room >= to { more.min(room) } else { more }, 0);
    }

    #[inline(always)]
    pub fn push(&mut self, id: u32) {
        if let Some([to]) = self.room::<1>(self.at) {
            *to = id;
            self.at += 1;
        }
    }

    pub fn extend(&mut self, ids: &[u32]) {
        if self.ids.len() < self.at + ids.len() {
            self.grow(self.at + ids.len());
        }
        if let Some(to) = self.ids.get_mut(self.at..self.at + ids.len()) {
            to.copy_from_slice(ids);
            self.at += ids.len();
        }
    }

    /// Writes the ids a near place keeps, two to a register, after the first `at`: all
    /// that it holds, of which those that are no token of the word are written over by the
    /// next. Whether there was room, which there is.
    #[inline(always)]
    pub fn store_near(&mut self, at: usize, tokens: &[u64; 6]) -> bool {
        let Some(to) = self.room::<12>(at) else {
            return false;
        };
        for (to, two) in to.as_chunks_mut::<2>().0.iter_mut().zip(tokens) {
            *to = [*two as u32, (*two >> 32) as u32];
        }
        true
    }

    /// [`Self::store_near`] for the ids a far place keeps.
    #[inline(always)]
    pub fn store_far(&mut self, at: usize, tokens: &[u64; 12]) -> bool {
        let Some(to) = self.room::<24>(at) else {
            return false;
        };
        for (to, two) in to.as_chunks_mut::<2>().0.iter_mut().zip(tokens) {
            *to = [*two as u32, (*two >> 32) as u32];
        }
        true
    }

    /// The first `count` of the ids `tokens` holds two to a register, as a word is kept.
    pub fn extend_two(&mut self, tokens: &[u64], count: usize) {
        let ids = tokens
            .iter()
            .flat_map(|two| [*two as u32, (*two >> 32) as u32]);
        for id in ids.take(count) {
            self.push(id);
        }
    }

    /// The ids written after the first `from`.
    pub fn since(&self, from: usize) -> &[u32] {
        self.ids.get(from..self.at).unwrap_or(&[])
    }

    /// If the id at `at` and the one before it are both `fused`, they are one: a run of
    /// unknown characters that two parts of a word share.
    pub fn fuse(&mut self, at: usize, fused: u32) {
        if at < self.at && at > 0 && self.ids[at] == fused && self.ids[at - 1] == fused {
            self.ids.copy_within(at + 1..self.at, at);
            self.at -= 1;
        }
    }

    /// Cuts the `Vec` to the ids that were written.
    pub fn finish(self) {
        self.ids.truncate(self.at);
    }
}

/// The words too long to be kept by their registers, each with its tokens: `PLACES` of them
/// at the most, in `BYTES` bytes of text between them. A word is looked for by all of its
/// bytes and is the word kept there only if every byte is that word's. When the text is full,
/// all of it is forgotten.
pub struct Arena<const PLACES: usize, const BYTES: usize> {
    /// Where a word's bytes are, its length and tag, where its tokens are, and how many.
    places: Vec<[u32; 4]>,
    text: Vec<u8>,
    ids: Vec<u32>,
}

impl<const PLACES: usize, const BYTES: usize> Default for Arena<PLACES, BYTES> {
    fn default() -> Self {
        Arena {
            places: Vec::new(),
            text: Vec::new(),
            ids: Vec::new(),
        }
    }
}

impl<const PLACES: usize, const BYTES: usize> Arena<PLACES, BYTES> {
    /// A longer word is not kept: one word is no more than a small part of what is kept.
    const LONGEST: usize = BYTES / 64;

    #[inline]
    fn place(word: &[u8], tag: u64) -> usize {
        (hash_bytes(word) ^ tag).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> 32 & (PLACES - 1)
    }

    /// The tokens of `word` under `tag`, if it is kept.
    pub fn find(&self, word: &[u8], tag: u64) -> Option<&[u32]> {
        if word.len() > Self::LONGEST {
            return None;
        }
        let [at, len, tokens, count] = *self.places.get(Self::place(word, tag))?;
        let (at, tokens) = (at as usize, tokens as usize);
        (len as u64 == word.len() as u64 | tag << 31 && self.text.get(at..at + word.len())? == word)
            .then(|| self.ids.get(tokens..tokens + count as usize))
            .flatten()
    }

    /// Keeps that `word` under `tag` is the tokens `found`.
    pub fn keep(&mut self, word: &[u8], tag: u64, found: &[u32]) {
        if word.len() > Self::LONGEST {
            return;
        }
        if self.text.len() + word.len() > BYTES || self.places.is_empty() {
            self.places.clear();
            self.places.resize(PLACES, [0; 4]);
            self.text.clear();
            self.ids.clear();
        }
        self.places[Self::place(word, tag)] = [
            self.text.len() as u32,
            word.len() as u32 | (tag as u32) << 31,
            self.ids.len() as u32,
            found.len() as u32,
        ];
        self.text.extend_from_slice(word);
        self.ids.extend_from_slice(found);
    }
}

/// A word of no more symbols than this is merged where it is.
pub const FEW: usize = 32;

/// What merging a word of more than [`FEW`] symbols works in, kept so that it is allocated
/// once.
#[derive(Default)]
pub struct Work {
    symbols: Vec<u32>,
    before: Vec<u32>,
    after: Vec<u32>,
    made: Vec<u32>,
    first: Vec<u64>,
    due: BinaryHeap<Reverse<u64>>,
}

/// The tokens of a word of no more than [`FEW`] bytes, by merging alone: into `tokens`, and
/// how many. A word is no more symbols than it is bytes.
#[inline]
pub fn work_out<P: Pairs, A: Atoms>(
    pairs: &P,
    atoms: &A,
    vocab: &Lookup,
    word: &[u8],
    tokens: &mut [u32; FEW],
) -> usize {
    let mut count = 0;
    atoms.symbols(vocab, word, &mut |symbol| {
        if let Some(to) = tokens.get_mut(count) {
            *to = symbol;
            count += 1;
        }
    });
    let count = merge_few(pairs, tokens, count);
    for token in &mut tokens[..count] {
        *token = pairs.unmap(*token);
    }
    count
}

/// The tokens of one word of any length by merging alone, left in `work`.
pub fn merge<'w, P: Pairs, A: Atoms>(
    pairs: &P,
    atoms: &A,
    vocab: &Lookup,
    word: &[u8],
    work: &'w mut Work,
) -> &'w [u32] {
    let symbols = &mut work.symbols;
    symbols.clear();
    atoms.symbols(vocab, word, &mut |symbol| symbols.push(symbol));
    if work.symbols.len() <= FEW {
        let mut tokens = [EMPTY; FEW];
        let count = work.symbols.len();
        tokens[..count].copy_from_slice(&work.symbols);
        let count = merge_few(pairs, &mut tokens, count);
        work.symbols.clear();
        let merged = tokens[..count].iter();
        work.symbols
            .extend(merged.map(|symbol| pairs.unmap(*symbol)));
    } else {
        merge_long(pairs, work);
    }
    &work.symbols
}

/// Merges the first `count` of `symbols` where they are, and says how many they then are.
/// The merge named first is found by looking at every pair, which few symbols make quick.
#[inline]
fn merge_few<P: Pairs>(pairs: &P, symbols: &mut [u32; FEW], mut count: usize) -> usize {
    // What each symbol and the one after it make, if they merge.
    let mut made = [EMPTY; FEW];
    for at in 1..count {
        made[at - 1] = pairs.pair(symbols[at - 1], symbols[at]);
    }
    while count > 1 {
        // The lowest, and of equals the leftmost.
        let (mut at, mut least) = (0, EMPTY);
        for (place, found) in made[..count - 1].iter().enumerate() {
            (at, least) = if *found < least {
                (place, *found)
            } else {
                (at, least)
            };
        }
        if least == EMPTY {
            break;
        }
        symbols[at] = least;
        symbols.copy_within(at + 2..count, at + 1);
        made.copy_within(at + 1..count - 1, at);
        count -= 1;
        made[at] = EMPTY;
        if at + 1 < count {
            made[at] = pairs.pair(symbols[at], symbols[at + 1]);
        }
        if at > 0 {
            made[at - 1] = pairs.pair(symbols[at - 1], symbols[at]);
        }
    }
    count
}

/// [`merge_few`] for any number of symbols: those in `work`, which are left as the
/// vocabulary's ids of what they merge into.
fn merge_long<P: Pairs>(pairs: &P, work: &mut Work) {
    let Work {
        symbols,
        before,
        after,
        made,
        first,
        due,
    } = work;
    let len = symbols.len() as u32;
    // The symbols as a list: a merged-away symbol is [`EMPTY`], and its neighbours skip it.
    before.clear();
    before.extend((0..len).map(|at| at.wrapping_sub(1)));
    after.clear();
    after.extend(1..=len);
    // What each symbol and the one after it make, as they are now. A pair that is due is
    // what it makes and then its place, so the lowest is the next merge; the pairs the word
    // starts with are sorted once and read in turn, and only those merging makes are
    // heaped.
    made.clear();
    made.resize(len as usize, EMPTY);
    first.clear();
    due.clear();
    for at in 0..len as usize - 1 {
        made[at] = pairs.pair(symbols[at], symbols[at + 1]);
        if made[at] != EMPTY {
            first.push((made[at] as u64) << 32 | at as u64);
        }
    }
    first.sort_unstable();
    let mut read = 0;
    loop {
        let next = match (first.get(read), due.peek()) {
            (Some(sorted), Some(Reverse(heaped))) if sorted <= heaped => {
                read += 1;
                *sorted
            }
            (Some(sorted), None) => {
                read += 1;
                *sorted
            }
            (_, Some(_)) => due.pop().map_or(0, |Reverse(heaped)| heaped),
            (None, None) => break,
        };
        let (token, at) = ((next >> 32) as u32, next as u32);
        let left = at as usize;
        // A pair that was due may be gone: one of its symbols merged since.
        if symbols[left] == EMPTY || made[left] != token {
            continue;
        }
        let right = after[left] as usize;
        symbols[left] = token;
        symbols[right] = EMPTY;
        let next = after[right];
        after[left] = next;
        made[left] = EMPTY;
        if next < len {
            before[next as usize] = at;
            made[left] = pairs.pair(symbols[left], symbols[next as usize]);
            if made[left] != EMPTY {
                due.push(Reverse((made[left] as u64) << 32 | at as u64));
            }
        }
        let previous = before[left];
        if previous != EMPTY {
            let to = previous as usize;
            made[to] = pairs.pair(symbols[to], symbols[left]);
            if made[to] != EMPTY {
                due.push(Reverse((made[to] as u64) << 32 | previous as u64));
            }
        }
    }
    symbols.retain_mut(|symbol| {
        let merged = *symbol != EMPTY;
        if merged {
            *symbol = pairs.unmap(*symbol);
        }
        merged
    });
}

/// Every token of one to sixteen bytes by its bytes, laid out by the compiler so that each
/// is in a place of its own that its bytes say: a word is the token in its place, or is no
/// token, and one place is read to know.
///
/// The compiler has every token there is, so it chooses, for each of `1 << buckets` groups
/// of them, the number that sends that group's tokens to places no other token has
/// ([`Self::place`]). A place is three `u64`s: a token as [`key_near`] reads it, and then its
/// id, a bit that says the token is what its own text merges into, and its length.
#[derive(Clone, Copy)]
pub struct Single {
    pub slots: &'static [u8],
    /// The number of each group, a `u16`.
    pub moves: &'static [u8],
    pub buckets: u32,
    /// What the hash is mixed with: the compiler's choice too, a different one if two tokens
    /// would be one to this.
    pub seed: u64,
}

impl Single {
    /// The hash a token is placed by.
    #[inline(always)]
    pub fn hash(key: [u64; 2], len: usize, seed: u64) -> u64 {
        let first = (key[0] ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let second = (key[1] ^ (len as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
            .wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        (first ^ second.rotate_left(27)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
    }

    /// The group of the token that hashes to `hash`.
    #[inline(always)]
    pub fn bucket(hash: u64, buckets: u32) -> usize {
        (hash >> (64 - buckets)) as usize
    }

    /// The place, of `places`, of the token that hashes to `hash` in a group whose number is
    /// `moved`.
    #[inline(always)]
    pub fn place(hash: u64, moved: u16, places: usize) -> usize {
        let mixed = (hash ^ (moved as u64).wrapping_mul(0xA24B_AED4_963E_E407))
            .wrapping_mul(0x9FB2_1C65_1E98_DF25);
        (((mixed >> 32) * places as u64) >> 32) as usize
    }

    /// The id of the token that is the word of `key` and `len` bytes, and whether its text
    /// merges into it.
    #[inline(always)]
    pub fn find(&self, key: [u64; 2], len: usize) -> Option<(u32, bool)> {
        let hash = Self::hash(key, len, self.seed);
        let moved = self
            .moves
            .get(Self::bucket(hash, self.buckets) * 2..)?
            .first_chunk::<2>()?;
        let at = Self::place(hash, u16::from_le_bytes(*moved), self.slots.len() / 24);
        let slot = self.slots.get(at * 24..)?.first_chunk::<24>()?;
        let part = |part: usize| {
            let b = &slot[part * 8..part * 8 + 8];
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        };
        ((part(0) ^ key[0]) | (part(1) ^ key[1]) | ((part(2) >> 32) ^ len as u64) == 0)
            .then(|| (part(2) as u32 & !(1 << 31), part(2) >> 31 & 1 == 1))
    }
}
