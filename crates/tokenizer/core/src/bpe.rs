// SPDX-License-Identifier: Apache-2.0
//! Byte-pair encoding: a `tokenizer.json`'s `"model": {"type": "BPE"}`.
//!
//! A word starts as its atoms (its bytes, or its characters) and is merged pair by pair: of all
//! the adjacent pairs the merge list names, the one named first is merged, leftmost first, until
//! none is left. That is the whole algorithm, and the only thing that varies is how the next pair
//! is found: by looking, in a short word, and from a heap in a long one.

use bitcannon::Span;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::data::{Bits, EMPTY, Lookup, U32s, pair_place, slot};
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
    /// that would join part of it to the byte `before` it or the byte after it ranks later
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

/// A word no longer than this is remembered.
const KEPT: usize = 24;
/// A word of no more tokens than this is remembered.
const KEPT_IDS: usize = 23;
/// How many words are remembered, a power of two.
const REMEMBERED: usize = 1 << 15;

/// A word and its tokens: the word as its [`key`], then its tokens two to a part, and how many
/// there are where a twenty-fourth would be. The word is all of its bytes, and its length: a
/// word is found here when it is this word, never when it only hashes like it.
///
/// All zeros is no word, so that the memory is asked for as zeros: the system hands out such
/// memory a page at a time, as each page is first touched, and a text of ten words pays for
/// ten places and not for all of them.
type Remembered = [u64; 16];

#[inline(always)]
fn eight(bytes: &[u8], at: usize) -> u64 {
    let b = &bytes[at..at + 8];
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// A word of 1 to [`KEPT`] bytes as [`Remembered::word`]: its bytes, zeros after them, and
/// then its length and its tag. Two words with one key are one word.
#[inline(always)]
fn key(word: &[u8], tag: u8) -> [u64; 4] {
    let mut bytes = [0u8; KEPT];
    bytes[..word.len()].copy_from_slice(word);
    [
        eight(&bytes, 0),
        eight(&bytes, 8),
        eight(&bytes, 16),
        word.len() as u64 | (tag as u64) << 8,
    ]
}

/// The first `bytes` (8 at the most) of eight.
#[inline(always)]
fn first(bytes: usize, of: u64) -> u64 {
    of & FIRST[bytes & 15]
}

/// What keeps the first so many bytes of eight, read from a table so that no step is taken
/// or not by how many they are.
const FIRST: [u64; 16] = {
    let mut first = [0; 16];
    let mut bytes = 1;
    while bytes <= 8 {
        first[bytes] = u64::MAX >> (64 - 8 * bytes);
        bytes += 1;
    }
    first
};

/// [`key`] for a word of 1 to 16 bytes that is `len` bytes at `at` in a text with 16 bytes to
/// read from there: the same key, with no step that depends on how long the word is.
#[inline(always)]
fn key_in(text: &[u8], at: usize, len: usize, tag: u8) -> [u64; 4] {
    [
        first(len.min(8), eight(text, at)),
        first(len.saturating_sub(8), eight(text, at + 8)),
        0,
        len as u64 | (tag as u64) << 8,
    ]
}

/// Where a key is kept, and its mark there, which is never zero. One multiplication: a word
/// is found by its bytes, so two words that land in one place cost a merge and never an answer.
#[inline(always)]
fn place(key: &[u64; 4]) -> (usize, u8) {
    let mixed = key[0] ^ key[1].rotate_left(29) ^ key[2].rotate_left(47) ^ key[3] << 40;
    let hash = mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (
        (hash >> 40) as usize & (REMEMBERED - 1),
        (hash >> 57) as u8 + 1,
    )
}

/// Where a longer word is kept, and its mark there, which is never zero.
#[inline(always)]
fn long_place(word: &[u8]) -> (usize, u8) {
    let hash = crate::data::hash_bytes(word);
    (slot(hash, REMEMBERED_LONG), (hash & 0x7F) as u8 + 1)
}

/// A word of no more than [`SHORT_WORD`] bytes that is several tokens, [`SHORT_IDS`] at the
/// most: its bytes in two parts, the second with its length and tag in its last byte, then its
/// tokens, and how many there are where a twelfth would be. One line of the cache, so a word
/// is asked after, answered and remembered in the one line. A word that is one token is not
/// here: the tables the macro wrote know it ([`Tables::words`]).
type Short = [u64; 8];
const SHORT_WORD: usize = 15;
const SHORT_IDS: usize = 11;
/// How many short words are remembered, a power of two.
const SHORTS: usize = 1 << 16;
/// How many ids [`Bpe::tokenize_parts`] makes room for at once.
const AHEAD: usize = 128;

/// A short word of `text` as it is kept, and where: its bytes, zeros after them, and then its
/// length and its tag.
#[inline(always)]
pub fn short_key(text: &[u8], at: usize, len: usize, tag: u8) -> ([u64; 2], usize) {
    let key = [
        first(len.min(8), eight(text, at)),
        first(len.saturating_sub(8), eight(text, at + 8)) | (len as u64 | (tag as u64) << 7) << 56,
    ];
    let hash = (key[0] ^ key[1].rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (key, (hash >> 40) as usize & (SHORTS - 1))
}

/// A longer word no longer than this is remembered too.
const KEPT_LONG: usize = 250;
/// A longer word of no more tokens than this is remembered.
const KEPT_LONG_IDS: usize = 63;
/// How many longer words are remembered, a power of two.
const REMEMBERED_LONG: usize = 1 << 12;
/// The bytes a longer word is remembered in: its length in two, its tag, how many tokens it
/// has, its bytes, and from [`LONG_IDS`] its tokens. All zeros is no word, as in [`Remembered`].
const LONG: usize = 512;
const LONG_WORD: usize = 4;
const LONG_IDS: usize = LONG - 4 * KEPT_LONG_IDS;

/// What a model needs between two words, kept so one text allocates it once: the word being
/// merged, and the words it has merged before with their tokens.
#[derive(Default)]
pub struct Scratch {
    short: Vec<Short>,
    /// A byte for each of the short words: zero where none is, and else the mark of the one
    /// there ([`Words::mark`]). A word not seen before is known not to be there by this byte,
    /// which is near, and the word's place, which is not, is left unread.
    marks: Vec<u8>,
    remembered: Vec<Remembered>,
    /// A byte for each of [`Self::remembered`], as [`Self::marks`] is of the short words.
    kept_marks: Vec<u8>,
    remembered_long: Vec<u8>,
    /// A byte for each of [`Self::remembered_long`].
    long_marks: Vec<u8>,
    longer: Longer,
    /// Whose words are remembered: where that model and its tables are.
    of: [usize; 4],
    symbols: Vec<u32>,
    before: Vec<u32>,
    after: Vec<u32>,
    ranks: Vec<u32>,
    first: Vec<u64>,
    due: BinaryHeap<Reverse<u64>>,
}

/// The words longer than [`KEPT_LONG`] that are remembered: where each one's bytes and
/// tokens are, its length and how many tokens, and then those, one word after another.
#[derive(Default)]
struct Longer {
    places: Vec<[u32; 4]>,
    text: Vec<u8>,
    ids: Vec<u32>,
}

/// How many words longer than [`KEPT_LONG`] are remembered, the longest that is, and how many
/// bytes they are between them.
const LONGER: usize = 1 << 10;
const LONGER_WORD: usize = 1 << 20;
const LONGER_TEXT: usize = 1 << 23;

/// The tag of a word that is part of a longer one.
const PART: u8 = 1;

/// The tag of a whole word longer than [`KEPT`].
const WHOLE: u8 = 2;

/// A word no longer than this finds its next merge by looking at every pair.
const SHORT: usize = 24;

/// What one model is: its atoms and its tables. The macro writes a type whose every answer is
/// a constant, and the merging below is compiled around them; the macro itself, which merges
/// while it builds those tables, answers from what it has built so far ([`Built`]).
pub trait Tables {
    type Atoms: Atoms;
    fn atoms(&self) -> &Self::Atoms;
    /// Token bytes to id, for a whole word and for a character.
    fn vocab(&self) -> Lookup;
    /// The ids whose own text merges back into that one id: a word that is such a token is that
    /// token, with no merging to do. The macro proves each bit by merging the token's text.
    fn whole(&self) -> Bits;
    /// The merge list, as the macro laid it out for this grammar.
    fn merges(&self) -> Merges;
    /// `ignore_merges`: a word that is a token is that token, whatever its text merges into.
    fn ignore_merges(&self) -> bool;
    /// How many bytes the longest token is: a longer word is no token, and is not looked up.
    fn longest(&self) -> usize;
    /// The tokens of one to fifteen bytes, by their bytes.
    fn words(&self) -> Words;
    /// Where a merge can happen: a bit for each end of a left token and start of a right one
    /// that the merge list joins ([`byte_seam`], [`char_seam`]). Between two symbols whose bit
    /// is clear no merge ever reaches, so a word merges as its two halves do.
    fn seams(&self) -> Bits;
}

/// A model's tables while the macro builds them: enough to [`Bpe::merge`] with.
pub struct Built<A> {
    pub atoms: A,
    pub vocab: Lookup,
    pub merges: Merges,
}

impl<A: Atoms> Tables for Built<A> {
    type Atoms = A;
    fn atoms(&self) -> &A {
        &self.atoms
    }
    fn vocab(&self) -> Lookup {
        self.vocab
    }
    fn whole(&self) -> Bits {
        Bits(&[])
    }
    fn merges(&self) -> Merges {
        self.merges
    }
    fn ignore_merges(&self) -> bool {
        false
    }
    fn longest(&self) -> usize {
        usize::MAX
    }
    fn words(&self) -> Words {
        Words(&[], &[])
    }
    fn seams(&self) -> Bits {
        Bits(&[])
    }
}

/// The merge list of one grammar, as the macro laid it out.
///
/// The model merges in numbers of its own: the tokens in the order the merge list first has a
/// use for them, so that the pairs a text is full of are pairs of small numbers. Those are read
/// from a grid, one read each. Every other pair is in a table of slots, a pair and its rank
/// packed into one `u64` by how many bits this grammar's numbers need, with a byte beside each
/// slot that says, for most pairs that are no merge, that the slot need not be read.
#[derive(Clone, Copy)]
pub struct Merges {
    /// The side of the grid: a pair of two tokens numbered below it is read there, at
    /// `left * side + right`, its rank or [`EMPTY`].
    pub side: u32,
    pub grid: U32s,
    /// A byte for each slot: zero for a free one, and else [`pair_place`]'s mark of its pair.
    pub marks: &'static [u8],
    /// `left | right << id_bits | rank << 2 * id_bits`, as many slots as a power of two.
    pub slots: &'static [u8],
    pub id_bits: u32,
    /// The token each merge makes, by rank, in the model's numbers.
    pub made: U32s,
    /// The vocabulary's id of each of the model's numbers.
    pub unmap: U32s,
}

impl Merges {
    /// The rank of the merge of `left` and `right`, which is its place in the merge list, or
    /// [`EMPTY`] if they do not merge.
    #[inline(always)]
    pub fn rank(&self, left: u32, right: u32) -> u32 {
        if (left | right) < self.side {
            let at = (left * self.side + right) as usize * 4;
            return match self
                .grid
                .0
                .get(at..)
                .and_then(|cell| cell.first_chunk::<4>())
            {
                Some(cell) => u32::from_le_bytes(*cell),
                None => EMPTY,
            };
        }
        let Some(last) = self.marks.len().checked_sub(1) else {
            return EMPTY;
        };
        let (place, mark) = pair_place(left, right);
        let key = left as u64 | (right as u64) << self.id_bits;
        let mut at = place & last;
        loop {
            match self.marks.get(at) {
                None | Some(0) => return EMPTY,
                Some(other) if *other != mark => {}
                _ => {
                    let slot = self.slots.get(at * 8..).and_then(|slot| slot.first_chunk());
                    let Some(slot) = slot else {
                        return EMPTY;
                    };
                    let slot = u64::from_le_bytes(*slot);
                    if slot & ((1 << (2 * self.id_bits)) - 1) == key {
                        return (slot >> (2 * self.id_bits)) as u32;
                    }
                }
            }
            at = (at + 1) & last;
        }
    }
}

/// Every token of one to fifteen bytes by its bytes, as the macro lays them out: slots of
/// three `u64`s, a token as a word of text is read ([`short_key`]) and then its id, with the
/// top bit of the id's half set if the token is what its own text merges into. A token is
/// found in the slot its bytes say or in one soon after; a slot of length zero ends the
/// looking.
#[derive(Clone, Copy)]
pub struct Words(pub &'static [u8], pub &'static [u8]);

impl Words {
    /// Where the word of `key` is looked for first, before the table's size is taken of it.
    #[inline(always)]
    pub fn place(key: [u64; 2]) -> usize {
        ((key[0] ^ key[1].rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    /// The id of the token that is the word of `key`, and whether its text merges into it.
    #[inline(always)]
    pub fn find(&self, (key, _): ([u64; 2], usize)) -> Option<(u32, bool)> {
        let last = (self.0.len() / 24).checked_sub(1)?;
        let mut at = Self::place(key) & last;
        let mark = Self::mark(key);
        loop {
            match self.1.get(at) {
                Some(0) => return None,
                Some(other) if *other != mark => {
                    at = (at + 1) & last;
                    continue;
                }
                _ => {}
            }
            let slot = self.0[at * 24..].first_chunk::<24>()?;
            let part = |part: usize| {
                let b = &slot[part * 8..part * 8 + 8];
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            };
            if part(1) == key[1] && part(0) == key[0] {
                return Some((part(2) as u32 & !(1 << 31), part(2) >> 31 & 1 == 1));
            }
            if part(1) == 0 {
                return None;
            }
            at = (at + 1) & last;
        }
    }

    /// The mark of the word of `key` in the table's second part, which has a byte for each
    /// slot: zero for an empty one. A word is in no slot whose mark is not its own, so most
    /// words that are no token are known without their slot being read.
    #[inline(always)]
    pub fn mark(key: [u64; 2]) -> u8 {
        ((key[0] ^ key[1].rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as u8 + 1
    }
}

/// The model of the tables `T`.
pub struct Bpe<T>(pub T);

impl<T: Tables> Bpe<T> {
    /// Ready `scratch` for a text by this model. What one model remembers is nothing to
    /// another: a scratch that last served another forgets.
    #[inline]
    pub fn begin(&self, scratch: &mut Scratch) {
        let of = [
            std::ptr::from_ref(self.0.atoms()).addr(),
            self.0.vocab().slots.0.as_ptr().addr(),
            self.0.vocab().pieces.pool.as_ptr().addr(),
            self.0.merges().made.0.as_ptr().addr(),
        ];
        if scratch.of != of {
            scratch.of = of;
            scratch.remembered.fill([0; 16]);
            scratch.kept_marks.fill(0);
            scratch.short.fill([0; 8]);
            scratch.marks.fill(0);
            scratch.remembered_long.fill(0);
            scratch.long_marks.fill(0);
            scratch.longer.places.clear();
        }
        if scratch.remembered.is_empty() {
            scratch.remembered = vec![[0; 16]; REMEMBERED];
            scratch.kept_marks = vec![0; REMEMBERED];
            scratch.short = vec![[0; 8]; SHORTS];
            scratch.marks = vec![0; SHORTS];
        }
    }

    /// [`Self::tokenize`] the words of `text` that start at `from` and end, one after another,
    /// `from` and each of `ends`, after [`Self::begin`].
    ///
    /// A word found among the short words is written where the ids end, which is counted here
    /// and not by `ids`, whose length is then not read and written again for every word.
    #[inline]
    pub fn tokenize_parts(
        &self,
        text: &str,
        from: usize,
        ends: &[Span],
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let ends = ends.iter().map(|span| from + span.end as usize);
        self.parts(text.as_bytes(), from, ends, (0, EMPTY, 0), scratch, ids)
    }

    /// [`Self::tokenize`] the words of `text` that end at each byte from `base` on that has
    /// its bit in `starts`, the first of them starting at `from`, after [`Self::begin`].
    #[inline]
    pub fn tokenize_between(
        &self,
        text: &str,
        (from, base): (usize, usize),
        mut starts: u64,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let ends = std::iter::from_fn(|| {
            let end = (starts != 0).then(|| base + starts.trailing_zeros() as usize);
            starts &= starts.wrapping_sub(1);
            end
        });
        self.parts(text.as_bytes(), from, ends, (0, EMPTY, 0), scratch, ids)
    }

    /// The tokens of the words of `bytes` that start at `from` and end, one after another,
    /// `from` and each of `ends`.
    #[inline(always)]
    fn parts(
        &self,
        bytes: &[u8],
        from: usize,
        ends: impl Iterator<Item = usize>,
        (tag, fused, start): (u8, u32, usize),
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let kept_as = if self.0.ignore_merges() { tag } else { 0 };
        let (mut at, mut found) = (from, ids.len());
        for end in ends {
            let len = end.saturating_sub(at);
            if (1..=SHORT_WORD).contains(&len) && at + 16 <= bytes.len() {
                // A word that is one token is known to the tables the macro wrote: it is
                // found there, and nothing of it is remembered. What is remembered is what
                // had to be worked out, the words of several tokens.
                let token = match self.0.words().find(short_key(bytes, at, len, 0)) {
                    Some((id, whole)) if whole || (self.0.ignore_merges() && tag == 0) => id,
                    _ => EMPTY,
                };
                if token != EMPTY && token != fused {
                    if ids.len() <= found {
                        ids.resize(found + AHEAD, 0);
                    }
                    ids[found] = token;
                    found += 1;
                    at = end;
                    continue;
                }
                let (key, place) = short_key(bytes, at, len, kept_as);
                if token == EMPTY
                    && scratch.marks.get(place) == Some(&Words::mark(key))
                    && let Some(kept) = scratch.short.get(place)
                    && (kept[0] ^ key[0]) | (kept[1] ^ key[1]) == 0
                    && kept[2] as u32 != fused
                {
                    if ids.len() < found + SHORT_IDS + 1 {
                        ids.resize(found + AHEAD, 0);
                    }
                    for (to, two) in ids[found..found + SHORT_IDS + 1]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&kept[2..])
                    {
                        *to = [*two as u32, (*two >> 32) as u32];
                    }
                    found += (kept[7] >> 32) as usize;
                    at = end;
                    continue;
                }
                ids.truncate(found);
                self.short_apart(bytes, at..end, token, (kept_as, key, place), scratch, ids);
                // An unknown character that ends one part and one that starts the next are one
                // run.
                if found > start && ids.get(found) == Some(&fused) && ids[found - 1] == fused {
                    ids.remove(found);
                }
                found = ids.len();
                at = end;
                continue;
            }
            ids.truncate(found);
            self.word_apart(bytes, at..end.max(at), tag, scratch, ids);
            // An unknown character that ends one part and one that starts the next are one run.
            if found > start && ids.get(found) == Some(&fused) && ids[found - 1] == fused {
                ids.remove(found);
            }
            found = ids.len();
            at = end;
        }
        ids.truncate(found);
    }

    /// [`Self::word`], for a word [`Self::tokenize_parts`] did not find.
    #[inline(never)]
    fn word_apart(
        &self,
        text: &[u8],
        word: std::ops::Range<usize>,
        tag: u8,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        if tag == 0 {
            self.word(text, word.start, word.len(), scratch, ids)
        } else {
            self.recall(text, word.start, word.len(), tag, scratch, ids)
        }
    }

    /// The tokens of one word.
    #[inline]
    pub fn tokenize(&self, word: &str, scratch: &mut Scratch, ids: &mut Vec<u32>) {
        self.begin(scratch);
        self.word(word.as_bytes(), 0, word.len(), scratch, ids);
    }

    /// [`Self::tokenize`] a word of `text`, after [`Self::begin`]. Where the word lies in the
    /// text, it is read there, which is quicker than reading it alone.
    #[inline(always)]
    pub fn tokenize_in(&self, text: &str, word: &str, scratch: &mut Scratch, ids: &mut Vec<u32>) {
        let (text, word) = (text.as_bytes(), word.as_bytes());
        let at = word.as_ptr().addr().wrapping_sub(text.as_ptr().addr());
        // `len` bytes at `at` of the text are at the word's own address: they are the word.
        match at.checked_add(word.len()) {
            Some(end) if end <= text.len() => self.word(text, at, word.len(), scratch, ids),
            _ => self.word(word, 0, word.len(), scratch, ids),
        }
    }

    /// [`Self::tokenize`] the word that is `text[from..to]`, after [`Self::begin`].
    #[inline(always)]
    pub fn tokenize_part(
        &self,
        text: &str,
        from: usize,
        to: usize,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        debug_assert!(text.is_char_boundary(from) && text.is_char_boundary(to));
        self.word(text.as_bytes(), from, to.saturating_sub(from), scratch, ids)
    }

    /// The tokens of the word that is `len` bytes at `at` of `text`.
    #[inline(always)]
    fn word(&self, text: &[u8], at: usize, len: usize, scratch: &mut Scratch, ids: &mut Vec<u32>) {
        if len <= KEPT {
            self.recall(text, at, len, 0, scratch, ids)
        } else {
            self.long_word(&text[at..at + len], scratch, ids)
        }
    }

    /// The tokens of a word longer than [`KEPT`], from memory if it is one that is remembered
    /// and has been seen: such a word is long in bytes more often than in characters.
    #[cold]
    #[inline(never)]
    fn long_word(&self, word: &[u8], scratch: &mut Scratch, ids: &mut Vec<u32>) {
        if word.len() > KEPT_LONG {
            return self.longer_word(word, scratch, ids);
        }
        if self.said_long(word, WHOLE, scratch, ids) {
            return;
        }
        let before = ids.len();
        self.cut_word(word, scratch, ids);
        Self::keep_long(word, WHOLE, &ids[before..], scratch);
    }

    /// Whether `word`, of no more than [`KEPT_LONG`] bytes, is among the longer words under
    /// `tag`: its tokens are then added to `ids`.
    fn said_long(&self, word: &[u8], tag: u8, scratch: &mut Scratch, ids: &mut Vec<u32>) -> bool {
        if scratch.remembered_long.is_empty() {
            scratch.remembered_long = vec![0; REMEMBERED_LONG * LONG];
            scratch.long_marks = vec![0; REMEMBERED_LONG];
        }
        let (place, mark) = long_place(word);
        if scratch.long_marks.get(place) != Some(&mark) {
            return false;
        }
        let kept = &scratch.remembered_long[place * LONG..(place + 1) * LONG];
        let len = [word.len() as u8, (word.len() >> 8) as u8, tag];
        let said = kept[..3] == len && kept[LONG_WORD..LONG_WORD + word.len()] == *word;
        if said {
            let tokens = kept[LONG_IDS..LONG_IDS + 4 * kept[3] as usize]
                .as_chunks::<4>()
                .0;
            ids.extend(tokens.iter().map(|token| u32::from_le_bytes(*token)));
        }
        said
    }

    /// Remembers among the longer words that `word`, of no more than [`KEPT_LONG`] bytes, is
    /// the tokens `found` under `tag`, if they are few enough. After [`Self::said_long`].
    fn keep_long(word: &[u8], tag: u8, found: &[u32], scratch: &mut Scratch) {
        let (place, mark) = long_place(word);
        if found.len() > KEPT_LONG_IDS || scratch.long_marks.len() <= place {
            return;
        }
        scratch.long_marks[place] = mark;
        let kept = &mut scratch.remembered_long[place * LONG..(place + 1) * LONG];
        kept[..3].copy_from_slice(&[word.len() as u8, (word.len() >> 8) as u8, tag]);
        kept[3] = found.len() as u8;
        kept[LONG_WORD..LONG_WORD + word.len()].copy_from_slice(word);
        for (to, token) in kept[LONG_IDS..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(found)
        {
            *to = token.to_le_bytes();
        }
    }

    /// The tokens of a word longer than [`KEPT_LONG`], from memory if it has been seen: a
    /// text that is one word to its model (a model of characters with nothing to split it),
    /// or a long run of white space, said again as a conversation says its earlier turns
    /// again. It is looked for by its length and a few of its bytes, and is the word
    /// remembered there if all its bytes are that word's.
    fn longer_word(&self, word: &[u8], scratch: &mut Scratch, ids: &mut Vec<u32>) {
        if word.len() > LONGER_WORD {
            return self.cut_word(word, scratch, ids);
        }
        let eight = |at: usize| {
            word[at..]
                .first_chunk::<8>()
                .map_or(0, |b| u64::from_le_bytes(*b))
        };
        let said = (eight(0) ^ word.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ eight(word.len() / 2).wrapping_mul(0xFF51_AFD7_ED55_8CCD)
            ^ eight(word.len() - 8).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let place = (said ^ said >> 29) as usize & (LONGER - 1);
        let longer = &mut scratch.longer;
        if let Some([at, len, tokens, count]) = longer.places.get(place).copied()
            && len as usize == word.len()
            && longer.text[at as usize..at as usize + word.len()] == *word
        {
            let tokens = tokens as usize;
            return ids.extend_from_slice(&longer.ids[tokens..tokens + count as usize]);
        }
        let before = ids.len();
        self.cut_word(word, scratch, ids);
        let (longer, found) = (&mut scratch.longer, &ids[before..]);
        // What is remembered is no more than so much: past that, all of it is forgotten.
        if longer.text.len() + word.len() > LONGER_TEXT || longer.places.is_empty() {
            longer.places.clear();
            longer.places.resize(LONGER, [0; 4]);
            longer.text.clear();
            longer.ids.clear();
        }
        longer.places[place] = [
            longer.text.len() as u32,
            word.len() as u32,
            longer.ids.len() as u32,
            found.len() as u32,
        ];
        longer.text.extend_from_slice(word);
        longer.ids.extend_from_slice(found);
    }

    /// The tokens of a word longer than [`KEPT`], by its parts.
    fn cut_word(&self, word: &[u8], scratch: &mut Scratch, ids: &mut Vec<u32>) {
        if word.len() <= self.0.longest()
            && let Some(id) = self.0.vocab().find(word)
            && (self.0.ignore_merges() || self.0.whole().get(id))
        {
            return ids.push(id);
        }
        // A word of few symbols, as a word of characters of several bytes is, is merged as it is:
        // its parts would be as new as it is.
        if word.len() <= 4 * SHORT && !word.is_ascii() {
            let symbols = &mut scratch.symbols;
            symbols.clear();
            let atoms = self.0.atoms();
            atoms.symbols(&self.0.vocab(), word, &mut |symbol| symbols.push(symbol));
            if scratch.symbols.len() <= SHORT {
                self.merge_short(scratch);
                return ids.extend_from_slice(&scratch.symbols);
            }
        }
        // As the words no merge joins.
        let as_parts = (PART, self.0.atoms().fused(), ids.len());
        let (mut from, mut at) = (0, 0);
        let mut cuts = [0u32; 256];
        while at < word.len() {
            let base = at;
            let found = self
                .0
                .atoms()
                .cuts(&self.0.seams(), word, &mut at, &mut cuts);
            let ends = cuts[..found].iter().map(|cut| base + *cut as usize);
            self.parts(word, from, ends, as_parts, scratch, ids);
            from = cuts[..found]
                .last()
                .map_or(from, |cut| base + *cut as usize);
        }
        self.parts(word, from, [word.len()].into_iter(), as_parts, scratch, ids);
    }

    /// The tokens of the word that is `len` bytes at `at` of `text`, from memory if it has been
    /// seen. A word that is a `PART` of a longer one is merged whatever `ignore_merges` says,
    /// so it is remembered apart.
    #[inline(always)]
    fn recall(
        &self,
        text: &[u8],
        at: usize,
        len: usize,
        tag: u8,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        if len == 0 || len > SHORT_WORD || at + 16 > text.len() {
            return self.recall_kept(text, at, len, tag, scratch, ids);
        }
        let token = match self.0.words().find(short_key(text, at, len, 0)) {
            Some((id, whole)) if whole || (self.0.ignore_merges() && tag == 0) => id,
            _ => EMPTY,
        };
        let tag = if self.0.ignore_merges() { tag } else { 0 };
        let (key, place) = short_key(text, at, len, tag);
        self.short_apart(text, at..at + len, token, (tag, key, place), scratch, ids)
    }

    /// The tokens of a short word that is `token`, if that is one, and else is looked for
    /// among the words that are remembered: from there if it has been seen, and worked out if
    /// not.
    #[inline(always)]
    fn short_apart(
        &self,
        text: &[u8],
        word: std::ops::Range<usize>,
        token: u32,
        (tag, key, place): (u8, [u64; 2], usize),
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        if token != EMPTY {
            return ids.push(token);
        }
        if scratch.marks.get(place) == Some(&Words::mark(key))
            && let Some(kept) = scratch.short.get(place)
            && (kept[0] ^ key[0]) | (kept[1] ^ key[1]) == 0
        {
            let count = (kept[7] >> 32) as usize;
            return ids.extend(
                kept[2..]
                    .iter()
                    .flat_map(|two| [*two as u32, (*two >> 32) as u32])
                    .take(count),
            );
        }
        self.learn_short(text, word, tag, (key, place), scratch, ids)
    }

    /// The tokens of a short word that is no token and not among the short words. It may be
    /// of more tokens than a short word is remembered with, and is then among the others that
    /// are remembered; if it is not, it is merged (every token as short as it is among
    /// [`Tables::words`], which did not know it) and from then on is remembered.
    #[cold]
    #[inline(never)]
    fn learn_short(
        &self,
        text: &[u8],
        word: std::ops::Range<usize>,
        tag: u8,
        (key, place): ([u64; 2], usize),
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let long = key_in(text, word.start, word.len(), tag);
        if Self::said(&long, scratch, ids) {
            return;
        }
        let mut tokens = [EMPTY; SHORT];
        let count = self.work_out(&text[word], &mut tokens);
        ids.extend_from_slice(&tokens[..count]);
        if count > SHORT_IDS {
            return Self::keep(&long, &tokens, count, scratch);
        }
        if let (Some(kept), Some(mark)) =
            (scratch.short.get_mut(place), scratch.marks.get_mut(place))
        {
            tokens[SHORT_IDS] = count as u32;
            let both = |pair: usize| tokens[2 * pair] as u64 | (tokens[2 * pair + 1] as u64) << 32;
            *kept = [
                key[0],
                key[1],
                both(0),
                both(1),
                both(2),
                both(3),
                both(4),
                both(5),
            ];
            *mark = Words::mark(key);
        }
    }

    /// Whether the word of `key` is remembered: its tokens are then added to `ids`. A word
    /// not seen before is told so by its mark, and its place is not read.
    #[inline(always)]
    fn said(key: &[u64; 4], scratch: &Scratch, ids: &mut Vec<u32>) -> bool {
        let (place, mark) = place(key);
        if scratch.kept_marks.get(place) == Some(&mark)
            && let Some(kept) = scratch.remembered.get(place)
            && kept[..4] == *key
        {
            let count = (kept[15] >> 32) as usize;
            let tokens = kept[4..].iter();
            ids.extend(
                tokens
                    .flat_map(|two| [*two as u32, (*two >> 32) as u32])
                    .take(count),
            );
            return true;
        }
        false
    }

    /// Remembers that the word of `key` is the first `count` of `tokens`, if they are few
    /// enough.
    fn keep(key: &[u64; 4], tokens: &[u32; SHORT], count: usize, scratch: &mut Scratch) {
        let (place, mark) = place(key);
        if let (Some(kept), Some(at), true) = (
            scratch.remembered.get_mut(place),
            scratch.kept_marks.get_mut(place),
            count <= KEPT_IDS,
        ) {
            kept[..4].copy_from_slice(key);
            for (to, two) in kept[4..].iter_mut().zip(tokens.as_chunks::<2>().0) {
                *to = two[0] as u64 | (two[1] as u64) << 32;
            }
            kept[15] = kept[15] & 0xFFFF_FFFF | (count as u64) << 32;
            *at = mark;
        }
    }

    /// [`Self::recall`] for a word that is not short, or is at the end of its text.
    #[inline]
    fn recall_kept(
        &self,
        text: &[u8],
        at: usize,
        len: usize,
        tag: u8,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        if len == 0 {
            return;
        }
        let bytes = &text[at..at + len];
        if len > KEPT {
            return self.recall_long(bytes, tag, scratch, ids);
        }
        let kept_as = if self.0.ignore_merges() { tag } else { 0 };
        let key = if len <= 16 && at + 16 <= text.len() {
            key_in(text, at, len, kept_as)
        } else {
            key(bytes, kept_as)
        };
        if !Self::said(&key, scratch, ids) {
            self.learn(bytes, &key, tag, scratch, ids)
        }
    }

    /// The tokens of a word that is not remembered, which then is. Apart from
    /// [`Self::recall`], so that a word that is remembered pays for none of this.
    #[cold]
    #[inline(never)]
    fn learn(
        &self,
        bytes: &[u8],
        key: &[u64; 4],
        tag: u8,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let mut tokens = [EMPTY; SHORT];
        let count = match self.0.vocab().find(bytes) {
            Some(id) if (self.0.ignore_merges() && tag == 0) || self.0.whole().get(id) => {
                tokens[0] = id;
                1
            }
            _ => self.work_out(bytes, &mut tokens),
        };
        ids.extend_from_slice(&tokens[..count]);
        Self::keep(key, &tokens, count, scratch);
    }

    /// [`Self::recall`] for a word longer than [`KEPT`], which is only ever part of a word: a
    /// whole one that long is cut first.
    #[cold]
    #[inline(never)]
    fn recall_long(&self, bytes: &[u8], tag: u8, scratch: &mut Scratch, ids: &mut Vec<u32>) {
        if bytes.len() > KEPT_LONG {
            self.merge(bytes, scratch);
            return ids.extend_from_slice(&scratch.symbols);
        }
        if self.said_long(bytes, tag, scratch, ids) {
            return;
        }
        self.merge(bytes, scratch);
        ids.extend_from_slice(&scratch.symbols);
        let found = std::mem::take(&mut scratch.symbols);
        Self::keep_long(bytes, tag, &found, scratch);
        scratch.symbols = found;
    }

    /// The tokens of a word of no more than [`SHORT`] bytes, by merging alone: into `tokens`,
    /// and how many. A word is no more symbols than it is bytes.
    #[inline]
    fn work_out(&self, word: &[u8], tokens: &mut [u32; SHORT]) -> usize {
        let mut count = 0;
        self.0
            .atoms()
            .symbols(&self.0.vocab(), word, &mut |symbol| {
                if let Some(to) = tokens.get_mut(count) {
                    *to = symbol;
                    count += 1;
                }
            });
        let count = self.merge_few(tokens, count);
        let merges = self.0.merges();
        for token in &mut tokens[..count] {
            *token = merges.unmap.get(*token as usize);
        }
        count
    }

    /// The tokens of one word by merging alone, left in `scratch`: what [`Self::tokenize`] does
    /// for a word that is not known to be a token, and what the macro proves `whole` with.
    pub fn merge<'s>(&self, word: &[u8], scratch: &'s mut Scratch) -> &'s [u32] {
        let symbols = &mut scratch.symbols;
        symbols.clear();
        let atoms = self.0.atoms();
        atoms.symbols(&self.0.vocab(), word, &mut |symbol| symbols.push(symbol));
        if scratch.symbols.len() <= SHORT {
            self.merge_short(scratch);
        } else {
            self.merge_long(scratch);
        }
        &scratch.symbols
    }

    /// Merges the symbols in `scratch`, which are few, and leaves the vocabulary's ids of what
    /// they merge into.
    fn merge_short(&self, scratch: &mut Scratch) {
        let mut tokens = [EMPTY; SHORT];
        let count = scratch.symbols.len();
        tokens[..count].copy_from_slice(&scratch.symbols);
        let count = self.merge_few(&mut tokens, count);
        let unmap = self.0.merges().unmap;
        scratch.symbols.clear();
        let merged = tokens[..count].iter();
        scratch
            .symbols
            .extend(merged.map(|symbol| unmap.get(*symbol as usize)));
    }

    /// Merges the first `count` of `symbols` where they are, and says how many they then are.
    /// The lowest merge is found by looking at every pair, which few symbols make quick.
    #[inline]
    fn merge_few(&self, symbols: &mut [u32; SHORT], mut count: usize) -> usize {
        let merges = self.0.merges();
        let mut ranks = [EMPTY; SHORT];
        for at in 1..count {
            ranks[at - 1] = merges.rank(symbols[at - 1], symbols[at]);
        }
        while count > 1 {
            // The lowest rank, and of equals the leftmost.
            let (mut at, mut rank) = (0, EMPTY);
            for (place, found) in ranks[..count - 1].iter().enumerate() {
                (at, rank) = if *found < rank {
                    (place, *found)
                } else {
                    (at, rank)
                };
            }
            if rank == EMPTY {
                break;
            }
            symbols[at] = merges.made.get(rank as usize);
            symbols.copy_within(at + 2..count, at + 1);
            ranks.copy_within(at + 1..count - 1, at);
            count -= 1;
            ranks[at] = EMPTY;
            if at + 1 < count {
                ranks[at] = merges.rank(symbols[at], symbols[at + 1]);
            }
            if at > 0 {
                ranks[at - 1] = merges.rank(symbols[at - 1], symbols[at]);
            }
        }
        count
    }

    /// [`Self::merge_short`] for any number of symbols.
    fn merge_long(&self, scratch: &mut Scratch) {
        let Scratch {
            symbols,
            before,
            after,
            ranks,
            first,
            due,
            ..
        } = scratch;
        let merges = self.0.merges();
        let len = symbols.len() as u32;
        // The symbols as a list: a merged-away symbol is [`EMPTY`], and its neighbours skip it.
        before.clear();
        before.extend((0..len).map(|at| at.wrapping_sub(1)));
        after.clear();
        after.extend(1..=len);
        // The merge of each symbol and the one after it, as they are now. A pair that is due
        // is its rank and then its place, so the lowest is the next merge; the pairs the word
        // starts with are sorted once and read in turn, and only those merging makes are
        // heaped.
        ranks.clear();
        ranks.resize(len as usize, EMPTY);
        first.clear();
        due.clear();
        for at in 0..len as usize - 1 {
            ranks[at] = merges.rank(symbols[at], symbols[at + 1]);
            if ranks[at] != EMPTY {
                first.push((ranks[at] as u64) << 32 | at as u64);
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
            let (rank, at) = ((next >> 32) as u32, next as u32);
            let left = at as usize;
            // A pair that was due may be gone: one of its symbols merged since.
            if symbols[left] == EMPTY || ranks[left] != rank {
                continue;
            }
            let right = after[left] as usize;
            symbols[left] = merges.made.get(rank as usize);
            symbols[right] = EMPTY;
            let next = after[right];
            after[left] = next;
            ranks[left] = EMPTY;
            if next < len {
                before[next as usize] = at;
                ranks[left] = merges.rank(symbols[left], symbols[next as usize]);
                if ranks[left] != EMPTY {
                    due.push(Reverse((ranks[left] as u64) << 32 | at as u64));
                }
            }
            let previous = before[left];
            if previous != EMPTY {
                let to = previous as usize;
                ranks[to] = merges.rank(symbols[to], symbols[left]);
                if ranks[to] != EMPTY {
                    due.push(Reverse((ranks[to] as u64) << 32 | previous as u64));
                }
            }
        }
        symbols.retain_mut(|symbol| {
            let merged = *symbol != EMPTY;
            if merged {
                *symbol = merges.unmap.get(*symbol as usize);
            }
            merged
        });
    }
}
