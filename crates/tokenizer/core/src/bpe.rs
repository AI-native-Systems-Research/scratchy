// SPDX-License-Identifier: Apache-2.0
//! Byte-pair encoding: a `tokenizer.json`'s `"model": {"type": "BPE"}`.
//!
//! A word starts as its atoms (its bytes, or its characters) and is merged pair by pair: of
//! all the adjacent pairs the merge list names, the one named first is merged, leftmost first,
//! until none is left. That is the whole algorithm, and [`Bpe`] is it, written once.
//!
//! A grammar is a type, [`Grammar`], which the macro writes: everything the file says is a
//! constant of it. So `Bpe<G>` is compiled for each grammar, by rustc, with that grammar's
//! constants in it.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::marker::PhantomData;

use crate::Model;
use crate::data::{U32s, held};
use crate::keyed::{Characters, Joins, NUMBER, Pairs, Words, character, mixed};
use crate::kind::{Ascii, Ask, Each, Kind, Whole};
use crate::pre::Known;
use crate::search::Tokens;
use crate::units::{Number, TokenId, Written};

/// One grammar: a vocabulary and a merge list.
///
/// Merging knows a token by a number, which is not its id: of two tokens merges make, the one
/// with the lower number is made by the merge named first.
pub trait Grammar: 'static {
    /// What a word is made of: [`crate::pre::Bytes`] or [`crate::pre::Text`].
    type Alphabet;
    /// `ignore_merges`: a word that is a token is that token, whatever its text merges into.
    const IGNORE_MERGES: bool;
    /// The words that are one token.
    const WORDS: Words;
    /// The number of each byte's token, or [`EMPTY`](crate::data::EMPTY). In a grammar of characters only a
    /// character of one byte has one here.
    const BYTES: U32s;
    /// The characters of more bytes that are a token from the start.
    const CHARACTERS: Characters;
    /// What a character that is no token is.
    const OTHERS: Others;
    const PAIRS: Pairs;
    /// Where a merge may reach across; `None` where that is not known.
    const JOINS: Option<Joins>;
    /// The id of each number.
    const IDS: U32s;
    /// The tokens by what each starts with, where every byte is one.
    const TOKENS: Option<Tokens>;
    /// Nothing splits a text: it is one word.
    const WHOLE: bool;
    /// Hands `each` the kind of the words of the script that has a character whose first two
    /// bytes are `lead`.
    fn script<E: Each>(lead: [u8; 2], each: E) -> E::Out;
}

/// What a character that is no token is.
#[derive(Clone, Copy)]
pub enum Others {
    /// The tokens of its bytes, those that have one, by [`Grammar::BYTES`].
    Bytes,
    Unknown {
        /// `byte_fallback`: the number of each byte's token `<0xNN>`, which it is spelled with
        /// if each of its bytes has one.
        spelled: Option<U32s>,
        /// The number of the `unk_token`, which it is otherwise; where there is none, it is
        /// nothing.
        token: Option<Number>,
        /// `fuse_unk`: any number of them in a row are one unknown token.
        fused: bool,
    },
}

/// The model of a grammar.
pub struct Bpe<G>(PhantomData<fn() -> G>);

impl<G> Bpe<G> {
    pub const NEW: Self = Bpe(PhantomData);
}

/// What the model of a grammar keeps: words that are more than one token, with their tokens,
/// and what a long word is merged in. It is of the grammar's type: what one grammar's words
/// are is nothing another's model can be handed.
///
/// How many words it keeps is set by hand, and is the same for every grammar: 32,768 short ones
/// (2 MB) and 8,192 longer ones in a megabyte of text, about what a core's own cache holds.
pub struct Memory<G> {
    short: Short<{ 1 << 15 }>,
    long: Long<{ 1 << 13 }, { 1 << 20 }>,
    work: Work,
    grammar: PhantomData<fn() -> G>,
}

impl<G> Default for Memory<G> {
    fn default() -> Self {
        Memory {
            short: Short::default(),
            long: Long::default(),
            work: Work::default(),
            grammar: PhantomData,
        }
    }
}

impl<G: Grammar> Model for Bpe<G> {
    type Alphabet = G::Alphabet;
    type Memory = Memory<G>;

    #[inline(always)]
    fn words<K: Known>(
        &self,
        text: &[u8],
        (mut from, to): (usize, usize),
        ends: impl Iterator<Item = usize>,
        memory: &mut Memory<G>,
        out: &mut Out<'_>,
    ) {
        let (ids, mut at) = out.room(to.saturating_sub(from));
        for end in ends {
            let (on, len) = (rest(text, from), end.saturating_sub(from));
            at = if G::WHOLE {
                word::<G, Whole>(on, len, memory, ids, at)
            } else if K::ASCII {
                word::<G, Ascii>(on, len, memory, ids, at)
            } else {
                scripted::<G, false>(on, len, memory, ids, at)
            };
            from = end;
        }
        out.written(at);
    }
}

/// [`word`] of the kind the word's own script is, or of a `PART` of that kind. Its script is
/// that of its first character of more than one byte, where it has one early on.
#[inline(always)]
fn scripted<G: Grammar, const PART: bool>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    at: usize,
) -> usize {
    let (first, second) = sixteen(on, len as u64, 0);
    let wide = first & 0x8080_8080_8080_8080;
    let lead = match wide {
        // Known to be ASCII only as far as it was looked at.
        0 if len <= 8 => {
            return match PART {
                true => word::<G, <Ascii as Kind>::Part>(on, len, memory, ids, at),
                false => word::<G, Ascii>(on, len, memory, ids, at),
            };
        }
        0 => [0; 2],
        wide => {
            let both = first as u128 | (second as u128) << 64;
            let both = (both >> (wide.trailing_zeros() & !7)) as u16;
            both.to_le_bytes()
        }
    };
    let word = Word::<G, PART> {
        on,
        len,
        memory,
        ids,
        at,
    };
    G::script(lead, word)
}

/// A word whose kind is being asked.
struct Word<'w, G, const PART: bool> {
    on: &'w [u8],
    len: usize,
    memory: &'w mut Memory<G>,
    ids: &'w mut [u32],
    at: usize,
}

impl<G: Grammar, const PART: bool> Each for Word<'_, G, PART> {
    type Out = usize;
    #[inline(always)]
    fn of<K: Kind>(self) -> usize {
        match PART {
            true => own::<G, K::Part>(self.on, self.len, self.memory, self.ids, self.at),
            false => own::<G, K>(self.on, self.len, self.memory, self.ids, self.at),
        }
    }
}

/// [`word`], as a function that is that kind's own.
#[inline(never)]
fn own<G: Grammar, K: Kind>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    at: usize,
) -> usize {
    if let Some(alone) = const { K::ALONE }
        && let Some(to) = alone.write(&on[..len], ids, at)
    {
        return to;
    }
    word::<G, K>(on, len, memory, ids, at)
}

/// The token a word is, or a part of one no merge reaches out of, of what [`Words`] has of it.
#[inline(always)]
fn token<G: Grammar, K: Kind>(kept: Option<u32>) -> Option<u32> {
    let id = kept?;
    let only_whole = G::IGNORE_MERGES && K::IS_PART && id & Words::WHOLE != 0;
    (!only_whole).then_some(id & !Words::WHOLE)
}

/// Writes the tokens of the word that is the first `len` bytes of `on` at `at` of `ids`, and
/// says how far they are then written.
///
/// It is code of its own for each kind of word, which says what the word is asked after
/// first.
#[inline(always)]
fn word<G: Grammar, K: Kind>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    at: usize,
) -> usize {
    if len > 16 {
        return longer::<G, K>(on, len, memory, ids, at);
    }
    let (first, second) = sixteen(on, len as u64, 0);
    // It has no eight past its second.
    let mixed = mixed(const { G::WORDS.by }, len, (first, second), |_| 0);
    let key = [first, second, 0];
    let kept_as = kept_as::<G, K>(len);
    let kept_first = K::Ask::KEPT_FIRST;
    if kept_first && let Some((tokens, count)) = memory.short.find(mixed, &key, kept_as) {
        return give(ids, at, tokens, count);
    }
    let id = const { G::WORDS }.short(mixed, (first, second), len);
    if let Some(id) = token::<G, K>(id) {
        if kept_first {
            memory.short.keep(mixed, &key, kept_as, &[id]);
        }
        return push(ids, at, id);
    }
    if !kept_first && let Some((tokens, count)) = memory.short.find(mixed, &key, kept_as) {
        return give(ids, at, tokens, count);
    }
    let to = learn::<G, K>(on, len, memory, ids, at);
    memory.short.keep(mixed, &key, kept_as, &ids[at..to]);
    to
}

/// [`word`] of more than sixteen bytes.
#[inline(never)]
fn longer<G: Grammar, K: Kind>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    at: usize,
) -> usize {
    // One this long is a text, not a word to be seen again.
    const KEPT: usize = 256;
    let longest = const { G::WORDS.longest.get() };
    if len > KEPT && len > longest {
        return learn::<G, K>(on, len, memory, ids, at);
    }
    let (first, second) = sixteen(on, len as u64, 0);
    let mut last = 0;
    let mixed = mixed(const { G::WORDS.by }, len, (first, second), |place| {
        last = eight(on, len as u64, place as u64);
        last
    });
    // So many bytes are seldom a token's, and a word of them that comes again is at hand
    // where it is kept: that is asked first, and a token is kept as any other word is.
    let word = &on[..len];
    let kept_as = kept_as::<G, K>(len);
    let key = [first, second, last];
    if len <= 24 {
        if let Some((tokens, count)) = memory.short.find(mixed, &key, kept_as) {
            return give(ids, at, tokens, count);
        }
    } else if let Some(tokens) = memory.long.find(mixed, word, kept_as)
        && let Some(to) = ids.get_mut(at..at + tokens.len())
    {
        to.copy_from_slice(tokens);
        return at + tokens.len();
    }
    let id = match len <= longest {
        true => const { G::WORDS }.long(mixed, word),
        false => None,
    };
    let to = match token::<G, K>(id) {
        Some(id) => push(ids, at, id),
        None => learn::<G, K>(on, len, memory, ids, at),
    };
    if len <= 24 {
        memory.short.keep(mixed, &key, kept_as, &ids[at..to]);
    } else if len <= KEPT {
        memory.long.keep(mixed, word, kept_as, &ids[at..to]);
    }
    to
}

/// What a word of `len` bytes is kept as: how long it is, and, where the same bytes may be
/// other tokens as a word and as a part of one, which of the two it is.
#[inline(always)]
fn kept_as<G: Grammar, K: Kind>(len: usize) -> u16 {
    len as u16 | ((G::IGNORE_MERGES && K::IS_PART) as u16) << 15
}

/// The tokens of a word that is no token and is not kept: those of each part of it that no
/// merge reaches out of, a word of its own, and those a word that has no parts merges into.
#[inline(never)]
fn learn<G: Grammar, K: Kind>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    mut at: usize,
) -> usize {
    let word = &on[..len];
    let mut from = 0;
    if !K::IS_PART
        && let Some(joins) = const { G::JOINS }
    {
        for base in (1..len).step_by(64) {
            for cut in joins.cuts::<K>(word, base) {
                let end = base + cut;
                at = part::<G, K>(&on[from..], end - from, memory, ids, at);
                from = end;
            }
        }
        if from != 0 {
            return part::<G, K>(&on[from..], len - from, memory, ids, at);
        }
    }
    K::Merge::merge::<G, K>(word, &mut memory.work, ids, at.into()).into()
}

/// [`word`] of a part of a word of kind `K`.
#[inline(always)]
fn part<G: Grammar, K: Kind>(
    on: &[u8],
    len: usize,
    memory: &mut Memory<G>,
    ids: &mut [u32],
    at: usize,
) -> usize {
    match K::MIXED {
        true => scripted::<G, true>(on, len, memory, ids, at),
        false => word::<G, K::Part>(on, len, memory, ids, at),
    }
}

/// A way to find the tokens of a word that is no token and has no parts.
pub trait Merge: 'static {
    /// Writes the tokens of `word` to `ids`, which are written up to `at`, and says how far they are
    /// then.
    fn merge<G: Grammar, K: Kind>(
        word: &[u8],
        work: &mut Work,
        ids: &mut [u32],
        at: Written,
    ) -> Written;
}

/// The word is merged, pair by pair.
pub struct Lanes;

impl Merge for Lanes {
    fn merge<G: Grammar, K: Kind>(
        word: &[u8],
        work: &mut Work,
        ids: &mut [u32],
        at: Written,
    ) -> Written {
        merge::<G, K>(word, work, ids, at.into()).into()
    }
}

/// Its tokens are found with nothing merged, where the search says what they are. This is for
/// a script that puts no space between its words, so that a word is a run of them: the search
/// takes as long as the word is, and merging longer.
pub struct Searched;

impl Merge for Searched {
    fn merge<G: Grammar, K: Kind>(
        word: &[u8],
        work: &mut Work,
        ids: &mut [u32],
        at: Written,
    ) -> Written {
        let at = usize::from(at);
        if let Some(tokens) = const { G::TOKENS }
            && let Some(to) = ids.get_mut(at..at + word.len())
            && let Some(count) = tokens.search(const { &G::PAIRS }, word, to)
        {
            for token in &mut to[..count] {
                *token = const { G::IDS }.get(*token as usize);
            }
            return (at + count).into();
        }
        merge::<G, K>(word, work, ids, at).into()
    }
}

/// The tokens `word` merges into.
fn merge<G: Grammar, K: Kind>(word: &[u8], work: &mut Work, ids: &mut [u32], at: usize) -> usize {
    // A word is no more symbols than it is bytes.
    if word.len() > 64 {
        return many::<G, K>(word, work, ids, at);
    }
    let (mut symbols, mut count) = ([0; 64], 0);
    spell::<G, K>(word, |symbol| {
        if let Some(to) = symbols.get_mut(count) {
            *to = symbol;
            count += 1;
        }
    });
    match count {
        0..=8 => few::<G, 8>(&symbols, count, ids, at),
        9..=16 => few::<G, 16>(&symbols, count, ids, at),
        17..=32 => few::<G, 32>(&symbols, count, ids, at),
        _ => few::<G, 64>(&symbols, count, ids, at),
    }
}

/// Hands `push` the number of each symbol `word` is before any merge.
#[inline(always)]
fn spell<G: Grammar, K: Kind>(word: &[u8], mut push: impl FnMut(u32)) {
    let mut at = 0;
    let mut after_unknown = false;
    while let Some(lead) = word.get(at) {
        let (token, wide) = if K::ASCII || *lead < 0x80 {
            (held(const { G::BYTES }.get(*lead as usize)), 1)
        } else {
            let (character, wide) = character(&word[at..]);
            let before = at.checked_sub(1).map(|at| word[at]);
            (const { G::CHARACTERS }.get(character, before), wide)
        };
        let bytes = &word[at..word.len().min(at + wide)];
        at += wide;
        if let Some(token) = token {
            push(token);
            after_unknown = false;
            continue;
        }
        match const { G::OTHERS } {
            Others::Bytes => {
                for byte in bytes {
                    if let Some(token) = held(const { G::BYTES }.get(*byte as usize)) {
                        push(token);
                    }
                }
            }
            Others::Unknown {
                spelled,
                token,
                fused,
            } => {
                let of = |tokens: U32s, byte: &u8| tokens.get(*byte as usize);
                let spelled =
                    spelled.filter(|all| bytes.iter().all(|byte| held(of(*all, byte)).is_some()));
                if let Some(tokens) = spelled {
                    bytes.iter().for_each(|byte| push(of(tokens, byte)));
                } else if let Some(token) = token
                    && !(fused && after_unknown)
                {
                    push(token.get());
                }
                after_unknown = spelled.is_none();
            }
        }
    }
}

/// Merges the first `count` of `symbols`, which are `N` at most and 64 at most.
///
/// Symbols stay where they are: `live` has a bit for each that is there. Each has a lane that
/// is what it and the next one make, and below that its place: the least of the lanes is the
/// merge named first, and of equals the leftmost.
fn few<G: Grammar, const N: usize>(
    symbols: &[u32; 64],
    count: usize,
    ids: &mut [u32],
    mut at: usize,
) -> usize {
    const { assert!(N <= 64 && NUMBER + 6 < u32::BITS) };
    let mut symbols: [u32; N] = std::array::from_fn(|at| symbols[at]);
    // The lane of a symbol that makes nothing is over every other.
    const NOTHING: u32 = u32::MAX;
    let lane = |left: u32, right: u32, place: usize| {
        let made = const { G::PAIRS }.make(left, right);
        made.map_or(NOTHING, |made| made << 6 | place as u32)
    };
    let mut lanes = [NOTHING; N];
    for place in 1..count.min(N) {
        lanes[place - 1] = lane(symbols[place - 1], symbols[place], place - 1);
    }
    let mut live = (1u128 << count.min(N)).wrapping_sub(1) as u64;
    loop {
        let least = lanes.iter().fold(NOTHING, |least, lane| least.min(*lane));
        if least == NOTHING {
            break;
        }
        let (made, place) = (least >> 6, least as usize % N);
        let after = live & (!1 << place);
        // The one after is gone, and what this one now is has other neighbours.
        let (gone, next) = (
            after.trailing_zeros() as usize % N,
            after & after.wrapping_sub(1),
        );
        live &= !(1 << gone);
        lanes[gone] = NOTHING;
        symbols[place] = made;
        lanes[place] = match next {
            0 => NOTHING,
            next => lane(made, symbols[next.trailing_zeros() as usize % N], place),
        };
        let before = live & ((1 << place) - 1);
        if before != 0 {
            let before = before.ilog2() as usize % N;
            lanes[before] = lane(symbols[before], made, before);
        }
    }
    while live != 0 {
        let symbol = symbols[live.trailing_zeros() as usize % N];
        at = push(ids, at, const { G::IDS }.get(symbol as usize));
        live &= live - 1;
    }
    at
}

/// What is written where there is no symbol, or none a symbol makes, in [`Work`]: more than any
/// number.
const NONE: u32 = u32::MAX;

/// What a word of many symbols is merged in, kept so that it is allocated once.
#[derive(Default)]
pub struct Work {
    symbols: Vec<u32>,
    /// Where the symbol before each is, and the one after.
    before: Vec<u32>,
    after: Vec<u32>,
    /// What each symbol and the one after it make, or [`NONE`].
    made: Vec<u32>,
    /// The merges there may be to make: what each makes, and below that its place.
    due: BinaryHeap<Reverse<u64>>,
}

/// [`few`] for a word of any length.
#[cold]
#[inline(never)]
fn many<G: Grammar, K: Kind>(
    word: &[u8],
    work: &mut Work,
    ids: &mut [u32],
    mut at: usize,
) -> usize {
    let Work {
        symbols,
        before,
        after,
        made,
        due,
    } = work;
    symbols.clear();
    spell::<G, K>(word, |symbol| symbols.push(symbol));
    let count = symbols.len();
    before.clear();
    before.extend((0..count as u32).map(|at| at.wrapping_sub(1)));
    after.clear();
    after.extend(1..=count as u32);
    made.clear();
    made.resize(count, NONE);
    due.clear();
    // What the symbol at `left` and the one at `right` make is due.
    let pair = |symbols: &[u32], made: &mut [u32], left: usize, right: usize| {
        made[left] = match symbols.get(right) {
            Some(right) => const { G::PAIRS }.make(symbols[left], *right),
            None => None,
        }
        .unwrap_or(NONE);
        (made[left] != NONE).then(|| Reverse((made[left] as u64) << 32 | left as u64))
    };
    due.extend((0..count).filter_map(|left| pair(symbols, made, left, left + 1)));
    while let Some(Reverse(next)) = due.pop() {
        let (token, place) = ((next >> 32) as u32, next as u32 as usize);
        // One of the two may have merged since: the symbol then makes something else, or it
        // is gone and makes nothing.
        if made[place] != token {
            continue;
        }
        let gone = after[place] as usize;
        let next = after[gone] as usize;
        symbols[place] = token;
        symbols[gone] = NONE;
        made[gone] = NONE;
        after[place] = next as u32;
        if let Some(before) = before.get_mut(next) {
            *before = place as u32;
        }
        due.extend(pair(symbols, made, place, next));
        if before[place] != NONE {
            due.extend(pair(symbols, made, before[place] as usize, place));
        }
    }
    for symbol in symbols.iter().filter(|symbol| **symbol != NONE) {
        at = push(ids, at, const { G::IDS }.get(*symbol as usize));
    }
    at
}

/// How many bits say which of `places` a word is kept in.
const fn bits(places: usize) -> u32 {
    assert!(places.is_power_of_two());
    places.trailing_zeros()
}

/// Words of 24 bytes at most with their tokens, nine at most, each at the one place its bytes
/// say, where it is kept until another is. A word is found by all of its bytes, so keeping
/// changes no answer.
///
/// A place is a line of the cache: the bytes of the word with zeros after them; then how long
/// it is and how many tokens it has; then the tokens.
struct Short<const PLACES: usize> {
    /// A byte for each place: zero for an empty one, and else some of what the word kept there
    /// mixes to. They are few enough to be at hand where a place seldom is, and say of most
    /// words that are not kept that they are not.
    marks: Box<[u8; PLACES]>,
    places: Box<[[u32; 16]; PLACES]>,
}

impl<const PLACES: usize> Default for Short<PLACES> {
    fn default() -> Self {
        Short {
            marks: zeroed(0),
            places: zeroed([0; 16]),
        }
    }
}

impl<const PLACES: usize> Short<PLACES> {
    #[inline(always)]
    fn place(mixed: u64) -> (usize, u8) {
        let mark = (mixed >> (56 - const { bits(PLACES) })) as u8 | 0x80;
        ((mixed >> (64 - const { bits(PLACES) })) as usize, mark)
    }

    /// The tokens kept for the word of `key` and `kept_as`, and how many of them there are.
    #[inline(always)]
    fn find(&self, mixed: u64, key: &[u64; 3], kept_as: u16) -> Option<([u32; 9], usize)> {
        let (place, mark) = Self::place(mixed);
        if self.marks[place] != mark {
            return None;
        }
        let kept = &self.places[place];
        let eight = |nth: usize| kept[2 * nth] as u64 | (kept[2 * nth + 1] as u64) << 32;
        let other = (eight(0) ^ key[0])
            | (eight(1) ^ key[1])
            | (eight(2) ^ key[2])
            | ((kept[6] >> 16) as u64 ^ kept_as as u64);
        let tokens = kept[7..].first_chunk()?;
        (other == 0).then_some((*tokens, kept[6] as u16 as usize))
    }

    /// Keeps `tokens` for the word of `key` and `kept_as`, if a place holds as many.
    #[inline(always)]
    fn keep(&mut self, mixed: u64, key: &[u64; 3], kept_as: u16, tokens: &[u32]) {
        let (place, mark) = Self::place(mixed);
        let kept = &mut self.places[place];
        let Some(to) = kept[7..].get_mut(..tokens.len()) else {
            return;
        };
        to.copy_from_slice(tokens);
        for (to, eight) in kept.as_chunks_mut().0.iter_mut().zip(key) {
            *to = [*eight as u32, (*eight >> 32) as u32];
        }
        kept[6] = (kept_as as u32) << 16 | tokens.len() as u32;
        self.marks[place] = mark;
    }
}

/// Longer words with their tokens, `PLACES` of them at most, in `BYTES` bytes of text between
/// them: when that is full, all of them are forgotten.
struct Long<const PLACES: usize, const BYTES: usize> {
    /// Some of what a word mixes to, where its bytes start, where its tokens do, and how many
    /// there are of each.
    places: Box<[[u32; 4]; PLACES]>,
    text: Vec<u8>,
    ids: Vec<u32>,
}

impl<const PLACES: usize, const BYTES: usize> Default for Long<PLACES, BYTES> {
    fn default() -> Self {
        Long {
            places: zeroed([0; 4]),
            text: Vec::with_capacity(BYTES),
            ids: Vec::with_capacity(BYTES),
        }
    }
}

impl<const PLACES: usize, const BYTES: usize> Long<PLACES, BYTES> {
    #[inline(always)]
    fn place(mixed: u64) -> usize {
        (mixed >> (64 - const { bits(PLACES) })) as usize
    }

    fn find(&self, mixed: u64, word: &[u8], kept_as: u16) -> Option<&[u32]> {
        let [mark, text, ids, both] = self.places[Self::place(mixed)];
        let (text, ids) = (text as usize, ids as usize);
        let (as_kept, count) = ((both >> 16) as u16, both as u16 as usize);
        (mark == (mixed >> 16) as u32
            && as_kept == kept_as
            && self.text.get(text..text + word.len())? == word)
            .then(|| self.ids.get(ids..ids + count))?
    }

    /// Keeps `tokens`, which are no more than its bytes, for `word`.
    fn keep(&mut self, mixed: u64, word: &[u8], kept_as: u16, tokens: &[u32]) {
        if self.text.len() + word.len() > BYTES {
            self.places.fill([0; 4]);
            self.text.clear();
            self.ids.clear();
        }
        self.places[Self::place(mixed)] = [
            (mixed >> 16) as u32,
            self.text.len() as u32,
            self.ids.len() as u32,
            (kept_as as u32) << 16 | tokens.len() as u32,
        ];
        self.text.extend_from_slice(word);
        self.ids.extend_from_slice(tokens);
    }
}

/// The text from where a word starts on. A word is that and how long it is, so where it is
/// in the text is asked of once, and not by each read of it.
#[inline(always)]
fn rest(text: &[u8], at: usize) -> &[u8] {
    text.get(at..).unwrap_or(&[])
}

/// The eight bytes from `index` of the word that is the first `len` bytes of `on`, as a
/// register, the first the lowest: zeros for those past its end. They are read from the text,
/// which mostly goes on past the word, and those that are not the word's are cut off: so
/// eight bytes are read whether the word has them or not, and nothing is asked of how long it
/// is that a text could not foretell.
#[inline(always)]
fn eight(on: &[u8], len: u64, index: u64) -> u64 {
    let at = index as usize;
    let read = match on.get(at..).and_then(|rest| rest.first_chunk::<8>()) {
        Some(eight) => u64::from_le_bytes(*eight),
        None => last(on, at),
    };
    match len.saturating_sub(index) {
        8.. => read,
        bytes => read & ((1u64 << (8 * bytes)) - 1),
    }
}

/// [`eight`] at `index` and at eight more, read at once and cut by the one shift: how many
/// bits of an eight are the word's is the same number for both, less a whole eight.
#[inline(always)]
fn sixteen(on: &[u8], len: u64, index: u64) -> (u64, u64) {
    let at = index as usize;
    let read = match on.get(at..).and_then(|rest| rest.first_chunk::<16>()) {
        Some(sixteen) => u128::from_le_bytes(*sixteen),
        None => last(on, at) as u128 | (last(on, at.saturating_add(8)) as u128) << 64,
    };
    let bytes = len.saturating_sub(index);
    let cut = !u64::MAX.wrapping_shl(8 * bytes as u32);
    let first = if bytes < 8 { cut } else { u64::MAX };
    let second = if bytes < 16 { cut } else { u64::MAX };
    let second = if bytes < 8 { 0 } else { second };
    (read as u64 & first, (read >> 64) as u64 & second)
}

/// The bytes of `text` from `place`, as many as eight: zeros for those it does not have.
#[cold]
#[inline(never)]
fn last(text: &[u8], place: usize) -> u64 {
    let mut eight = [0u8; 8];
    for (to, byte) in eight.iter_mut().zip(text.get(place..).unwrap_or(&[])) {
        *to = *byte;
    }
    u64::from_le_bytes(eight)
}

/// As many zeros as a memory is: asked of the system as zeros, which hands such memory out a
/// page at a time as each page is first written, so a text of ten words pays for ten places.
fn zeroed<T: Copy, const N: usize>(zero: T) -> Box<[T; N]> {
    let zeros = vec![zero; N].into_boxed_slice().try_into();
    zeros.unwrap_or_else(|_| written(zero))
}

/// [`zeroed`] of a slice that is not `N` long, which one of `N` is. Apart, so that the array it has
/// on the stack is on no other's.
#[cold]
#[inline(never)]
fn written<T: Copy, const N: usize>(zero: T) -> Box<[T; N]> {
    Box::new([zero; N])
}

/// Where ids are written: a `Vec` whose length is kept ahead of what has been written to it.
/// [`Self::finish`] cuts it to what was written.
///
/// A model is given [`Self::room`] for all the words of a stretch of text at once, and writes
/// their ids there with [`push`] and [`give`]: with nothing asked of the `Vec`, and how far it
/// is written a number that goes from word to word in a register.
pub struct Out<'v> {
    ids: &'v mut Vec<u32>,
    at: usize,
}

/// How many ids more than a stretch of text has bytes there is room for: [`give`] writes
/// that many more than it gives, at most.
const SPARE: usize = 64;

impl<'v> Out<'v> {
    pub(crate) fn new(ids: &'v mut Vec<u32>) -> Self {
        let at = ids.len();
        Out { ids, at }
    }

    /// Room for the ids of `bytes` bytes of text, and how far it is written already: what is
    /// written after is told by [`Self::written`].
    #[inline(always)]
    pub(crate) fn room(&mut self, bytes: usize) -> (&mut [u32], usize) {
        let to = self.at + bytes + SPARE;
        if self.ids.len() < to {
            self.grow(to);
        }
        (self.ids, self.at)
    }

    #[inline(always)]
    pub(crate) fn written(&mut self, to: usize) {
        self.at = to;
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
    pub(crate) fn push(&mut self, id: TokenId) {
        let (ids, at) = self.room(1);
        self.at = push(ids, at, id.into());
    }

    /// Cuts the `Vec` to the ids that were written.
    pub(crate) fn finish(self) {
        self.ids.truncate(self.at);
    }
}

/// Writes `id` at `at` of `ids`: how far they are then written.
#[inline(always)]
fn push(ids: &mut [u32], at: usize, id: u32) -> usize {
    match ids.get_mut(at) {
        Some(to) => {
            *to = id;
            at + 1
        }
        None => at,
    }
}

/// Writes the first `count` of `all` at `at` of `ids`: how far they are then written. All are
/// written, whatever `count` is, and those past it are written over by what comes next.
#[inline(always)]
pub(crate) fn give<const N: usize>(
    ids: &mut [u32],
    at: usize,
    all: [u32; N],
    count: usize,
) -> usize {
    const { assert!(N <= SPARE) };
    match ids.get_mut(at..).and_then(|ids| ids.first_chunk_mut::<N>()) {
        Some(to) => {
            *to = all;
            at + count
        }
        None => at,
    }
}
