// SPDX-License-Identifier: Apache-2.0
//! What holds of every word, proved once from the grammar: the model's code reads a bit where
//! it would otherwise merge.

use std::collections::HashMap;

use scratchy_tokenizer_core::bpe::{
    ASCII_SEAMS, Atoms, Bytes, CHAR_ROWS, Chars, Pairs, Work, byte_seam, char_seam, merge,
};
use scratchy_tokenizer_core::data::{EMPTY, Lookup, Pieces, U32s};

use super::number::Numbers;
use crate::emit::{le, leak, pack, set};
use crate::grammar::{Grammar, byte_alphabet};

/// The merge list as the grammar gives it, in the model's numbers: what the proofs merge by.
/// The model's own code answers the same from the tables [`super::layout`] lays out.
struct Reference<'n> {
    ranks: HashMap<(u32, u32), u32>,
    made: Vec<u32>,
    numbers: &'n Numbers,
}

impl Pairs for Reference<'_> {
    fn rank(&self, left: u32, right: u32) -> u32 {
        self.ranks.get(&(left, right)).copied().unwrap_or(EMPTY)
    }
    fn made(&self, rank: u32) -> u32 {
        self.made[rank as usize]
    }
    fn unmap(&self, number: u32) -> u32 {
        self.numbers.unmap[number as usize]
    }
}

/// What a word is before any merge, in the model's numbers.
pub enum Alphabet {
    /// A byte-level model: [`Bytes`].
    Bytes {
        ids: Box<[u32; 256]>,
        chars: Vec<u32>,
        ragged: Vec<u32>,
    },
    /// A model of characters: [`Chars`].
    Chars {
        ascii: Box<[u32; 128]>,
        bytes: Option<Box<[u32; 256]>>,
        unk: u32,
        unk_in: u32,
        fuse_unk: bool,
        intern: Vec<u32>,
    },
}

/// The grammar's alphabet.
pub fn alphabet(grammar: &Grammar, numbers: &Numbers) -> Alphabet {
    let number = |token: &str| numbers.of(grammar.id_of(token));
    if grammar.byte_level {
        let alphabet = byte_alphabet();
        let (mut chars, ragged) = characters(grammar);
        for entry in chars[CHAR_ROWS..].chunks_mut(2) {
            entry[0] = numbers.of(entry[0]);
        }
        return Alphabet::Bytes {
            ids: Box::new(std::array::from_fn(|byte| {
                number(&alphabet[byte].to_string())
            })),
            chars,
            ragged,
        };
    }
    Alphabet::Chars {
        ascii: Box::new(std::array::from_fn(|c| match grammar.spelled_with {
            Some((from, to)) if from == c as u8 as char => number(&to.to_string()),
            _ => number(&(c as u8 as char).to_string()),
        })),
        bytes: grammar.byte_fallback.then(|| {
            Box::new(std::array::from_fn(|byte| {
                number(&format!("<0x{byte:02X}>"))
            }))
        }),
        unk: grammar.unk,
        unk_in: numbers.of(grammar.unk),
        fuse_unk: grammar.fuse_unk,
        intern: numbers.intern.clone(),
    }
}

/// Which tokens are themselves when their own text is merged: a word that is such a token is
/// that token, with no merging to do. Each bit is proved by merging the token's text.
pub fn whole(
    grammar: &Grammar,
    numbers: &Numbers,
    alphabet: &Alphabet,
    (slots, marks): (&[u32], &[u8]),
) -> Vec<u8> {
    let (ends, pool) = pack(&grammar.pieces);
    let vocab = Lookup {
        slots: U32s(leak(le(slots))),
        marks: leak(marks.to_vec()),
        pieces: Pieces {
            ends: U32s(leak(le(&ends))),
            pool: leak(pool),
        },
    };
    let reference = Reference {
        ranks: grammar
            .ranks
            .iter()
            .map(|((left, right), rank)| ((numbers.of(*left), numbers.of(*right)), *rank))
            .collect(),
        made: grammar.merged.iter().map(|id| numbers.of(*id)).collect(),
        numbers,
    };
    match alphabet {
        Alphabet::Bytes { ids, chars, ragged } => {
            let atoms = Bytes {
                ids: **ids,
                chars: U32s(leak(le(chars))),
                ragged: U32s(leak(le(ragged))),
            };
            prove_whole(grammar, &reference, &atoms, &vocab)
        }
        Alphabet::Chars {
            ascii,
            bytes,
            unk,
            unk_in,
            fuse_unk,
            intern,
        } => {
            let atoms = Chars {
                ascii: **ascii,
                bytes: bytes.clone().map(|table| &*Box::leak(table)),
                unk: *unk,
                unk_in: *unk_in,
                fuse_unk: *fuse_unk,
                intern: U32s(leak(le(intern))),
            };
            prove_whole(grammar, &reference, &atoms, &vocab)
        }
    }
}

fn prove_whole<A: Atoms>(
    grammar: &Grammar,
    reference: &Reference,
    atoms: &A,
    vocab: &Lookup,
) -> Vec<u8> {
    let mut whole = vec![0u8; grammar.ids.div_ceil(8)];
    let mut work = Work::default();
    for (id, piece) in grammar.pieces.iter().enumerate() {
        if grammar.insertable[id]
            && std::str::from_utf8(piece).is_ok()
            && merge(reference, atoms, vocab, piece, &mut work) == [id as u32]
        {
            set(&mut whole, id as u32);
        }
    }
    whole
}

/// [`Bytes::chars`] and [`Bytes::ragged`], in the vocabulary's ids.
///
/// While a character of a word is still in parts, one of its own merges is there to make, and
/// it ranks no later than the character's last. So if every merge that could touch the
/// character from outside ranks after that (one its token is a side of, or one that joins some
/// of its bytes to what is beside it), the lowest merge the word has is inside a character
/// until each is its token: merging the bytes passes through the characters' tokens, and goes
/// on as merging those does.
fn characters(grammar: &Grammar) -> (Vec<u32>, Vec<u32>) {
    let (pieces, insertable, ranks) = (&grammar.pieces, &grammar.insertable, &grammar.ranks);
    let text = |id: u32| std::str::from_utf8(&pieces[id as usize]).ok();
    let made = |pair: &(u32, u32)| insertable[pair.0 as usize] && insertable[pair.1 as usize];
    let mut ragged = vec![EMPTY; 2 << 16];
    let mut first_use = vec![EMPTY; pieces.len()];
    for (pair, rank) in ranks.iter().filter(|(pair, _)| made(pair)) {
        for side in [pair.0, pair.1] {
            first_use[side as usize] = first_use[side as usize].min(*rank);
        }
        let (left, right) = (&pieces[pair.0 as usize], &pieces[pair.1 as usize]);
        let (Some(last), Some(first)) = (left.last(), right.first()) else {
            continue;
        };
        // Text that is whole characters is no part of one.
        let junction = 2 * ((*last as usize) << 8 | *first as usize);
        for (side, part) in [(junction, pair.1), (junction + 1, pair.0)] {
            if text(part).is_none() {
                ragged[side] = ragged[side].min(*rank);
            }
        }
    }
    let ids: HashMap<&[u8], u32> = (0..pieces.len())
        .filter(|id| insertable[*id] && pieces[*id].len() == 1)
        .map(|id| (&pieces[id][..], id as u32))
        .collect();
    let mut rows = vec![EMPTY; CHAR_ROWS + 512];
    let mut row_of: HashMap<usize, usize> = HashMap::new();
    for id in (0..pieces.len()).filter(|id| insertable[*id]) {
        let Some(character) = text(id as u32).and_then(|text| {
            let mut chars = text.chars();
            chars
                .next()
                .filter(|c| chars.next().is_none() && !c.is_ascii())
        }) else {
            continue;
        };
        let Some(mut symbols) = pieces[id]
            .chunks(1)
            .map(|byte| ids.get(byte).copied())
            .collect::<Option<Vec<u32>>>()
        else {
            continue;
        };
        let mut last = None;
        while let Some((rank, at)) = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(at, pair)| Some((*ranks.get(&(pair[0], pair[1]))?, at)))
            .min()
        {
            symbols[at] = grammar.merged[rank as usize];
            symbols.remove(at + 1);
            last = last.max(Some(rank));
        }
        let Some(last) = last.filter(|last| symbols == [id as u32] && first_use[id] > *last) else {
            continue;
        };
        let character = character as usize;
        let next = rows.len();
        let row = *row_of.entry(character >> 8).or_insert(next);
        if row == next {
            rows.resize(next + 512, EMPTY);
        }
        rows[row + 2 * (character & 0xFF)..][..2].copy_from_slice(&[id as u32, last + 1]);
    }
    for (high, row) in rows[..CHAR_ROWS].iter_mut().enumerate() {
        *row = row_of.get(&high).copied().unwrap_or(CHAR_ROWS) as u32;
    }
    (rows, ragged)
}

/// How many bits the seams of a model of characters are.
const CHAR_SEAMS: usize = 1 << 22;

/// Where a merge can happen: a bit for each end of a left token and start of a right one that
/// some merge joins ([`byte_seam`], [`char_seam`]). Between two symbols whose bit is clear no
/// merge ever reaches, so a word merges as its two halves do. If a merge names a token that
/// stands for other text, every bit: no word is cut.
pub fn seams(grammar: &Grammar) -> Vec<u8> {
    let (byte_level, pieces) = (grammar.byte_level, &grammar.pieces);
    let stand_ins = grammar.stand_ins();
    let bits = if byte_level { 1 << 16 } else { CHAR_SEAMS };
    let mut seams = vec![0u8; bits / 8];
    for (left, right) in grammar.made() {
        let (before, after) = (&pieces[left as usize], &pieces[right as usize]);
        let bit = if stand_ins.contains(&left) || stand_ins.contains(&right) {
            None
        } else if byte_level {
            before
                .last()
                .zip(after.first())
                .map(|(before, after)| byte_seam(*before, *after))
        } else {
            let before = std::str::from_utf8(before)
                .ok()
                .and_then(|text| text.chars().next_back());
            let after = std::str::from_utf8(after)
                .ok()
                .and_then(|text| text.chars().next());
            before
                .zip(after)
                .map(|(before, after)| char_seam(before as u32, after as u32, bits))
        };
        match bit {
            Some(bit) => set(&mut seams, bit),
            None => return vec![0xFF; if byte_level { bits } else { 2 * ASCII_SEAMS } / 8],
        }
    }
    seams
}
