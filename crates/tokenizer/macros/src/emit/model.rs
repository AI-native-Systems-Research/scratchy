// SPDX-License-Identifier: Apache-2.0
//! The model stage, written out: the code that finds the tokens of this grammar's words, by
//! the plan the passes made and over the tables they laid out.

use super::{Blobs, fill, le};
use crate::HOME;
use crate::grammar::Grammar;
use crate::passes::layout::{Merges, Singles};
use crate::passes::memo::Memo;
use crate::passes::number::Numbers;
use crate::passes::prove::Alphabet;

/// What the passes found, for the back end.
pub struct Compiled<'a> {
    pub grammar: &'a Grammar<'a>,
    pub numbers: &'a Numbers,
    pub merges: &'a Merges,
    pub alphabet: &'a Alphabet,
    /// The vocabulary by its tokens' bytes: slots and marks.
    pub vocabulary: &'a (Vec<u32>, Vec<u8>),
    pub whole: &'a [u8],
    pub seams: &'a [u8],
    /// The tokens a short word can be, each in its place.
    pub singles: &'a Singles,
    pub memo: &'a Memo,
}

/// The model's items, its tables in `blobs`.
pub fn model(compiled: &Compiled, blobs: &mut Blobs) -> String {
    let Compiled {
        grammar,
        numbers,
        merges,
        alphabet,
        vocabulary,
        whole,
        seams,
        singles,
        memo,
    } = compiled;
    let rt = format!("{HOME}::model");
    let (atoms_type, atoms) = match alphabet {
        Alphabet::Bytes { ids, chars, ragged } => (
            format!("{rt}::Bytes"),
            format!(
                "{rt}::Bytes {{ ids: {ids:?}, chars: {}, ragged: {} }}",
                blobs.u32s(chars),
                blobs.u32s(ragged),
            ),
        ),
        Alphabet::Chars {
            ascii,
            bytes,
            unk,
            unk_in,
            fuse_unk,
            intern,
        } => (
            format!("{rt}::Chars"),
            format!(
                "{rt}::Chars {{ ascii: {ascii:?}, bytes: {}, unk: {unk}, unk_in: {unk_in}, \
                 fuse_unk: {fuse_unk}, intern: {} }}",
                bytes
                    .as_ref()
                    .map_or("None".to_string(), |table| format!("Some(&{table:?})")),
                blobs.u32s(intern),
            ),
        ),
    };
    let vocab = format!(
        "{HOME}::tables::Lookup {{ slots: {}, marks: {}, pieces: {} }}",
        blobs.u32s(&vocabulary.0),
        blobs.bytes(vocabulary.1.clone()),
        blobs.pieces(&grammar.pieces),
    );
    let moves: Vec<u8> = singles
        .moves
        .iter()
        .flat_map(|moved| moved.to_le_bytes())
        .collect();
    let single = format!(
        "{rt}::Single {{ slots: {}, moves: {}, buckets: {}, seed: {:#x} }}",
        blobs.bytes(singles.slots.clone()),
        blobs.bytes(moves),
        singles.buckets,
        singles.seed,
    );
    let side = merges.side as usize;
    let slots = merges.slots.len();
    let slot_bytes: Vec<u8> = merges
        .slots
        .iter()
        .flat_map(|slot| slot.to_le_bytes())
        .collect();
    let values = [
        ("RT", rt),
        ("DATA", format!("{HOME}::tables")),
        ("HOME", HOME.to_string()),
        ("ATOMS_TYPE", atoms_type),
        ("ATOMS", atoms),
        ("VOCAB", vocab),
        ("WHOLE", blobs.bits(whole)),
        ("SEAMS", blobs.bits(seams)),
        ("SINGLE", single),
        ("SIDE", side.to_string()),
        ("GRID_MASK", (side * side - 1).to_string()),
        ("GRID", blobs.table(le(&merges.grid))),
        ("ID_BITS", merges.id_bits.to_string()),
        ("SLOT_MASK", slots.saturating_sub(1).to_string()),
        ("MARKS", blobs.table(merges.marks.clone())),
        ("SLOTS", blobs.table(slot_bytes)),
        (
            "PAIR_MASK",
            format!("{:#x}", (1u64 << (2 * merges.id_bits)) - 1),
        ),
        ("RANK_SHIFT", (2 * merges.id_bits).to_string()),
        ("MADE", blobs.table(le(&merges.made))),
        ("UNMAP", blobs.table(le(&numbers.unmap))),
        ("NEAR_KEY", memo.near_key.to_string()),
        ("FAR_KEY", memo.far_key.to_string()),
        ("NEAR_IDS", memo.near_ids.to_string()),
        ("FAR_IDS", memo.far_ids.to_string()),
        ("ELSEWHERE", "0xFF".to_string()),
        ("NEAR", memo.near.to_string()),
        ("FAR", memo.far.to_string()),
        ("WORDS", (memo.near * 8 + memo.far * 16).to_string()),
        (
            "PLACES_KEPT",
            (memo.near + memo.far).next_power_of_two().to_string(),
        ),
        (
            "PLACE_MASK",
            ((memo.near + memo.far).next_power_of_two() - 1).to_string(),
        ),
        ("NEAR_SHIFT", (64 - memo.near.trailing_zeros()).to_string()),
        ("FAR_SHIFT", (64 - memo.far.trailing_zeros()).to_string()),
        ("PLACES", memo.places.to_string()),
        ("ARENA", memo.arena.to_string()),
        ("TAGGED", (memo.tagged as u64).to_string()),
        ("WHOLE_WORDS", memo.whole_words.to_string()),
        ("IGNORE_MERGES", grammar.ignore_merges.to_string()),
        ("LONGEST", grammar.longest().to_string()),
    ];
    let flags = [("FUSE", memo.fuses), ("SLOTS", slots != 0)];
    fill(include_str!("model.rs.in"), &values, &flags)
}
