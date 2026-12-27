// SPDX-License-Identifier: Apache-2.0
//! The merge list of one grammar, compiled for [`Merges`]: its tokens numbered by when the
//! list first has a use for them, and its pairs laid out by those numbers.

use std::collections::HashMap;

use scratchy_tokenizer_core::bpe::Merges;
use scratchy_tokenizer_core::data::{EMPTY, U32s, pair_place};

/// The numbers a model merges in.
pub struct Numbers {
    /// The model's number for each of the vocabulary's ids.
    pub intern: Vec<u32>,
    /// The vocabulary's id of each of the model's numbers.
    pub unmap: Vec<u32>,
}

/// Numbers `tokens` tokens: first the `atoms`, which a word is before any merge, and then the
/// rest, each kind by the lowest rank of a merge that makes or joins a token, with those no
/// merge names last.
///
/// Every word that is merged starts as atoms, so the pairs looked up most are pairs of atoms,
/// whatever the text; and a merge list is in the order its pairs were found most often in the
/// text it was learned from, so a token the list names early is one a text is full of.
/// Numbered so, the pairs a word is looked up by are mostly pairs of small numbers, which is
/// what the grid holds.
pub fn number(
    tokens: usize,
    atoms: &[bool],
    ranks: &HashMap<(u32, u32), u32>,
    merged: &[u32],
) -> Numbers {
    let mut first = vec![EMPTY; tokens];
    for ((left, right), rank) in ranks {
        for token in [*left, *right, merged[*rank as usize]] {
            first[token as usize] = first[token as usize].min(*rank);
        }
    }
    let mut unmap: Vec<u32> = (0..tokens as u32).collect();
    unmap.sort_by_key(|token| (!atoms[*token as usize], first[*token as usize], *token));
    let mut intern = vec![EMPTY; tokens];
    for (number, token) in unmap.iter().enumerate() {
        intern[*token as usize] = number as u32;
    }
    Numbers { intern, unmap }
}

/// The merge list as [`Merges`] reads it.
pub struct Laid {
    pub side: u32,
    pub id_bits: u32,
    pub grid: Vec<u32>,
    pub marks: Vec<u8>,
    pub slots: Vec<u64>,
    pub made: Vec<u32>,
    pub unmap: Vec<u32>,
}

/// The bytes the grid may be: what it is read from has to stay near, and a grid of twice the
/// side is four times the bytes for the pairs of tokens the list names half as early.
const GRID_BYTES: usize = 1 << 20;

/// Lays the merge list out by `numbers`: the pairs of two tokens numbered below the grid's
/// side in the grid, and every other pair in a slot, by the bits this grammar's numbers need.
pub fn lay_out(
    numbers: &Numbers,
    ranks: &HashMap<(u32, u32), u32>,
    merged: &[u32],
) -> Result<Laid, String> {
    let tokens = numbers.unmap.len();
    let mut side = tokens.next_power_of_two();
    while side * side * 4 > GRID_BYTES {
        side /= 2;
    }
    let id_bits = (usize::BITS - tokens.saturating_sub(1).leading_zeros()).max(1);
    // A slot of every bit set is a slot with a rank no merge has.
    if 2 * id_bits >= 64 || merged.len() as u64 >= (1u64 << (64 - 2 * id_bits)) - 1 {
        return Err(format!(
            "{tokens} tokens and {} merges are more than one slot of the merge table holds",
            merged.len()
        ));
    }
    let mut by_rank: Vec<(u32, u32, u32)> = ranks
        .iter()
        .map(|((left, right), rank)| {
            let number = |token: &u32| numbers.intern[*token as usize];
            (*rank, number(left), number(right))
        })
        .collect();
    by_rank.sort_unstable();
    let mut grid = vec![EMPTY; side * side];
    let apart = by_rank
        .iter()
        .filter(|(_, left, right)| (left | right) as usize >= side)
        .count();
    let count = if apart == 0 {
        0
    } else {
        (apart * 2).next_power_of_two()
    };
    let (mut marks, mut slots) = (vec![0u8; count], vec![u64::MAX; count]);
    // The earliest merges first, so that each is as near where it is looked for as it can be.
    for (rank, left, right) in by_rank {
        if ((left | right) as usize) < side {
            grid[left as usize * side + right as usize] = rank;
            continue;
        }
        let (place, mark) = pair_place(left, right);
        let mut at = place & (count - 1);
        while marks[at] != 0 {
            at = (at + 1) & (count - 1);
        }
        marks[at] = mark;
        slots[at] = left as u64 | (right as u64) << id_bits | (rank as u64) << (2 * id_bits);
    }
    Ok(Laid {
        side: side as u32,
        id_bits,
        grid,
        marks,
        slots,
        made: merged
            .iter()
            .map(|token| numbers.intern[*token as usize])
            .collect(),
        unmap: numbers.unmap.clone(),
    })
}

fn leak(bytes: Vec<u8>) -> &'static [u8] {
    Box::leak(bytes.into_boxed_slice())
}

fn le(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

impl Laid {
    /// The slots as the bytes they are read from.
    pub fn slot_bytes(&self) -> Vec<u8> {
        self.slots
            .iter()
            .flat_map(|slot| slot.to_le_bytes())
            .collect()
    }

    /// These tables for the macro's own merging, which it proves the model's other tables by.
    pub fn built(&self) -> Merges {
        Merges {
            side: self.side,
            grid: U32s(leak(le(&self.grid))),
            marks: leak(self.marks.clone()),
            slots: leak(self.slot_bytes()),
            id_bits: self.id_bits,
            made: U32s(leak(le(&self.made))),
            unmap: U32s(leak(le(&self.unmap))),
        }
    }
}
