// SPDX-License-Identifier: Apache-2.0
//! The grammar's tables, laid out: the merge list by the model's numbers, and the vocabulary
//! by its tokens' bytes.

use scratchy_tokenizer_core::bpe::{Words, short_key};
use scratchy_tokenizer_core::data::{EMPTY, Lookup, hash_bytes, pair_place, slot};

use super::number::Numbers;
use crate::grammar::Grammar;
use crate::machine;

/// The merge list as the model's code reads it.
///
/// A pair of two tokens numbered below the grid's side is read from the grid, one read each,
/// at `left * side + right`: its rank, or [`EMPTY`]. Every other pair is in a table of slots,
/// a pair and its rank packed into one `u64` by how many bits this grammar's numbers need,
/// with a byte beside each slot that says, for most pairs that are no merge, that the slot
/// need not be read.
pub struct Merges {
    pub side: u32,
    pub id_bits: u32,
    pub grid: Vec<u32>,
    /// A byte for each slot: zero for a free one, and else [`pair_place`]'s mark of its pair.
    pub marks: Vec<u8>,
    /// `left | right << id_bits | rank << 2 * id_bits`, as many slots as a power of two.
    pub slots: Vec<u64>,
    /// The token each merge makes, by rank, in the model's numbers.
    pub made: Vec<u32>,
}

/// Lays the merge list out by `numbers`. The grid is as large as stays near
/// ([`machine::NEAR`]): one of twice the side is four times the bytes, for the pairs of
/// tokens the list names half as early.
pub fn merges(grammar: &Grammar, numbers: &Numbers) -> Result<Merges, String> {
    let tokens = numbers.unmap.len();
    let mut side = tokens.next_power_of_two();
    while side * side * machine::ID > machine::NEAR {
        side /= 2;
    }
    let id_bits = (usize::BITS - tokens.saturating_sub(1).leading_zeros()).max(1);
    // A slot of every bit set is a slot with a rank no merge has.
    if 2 * id_bits >= 64 || grammar.merged.len() as u64 >= (1u64 << (64 - 2 * id_bits)) - 1 {
        return Err(format!(
            "{tokens} tokens and {} merges are more than one slot of the merge table holds",
            grammar.merged.len()
        ));
    }
    let mut by_rank: Vec<(u32, u32, u32)> = grammar
        .ranks
        .iter()
        .map(|((left, right), rank)| (*rank, numbers.of(*left), numbers.of(*right)))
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
    Ok(Merges {
        side: side as u32,
        id_bits,
        grid,
        marks,
        slots,
        made: grammar
            .merged
            .iter()
            .map(|token| numbers.of(*token))
            .collect(),
    })
}

/// The vocabulary by its tokens' bytes, for [`Lookup`]: each slot an id, with its mark beside
/// it.
pub fn vocabulary(grammar: &Grammar) -> (Vec<u32>, Vec<u8>) {
    let tokens = (0..grammar.ids).filter(|id| grammar.insertable[*id]);
    let count = tokens.clone().count() * 3 / 2 + 1;
    let (mut slots, mut marks) = (vec![EMPTY; count], vec![0u8; count]);
    for id in tokens {
        let hash = hash_bytes(&grammar.pieces[id]);
        let mut at = slot(hash, count);
        while slots[at] != EMPTY {
            at = if at + 1 == count { 0 } else { at + 1 };
        }
        (slots[at], marks[at]) = (id as u32, Lookup::mark(hash));
    }
    (slots, marks)
}

/// Every token of one to fifteen bytes by its bytes, for [`Words`]: slots of three `u64`s, a
/// token's bytes and length as [`short_key`] reads them and then its id, with the top bit set
/// if the token is what its own text merges into (`whole`). A slot whose length is zero is
/// empty, and half of them are.
pub fn words(grammar: &Grammar, whole: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let short: Vec<usize> = (0..grammar.ids)
        .filter(|id| grammar.insertable[*id] && (1..=15).contains(&grammar.pieces[*id].len()))
        .collect();
    let slots = (short.len() * 2).next_power_of_two().max(2);
    let mut table = vec![[0u64; 3]; slots];
    for id in short {
        let mut text = grammar.pieces[id].clone();
        text.resize(16, 0);
        let key = short_key(&text, 0, grammar.pieces[id].len());
        let mut at = Words::place(key) & (slots - 1);
        while table[at][1] != 0 {
            at = (at + 1) & (slots - 1);
        }
        let is_whole = whole
            .get(id / 8)
            .is_some_and(|byte| byte >> (id % 8) & 1 == 1);
        table[at] = [key[0], key[1], id as u64 | (is_whole as u64) << 31];
    }
    let marks = table
        .iter()
        .map(|slot| match *slot {
            [_, 0, _] => 0,
            [first, second, _] => Words::mark([first, second]),
        })
        .collect();
    let slots = table
        .iter()
        .flatten()
        .flat_map(|part| part.to_le_bytes())
        .collect();
    (slots, marks)
}
