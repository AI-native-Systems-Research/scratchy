// SPDX-License-Identifier: Apache-2.0
//! What the merge list means, worked out here so that no text is merged to find it.
//!
//! A merge list is a program: a word starts as its atoms, and of the pairs the list names the
//! one named first is merged, leftmost first, until none is left. Run on a token's own text it
//! says how that token is made, if it is: by which merge, of which two tokens.
//!
//! A token a word holds was made, in that word, exactly as its own text makes it: until it is
//! whole no merge reaches across its ends, so the merges inside it are chosen as they are
//! when it stands alone. So only a token that is what its own text merges into is ever made,
//! and only by the merge that makes it there. Every other merge is dead: no word makes it,
//! and it is in no table. Each merge that is left makes a token no other makes, so the
//! tokens can be numbered in the order of their merges ([`super::number`]), and the rank of
//! a merge is then the number of what it makes.

use std::collections::HashMap;

use crate::grammar::Grammar;

/// How each token is made.
pub struct Derived {
    /// What a word is before any merge.
    pub atoms: Vec<bool>,
    /// For a token that is what its own text merges into, and is no atom: the two tokens
    /// its last merge joins, and that merge's rank.
    pub split: Vec<Option<(u32, u32, u32)>>,
}

impl Derived {
    /// A bit for each token a word can hold.
    pub fn whole(&self) -> Vec<u8> {
        let mut whole = vec![0u8; self.atoms.len().div_ceil(8)];
        let made = |id: &usize| self.atoms[*id] || self.split[*id].is_some();
        for id in (0..self.atoms.len()).filter(made) {
            whole[id / 8] |= 1 << (id % 8);
        }
        whole
    }
}

/// Runs the merge list on every token's own text.
pub fn derive(grammar: &Grammar) -> Derived {
    let atoms = grammar.atoms();
    let atom_of: HashMap<&[u8], u32> = (0..grammar.ids)
        .filter(|id| atoms[*id])
        .map(|id| (&grammar.pieces[id][..], id as u32))
        .collect();
    let mut split = vec![None; grammar.ids];
    for id in (0..grammar.ids).filter(|id| grammar.insertable[*id] && !atoms[*id]) {
        let piece = &grammar.pieces[id];
        let atom = |bytes: &[u8]| atom_of.get(bytes).copied();
        let spelled: Option<Vec<u32>> = match grammar.byte_level {
            true => piece.chunks(1).map(atom).collect(),
            false => std::str::from_utf8(piece).ok().and_then(|text| {
                text.char_indices()
                    .map(|(at, c)| atom(&piece[at..at + c.len_utf8()]))
                    .collect()
            }),
        };
        let Some(mut symbols) = spelled else {
            continue;
        };
        let mut last = None;
        while let Some((rank, at)) = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(at, pair)| Some((*grammar.ranks.get(&(pair[0], pair[1]))?, at)))
            .min()
        {
            last = Some((symbols[at], symbols[at + 1], rank));
            symbols[at] = grammar.merged[rank as usize];
            symbols.remove(at + 1);
        }
        if symbols == [id as u32] {
            split[id] = last;
        }
    }
    Derived { atoms, split }
}
