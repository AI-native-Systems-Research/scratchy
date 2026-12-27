// SPDX-License-Identifier: Apache-2.0
//! The numbers a model merges in.

use scratchy_tokenizer_core::data::EMPTY;

use crate::grammar::Grammar;

/// The numbers a model merges in, which are not the vocabulary's ids.
pub struct Numbers {
    /// The model's number for each of the vocabulary's ids.
    pub intern: Vec<u32>,
    /// The vocabulary's id of each of the model's numbers.
    pub unmap: Vec<u32>,
}

impl Numbers {
    /// The number of the token `id`; [`EMPTY`] is no token's.
    pub fn of(&self, id: u32) -> u32 {
        match id {
            EMPTY => EMPTY,
            id => self.intern[id as usize],
        }
    }
}

/// Numbers the grammar's tokens: first the atoms, which a word is before any merge, and then
/// the rest, each kind by the lowest rank of a merge that makes or joins a token, with those
/// no merge names last.
///
/// Every word that is merged starts as atoms, so the pairs looked up most are pairs of atoms,
/// whatever the text; and a merge list is in the order its pairs were found most often in the
/// text it was learned from, so a token the list names early is one a text is full of.
/// Numbered so, the pairs a word is looked up by are mostly pairs of small numbers, which is
/// what [`super::layout`] puts where one read finds them.
pub fn number(grammar: &Grammar) -> Numbers {
    let atoms = grammar.atoms();
    let mut first = vec![EMPTY; grammar.ids];
    for ((left, right), rank) in &grammar.ranks {
        for token in [*left, *right, grammar.merged[*rank as usize]] {
            first[token as usize] = first[token as usize].min(*rank);
        }
    }
    let mut unmap: Vec<u32> = (0..grammar.ids as u32).collect();
    unmap.sort_by_key(|token| (!atoms[*token as usize], first[*token as usize], *token));
    let mut intern = vec![EMPTY; grammar.ids];
    for (number, token) in unmap.iter().enumerate() {
        intern[*token as usize] = number as u32;
    }
    Numbers { intern, unmap }
}
