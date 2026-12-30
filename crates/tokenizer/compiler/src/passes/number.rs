// SPDX-License-Identifier: Apache-2.0
//! The numbers a model knows its tokens by.

use scratchy_tokenizer_core::units::Number;

use super::derive::Derived;
use crate::grammar::Grammar;

/// The numbers a model knows its tokens by, which are not the vocabulary's ids.
pub(crate) struct Numbers {
    /// The model's number for each of the vocabulary's ids.
    pub(crate) intern: Vec<Number>,
    /// The vocabulary's id of each of the model's numbers.
    pub(crate) unmap: Vec<u32>,
    /// One more than the last number of a token a word can hold.
    pub(crate) made: u32,
}

impl Numbers {
    /// The number of the token `id`.
    pub(crate) fn of(&self, id: u32) -> Number {
        self.intern[id as usize]
    }
}

/// Numbers the grammar's tokens so that a number says when its token is made.
///
/// The atoms come first, in the order the merge list first uses them. The tokens a word can
/// hold come after, in the order of the merges that make them: of two such tokens, the one
/// with the lower number is made by the merge named first, so the rank of a merge is the
/// number of what it makes, and no table of ranks is read. A merge list is in the order its
/// pairs were found most often in the text it was learned from, so the low numbers are also
/// the tokens a text is full of.
///
/// There are none where the grammar has more tokens than there are numbers.
pub(crate) fn number(grammar: &Grammar, derived: &Derived) -> Option<Numbers> {
    // The first merge each token is in; one in none is after every other.
    let mut first = vec![u32::MAX; grammar.ids];
    for ((left, right), rank) in &grammar.ranks {
        for token in [*left, *right, grammar.merged[*rank as usize]] {
            first[token as usize] = first[token as usize].min(*rank);
        }
    }
    let kind = |token: u32| {
        let id = token as usize;
        match (derived.atoms[id], derived.split[id]) {
            (true, _) => (0, first[id]),
            (_, Some((_, _, rank))) => (1, rank),
            _ => (2, first[id]),
        }
    };
    let mut unmap: Vec<u32> = (0..grammar.ids as u32).collect();
    unmap.sort_by_key(|token| (kind(*token), *token));
    let mut numbered: Vec<(u32, Number)> = (unmap.iter().zip(0..))
        .map(|(token, number)| Some((*token, Number::try_from(number).ok()?)))
        .collect::<Option<_>>()?;
    numbered.sort_unstable();
    let intern = numbered.into_iter().map(|(_, number)| number).collect();
    Some(Numbers {
        made: unmap.iter().filter(|token| kind(**token).0 < 2).count() as u32,
        intern,
        unmap,
    })
}
