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

/// The merges a word can make, to be run on any text.
pub struct Merges<'g> {
    grammar: &'g Grammar<'g>,
    atom: HashMap<&'g [u8], u32>,
    /// What two tokens make, and the rank of the merge.
    made: HashMap<(u32, u32), (u32, u32)>,
}

impl<'g> Merges<'g> {
    pub fn of(grammar: &'g Grammar<'g>, derived: &Derived) -> Self {
        let atom = (0..grammar.ids)
            .filter(|id| derived.atoms[*id])
            .map(|id| (&grammar.pieces[id][..], id as u32))
            .collect();
        let made = (derived.split.iter().enumerate())
            .filter_map(|(id, split)| {
                let (left, right, rank) = (*split)?;
                Some(((left, right), (rank, id as u32)))
            })
            .collect();
        Merges {
            grammar,
            atom,
            made,
        }
    }

    /// How many tokens `text` has, a character that is no token counted as one, and the
    /// tokens: which each is and how many bytes, where the text is not too long to merge.
    /// `asked` is told each pair of neighbours merging it asks after, and whether they are
    /// a merge's.
    pub fn merged(
        &self,
        text: &[u8],
        asked: &mut dyn FnMut(u32, u32, bool),
    ) -> (usize, Vec<(u32, u16)>) {
        /// More symbols than this are not merged, only counted: three to a token.
        const MANY: usize = 512;
        let mut symbols: Vec<u32> = Vec::new();
        let mut lens: Vec<u16> = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let bytes = match (self.grammar.byte_level, text[at]) {
                (true, _) | (_, ..0x80) => 1,
                (_, ..0xE0) => 2,
                (_, ..0xF0) => 3,
                _ => 4,
            };
            let character = text.get(at..at + bytes).unwrap_or(&text[at..]);
            // A token that is none merges with nothing.
            let none = u32::MAX - symbols.len() as u32;
            symbols.push(self.atom.get(character).copied().unwrap_or(none));
            lens.push(character.len() as u16);
            at += bytes;
        }
        if symbols.len() > MANY {
            return (symbols.len() / 3, Vec::new());
        }
        let mut ask = |left: u32, right: u32| {
            asked(left, right, self.made.contains_key(&(left, right)));
        };
        for pair in symbols.windows(2) {
            ask(pair[0], pair[1]);
        }
        while let Some((_, at, made)) = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(at, pair)| {
                let (rank, made) = *self.made.get(&(pair[0], pair[1]))?;
                Some((rank, at, made))
            })
            .min()
        {
            symbols[at] = made;
            symbols.remove(at + 1);
            lens[at] += lens.remove(at + 1);
            if at > 0 {
                ask(symbols[at - 1], made);
            }
            if at + 1 < symbols.len() {
                ask(made, symbols[at + 1]);
            }
        }
        (symbols.len(), symbols.into_iter().zip(lens).collect())
    }
}
