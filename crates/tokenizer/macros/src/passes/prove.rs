// SPDX-License-Identifier: Apache-2.0
//! Where no merge reaches, proved once from the grammar.
//!
//! A token that lies across two neighbouring characters of a word is made by a merge of a
//! token that ends in the first and one that starts with the second. If no merge a word can
//! make joins two such tokens, nothing ever lies across them: the word's symbols on one
//! side merge as they would with nothing on the other, in whatever order the two sides
//! take turns. So the tokens of the word are the tokens of what is before the two
//! characters' meeting and then the tokens of what is after.
//!
//! A grammar of bytes has tokens that end or start inside a character. One that ends where
//! a character does, and is not all of it, ends every character that ends in its last byte,
//! and one that starts a character and is not all of it starts every character of its first
//! byte: what such a merge joins is known by those two bytes alone.

use std::collections::HashSet;

use scratchy_tokenizer_core::data::EMPTY;

use super::derive::Derived;
use crate::grammar::Grammar;

/// A character as a number: its bytes, the first the lowest.
pub fn character(bytes: &[u8]) -> u32 {
    let mut four = [0u8; 4];
    four[..bytes.len()].copy_from_slice(bytes);
    u32::from_le_bytes(four)
}

/// How many bytes the character is that starts with `lead`.
pub fn wide(lead: u8) -> usize {
    match lead {
        ..0x80 => 1,
        0x80..0xE0 => 2,
        0xE0..0xF0 => 3,
        _ => 4,
    }
}

/// The character `piece` starts with, where it has all of it.
fn first(piece: &[u8]) -> Option<&[u8]> {
    let lead = *piece.first()?;
    let whole = !(0x80..0xC0).contains(&lead) && piece.len() >= wide(lead);
    whole.then(|| &piece[..wide(lead)])
}

/// The character `piece` ends in, where it has all of it.
fn last(piece: &[u8]) -> Option<&[u8]> {
    let from = (piece.len().saturating_sub(4)..piece.len())
        .rev()
        .find(|at| !(0x80..0xC0).contains(&piece[*at]))?;
    (wide(piece[from]) == piece.len() - from).then(|| &piece[from..])
}

#[derive(Clone)]
pub struct Joins {
    /// The pairs of characters some merge reaches across: an end of its left token and a
    /// start of its right one.
    pub pairs: HashSet<(u32, u32)>,
    /// The same of a merge whose left token does not end in all of a character, or whose
    /// right one does not start with all of one: the last byte of the one and the first of
    /// the other.
    pub bytes: HashSet<(u8, u8)>,
    /// The characters of one byte that are a symbol of their own in every word: any other
    /// may be no symbol, or one with its neighbour, and what is on its two sides then meets.
    pub firm: [bool; 256],
    /// Whether a character of more than one byte is always symbols of its own.
    pub wide_firm: bool,
}

impl Joins {
    /// Whether a merge may reach across where `before` and `after` meet.
    pub fn joined(&self, before: &[u8], after: &[u8]) -> bool {
        let firm = |bytes: &[u8]| match bytes {
            [byte] => self.firm[*byte as usize],
            _ => self.wide_firm,
        };
        let pair = (character(before), character(after));
        let ends = (before[before.len() - 1], after[0]);
        self.pairs.contains(&pair) || self.bytes.contains(&ends) || !firm(before) || !firm(after)
    }

    /// `word` as the stretches no merge reaches out of.
    pub fn stretches<'w>(&self, word: &'w [u8]) -> Vec<&'w [u8]> {
        let mut stretches = Vec::new();
        let (mut from, mut at) = (0, 0);
        while at < word.len() {
            let next = (at + wide(word[at])).min(word.len());
            let after = next < word.len();
            let end = (next + if after { wide(word[next]) } else { 0 }).min(word.len());
            if !after || !self.joined(&word[at..next], &word[next..end]) {
                stretches.push(&word[from..next]);
                from = next;
            }
            at = next;
        }
        stretches
    }
}

/// The grammar's joins, unless a merge names a token that stands for text other than its
/// own: then nothing is known of where it reaches.
pub fn joins(grammar: &Grammar, derived: &Derived) -> Option<Joins> {
    let stand_ins = grammar.stand_ins();
    let (mut pairs, mut bytes) = (HashSet::new(), HashSet::new());
    for (left, right, _) in derived.split.iter().flatten() {
        if stand_ins.contains(left) || stand_ins.contains(right) {
            return None;
        }
        let (left, right) = (
            &grammar.pieces[*left as usize],
            &grammar.pieces[*right as usize],
        );
        match (last(left), first(right)) {
            (Some(last), Some(first)) => {
                pairs.insert((character(last), character(first)));
            }
            // In a grammar of characters every token is whole ones.
            _ if !grammar.byte_level => return None,
            _ => {
                bytes.insert((*left.last()?, *right.first()?));
            }
        }
    }
    let atom = |byte: usize| {
        (0..grammar.ids).any(|id| derived.atoms[id] && grammar.pieces[id] == [byte as u8])
    };
    // A character that is no token is the tokens of its bytes, where there is one for each
    // byte; or the unknown token, which is one of its own unless such are fused; or nothing.
    let spelled = grammar.byte_fallback
        && (0..256).all(|byte| grammar.id_of(&format!("<0x{byte:02X}>")) != EMPTY);
    let stands = spelled || (grammar.unk != EMPTY && !grammar.fuse_unk);
    // The bytes a character of more than one is made of.
    let wide = (0x80..0xC0).chain(0xC2..0xF5);
    Some(Joins {
        pairs,
        bytes,
        firm: std::array::from_fn(|byte| match grammar.byte_level {
            true => atom(byte),
            false => byte < 0x80 && (atom(byte) || stands),
        }),
        wide_firm: match grammar.byte_level {
            true => wide.into_iter().all(atom),
            false => stands,
        },
    })
}
