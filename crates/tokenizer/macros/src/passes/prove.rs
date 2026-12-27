// SPDX-License-Identifier: Apache-2.0
//! Where no merge reaches, proved once from the grammar.
//!
//! A token that lies across two neighbouring characters of a word is made by a merge of a
//! token that ends in the first and one that starts with the second. If no merge a word can
//! make joins two such tokens, nothing ever lies across them: the word's symbols on one
//! side merge as they would with nothing on the other, in whatever order the two sides
//! take turns. So the tokens of the word are the tokens of what is before the two
//! characters' meeting and then the tokens of what is after.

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

pub struct Joins {
    /// The pairs of characters some merge reaches across: an end of its left token and a
    /// start of its right one. For a byte-level grammar a character is a byte.
    pub pairs: HashSet<(u32, u32)>,
    /// The characters of one byte that are a symbol of their own in every word: any other
    /// may be no symbol, or one with its neighbour, and what is on its two sides then meets.
    pub firm: [bool; 256],
    /// Whether a character of more than one byte is always a symbol of its own.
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
        self.pairs.contains(&pair) || !firm(before) || !firm(after)
    }

    /// `word` as the stretches no merge reaches out of.
    pub fn stretches<'w>(&self, word: &'w [u8], byte_level: bool) -> Vec<&'w [u8]> {
        let wide = |at: usize| match (byte_level, word[at]) {
            (true, _) | (_, ..0x80) => 1,
            (_, ..0xE0) => 2,
            (_, ..0xF0) => 3,
            _ => 4,
        };
        let mut stretches = Vec::new();
        let (mut from, mut at) = (0, 0);
        while at < word.len() {
            let next = (at + wide(at)).min(word.len());
            let after = next < word.len();
            let end = (next + if after { wide(next) } else { 0 }).min(word.len());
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
    let ends = |piece: &[u8]| -> Option<(u32, u32)> {
        if grammar.byte_level {
            return Some((*piece.first()? as u32, *piece.last()? as u32));
        }
        let text = std::str::from_utf8(piece).ok()?;
        let (first, last) = (text.chars().next()?, text.chars().next_back()?);
        let of = |c: char| character(c.encode_utf8(&mut [0; 4]).as_bytes());
        Some((of(first), of(last)))
    };
    let mut pairs = HashSet::new();
    for (left, right, _) in derived.split.iter().flatten() {
        if stand_ins.contains(left) || stand_ins.contains(right) {
            return None;
        }
        let (_, last) = ends(&grammar.pieces[*left as usize])?;
        let (first, _) = ends(&grammar.pieces[*right as usize])?;
        pairs.insert((last, first));
    }
    let atom = |byte: usize| {
        (0..grammar.ids).any(|id| derived.atoms[id] && grammar.pieces[id] == [byte as u8])
    };
    // A character that is no token is the tokens of its bytes, where there is one for each
    // byte; or the unknown token, which is one of its own unless such are fused; or nothing.
    let spelled = grammar.byte_fallback
        && (0..256).all(|byte| grammar.id_of(&format!("<0x{byte:02X}>")) != EMPTY);
    let stands = spelled || (grammar.unk != EMPTY && !grammar.fuse_unk);
    Some(Joins {
        pairs,
        firm: std::array::from_fn(|byte| match grammar.byte_level {
            true => atom(byte),
            false => byte < 0x80 && (atom(byte) || stands),
        }),
        wide_firm: !grammar.byte_level && stands,
    })
}
