// SPDX-License-Identifier: Apache-2.0
//! What one expansion writes into the binary: its tables, and the items beside them.

use crate::HOME;
use crate::dfa;

/// The tables of one expansion, each written into the binary once, and the items written
/// beside them: the types that are this tokenizer's own.
#[derive(Default)]
pub struct Blobs(pub Vec<Vec<u8>>, pub String);

impl Blobs {
    const PLACEHOLDER: &'static str = "__scratchy_tokenizer_table_";

    /// What stands for table `index` in the generated source until the literal takes its place.
    pub fn name(index: usize) -> String {
        format!("{}{index}", Self::PLACEHOLDER)
    }

    pub fn index(ident: &str) -> Option<usize> {
        ident.strip_prefix(Self::PLACEHOLDER)?.parse().ok()
    }

    /// The name of the static holding `bytes`, which is an array of as many bytes. Equal
    /// tables are one static.
    pub fn table(&mut self, bytes: Vec<u8>) -> String {
        let index = self.0.iter().position(|b| *b == bytes).unwrap_or_else(|| {
            self.0.push(bytes);
            self.0.len() - 1
        });
        format!("B{index}.0")
    }

    /// [`Self::table`] as a slice.
    pub fn bytes(&mut self, bytes: Vec<u8>) -> String {
        format!("&{}", self.table(bytes))
    }

    pub fn u32s(&mut self, values: &[u32]) -> String {
        let table = self.bytes(le(values));
        format!("{HOME}::tables::U32s({table})")
    }

    pub fn bits(&mut self, bits: &[u8]) -> String {
        let table = self.bytes(bits.to_vec());
        format!("{HOME}::tables::Bits({table})")
    }

    pub fn pieces(&mut self, pieces: &[Vec<u8>]) -> String {
        let (ends, pool) = pack(pieces);
        let (ends, pool) = (self.u32s(&ends), self.bytes(pool));
        format!("{HOME}::tables::Pieces {{ ends: {ends}, pool: {pool} }}")
    }

    pub fn dfa(&mut self, table: &dfa::Table) -> String {
        format!(
            "{HOME}::tables::Dfa {{ classes: {:?}, stride: {}, start: {}, last_match: {}, \
             transitions: {}, patterns: {} }}",
            table.classes,
            table.stride,
            table.start,
            table.last_match,
            self.u32s(&table.transitions),
            self.u32s(&table.patterns),
        )
    }
}

pub fn le(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Pieces as they are read: where each ends, and all of them end to end.
pub fn pack(pieces: &[Vec<u8>]) -> (Vec<u32>, Vec<u8>) {
    let mut ends = vec![0u32];
    let mut pool = Vec::new();
    for piece in pieces {
        pool.extend_from_slice(piece);
        ends.push(pool.len() as u32);
    }
    (ends, pool)
}

pub fn set(bits: &mut [u8], id: u32) {
    bits[id as usize >> 3] |= 1 << (id & 7);
}

/// A Rust string literal.
pub fn quote(text: &str) -> String {
    format!("{text:?}")
}
