// SPDX-License-Identifier: Apache-2.0
//! What one expansion writes into the binary: its tables, and the items beside them.

use scratchy_tokenizer_core::data::U32s;

use crate::HOME;
use crate::dfa;

/// The tables of one expansion, each written into the binary once, and the items written
/// beside them: the types that are this tokenizer's own.
#[derive(Default)]
pub(crate) struct Blobs(pub Vec<Vec<u8>>, pub String);

impl Blobs {
    const PLACEHOLDER: &'static str = "__scratchy_tokenizer_table_";

    /// What stands for table `index` in the generated source until the literal takes its place.
    pub(crate) fn name(index: usize) -> String {
        format!("{}{index}", Self::PLACEHOLDER)
    }

    pub(crate) fn index(ident: &str) -> Option<usize> {
        ident.strip_prefix(Self::PLACEHOLDER)?.parse().ok()
    }

    /// The table that is `bytes`, an array of as many of them. Equal tables are one static.
    pub(crate) fn bytes(&mut self, bytes: Vec<u8>) -> String {
        let index = self.0.iter().position(|b| *b == bytes).unwrap_or_else(|| {
            self.0.push(bytes);
            self.0.len() - 1
        });
        format!("B{index}.bytes()")
    }

    /// The table of `values`, each of as few bytes as the largest has.
    pub(crate) fn u32s(&mut self, values: &[u32]) -> String {
        let most = values
            .iter()
            .max()
            .map_or(0, |most| most.checked_ilog2().unwrap_or(0));
        let wide = most as usize / 8 + 1;
        let mut table: Vec<u8> = (values.iter())
            .flat_map(|value| value.to_le_bytes().into_iter().take(wide))
            .collect();
        if wide == 3 {
            table.extend([0; U32s::AFTER]);
        }
        let table = self.bytes(table);
        format!("{HOME}::tables::U32s::of::<{wide}>({table})")
    }

    /// The table of `values`, each of four bytes: one that is read too often to be cut out of
    /// more than it is.
    pub(crate) fn wide(&mut self, values: &[u32]) -> String {
        let table = values.iter().flat_map(|value| value.to_le_bytes());
        let table = self.bytes(table.collect());
        format!("{HOME}::tables::U32s::of::<4>({table})")
    }

    pub(crate) fn bits(&mut self, bits: &[u8]) -> String {
        let table = self.bytes(bits.to_vec());
        format!("{HOME}::tables::Bits::of({table})")
    }

    pub(crate) fn pieces(&mut self, pieces: &[Vec<u8>]) -> String {
        let (ends, pool) = pack(pieces);
        let (ends, pool) = (self.wide(&ends), self.bytes(pool));
        format!("{HOME}::tables::Pieces {{ ends: {ends}, pool: {pool} }}")
    }

    pub(crate) fn dfa(&mut self, table: &dfa::Table) -> String {
        format!(
            "{HOME}::tables::Dfa::of::<{}, {}, {}>({:?}, {}, {})",
            table.stride,
            table.start,
            table.last_match,
            table.classes,
            self.u32s(&table.transitions),
            self.u32s(&table.patterns),
        )
    }
}

/// Pieces as they are read: where each ends, and all of them end to end.
pub(crate) fn pack(pieces: &[Vec<u8>]) -> (Vec<u32>, Vec<u8>) {
    let mut ends = vec![0u32];
    let mut pool = Vec::new();
    for piece in pieces {
        pool.extend_from_slice(piece);
        ends.push(pool.len() as u32);
    }
    (ends, pool)
}

pub(crate) fn set(bits: &mut [u8], id: u32) {
    bits[id as usize >> 3] |= 1 << (id & 7);
}

/// A Rust string literal.
pub(crate) fn quote(text: &str) -> String {
    format!("{text:?}")
}
