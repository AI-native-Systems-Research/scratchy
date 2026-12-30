// SPDX-License-Identifier: Apache-2.0
//! What a tokenizer is written as: its tables, and the items beside them.

use std::collections::BTreeMap;

use scratchy_tokenizer_core::data::{U32s, Width};
use sha2::{Digest, Sha256};

use crate::HOME;
use crate::dfa;

/// Tables as they are in a binary, each a static named by what is in it: a table two tokenizers
/// have is one of one name.
#[derive(Default)]
pub struct Tables(BTreeMap<String, Vec<u8>>);

impl Tables {
    /// The name of the table that is `bytes`, which is one of these from now on.
    fn put(&mut self, bytes: Vec<u8>) -> String {
        let hash = Sha256::digest(&bytes);
        let hash = hash.iter().take(16).map(|byte| format!("{byte:02X}"));
        let name = format!("T{}", hash.collect::<String>());
        self.0.entry(name.clone()).or_insert(bytes);
        name
    }

    /// Has those of `other` too.
    pub fn extend(&mut self, other: Tables) {
        self.0.extend(other.0);
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.0.get(name).map(Vec::as_slice)
    }

    /// The statics, each of the bytes that `bytes` says the source of by its name: a reference to
    /// an array of them.
    pub fn statics(&self, bytes: impl Fn(&str) -> String) -> String {
        let lined = format!("{HOME}::tables::Lined");
        let each = self.0.iter().map(|(name, table)| {
            let (len, bytes) = (table.len(), bytes(name));
            format!("pub(crate) static {name}: {lined}<{len}> = {lined}::of(*{bytes});\n")
        });
        each.collect()
    }
}

/// What one tokenizer is written as: its tables, and the items beside them, which are the types
/// that are its own.
#[derive(Default)]
pub(crate) struct Blobs {
    pub(crate) tables: Tables,
    pub(crate) items: String,
}

impl Blobs {
    /// The table that is `bytes`, an array of as many of them.
    pub(crate) fn bytes(&mut self, bytes: Vec<u8>) -> String {
        format!("{}.bytes()", self.tables.put(bytes))
    }

    /// The table of `values`, each of as few bytes as the largest has.
    pub(crate) fn u32s(&mut self, values: &[u32]) -> String {
        self.numbers(values, Width::of(values))
    }

    /// The table of `values`, each of four bytes: one that is read too often to be cut out of
    /// more than it is.
    pub(crate) fn wide(&mut self, values: &[u32]) -> String {
        self.numbers(values, Width::Four)
    }

    fn numbers(&mut self, values: &[u32], width: Width) -> String {
        let bytes = usize::from(width.bytes());
        let mut table: Vec<u8> = (values.iter())
            .flat_map(|value| value.to_le_bytes().into_iter().take(bytes))
            .collect();
        if width == Width::Three {
            table.extend([0; U32s::AFTER]);
        }
        let table = self.bytes(table);
        format!("{HOME}::tables::U32s::of({table}, {HOME}::tables::Width::{width:?})")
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

    /// The automaton that is `table`: its type, and the expression of it.
    pub(crate) fn dfa(&mut self, table: &dfa::Table) -> (String, String) {
        let (stride, start, last_match) = (table.stride, table.start, table.last_match);
        let of = format!(
            "{HOME}::tables::Dfa::of({:?}, {}, {})",
            table.classes,
            self.u32s(&table.transitions),
            self.u32s(&table.patterns),
        );
        let dfa = format!("{HOME}::tables::Dfa<{stride}, {start}, {last_match}>");
        (dfa, of)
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
