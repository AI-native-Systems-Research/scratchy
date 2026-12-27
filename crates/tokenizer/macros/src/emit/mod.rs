// SPDX-License-Identifier: Apache-2.0
//! The back end: the Rust that is one tokenizer, and the tables it reads.

pub mod model;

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
        format!("B{index}")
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

pub fn leak(bytes: Vec<u8>) -> &'static [u8] {
    Box::leak(bytes.into_boxed_slice())
}

pub fn set(bits: &mut [u8], id: u32) {
    bits[id as usize >> 3] |= 1 << (id & 7);
}

/// A Rust string literal.
pub fn quote(text: &str) -> String {
    format!("{text:?}")
}

/// `template` with each `${NAME}` written as its value, and each line that starts `//#FLAG`
/// kept, without that, if the flag is set (`//#!FLAG`: if it is not), and left out otherwise.
pub fn fill(template: &str, values: &[(&str, String)], flags: &[(&str, bool)]) -> String {
    let mut code = String::new();
    for line in template.lines() {
        let kept = match line.trim_start().strip_prefix("//#") {
            None => Some(line),
            Some(rest) => {
                let (name, rest) = rest.split_once(' ').unwrap_or((rest, ""));
                let (name, wanted) = match name.strip_prefix('!') {
                    Some(name) => (name, false),
                    None => (name, true),
                };
                let set = flags.iter().any(|(flag, set)| *flag == name && *set);
                (set == wanted).then_some(rest)
            }
        };
        if let Some(line) = kept {
            code += line;
            code.push('\n');
        }
    }
    for (name, value) in values {
        code = code.replace(&format!("${{{name}}}"), value);
    }
    code
}
