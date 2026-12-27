// SPDX-License-Identifier: Apache-2.0
//! The front end: a `tokenizer.json`'s model as the grammar the passes read. Nothing is
//! decided here, and nothing is laid out: this is what the file says, with its tokens named
//! by id and spelled as the model reads them.

use std::collections::HashMap;

use scratchy_tokenizer_core::data::EMPTY;
use serde_json::Value;

use crate::stages::{Fail, flag, kind, missing};

/// One grammar: the vocabulary and the merge list of a `"model": {"type": "BPE"}`, and what
/// the stages around it mean for it.
pub struct Grammar<'d> {
    /// Whether a word is its bytes (a `ByteLevel` pre-tokenizer), or its characters.
    pub byte_level: bool,
    /// Whether a pre-tokenizer splits the text into words, or the text is one word.
    pub splits: bool,
    /// A normalizer's one character written for one ASCII character, which the model is
    /// built as if its tokens were spelled with: the ASCII character, and the other.
    pub spelled_with: Option<(char, char)>,
    pub vocab: HashMap<&'d str, u32>,
    /// One past the largest id, added tokens included.
    pub ids: usize,
    /// What the model reads each token as: its bytes, for a byte-level model, and its text
    /// otherwise.
    pub pieces: Vec<Vec<u8>>,
    /// The tokens a word can be or hold: one the alphabet cannot spell is none.
    pub insertable: Vec<bool>,
    /// The merge list: each pair's rank, which is its place in the list. A pair named twice
    /// is the later of the two, as it is for `tokenizers`.
    pub ranks: HashMap<(u32, u32), u32>,
    /// The token each merge makes, by rank.
    pub merged: Vec<u32>,
    pub ignore_merges: bool,
    pub byte_fallback: bool,
    /// `unk_token`, or [`EMPTY`].
    pub unk: u32,
    pub fuse_unk: bool,
}

/// The character the byte-level alphabet writes each byte as: itself where that is a printable
/// character, and the characters from U+0100 on, in order, where it is not.
pub fn byte_alphabet() -> [char; 256] {
    let mut next = 256u32;
    std::array::from_fn(|byte| {
        let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if printable { byte as u32 } else { next };
        next += !printable as u32;
        char::from_u32(code).expect("below U+0200")
    })
}

/// What a model reads a token written `token` as: its bytes, for a byte-level model, and its
/// text otherwise. A token the byte-level alphabet cannot spell is one no word can be.
fn spell(byte_level: bool, spelled_with: Option<(char, char)>, token: &str) -> Option<Vec<u8>> {
    if byte_level {
        let alphabet = byte_alphabet();
        let byte_of = |c: char| alphabet.iter().position(|other| *other == c);
        token.chars().map(|c| Some(byte_of(c)? as u8)).collect()
    } else if let Some((from, to)) = spelled_with {
        (!token.contains(from)).then(|| {
            token
                .replace(to, from.encode_utf8(&mut [0; 4]))
                .into_bytes()
        })
    } else {
        Some(token.as_bytes().to_vec())
    }
}

impl<'d> Grammar<'d> {
    /// Reads `model`. `added` are the ids of the tokens added beside it.
    pub fn read(
        model: &'d Value,
        added: impl Iterator<Item = u32>,
        (byte_level, splits): (bool, bool),
        spelled_with: Option<(char, char)>,
    ) -> Result<Self, Fail> {
        if kind(model) != "BPE" {
            return Err(missing("model", kind(model)));
        }
        if model["dropout"].as_f64().is_some_and(|p| p != 0.0) {
            return Err(missing("model", "BPEWithDropout"));
        }
        let affix = |key: &str| model[key].as_str().is_some_and(|s| !s.is_empty());
        if affix("continuing_subword_prefix") || affix("end_of_word_suffix") {
            return Err(missing("model", "BPEWithAffixes"));
        }
        let vocab: HashMap<&str, u32> = model["vocab"]
            .as_object()
            .ok_or("the model has no vocab")?
            .iter()
            .map(|(token, id)| Some((token.as_str(), u32::try_from(id.as_u64()?).ok()?)))
            .collect::<Option<_>>()
            .ok_or("a vocab id that is not a u32")?;
        let ids = vocab
            .values()
            .copied()
            .chain(added)
            .max()
            .map_or(0, |id| id as usize + 1);

        let mut pieces = vec![Vec::new(); ids];
        let mut insertable = vec![false; ids];
        for (token, id) in &vocab {
            if let Some(bytes) = spell(byte_level, spelled_with, token) {
                pieces[*id as usize] = bytes;
                insertable[*id as usize] = true;
            }
        }

        let mut ranks: HashMap<(u32, u32), u32> = HashMap::new();
        let mut merged = Vec::new();
        for (rank, merge) in model["merges"].as_array().into_iter().flatten().enumerate() {
            let (left, right) = match merge {
                Value::String(both) => both.split_once(' '),
                _ => merge[0].as_str().zip(merge[1].as_str()),
            }
            .ok_or_else(|| format!("merge {rank} is not a pair of tokens"))?;
            let id = |token: &str| {
                vocab
                    .get(token)
                    .copied()
                    .ok_or_else(|| format!("merge {rank} names {token:?}, which is no token"))
            };
            ranks.insert((id(left)?, id(right)?), rank as u32);
            merged.push(id(&format!("{left}{right}"))?);
        }
        let unk = model["unk_token"]
            .as_str()
            .and_then(|token| vocab.get(token).copied())
            .unwrap_or(EMPTY);
        Ok(Grammar {
            byte_level,
            splits,
            spelled_with,
            vocab,
            ids,
            pieces,
            insertable,
            ranks,
            merged,
            ignore_merges: flag(model, "ignore_merges"),
            byte_fallback: flag(model, "byte_fallback"),
            unk,
            fuse_unk: flag(model, "fuse_unk"),
        })
    }

    /// The id of `token`, or [`EMPTY`].
    pub fn id_of(&self, token: &str) -> u32 {
        self.vocab.get(token).copied().unwrap_or(EMPTY)
    }

    /// What the model reads a token written `token` as, if the alphabet can spell it.
    pub fn spell(&self, token: &str) -> Option<Vec<u8>> {
        spell(self.byte_level, self.spelled_with, token)
    }

    /// What a word is before any merge: the tokens that are one byte, or one character.
    pub fn atoms(&self) -> Vec<bool> {
        (0..self.ids)
            .map(|id| {
                let piece = &self.pieces[id];
                let one = match self.byte_level {
                    true => piece.len() == 1,
                    false => std::str::from_utf8(piece).is_ok_and(|text| text.chars().count() == 1),
                };
                self.insertable[id] && one
            })
            .collect()
    }

    /// The merges a word can make: one of a token no word can hold is never made.
    pub fn made(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.ranks.keys().copied().filter(|(left, right)| {
            self.insertable[*left as usize] && self.insertable[*right as usize]
        })
    }

    /// The tokens that stand for text other than their own: the unknown token, and the
    /// tokens of bytes a model of characters falls back to.
    pub fn stand_ins(&self) -> Vec<u32> {
        let mut stand_ins: Vec<u32> = Some(self.unk)
            .into_iter()
            .filter(|id| *id != EMPTY)
            .collect();
        if !self.byte_level && self.byte_fallback {
            stand_ins.extend(
                (0..256)
                    .map(|byte| self.id_of(&format!("<0x{byte:02X}>")))
                    .filter(|id| *id != EMPTY),
            );
        }
        stand_ins
    }

    /// How many bytes the longest token is: a longer word is no token.
    pub fn longest(&self) -> usize {
        self.pieces.iter().map(Vec::len).max().unwrap_or(0)
    }
}
