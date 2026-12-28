// SPDX-License-Identifier: Apache-2.0
//! The front end: a `tokenizer.json`'s model as the grammar the passes read. Nothing is
//! decided here, and nothing is laid out: this is what the file says, with its tokens named
//! by id and spelled as the model reads them.

use std::collections::HashMap;

use scratchy_tokenizer_core::data::EMPTY;
use scratchy_tokenizer_core::names::bytes_of;
use serde_json::Value;

use crate::stages::{Fail, flag, kind, missing};

/// One grammar: the vocabulary and the merge list of a `"model": {"type": "BPE"}`, and what
/// the stages around it mean for it.
pub(crate) struct Grammar<'d> {
    alphabet: Alphabet,
    pub(crate) words: Words,
    pub(crate) vocab: HashMap<&'d str, u32>,
    /// One past the largest id, added tokens included.
    pub(crate) ids: usize,
    /// What the model reads each token as: its bytes, for a byte-level model, and its text
    /// otherwise.
    pub(crate) pieces: Vec<Vec<u8>>,
    /// The tokens a word can be or hold: one the alphabet cannot spell is none.
    pub(crate) insertable: Vec<bool>,
    /// The merge list: each pair's rank, which is its place in the list. A pair named twice
    /// is the later of the two, as it is for `tokenizers`.
    pub(crate) ranks: HashMap<(u32, u32), u32>,
    /// The token each merge makes, by rank.
    pub(crate) merged: Vec<u32>,
    pub(crate) ignore_merges: bool,
    pub(crate) byte_fallback: bool,
    /// `unk_token`, or [`EMPTY`].
    pub(crate) unk: u32,
    pub(crate) fuse_unk: bool,
}

/// What the words of a text are.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Words {
    /// What a pre-tokenizer splits it into.
    Split,
    /// The text, which is one word.
    Whole,
}

/// What a model reads its tokens as.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Alphabet {
    /// Their bytes, which the byte-level alphabet spells (a `ByteLevel` pre-tokenizer).
    Bytes,
    /// Their text.
    Text,
    /// Their text, as if it were spelled with the first of these characters, which is ASCII, and
    /// not the second, which a normalizer writes for it.
    TextWith(char, char),
}

impl Alphabet {
    /// What a token written `token` is read as. One the alphabet cannot spell is one no word can
    /// be.
    fn spell(self, token: &str) -> Option<Vec<u8>> {
        match self {
            Alphabet::Bytes => bytes_of(token),
            Alphabet::Text => Some(token.as_bytes().to_vec()),
            Alphabet::TextWith(from, to) => (!token.contains(from)).then(|| {
                token
                    .replace(to, from.encode_utf8(&mut [0; 4]))
                    .into_bytes()
            }),
        }
    }
}

impl<'d> Grammar<'d> {
    /// Reads `model`. `added` are the ids of the tokens added beside it.
    pub(crate) fn read(
        model: &'d Value,
        added: impl Iterator<Item = u32>,
        words: Words,
        alphabet: Alphabet,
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
            if let Some(bytes) = alphabet.spell(token) {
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
            alphabet,
            words,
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

    /// Whether a word is its bytes, or its characters.
    pub(crate) fn byte_level(&self) -> bool {
        self.alphabet == Alphabet::Bytes
    }

    /// The id of `token`, or [`EMPTY`].
    pub(crate) fn id_of(&self, token: &str) -> u32 {
        self.vocab.get(token).copied().unwrap_or(EMPTY)
    }

    /// What the model reads a token written `token` as, if the alphabet can spell it.
    pub(crate) fn spell(&self, token: &str) -> Option<Vec<u8>> {
        self.alphabet.spell(token)
    }

    /// What a word is before any merge: the tokens that are one byte, or one character.
    pub(crate) fn atoms(&self) -> Vec<bool> {
        (0..self.ids)
            .map(|id| {
                let piece = &self.pieces[id];
                let one = match self.byte_level() {
                    true => piece.len() == 1,
                    false => std::str::from_utf8(piece).is_ok_and(|text| text.chars().count() == 1),
                };
                self.insertable[id] && one
            })
            .collect()
    }

    /// The tokens that stand for text other than their own: the unknown token, and the
    /// tokens of bytes a model of characters falls back to.
    pub(crate) fn stand_ins(&self) -> Vec<u32> {
        let mut stand_ins: Vec<u32> = Some(self.unk)
            .into_iter()
            .filter(|id| *id != EMPTY)
            .collect();
        if !self.byte_level() && self.byte_fallback {
            stand_ins.extend(
                (0..256)
                    .map(|byte| self.id_of(&format!("<0x{byte:02X}>")))
                    .filter(|id| *id != EMPTY),
            );
        }
        stand_ins
    }
}
