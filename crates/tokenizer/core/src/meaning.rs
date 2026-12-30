// SPDX-License-Identifier: Apache-2.0
//! What a `tokenizer.json` means: the file, less all that changes nothing.
//!
//! One tokenizer is written many ways. A file says how to cut a text short and how to pad one, which
//! is not the tokenizer's to do; it says where a token's text is taken to start, which changes no id;
//! it leaves out what is as it mostly is, or writes that out; it writes a merge as one string or as
//! two. A checkpoint's copy is written anew by each program that saves it.
//!
//! [`Meaning`] is what is left. The compiler reads a file through it and nothing else, so two files
//! of one meaning are one tokenizer, whatever their bytes: what is left out here is nothing the
//! compiler can have looked at.

use std::fmt;

use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

/// What one `tokenizer.json` means.
#[derive(Debug, PartialEq)]
pub struct Meaning(Value);

/// What a meaning is known by.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Digest([u8; 32]);

impl Digest {
    /// The digest that is these bytes, as a program that was handed one has it.
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(to, "{byte:02x}"))
    }
}

/// A file that is no `tokenizer.json`.
#[derive(Debug)]
pub struct NotATokenizer(serde_json::Error);

impl fmt::Display for NotATokenizer {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(to, "not a tokenizer.json: {}", self.0)
    }
}

impl std::error::Error for NotATokenizer {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

impl Meaning {
    /// The meaning of `tokenizer`, the bytes of a `tokenizer.json`, for a checkpoint that beside it
    /// names `registered` as special tokens.
    ///
    /// Hugging Face's `transformers` adds those it has not to the tokenizer it loads: one the
    /// vocabulary has keeps its id, and one it has not is given the next.
    pub fn read(tokenizer: &[u8], registered: &[String]) -> Result<Self, NotATokenizer> {
        let mut file: Value = serde_json::from_slice(tokenizer).map_err(NotATokenizer)?;
        let mut stanza = |name: &str| file[name].take();
        let model = model(stanza("model"));
        let mut added = match stanza("added_tokens") {
            Value::Array(tokens) => tokens.into_iter().map(added_token).collect(),
            _ => Vec::new(),
        };
        register(&mut added, &model["vocab"], registered);
        // The order they are written in is no part of it: a token has its id.
        added.sort_by_key(|token| token["id"].as_u64());
        Ok(Meaning(json!({
            "added_tokens": added,
            "normalizer": stanza("normalizer"),
            "pre_tokenizer": pre_tokenizer(stanza("pre_tokenizer")),
            "post_processor": post_processor(stanza("post_processor")),
            "decoder": decoder(stanza("decoder")),
            "model": model,
        })))
    }

    /// It, as the `tokenizer.json` that says no more.
    pub fn file(&self) -> &Value {
        &self.0
    }

    pub fn digest(&self) -> Digest {
        let mut hash = Sha256::new();
        digest(&self.0, &mut hash);
        Digest(hash.finalize().into())
    }
}

/// Digests `value`, its keys in order: which order a map has them in is the program's to say.
fn digest(value: &Value, hash: &mut Sha256) {
    let mut text = |kind: u8, text: &str| {
        hash.update([kind]);
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text);
    };
    match value {
        Value::Null => text(b'0', ""),
        Value::Bool(is) => text(b'b', if *is { "1" } else { "" }),
        Value::Number(number) => text(b'n', &number.to_string()),
        Value::String(string) => text(b's', string),
        Value::Array(all) => {
            text(b'a', &all.len().to_string());
            all.iter().for_each(|one| digest(one, hash));
        }
        Value::Object(map) => {
            text(b'o', &map.len().to_string());
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_unstable_by_key(|(key, _)| *key);
            for (key, one) in entries {
                hash.update((key.len() as u64).to_le_bytes());
                hash.update(key);
                digest(one, hash);
            }
        }
    }
}

fn kind(stanza: &Value) -> &str {
    stanza["type"].as_str().unwrap_or_default()
}

/// `stanza`, of its keys those of `keep` alone, each that it leaves out as it then is.
fn keeping<const N: usize>(mut stanza: Value, keep: [(&str, Value); N]) -> Value {
    let kept = keep.map(|(key, otherwise)| {
        let value = match stanza[key].take() {
            Value::Null => otherwise,
            value => value,
        };
        (key.to_string(), value)
    });
    let kind = ("type".to_string(), stanza["type"].take());
    Value::Object(Map::from_iter(kept.into_iter().chain([kind])))
}

/// The stages `stanza` has under `name`, each read by `each`, with those that are nothing left out;
/// and where that leaves one, that one.
fn sequence(mut stanza: Value, name: &str, each: fn(Value) -> Value) -> Value {
    let Value::Array(stages) = stanza[name].take() else {
        return stanza;
    };
    let mut stages: Vec<Value> = stages
        .into_iter()
        .map(each)
        .filter(|stage| !stage.is_null())
        .collect();
    match stages.len() {
        1 => stages.remove(0),
        _ => json!({"type": "Sequence", name: stages}),
    }
}

fn pre_tokenizer(stanza: Value) -> Value {
    match kind(&stanza) {
        "Sequence" => sequence(stanza, "pretokenizers", pre_tokenizer),
        // `trim_offsets` is where a token is said to start.
        "ByteLevel" => keeping(
            stanza,
            [
                ("add_prefix_space", json!(false)),
                ("use_regex", json!(true)),
            ],
        ),
        "Split" => keeping(
            stanza,
            [
                ("pattern", Value::Null),
                ("behavior", Value::Null),
                ("invert", json!(false)),
            ],
        ),
        "Metaspace" => {
            let scheme = match stanza["add_prefix_space"].as_bool() {
                Some(false) => "never",
                _ => stanza["prepend_scheme"].as_str().unwrap_or("always"),
            };
            json!({
                "type": "Metaspace",
                "replacement": stanza["replacement"],
                "prepend_scheme": scheme,
                "split": stanza["split"].as_bool().unwrap_or(true),
            })
        }
        _ => stanza,
    }
}

/// A `ByteLevel` post-processor says where tokens start, and so is nothing. A template is what it
/// puts around one text.
fn post_processor(stanza: Value) -> Value {
    match kind(&stanza) {
        "ByteLevel" => Value::Null,
        "Sequence" => match sequence(stanza, "processors", post_processor) {
            none if none["processors"].as_array().is_some_and(Vec::is_empty) => Value::Null,
            stages => stages,
        },
        "TemplateProcessing" => {
            let part = |part: &Value| match part["SpecialToken"]["id"].as_str() {
                Some(token) => json!({"SpecialToken": {"id": token}}),
                None if part["Sequence"].is_null() => part.clone(),
                None => json!({"Sequence": {}}),
            };
            let single = stanza["single"].as_array();
            let single: Vec<Value> = single.into_iter().flatten().map(part).collect();
            let named = single
                .iter()
                .filter_map(|part| part["SpecialToken"]["id"].as_str());
            let tokens: Map<String, Value> = named
                .map(|token| {
                    let ids = &stanza["special_tokens"][token]["ids"];
                    (token.to_string(), json!({"ids": ids}))
                })
                .collect();
            if single.iter().all(|part| !part["Sequence"].is_null()) {
                return Value::Null;
            }
            json!({"type": "TemplateProcessing", "single": single, "special_tokens": tokens})
        }
        _ => stanza,
    }
}

/// A `ByteLevel` decoder reads none of the flags it is written with.
fn decoder(stanza: Value) -> Value {
    match kind(&stanza) {
        "ByteLevel" => json!({"type": "ByteLevel"}),
        _ => stanza,
    }
}

fn model(mut stanza: Value) -> Value {
    if kind(&stanza) != "BPE" {
        return stanza;
    }
    let merges: Vec<Value> = match stanza["merges"].take() {
        Value::Array(merges) => merges
            .into_iter()
            .map(|merge| {
                let two = merge.as_str().and_then(|both| both.split_once(' '));
                two.map(|(left, right)| json!([left, right]))
                    .unwrap_or(merge)
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut stanza = keeping(
        stanza,
        [
            ("vocab", json!({})),
            ("dropout", json!(0.0)),
            ("unk_token", Value::Null),
            ("continuing_subword_prefix", json!("")),
            ("end_of_word_suffix", json!("")),
            ("fuse_unk", json!(false)),
            ("byte_fallback", json!(false)),
            ("ignore_merges", json!(false)),
        ],
    );
    stanza["merges"] = Value::Array(merges);
    stanza
}

fn added_token(token: Value) -> Value {
    let flag = |name: &str| token[name].as_bool().unwrap_or(false);
    json!({
        "id": token["id"],
        "content": token["content"],
        "special": flag("special"),
        "lstrip": flag("lstrip"),
        "rstrip": flag("rstrip"),
        "single_word": flag("single_word"),
        "normalized": flag("normalized"),
    })
}

/// Adds to `added` the special tokens among `registered` that it has not.
fn register(added: &mut Vec<Value>, vocab: &Value, registered: &[String]) {
    let vocab = vocab.as_object();
    let ids =
        (added.iter().map(|token| &token["id"])).chain(vocab.into_iter().flat_map(Map::values));
    let mut next = ids.filter_map(Value::as_u64).max().map_or(0, |id| id + 1);
    for name in registered {
        let known = added
            .iter()
            .position(|token| token["content"] == json!(name));
        if known.is_some_and(|known| added[known]["special"] == json!(true)) {
            continue;
        }
        let id = known
            .map(|known| added.remove(known)["id"].take())
            .or_else(|| vocab.and_then(|vocab| vocab.get(name)).cloned())
            .unwrap_or_else(|| {
                next += 1;
                json!(next - 1)
            });
        added.push(added_token(
            json!({"id": id, "content": name, "special": true}),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(file: &Value) -> Meaning {
        Meaning::read(file.to_string().as_bytes(), &[]).expect("a tokenizer.json")
    }

    /// A file as `tokenizers` writes one today.
    fn file() -> Value {
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 3, "content": "<end>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<tool>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": false},
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": true, "use_regex": true},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": true,
                "trim_offsets": false, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
                "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
                "byte_fallback": false, "ignore_merges": false,
                "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
        })
    }

    /// Every way here of writing the same tokenizer otherwise is one meaning, and one digest.
    #[test]
    fn what_changes_nothing_is_no_part_of_it() {
        type Edit = fn(&mut Value);
        let same: [(&str, Edit); 8] = [
            ("truncation", |file| {
                file["truncation"] = json!({"max_length": 2048})
            }),
            ("padding", |file| file["padding"] = json!({"pad_id": 0})),
            ("a merge as one string", |file| {
                file["model"]["merges"] = json!(["a b"]);
            }),
            ("the decoder's flags", |file| {
                file["decoder"] = json!({"type": "ByteLevel"});
            }),
            ("where a token starts", |file| {
                file["pre_tokenizer"]["trim_offsets"] = json!(false);
                file["post_processor"] = Value::Null;
            }),
            ("a flag left out that is as it mostly is", |file| {
                file["model"] = json!({"type": "BPE", "vocab": {"b": 1, "ab": 2, "a": 0},
                    "merges": [["a", "b"]]});
                file["pre_tokenizer"] = json!({"type": "ByteLevel"});
            }),
            ("the order of the added tokens", |file| {
                let added = file["added_tokens"].as_array_mut().expect("added tokens");
                added.reverse();
            }),
            ("a sequence of one", |file| {
                let one = file["pre_tokenizer"].take();
                file["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [one]});
            }),
        ];
        let meaning = read(&file());
        for (name, edit) in same {
            let mut other = file();
            edit(&mut other);
            assert_ne!(other, file(), "{name}: the edit does nothing");
            assert_eq!(read(&other), meaning, "{name}");
            assert_eq!(read(&other).digest(), meaning.digest(), "{name}");
        }
    }

    /// Every one of these makes other ids of some text, or other text of some ids.
    #[test]
    fn what_changes_something_is() {
        type Edit = fn(&mut Value);
        let other: [(&str, Edit); 8] = [
            ("a token's id", |file| {
                file["added_tokens"][0]["id"] = json!(5)
            }),
            ("a token's being special", |file| {
                file["added_tokens"][1]["special"] = json!(true);
            }),
            ("an added token", |file| {
                file["added_tokens"].as_array_mut().expect("tokens").pop();
            }),
            ("the normalizer", |file| file["normalizer"] = Value::Null),
            ("the split", |file| {
                file["pre_tokenizer"]["use_regex"] = json!(false);
            }),
            ("the frame", |file| {
                file["post_processor"] = json!({"type": "TemplateProcessing",
                    "single": [{"SpecialToken": {"id": "<end>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}}],
                    "special_tokens": {"<end>": {"ids": [3]}}});
            }),
            ("the merges", |file| file["model"]["merges"] = json!([])),
            ("ignore_merges", |file| {
                file["model"]["ignore_merges"] = json!(true);
            }),
        ];
        let digest = read(&file()).digest();
        for (name, edit) in other {
            let mut other = file();
            edit(&mut other);
            assert_ne!(read(&other).digest(), digest, "{name}");
        }
    }

    /// A template that puts nothing around a text is no template.
    #[test]
    fn a_template_of_the_text_alone_is_nothing() {
        let mut framed = file();
        framed["post_processor"] = json!({"type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}], "special_tokens": {}});
        assert_eq!(read(&framed), read(&file()));
    }

    /// A meaning read again, as the file it is, is itself.
    #[test]
    fn it_is_its_own_meaning() {
        let meaning = read(&file());
        assert_eq!(read(meaning.file()), meaning);
    }

    #[test]
    fn registered_tokens_are_added_as_transformers_adds_them() {
        let registered = ["<end>", "<tool>", "ab", "<new>", "<newer>"].map(str::to_string);
        let read = Meaning::read(file().to_string().as_bytes(), &registered);
        let meaning = read.expect("a tokenizer.json");
        let added = meaning.file()["added_tokens"].as_array().expect("tokens");
        let added: Vec<(u64, &str)> = (added.iter())
            .filter(|token| token["special"] == json!(true))
            .map(|token| {
                let id = token["id"].as_u64().expect("an id");
                (id, token["content"].as_str().expect("its text"))
            })
            .collect();
        // One it has as it is, one it had as no special token, one the vocabulary has, two new.
        let as_they_are = [
            (2, "ab"),
            (3, "<end>"),
            (4, "<tool>"),
            (5, "<new>"),
            (6, "<newer>"),
        ];
        assert_eq!(added, as_they_are);
    }

    /// Registering what the file has already is nothing.
    #[test]
    fn a_registered_token_the_file_has_changes_nothing() {
        let registered = ["<end>".to_string()];
        let again = Meaning::read(file().to_string().as_bytes(), &registered);
        assert_eq!(again.expect("a tokenizer.json"), read(&file()));
    }

    #[test]
    fn a_file_that_is_no_json_is_none() {
        assert!(Meaning::read(b"<html>", &[]).is_err());
    }
}
