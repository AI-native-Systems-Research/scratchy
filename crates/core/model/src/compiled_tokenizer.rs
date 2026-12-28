// SPDX-License-Identifier: Apache-2.0
//! The tokenizers compiled into the binary.
//!
//! The build writes a `tokenizer!` for the `tokenizer.json` of each checkpoint it finds of the
//! models it compiles (`scratchy_models_build`), and `scratchy-tokenizer` makes Rust of it. Nothing
//! reads a `tokenizer.json` when the program runs: which one a checkpoint has is all that is asked,
//! and the answer is the name its cache keeps the file under.

use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

use scratchy_tokenizer::Tokenizer;
use sha2::{Digest, Sha256};

/// A checkpoint's own files a tokenizer is made of: `tokenizer.json`, and in
/// `tokenizer_config.json` the special tokens it adds ([`registered`]).
pub const TOKENIZER: &str = "tokenizer.json";
const CONFIG: &str = "tokenizer_config.json";

/// One tokenizer the build compiled in.
pub struct CompiledTokenizer {
    /// The SHA-256 of the `tokenizer.json`, as the Hub's cache names a large file's blob.
    pub sha256: &'static str,
    /// Git's SHA-1 of it, as that cache names a small one's.
    pub git_sha1: &'static str,
    /// The special tokens added to it that only `tokenizer_config.json` names, in its order.
    pub registered: &'static [&'static str],
    pub tokenizer: &'static dyn Tokenizer,
}

inventory::collect!(CompiledTokenizer);

/// The `additional_special_tokens` of the checkpoint in `dir`.
///
/// Hugging Face's `transformers` adds these to the tokenizer it loads, and some checkpoints
/// (Qwen2-VL's `<|image_pad|>`) name one nowhere else: without it a chat template's
/// `<|image_pad|>` is not one token but the several its text splits into.
pub fn registered(dir: &Path) -> Vec<String> {
    let read = || {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(CONFIG)).ok()?).ok()?;
        let tokens = config.get("additional_special_tokens")?.as_array()?;
        Some(
            (tokens.iter())
                .filter_map(|token| Some(token.as_str()?.to_string()))
                .collect(),
        )
    };
    read().unwrap_or_default()
}

/// Lowercase hexadecimal.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A checkpoint whose tokenizer this binary was not built with.
#[derive(Debug, thiserror::Error)]
#[error(
    "the tokenizer of {} is not compiled into this binary (its tokenizer.json is {hash}). A build \
     compiles in those of the checkpoints in the Hugging Face cache of the models it names: build \
     again, naming this checkpoint's model, with the checkpoint in the cache",
    dir.display()
)]
pub struct NotCompiledIn {
    dir: PathBuf,
    hash: String,
}

impl CompiledTokenizer {
    /// The tokenizer of the checkpoint in `dir`, if this binary has it.
    pub fn of(dir: &Path) -> std::io::Result<&'static CompiledTokenizer> {
        let file = dir.join(TOKENIZER);
        // In the Hub's cache the file is a link to `blobs/<its hash>`: to know it is to read the
        // link. A directory of another kind has the file itself, which is hashed.
        let hash = match std::fs::read_link(&file)
            .ok()
            .and_then(|blob| hash_of(&blob))
        {
            Some(hash) => hash,
            None => {
                let text = std::fs::read(&file).map_err(|e| {
                    Error::new(e.kind(), format!("could not read {}: {e}", file.display()))
                })?;
                hex(&Sha256::digest(&text))
            }
        };
        let wanted = registered(dir);
        inventory::iter::<CompiledTokenizer>()
            .filter(|compiled| compiled.sha256 == hash || compiled.git_sha1 == hash)
            .find(|compiled| compiled.registers(&wanted))
            .ok_or_else(|| {
                let dir = dir.to_path_buf();
                Error::new(ErrorKind::NotFound, NotCompiledIn { dir, hash })
            })
    }

    /// Whether the special tokens added to this are those a checkpoint that names `wanted` needs:
    /// all of them are special, and none was added for another checkpoint's sake.
    fn registers(&self, wanted: &[String]) -> bool {
        let special = |token: &str| {
            let id = self.tokenizer.added_token(token);
            id.is_some_and(|id| self.tokenizer.is_special(id))
        };
        wanted.iter().all(|token| special(token))
            && (self.registered.iter()).all(|token| wanted.iter().any(|other| other == token))
    }
}

/// The hash a blob is named by, if that is what its name is.
fn hash_of(blob: &Path) -> Option<String> {
    let name = blob.file_name()?.to_str()?;
    (matches!(name.len(), 40 | 64) && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_string())
}
