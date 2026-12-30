// SPDX-License-Identifier: Apache-2.0
//! The tokenizers compiled into the binary.
//!
//! The build finds the tokenizers of the checkpoints its models can be, and has Rust made of each
//! (`scratchy_models_build::tokenizers`). When the program runs, all that is asked of a checkpoint is
//! which of them it has. A file the build saw is known by the name its cache keeps it under, and is
//! not opened, or by the digest of its bytes. Any other is read for what it means ([`Meaning`]): a
//! checkpoint that was saved again has a file of other bytes and the same tokenizer.

use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

use scratchy_tokenizer::Tokenizer;
pub use scratchy_tokenizer::meaning::Digest;
use scratchy_tokenizer::meaning::Meaning;

/// A checkpoint's own files a tokenizer is made of: `tokenizer.json`, and in
/// `tokenizer_config.json` the special tokens it adds ([`registered`]).
pub const TOKENIZER: &str = "tokenizer.json";
pub const CONFIG: &str = "tokenizer_config.json";

/// One tokenizer the build compiled in.
pub struct CompiledTokenizer {
    /// What it is.
    pub meaning: Digest,
    /// The files the build saw that mean it.
    pub files: &'static [File],
    /// The repositories on the Hub the build knows to have it.
    pub repos: &'static [&'static str],
    pub tokenizer: &'static dyn Tokenizer,
}

/// A `tokenizer.json`, and the special tokens a checkpoint names beside it.
pub struct File {
    /// The [`blob`]s the `tokenizer.json` is.
    pub blobs: &'static [&'static str],
    /// The digest of its bytes.
    pub bytes: Digest,
    /// The checkpoint's [`registered`].
    pub registered: &'static [&'static str],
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

/// The name of the blob `file` is, if it is in a Hub's cache: there a file is a link to
/// `blobs/<its hash>`, so to know which it is is to read the link.
pub fn blob(file: &Path) -> Option<String> {
    let blob = std::fs::read_link(file).ok()?;
    let name = blob.file_name()?.to_str()?;
    (matches!(name.len(), 40 | 64) && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_string())
}

/// A checkpoint whose tokenizer this binary was not built with.
#[derive(Debug, thiserror::Error)]
#[error(
    "the tokenizer of {} is not compiled into this binary, and no tokenizer that is means the same. \
     A build compiles in those of the checkpoints of its models that are in the Hugging Face cache or \
     on the Hub: build again, naming this checkpoint's model, with the checkpoint in the cache",
    dir.display()
)]
pub struct NotCompiledIn {
    dir: PathBuf,
}

impl CompiledTokenizer {
    /// The tokenizer of the checkpoint in `dir`, if this binary has it.
    pub fn of(dir: &Path) -> std::io::Result<&'static CompiledTokenizer> {
        Self::among(inventory::iter::<CompiledTokenizer>(), dir)
    }

    /// Whether this binary has the tokenizer of `repo`, a repository on the Hub, as far as the
    /// build knew.
    pub fn is_of(repo: &str) -> bool {
        inventory::iter::<CompiledTokenizer>().any(|compiled| compiled.repos.contains(&repo))
    }

    fn among(
        compiled: impl IntoIterator<Item = &'static CompiledTokenizer>,
        dir: &Path,
    ) -> std::io::Result<&'static CompiledTokenizer> {
        let compiled: Vec<_> = compiled.into_iter().collect();
        let file = dir.join(TOKENIZER);
        let registered = registered(dir);
        let seen = |is: &dyn Fn(&File) -> bool| {
            let is = |file: &File| is(file) && file.registered == registered;
            (compiled.iter().copied()).find(|compiled| compiled.files.iter().any(is))
        };
        let blob = blob(&file);
        let known = blob.and_then(|blob| seen(&|file| file.blobs.contains(&blob.as_str())));
        if let Some(found) = known {
            return Ok(found);
        }
        let text = std::fs::read(&file)
            .map_err(|e| Error::new(e.kind(), format!("could not read {}: {e}", file.display())))?;
        let bytes = Digest::of(&text);
        if let Some(found) = seen(&|file| file.bytes == bytes) {
            return Ok(found);
        }
        let meaning = Meaning::read(&text, &registered)
            .map_err(|e| Error::new(ErrorKind::InvalidData, format!("{}: {e}", file.display())))?
            .digest();
        (compiled.into_iter())
            .find(|compiled| compiled.meaning == meaning)
            .ok_or_else(|| {
                let dir = dir.to_path_buf();
                Error::new(ErrorKind::NotFound, NotCompiledIn { dir })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const BYTES_JSON: &[u8] = include_bytes!("../../../tokenizer/tests/data/bytes.json");
    scratchy_tokenizer::tokenizer!(static BYTES = file("../../tokenizer/tests/data/bytes.json"));

    /// `BYTES` as a build that saw `BYTES_JSON` has it.
    fn compiled() -> &'static CompiledTokenizer {
        Box::leak(Box::new(CompiledTokenizer {
            meaning: Meaning::read(BYTES_JSON, &[]).unwrap().digest(),
            files: Box::leak(Box::new([File {
                blobs: &["0123456789012345678901234567890123456789"],
                bytes: Digest::of(BYTES_JSON),
                registered: &[],
            }])),
            repos: &["a/one"],
            tokenizer: &BYTES,
        }))
    }

    /// Whether the checkpoint in `dir` has that tokenizer.
    fn has(dir: &Path) -> std::io::Result<bool> {
        let compiled = compiled();
        Ok(std::ptr::eq(
            CompiledTokenizer::among([compiled], dir)?,
            compiled,
        ))
    }

    #[test]
    fn a_file_the_build_saw_is_known_and_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let blob = Path::new("../../blobs").join(compiled().files[0].blobs[0]);
        // A link to nothing: to read it would be an error.
        std::os::unix::fs::symlink(blob, dir.path().join(TOKENIZER)).unwrap();
        assert!(has(dir.path()).unwrap());
    }

    #[test]
    fn a_file_the_build_did_not_see_is_known_by_what_it_means() {
        let dir = tempfile::tempdir().unwrap();
        let mut file: Value = serde_json::from_slice(BYTES_JSON).unwrap();
        file["padding"] = json!({"strategy": "BatchLongest"});
        std::fs::write(dir.path().join(TOKENIZER), file.to_string()).unwrap();
        assert!(has(dir.path()).unwrap());

        // A special token it has already changes nothing.
        let config = json!({"additional_special_tokens": ["<|end|>"]});
        std::fs::write(dir.path().join(CONFIG), config.to_string()).unwrap();
        assert!(has(dir.path()).unwrap());
    }

    #[test]
    fn another_tokenizer_is_not_taken_for_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(TOKENIZER), BYTES_JSON).unwrap();
        assert!(has(dir.path()).unwrap());
        // The file is the one the build saw, and the checkpoint adds a token to it.
        let config = json!({"additional_special_tokens": ["<|image|>"]});
        std::fs::write(dir.path().join(CONFIG), config.to_string()).unwrap();
        let error = has(dir.path()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);

        std::fs::write(dir.path().join(TOKENIZER), "{").unwrap();
        assert_eq!(has(dir.path()).unwrap_err().kind(), ErrorKind::InvalidData);
    }
}
