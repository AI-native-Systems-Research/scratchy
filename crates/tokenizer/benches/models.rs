// SPDX-License-Identifier: Apache-2.0
//! The tokenizers the benches measure: each compiled by this crate, and the file it was
//! compiled from, which is what `tokenizers` loads.
//!
//! The two in `tests/data` are always here. A real one is a feature, because it is read from
//! the Hugging Face cache of the machine that builds: name the repository you have, and the
//! digest of its `tokenizer.json` (`readlink` the snapshot's file).

use std::path::PathBuf;

use scratchy_tokenizer::{Tokenizer, tokenizer};

pub struct Model {
    pub name: &'static str,
    pub compiled: &'static dyn Tokenizer,
    pub file: PathBuf,
}

impl Model {
    /// The file as `tokenizers` 1 reads it, set to encode a whole text as this crate does.
    pub fn reference(&self) -> tokenizers::Tokenizer {
        tokenizers::from_file(&self.file).expect("tokenizers reads the file")
    }
}

/// How `tokenizers` is asked to encode: framed, and never cut short.
pub fn encode_options() -> tokenizers::EncodeOptions {
    let mut options = tokenizers::EncodeOptions::default();
    options.add_special_tokens = true;
    options.truncation = tokenizers::Override::Off;
    options
}

/// How `tokenizers` is asked to decode: special tokens and all.
pub fn decode_options() -> tokenizers::DecodeOptions {
    let mut options = tokenizers::DecodeOptions::default();
    options.skip_special_tokens = false;
    options
}

/// A file of the Hugging Face cache, found as the macro finds it.
// Used by the real models alone, which are features.
#[cfg(any(
    feature = "bench-gemma-4",
    feature = "bench-gpt-oss",
    feature = "bench-qwen-3_6",
    feature = "bench-glm-4_7"
))]
fn hub(repo: &str, digest: &str) -> PathBuf {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let cache = var("HF_HUB_CACHE")
        .or_else(|| var("HF_HOME").map(|home| home.join("hub")))
        .or_else(|| var("HOME").map(|home| home.join(".cache/huggingface/hub")))
        .expect("a Hugging Face cache");
    let snapshots = cache
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .expect("the repository's snapshots")
        .flatten()
        .map(|snapshot| snapshot.path().join("tokenizer.json"))
        .find(|file| std::fs::read_link(file).is_ok_and(|blob| blob.ends_with(digest)))
        .expect("the tokenizer.json the macro compiled")
}

tokenizer!(static BYTES = file("tests/data/bytes.json"));
tokenizer!(static CHARS = file("tests/data/chars.json"));

macro_rules! real {
    ($($feature:literal $label:literal $name:ident = hub($repo:literal, $digest:literal);)*) => {
        $(
            #[cfg(feature = $feature)]
            tokenizer!(static $name = hub($repo, $digest));
        )*
        pub fn models() -> Vec<Model> {
            let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
            vec![
                Model { name: "bytes (tests/data)", compiled: &BYTES, file: data.join("bytes.json") },
                Model { name: "chars (tests/data)", compiled: &CHARS, file: data.join("chars.json") },
                $(
                    #[cfg(feature = $feature)]
                    Model { name: $label, compiled: &$name, file: hub($repo, $digest) },
                )*
            ]
        }
    };
}

real! {
    "bench-gemma-4" "gemma-4" GEMMA_4 = hub("scratchery/gemma-4-26b-a4b-it-4bit", "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f");
    "bench-gpt-oss" "gpt-oss" GPT_OSS = hub("scratchery/gpt-oss-20b-4bit", "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3");
    "bench-qwen-3_6" "qwen-3.6" QWEN_3_6 = hub("scratchery/Qwen3.6-35B-A3B-4bit", "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4");
    "bench-glm-4_7" "glm-4.7" GLM_4_7 = hub("scratchery/GLM-4.7-Flash-OptiQ-3bit", "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d");
}
