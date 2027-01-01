// SPDX-License-Identifier: Apache-2.0
//! Every `tokenizer.json` these tests compile, beside the file it was compiled from.

use scratchy_tokenizer::{Tokenizer, tokenizer};

/// A compiled tokenizer and the file it was compiled from.
pub struct Case {
    pub name: &'static str,
    pub compiled: &'static dyn Tokenizer,
    pub file: std::path::PathBuf,
}

// The small tokenizers the crate itself is tested and shown with, and theirs written
// as other files write the same.
tokenizer!(pub static BYTES = file("../tests/data/bytes.json"));
tokenizer!(pub static CHARS = file("../tests/data/chars.json"));
tokenizer!(pub static INVERTED = file("../tests/data/inverted.json"));
// `BYTES`, split by each of the other patterns there is a program for.
tokenizer!(pub static ONE_DIGIT = file("../tests/data/one_digit.json"));
tokenizer!(pub static ONE_DIGIT_MARKS = file("../tests/data/one_digit_marks.json"));
tokenizer!(pub static CASED = file("../tests/data/cased.json"));
tokenizer!(pub static CASED_ONE_DIGIT = file("../tests/data/cased_one_digit.json"));
tokenizer!(pub static CASED_HAN = file("../tests/data/cased_han.json"));
tokenizer!(pub static PREFIXED = file("../tests/data/prefixed.json"));
tokenizer!(pub static METASPACE = file("../tests/data/metaspace.json"));
// Words with no merges between them, some of which only look like the token of a byte.
tokenizer!(pub static WORDS = file("../tests/data/sentencepiece.json"));
tokenizer!(pub static WORDS_STRIP = file("../tests/data/sentencepiece_strip.json"));

macro_rules! cases {
    ($($feature:literal $name:ident = hub($repo:literal, $digest:literal);)*) => {
        $(
            #[cfg(feature = $feature)]
            tokenizer!(pub static $name = hub($repo, $digest));
        )*
        /// The tokenizers this build compiled.
        pub fn cases() -> Vec<Case> {
            let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
            vec![
                Case { name: "bytes", compiled: &BYTES, file: data.join("bytes.json") },
                Case { name: "chars", compiled: &CHARS, file: data.join("chars.json") },
                Case { name: "inverted", compiled: &INVERTED, file: data.join("inverted.json") },
                Case { name: "one_digit", compiled: &ONE_DIGIT, file: data.join("one_digit.json") },
                Case { name: "one_digit_marks", compiled: &ONE_DIGIT_MARKS, file: data.join("one_digit_marks.json") },
                Case { name: "cased", compiled: &CASED, file: data.join("cased.json") },
                Case { name: "cased_one_digit", compiled: &CASED_ONE_DIGIT, file: data.join("cased_one_digit.json") },
                Case { name: "cased_han", compiled: &CASED_HAN, file: data.join("cased_han.json") },
                Case { name: "prefixed", compiled: &PREFIXED, file: data.join("prefixed.json") },
                Case { name: "metaspace", compiled: &METASPACE, file: data.join("metaspace.json") },
                Case { name: "words", compiled: &WORDS, file: data.join("sentencepiece.json") },
                Case { name: "words_strip", compiled: &WORDS_STRIP, file: data.join("sentencepiece_strip.json") },
                $(
                    #[cfg(feature = $feature)]
                    Case { name: $feature, compiled: &$name, file: hub($repo, $digest) },
                )*
            ]
        }
    };
}

cases! {
    "gemma-4" GEMMA_4 = hub("scratchery/gemma-4-26b-a4b-it-4bit", "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f");
    "gpt-oss" GPT_OSS = hub("scratchery/gpt-oss-20b-4bit", "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3");
    "qwen-3_6" QWEN_3_6 = hub("scratchery/Qwen3.6-35B-A3B-4bit", "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4");
    "glm-4_7" GLM_4_7 = hub("scratchery/GLM-4.7-Flash-OptiQ-3bit", "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d");
    "llama-3_2" LLAMA_3_2 = hub("meta-llama/Llama-3.2-1B-Instruct", "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8");
    "granite-3_1" GRANITE_3_1 = hub("ibm-granite/granite-3.1-2b-instruct", "11f3f2c66235d30bc9bf04ad7e1b4a19d80e84da");
    "smollm2" SMOLLM2 = hub("HuggingFaceTB/SmolLM2-135M-Instruct", "f922b1797f0c88e71addc8393787831f2477a4bd");
    "gemma-3" GEMMA_3 = hub("mlx-community/gemma-3-1b-it-4bit", "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795");
    "qwen-2_5" QWEN_2_5 = hub("Qwen/Qwen2.5-0.5B-Instruct", "443909a61d429dff23010e5bddd28ff530edda00");
    "nemotron-3" NEMOTRON_3 = hub("mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit", "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7");
}

/// A file of the Hugging Face cache, found as the macro finds it.
fn hub(repo: &str, digest: &str) -> std::path::PathBuf {
    let var = |name: &str| std::env::var_os(name).map(std::path::PathBuf::from);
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
