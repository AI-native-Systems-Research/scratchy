// SPDX-License-Identifier: Apache-2.0
//! Writes `../tests/data/{bytes,inverted,chars,prefixed,metaspace}.json`: the small tokenizers `scratchy-tokenizer`'s own
//! tests, examples and benches compile. Each is trained by `tokenizers` on `tests/data/sample.txt`, so
//! they are real `tokenizer.json`s and small enough to check in.
//!
//! `cargo run --bin make_fixture`

use serde_json::{Value, json};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::TrainerWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainerBuilder};
use tokenizers::normalizers::replace::Replace;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

fn main() {
    let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let prose: Vec<String> = ["../tests/data/sample.txt"]
        .iter()
        .map(|file| here.join(file).to_str().expect("a path").to_string())
        .collect();
    let data = here.join("../tests/data");
    let specials = || {
        vec![
            AddedToken::from("<|start|>", true),
            AddedToken::from("<|end|>", true),
        ]
    };

    // A GPT-style tokenizer: bytes, split by `ByteLevel`'s own pattern.
    let mut bytes = Tokenizer::new(BPE::default());
    bytes.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    bytes.with_decoder(Some(ByteLevelDecoder::default()));
    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new()
        .vocab_size(1200)
        .show_progress(false)
        .special_tokens(specials())
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .build()
        .into();
    bytes
        .train_from_files(&mut trainer, prose.clone())
        .expect("training");
    bytes.save(data.join("bytes.json"), false).expect("saving");
    let write = |name: &str, doc: &Value| {
        let text = serde_json::to_string(doc).expect("json");
        // What is written is a tokenizer `tokenizers` itself reads.
        text.parse::<Tokenizer>()
            .expect("the edited tokenizer loads");
        std::fs::write(data.join(name), text).expect("saving");
    };
    // The same, split as Phi-4's file writes it: all that the pattern does not match left out,
    // which is nothing.
    let mut doc: Value =
        serde_json::from_str(&bytes.to_string(false).expect("json")).expect("json");
    doc["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
        {
            "type": "Split",
            "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},
            "behavior": "Removed",
            "invert": true,
        },
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
    ]});
    write("inverted.json", &doc);

    // A SentencePiece-style tokenizer, as Gemma's is written: characters, spaces as `▁`, and
    // the bytes of any character the vocabulary lacks.
    let mut chars = Tokenizer::new(BPE::default());
    chars
        .with_normalizer(Some(Replace::new(" ", "\u{2581}").expect("a replace")))
        .expect("a normalizer");
    chars.with_pre_tokenizer(Some(
        Split::new(
            SplitPattern::String(" ".into()),
            SplitDelimiterBehavior::MergedWithPrevious,
            false,
        )
        .expect("a split"),
    ));
    let mut special_tokens = vec![AddedToken::from("<unk>", true)];
    special_tokens.extend(specials());
    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new()
        .vocab_size(1000)
        .show_progress(false)
        .special_tokens(special_tokens)
        // A small alphabet, so the fixture has characters it must spell in bytes.
        .limit_alphabet(120)
        .build()
        .into();
    chars
        .train_from_files(&mut trainer, prose)
        .expect("training");
    let mut doc: Value =
        serde_json::from_str(&chars.to_string(false).expect("json")).expect("json");
    let vocab = doc["model"]["vocab"].as_object_mut().expect("a vocab");
    let first = vocab.len();
    for byte in 0..=255u32 {
        vocab.insert(format!("<0x{byte:02X}>"), json!(first as u32 + byte));
    }
    doc["model"]["unk_token"] = json!("<unk>");
    doc["model"]["fuse_unk"] = json!(true);
    doc["model"]["byte_fallback"] = json!(true);
    doc["decoder"] = json!({"type": "Sequence", "decoders": [
        {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ]});
    doc["post_processor"] = json!({
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"<|start|>": {"id": "<|start|>", "ids": [1], "tokens": ["<|start|>"]}},
    });
    write("chars.json", &doc);

    // The same model as Llama 2's file writes it: `▁` before every stretch of text, off again
    // when it is decoded, and an added token looked for in the text once it is normalized.
    let decoders = doc["decoder"]["decoders"].as_array_mut();
    (decoders.expect("the decoders"))
        .push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    let replace = doc["normalizer"].take();
    doc["normalizer"] = json!({"type": "Sequence", "normalizers": [
        {"type": "Prepend", "prepend": "\u{2581}"},
        replace,
    ]});
    doc["pre_tokenizer"] = Value::Null;
    let normalize_the_end = |doc: &mut Value, normalized: bool| {
        let added = doc["added_tokens"].as_array_mut().expect("added tokens");
        let end = added.iter_mut().find(|token| token["content"] == "<|end|>");
        end.expect("<|end|>")["normalized"] = json!(normalized);
    };
    normalize_the_end(&mut doc, true);
    write("prefixed.json", &doc);

    // And as Mistral's: `▁` before the first stretch alone.
    normalize_the_end(&mut doc, false);
    doc["normalizer"] = Value::Null;
    doc["pre_tokenizer"] = json!({
        "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false,
    });
    write("metaspace.json", &doc);
}
