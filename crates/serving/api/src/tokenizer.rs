// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Tokenizer wrapper around the HuggingFace `tokenizers` crate.
//!
//! Provides encoding (text → token IDs) and decoding (token IDs → text)
//! for use in input processing and incremental detokenization.
//!
//! Port of: `vllm/tokenizers/` (subset)

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use scratchy_core_model::baked_tokenizer::pieces::{self, Joined, PieceBuf, Pieces};
use scratchy_core_model::baked_tokenizer::{self, Baked, BakedTokenizer};
use scratchy_serving_engine::grammar_vocab::{GrammarToken, GrammarTokens};
use tokenizers::tokenizer::PostProcessor as _;
use tokenizers::{AddedToken, Tokenizer as HfTokenizer};

use crate::error::{ServeError, ServeResult};

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// A wrapper around the HuggingFace `tokenizers` tokenizer that provides
/// the core encode/decode interface needed by the serving layer.
pub struct Tokenizer {
    inner: Inner,
    /// Cached set of special token IDs for fast lookup.
    special_ids: HashSet<u32>,
    /// The EOS token ID, if present.
    eos_token_id: Option<u32>,
    /// The most bytes one token adds to a decode's text ([`Joined::longest_render`]), when the
    /// tokenizer decodes through its piece table; `None` otherwise.
    longest_render: Option<usize>,
}

/// The `tokenizers` tokenizer a [`Tokenizer`] wraps: parsed from a `tokenizer.json`, or compiled
/// into the binary (`scratchy_core_model::baked_tokenizer`). Both are `tokenizers::TokenizerImpl`s
/// differing only in their model, so every method is the same call on either.
enum Inner {
    File(Box<HfTokenizer>),
    /// With each token's piece of text, which the build bakes beside it when the decoder joins
    /// pieces end to end: what [`Tokenizer::decode_into`] decodes through.
    Baked(Box<Baked>, Option<Pieces<'static>>),
}

/// `$body`, with `$t` bound to whichever tokenizer `$inner` holds.
macro_rules! with_inner {
    ($inner:expr, $t:ident => $body:expr) => {
        match $inner {
            Inner::File($t) => $body,
            Inner::Baked($t, _) => $body,
        }
    };
}

impl Tokenizer {
    /// Load the tokenizer of a `tokenizer.json` file: the one compiled into this binary when the
    /// build baked it (a Hub-cache file, keyed by its blob digest) — no parse, where gemma-4's
    /// file takes ~300 ms — else the file's.
    pub fn from_file(path: impl AsRef<Path>) -> ServeResult<Self> {
        let path = path.as_ref();
        if let Some(baked) =
            baked_tokenizer::cached_digest(path).and_then(|digest| BakedTokenizer::find(&digest))
        {
            match baked.load() {
                Ok(tokenizer) => {
                    tracing::info!("Tokenizer compiled in (tokenizer.json {})", baked.digest);
                    let pieces = baked.pieces.and_then(|blob| {
                        (Pieces::parse(blob))
                            .inspect_err(|e| tracing::warn!("tokenizer.json {}: {e}", baked.digest))
                            .ok()
                    });
                    return Ok(Self::new(Inner::Baked(Box::new(tokenizer), pieces)));
                }
                Err(e) => tracing::warn!("{e}; loading {} instead", path.display()),
            }
        }
        let inner = HfTokenizer::from_file(path)
            .map_err(|e| ServeError::Engine(format!("Failed to load tokenizer: {e}")))?;
        Ok(Self::from_hf_tokenizer(inner))
    }

    /// Create a `Tokenizer` from a raw HuggingFace `Tokenizer` instance.
    pub fn from_hf_tokenizer(inner: HfTokenizer) -> Self {
        Self::new(Inner::File(Box::new(inner)))
    }

    /// Every [`Tokenizer`], whatever its source.
    ///
    /// ⛔⛔⛔ TRUNCATION IS DISABLED HERE, AND IT MUST STAY DISABLED. A `tokenizer.json` may carry its
    /// own `truncation` stanza, and the `tokenizers` crate then applies it to every `encode` with no
    /// warning and no error. `RedHatAI/granite-3.1-8b-instruct-FP8-dynamic` ships
    /// `{"direction":"Right","max_length":2048,...}` while its `model_max_length` is `i64::MAX` and its
    /// `max_position_embeddings` is 131072 — so every prompt over 2048 tokens was silently CUT ON THE
    /// RIGHT, losing the question at the end of it.
    ///
    /// MEASURED 2026-08-12: probes built for ~2400 and ~3300 tokens both reported `prompt_tokens: 2048`
    /// and answered by continuing the passage, because the question had been cut off. It cost a whole
    /// investigation — it presented as a "2048 context wall", and the scheduler budget was blamed
    /// (exonerated: the trace prints `budget=8192` and the clamp stays at 2048).
    ///
    /// LENGTH IS THE SERVING LAYER'S DECISION, NOT THE TOKENIZER'S: `max_model_len` and the scheduler
    /// budget already bound it, and they can REFUSE. A silent right-truncation cannot — it produces a
    /// fluent answer to a question the user did not ask.
    fn new(mut inner: Inner) -> Self {
        with_inner!(&mut inner, t => {
            t.with_truncation(None)
                .expect("disabling truncation cannot fail");
        });
        let special_ids = Self::collect_special_ids(&inner);
        let eos_token_id = with_inner!(&inner, t => t
            .token_to_id("</s>")
            .or_else(|| t.token_to_id("<|endoftext|>"))
            .or_else(|| t.token_to_id("<|end_of_text|>")));
        let longest_render = Self::longest_render_of(&inner);
        Self {
            inner,
            special_ids,
            eos_token_id,
            longest_render,
        }
    }

    /// Register additional special tokens that the underlying
    /// `tokenizer.json::added_tokens` list missed.
    ///
    /// HuggingFace tokenizer files split special-token configuration
    /// across two artifacts: `tokenizer.json::added_tokens` (the
    /// authoritative list the Rust `tokenizers` crate honors) and
    /// `tokenizer_config.json::additional_special_tokens` (a string
    /// list `transformers` reads at load time and merges in). Some
    /// checkpoints — notably Qwen2-VL — register
    /// `<|image_pad|>` / `<|video_pad|>` / `<|vision_pad|>` only in
    /// the latter, so the chat template's `<|image_pad|>` emission
    /// subword-splits inside the Rust loader and
    /// `expand_image_placeholders` finds zero occurrences.
    ///
    /// Mirrors `transformers`' merge: tokens already present in the
    /// vocabulary keep their existing ID and just get flagged
    /// `special` so the pre-tokenizer respects them; tokens absent
    /// from the vocabulary are appended (uncommon — flagged in a
    /// debug log).
    pub fn register_additional_special_tokens(&mut self, contents: &[String]) {
        let added: Vec<AddedToken> = contents
            .iter()
            .filter(|c| {
                // Skip entries the tokenizer already treats as
                // special — re-adding via `add_special_tokens` would
                // append a fresh ID and break vocabulary alignment.
                with_inner!(&self.inner, t => t.token_to_id(c).is_none_or(|id| {
                    let dec = t.get_added_tokens_decoder();
                    !dec.get(&id).map(|t| t.special).unwrap_or(false)
                }))
            })
            .map(|c| AddedToken::from(c.clone(), true))
            .collect();
        if added.is_empty() {
            return;
        }
        let names: Vec<&str> = added.iter().map(|t| t.content.as_str()).collect();
        tracing::info!(
            "Registering {} additional special tokens missing from tokenizer.json: {:?}",
            added.len(),
            names
        );
        let added = with_inner!(&mut self.inner, t => t.add_special_tokens(added).map(|_| ()));
        if let Err(err) = added {
            tracing::warn!("failed to register additional special tokens: {err}");
            return;
        }
        self.special_ids = Self::collect_special_ids(&self.inner);
        // The build baked the pieces of the tokens it saw: this tokenizer's are other now.
        if let Inner::Baked(_, pieces) = &mut self.inner {
            *pieces = None;
        }
        self.longest_render = Self::longest_render_of(&self.inner);
    }

    /// Encode text into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> ServeResult<Vec<u32>> {
        let encoding = with_inner!(&self.inner, t => t.encode(text, add_special_tokens))
            .map_err(|e| ServeError::Engine(format!("Tokenization failed: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode text into token IDs, and for each byte offset of `marks`, the tokens before the first
    /// one that ends past it: the prompt length that reaches that point of the text and no further
    /// (a special token a post-processor appends, offset `(0, 0)`, comes after every mark).
    pub fn encode_through(
        &self,
        text: &str,
        add_special_tokens: bool,
        marks: &[usize],
    ) -> ServeResult<(Vec<u32>, Vec<u32>)> {
        let encoding = with_inner!(&self.inner, t => t.encode(text, add_special_tokens))
            .map_err(|e| ServeError::Engine(format!("Tokenization failed: {e}")))?;
        let offsets = encoding.get_offsets();
        let through = (marks.iter())
            .map(|&mark| {
                let past = offsets.iter().position(|&(_, end)| end > mark);
                past.unwrap_or(offsets.len()) as u32
            })
            .collect();
        Ok((encoding.get_ids().to_vec(), through))
    }

    /// A chat prompt the template rendered, encoded as [`Self::encode_through`] does, with the
    /// post-processor's special tokens: the one rule for every path that encodes one, so
    /// `/tokenize` counts the ids the prefill reads.
    pub fn encode_chat(&self, text: &str, marks: &[usize]) -> ServeResult<(Vec<u32>, Vec<u32>)> {
        self.encode_through(text, true, marks)
    }

    /// Decode token IDs back into text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> ServeResult<String> {
        with_inner!(&self.inner, t => t.decode(ids, skip_special_tokens))
            .map_err(|e| ServeError::Engine(format!("Detokenization failed: {e}")))
    }

    /// [`Self::decode`] into `out`, with `run` its scratch. Through the tokens' pieces when the
    /// build baked them beside a compiled-in tokenizer whose decoder joins them end to end, so a
    /// caller that keeps both buffers decodes without allocating; else through `tokenizers`,
    /// leaving `out` as it was when that fails.
    pub fn decode_into(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
        run: &mut Vec<u8>,
        out: &mut String,
    ) -> ServeResult<()> {
        match self.joined() {
            Some(joined) => joined.decode_into(ids, skip_special_tokens, run, out),
            None => *out = self.decode(ids, skip_special_tokens)?,
        }
        Ok(())
    }

    /// The most bytes one token adds to the text [`Self::decode_into`] decodes, when it decodes
    /// through the tokenizer's piece table; `None` when it decodes through `tokenizers`.
    pub fn longest_render(&self) -> Option<usize> {
        self.longest_render
    }

    /// The piece table [`Self::decode_into`] decodes through, if any: what a streaming decode
    /// follows past a whole-character prefix ([`Joined::next`]).
    pub(crate) fn joined(&self) -> Option<Joined<'static>> {
        Self::joined_of(&self.inner)
    }

    fn joined_of(inner: &Inner) -> Option<Joined<'static>> {
        match inner {
            Inner::Baked(_, Some(pieces)) => pieces.joined(),
            _ => None,
        }
    }

    fn longest_render_of(inner: &Inner) -> Option<usize> {
        Self::joined_of(inner).map(|joined| joined.longest_render())
    }

    /// Get the string representation of a single token ID.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        with_inner!(&self.inner, t => t.id_to_token(id))
    }

    /// Get the token ID for a string token.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        with_inner!(&self.inner, t => t.token_to_id(token))
    }

    /// Get the vocabulary size.
    pub fn vocab_size(&self) -> usize {
        with_inner!(&self.inner, t => t.get_vocab_size(true))
    }

    /// How many special tokens encoding a single sequence (`is_pair` false) or a pair adds.
    pub fn num_special_tokens_to_add(&self, is_pair: bool) -> usize {
        with_inner!(&self.inner, t => t.get_post_processor().map_or(0, |p| p.added_tokens(is_pair)))
    }

    /// The special token IDs.
    pub fn special_token_ids(&self) -> &HashSet<u32> {
        &self.special_ids
    }

    /// Get the EOS token ID, if known.
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Check if a token ID is a special token.
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Get the full vocabulary as a token-to-id mapping.
    pub fn get_vocab(&self) -> std::collections::HashMap<String, u32> {
        with_inner!(&self.inner, t => t.get_vocab(true))
    }

    /// Collect all special token IDs from the tokenizer.
    fn collect_special_ids(tokenizer: &Inner) -> HashSet<u32> {
        let mut ids = HashSet::new();
        let added = with_inner!(tokenizer, t => t.get_added_tokens_decoder());
        for (&id, token) in &added {
            if token.special {
                ids.insert(id);
            }
        }
        ids
    }
}

/// A [`Tokenizer`] as guided grammars read it ([`GrammarTokens`]): each token's bytes from its
/// piece table, its added tokens by name, and the tokenizer encoding a fragment of text.
pub struct TokenizerGrammar {
    /// The tokenizer as it encodes a fragment of a reply ([`fragment_encoder`]).
    encoder: Inner,
    pieces: PieceTable,
    added: HashMap<u32, AddedToken>,
}

/// Where a [`TokenizerGrammar`]'s pieces come from.
enum PieceTable {
    /// The table the build baked beside the compiled-in tokenizer.
    Baked(Pieces<'static>),
    /// The one `pieces::of` builds now, from the same rule: for a tokenizer the build did not
    /// bake, or one whose baked table special tokens registered since have outdated.
    Built(PieceBuf),
}

/// `inner` as it encodes a fragment of text rather than a whole prompt: without the space its
/// normalizer (`Prepend`) or pre-tokenizer (`Metaspace`'s `prepend_scheme`) puts in front of a
/// prompt. A grammar's trie encodes the text a reply goes on with, mid-reply, where no such
/// space belongs. A baked tokenizer's copy shares its tables: only the pipeline around them is
/// its own.
fn fragment_encoder(inner: &Inner) -> Result<Inner, tokenizers::Error> {
    use tokenizers::normalizers::{NormalizerWrapper, Sequence as Normalizers};
    use tokenizers::pre_tokenizers::PreTokenizerWrapper;
    use tokenizers::pre_tokenizers::metaspace::PrependScheme;
    use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizers;

    fn without_prepend(n: NormalizerWrapper) -> Option<NormalizerWrapper> {
        match n {
            NormalizerWrapper::Prepend(_) => None,
            NormalizerWrapper::Sequence(seq) => {
                let kept: Vec<_> = (seq.as_ref().iter().cloned())
                    .filter_map(without_prepend)
                    .collect();
                (!kept.is_empty()).then(|| NormalizerWrapper::Sequence(Normalizers::new(kept)))
            }
            n => Some(n),
        }
    }
    fn never_prepend(pt: PreTokenizerWrapper) -> PreTokenizerWrapper {
        match pt {
            PreTokenizerWrapper::Metaspace(mut ms) => {
                ms.prepend_scheme = PrependScheme::Never;
                PreTokenizerWrapper::Metaspace(ms)
            }
            PreTokenizerWrapper::Sequence(seq) => PreTokenizerWrapper::Sequence(
                PreTokenizers::new(seq.as_ref().iter().cloned().map(never_prepend).collect()),
            ),
            pt => pt,
        }
    }

    let mut encoder = match inner {
        Inner::File(t) => Inner::File(t.clone()),
        Inner::Baked(t, _) => Inner::Baked(t.clone(), None),
    };
    with_inner!(&mut encoder, t => {
        if let Some(n) = t.get_normalizer().cloned() {
            t.with_normalizer(without_prepend(n))?;
        }
        if let Some(pt) = t.get_pre_tokenizer().cloned() {
            t.with_pre_tokenizer(Some(never_prepend(pt)));
        }
    });
    Ok(encoder)
}

impl TokenizerGrammar {
    /// `tokenizer`'s grammar tokens; `None` when its decoder joins no pieces end to end, so it
    /// has no piece table to read its tokens' bytes from.
    pub fn of(tokenizer: &Tokenizer) -> Option<Self> {
        let built = |blob: Option<Vec<u8>>| match PieceBuf::new(blob?) {
            Ok(buf) => Some(PieceTable::Built(buf)),
            Err(e) => {
                tracing::warn!("guided-decoding: the tokenizer's piece table: {e}");
                None
            }
        };
        let table = match &tokenizer.inner {
            Inner::Baked(_, Some(pieces)) => Some(PieceTable::Baked(*pieces)),
            Inner::Baked(t, None) => built(pieces::of(&**t)),
            Inner::File(t) => built(pieces::of(&***t)),
        };
        let Some(pieces) = table else {
            tracing::warn!(
                "guided-decoding: the tokenizer has no piece table (its decoder joins no pieces \
                 end to end), so grammar requests will be unconstrained"
            );
            return None;
        };
        let encoder = (fragment_encoder(&tokenizer.inner))
            .inspect_err(|e| tracing::warn!("guided-decoding: the tokenizer's encoder: {e}"))
            .ok()?;
        let added = with_inner!(&tokenizer.inner, t => t.get_added_tokens_decoder());
        Some(Self {
            encoder,
            pieces,
            added: added.into_iter().collect(),
        })
    }

    fn pieces(&self) -> Pieces<'_> {
        match &self.pieces {
            PieceTable::Baked(pieces) => *pieces,
            PieceTable::Built(buf) => buf.pieces(),
        }
    }
}

impl GrammarTokens for TokenizerGrammar {
    fn vocab_size(&self) -> u32 {
        with_inner!(&self.encoder, t => t.get_vocab_size(true)) as u32
    }

    fn token(&self, id: u32) -> GrammarToken<'_> {
        let text = self.pieces().bytes(id);
        match (self.added.get(&id), text) {
            (Some(added), text) => GrammarToken::Added {
                name: Cow::Borrowed(&added.content),
                special: added.special,
                text: text.unwrap_or_default(),
            },
            (None, Some(text)) => GrammarToken::Text(text),
            (None, None) => GrammarToken::Absent,
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match with_inner!(&self.encoder, t => t.encode(text, false)) {
            Ok(encoding) => encoding.get_ids().to_vec(),
            Err(e) => {
                tracing::warn!("guided-decoding: encoding a grammar's text: {e}");
                Vec::new()
            }
        }
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("eos_token_id", &self.eos_token_id)
            .field("num_special_tokens", &self.special_ids.len())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Create a simple BPE tokenizer for testing.
///
/// Uses a byte-level pre-tokenizer (GPT-2 style) with the full 256 byte-token
/// vocabulary. No merges — each byte is its own token. Good enough for testing
/// encode/decode roundtrips.
#[cfg(test)]
pub(crate) fn make_test_tokenizer() -> Tokenizer {
    Tokenizer::from_hf_tokenizer(test_tokenizer_json().to_string().parse().unwrap())
}

/// [`make_test_tokenizer`] with a `<s>` (id 256) its post-processor puts in front of every
/// sequence, as Llama 3's, Mistral's and Gemma's do.
#[cfg(test)]
pub(crate) fn make_test_tokenizer_with_bos() -> Tokenizer {
    let mut json = test_tokenizer_json();
    json["added_tokens"] = serde_json::json!([{
        "id": 256, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false,
        "normalized": false, "special": true
    }]);
    let bos = serde_json::json!({"SpecialToken": {"id": "<s>", "type_id": 0}});
    let seq = |id: &str| serde_json::json!({"Sequence": {"id": id, "type_id": 0}});
    json["post_processor"] = serde_json::json!({
        "type": "TemplateProcessing",
        "single": [bos, seq("A")],
        "pair": [bos, seq("A"), seq("B")],
        "special_tokens": {"<s>": {"id": "<s>", "ids": [256], "tokens": ["<s>"]}}
    });
    Tokenizer::from_hf_tokenizer(json.to_string().parse().unwrap())
}

/// `json`'s tokenizer as the build compiles it in ([`baked_tokenizer::bake`]), its piece table
/// with it.
#[cfg(test)]
pub(crate) fn make_baked_tokenizer(json: &serde_json::Value) -> Tokenizer {
    let bake = baked_tokenizer::bake(&json.to_string(), "test").expect("the fixture bakes");
    let tables = baked_tokenizer::aligned_copy(&bake.tables);
    let tokenizer = baked_tokenizer::load("test", tables, &bake.pipeline).expect("the bake loads");
    let pieces = bake.pieces.map(|blob| {
        let blob: &'static [u8] = Box::leak(blob.into_boxed_slice());
        Pieces::parse(blob).expect("its piece table parses")
    });
    Tokenizer::new(Inner::Baked(Box::new(tokenizer), pieces))
}

/// [`make_test_tokenizer`]'s `tokenizer.json` with added tokens: a special `<|endoftext|>` (256),
/// and two plain ones whose characters `ByteLevel`'s decode reads differently — `é` (257) is in its
/// byte map, so it stands for the one byte `0xE9`, and `中` (258) is not, so it stays its own UTF-8.
#[cfg(test)]
pub(crate) fn test_tokenizer_with_added_json() -> serde_json::Value {
    let mut json = test_tokenizer_json();
    json["added_tokens"] = serde_json::json!([
        added_token(256, "<|endoftext|>", true),
        added_token(257, "é", false),
        added_token(258, "中", false),
    ]);
    json
}

/// A SentencePiece byte-fallback `tokenizer.json`, decoded as Llama 2's and Mistral's are
/// (`Replace("▁", " ")`, `ByteFallback`, `Fuse`, `Strip` of one leading space) or, without
/// `strip`, as Gemma's. Its ids: `<0x00>`..`<0xFF>` (0..=255); [`SENTENCEPIECE_WORDS`] from 256;
/// then a special `<s>` and a plain `<extra>`.
#[cfg(test)]
pub(crate) fn test_sentencepiece_json(strip: bool) -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u32 {
        vocab.insert(format!("<0x{b:02X}>"), b.into());
    }
    for (i, word) in SENTENCEPIECE_WORDS.iter().enumerate() {
        vocab.insert((*word).to_string(), (256 + i).into());
    }
    let words = SENTENCEPIECE_WORDS.len() as u32;
    let mut decoders = vec![
        serde_json::json!({"type": "Replace", "pattern": {"String": "▁"}, "content": " "}),
        serde_json::json!({"type": "ByteFallback"}),
        serde_json::json!({"type": "Fuse"}),
    ];
    if strip {
        decoders.push(serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    }
    serde_json::json!({
        "version": "1.0",
        "added_tokens": [added_token(256 + words, "<s>", true), added_token(257 + words, "<extra>", false)],
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": true},
        "decoder": {"type": "Sequence", "decoders": decoders},
    })
}

/// [`test_sentencepiece_json`]'s words, from id 256: whole words, spaces alone and
/// doubled, a `▁` inside a word, and two that only look like byte tokens — `<0x+A>`, which
/// `ByteFallback`'s own parse reads as byte `0x0A`, and `<0xé>`, which it cannot read.
#[cfg(test)]
pub(crate) const SENTENCEPIECE_WORDS: [&str; 9] = [
    "▁", "▁the", "▁quick", "é", "▁▁", "a▁b", "▁中", "<0x+A>", "<0xé>",
];

/// A `tokenizer.json` added token.
#[cfg(test)]
fn added_token(id: u32, content: &str, special: bool) -> serde_json::Value {
    serde_json::json!({
        "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
        "normalized": false, "special": special
    })
}

#[cfg(test)]
fn test_tokenizer_json() -> serde_json::Value {
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    // Build vocabulary JSON from the byte-level alphabet.
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort();

    let mut vocab_entries = Vec::new();
    for (i, &c) in alphabet.iter().enumerate() {
        // Escape the character for JSON.
        let escaped = serde_json::to_string(&c.to_string()).unwrap();
        vocab_entries.push(format!("{escaped}:{i}"));
    }
    let vocab_json = format!("{{{}}}", vocab_entries.join(","));

    // Build a complete tokenizer JSON with byte-level BPE.
    let tokenizer_json = format!(
        r#"{{
            "version": "1.0",
            "model": {{
                "type": "BPE",
                "vocab": {vocab_json},
                "merges": []
            }},
            "pre_tokenizer": {{
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            }},
            "decoder": {{
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            }}
        }}"#
    );
    serde_json::from_str(&tokenizer_json).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `encode_through` counts, for each byte offset, the tokens that end at or before it: the
    /// prompt length that reaches that point and no further.
    #[test]
    fn test_tokenizer_encode_through_counts_the_tokens_before_a_mark() {
        let tok = make_test_tokenizer();
        let text = "hello world";
        let (ids, through) = tok.encode_through(text, false, &[0, 5, 11]).unwrap();
        assert_eq!(ids, tok.encode(text, false).unwrap());
        assert_eq!(through, vec![0, 5, 11]);
        let reached = tok.decode(&ids[..through[1] as usize], false).unwrap();
        assert_eq!(reached, "hello");
    }

    /// The BOS fixture's post-processor puts `<s>` in front, and `<s>` in the text reads as that
    /// one special token: what a template that writes `{{ bos_token }}` gives such a tokenizer.
    #[test]
    fn test_tokenizer_with_bos_posts_and_reads_its_bos() {
        let tok = make_test_tokenizer_with_bos();
        let bos_hi = [&[256], &tok.encode("hi", false).unwrap()[..]].concat();
        assert_eq!(tok.encode("hi", true).unwrap(), bos_hi);
        assert_eq!(tok.encode("<s>hi", false).unwrap(), bos_hi);
        assert_eq!(tok.num_special_tokens_to_add(false), 1);
    }

    #[test]
    fn test_tokenizer_encode_decode_roundtrip() {
        let tok = make_test_tokenizer();
        let text = "Hello, world!";
        let ids = tok.encode(text, false).unwrap();
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, false).unwrap();
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_tokenizer_encode_empty() {
        let tok = make_test_tokenizer();
        let ids = tok.encode("", false).unwrap();
        assert!(ids.is_empty());
    }

    #[test]
    fn test_tokenizer_decode_empty() {
        let tok = make_test_tokenizer();
        let text = tok.decode(&[], false).unwrap();
        assert_eq!(text, "");
    }

    #[test]
    fn test_tokenizer_vocab_size() {
        let tok = make_test_tokenizer();
        // Byte-level BPE has at least 256 byte tokens.
        assert!(tok.vocab_size() >= 256);
    }

    #[test]
    fn test_tokenizer_debug() {
        let tok = make_test_tokenizer();
        let debug_str = format!("{tok:?}");
        assert!(debug_str.contains("Tokenizer"));
        assert!(debug_str.contains("vocab_size"));
    }

    #[test]
    fn test_tokenizer_multibyte_text() {
        let tok = make_test_tokenizer();
        let text = "こんにちは世界";
        let ids = tok.encode(text, false).unwrap();
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, false).unwrap();
        assert_eq!(decoded, text);
    }

    /// The compiled-in tokenizer of `json` decodes every window of ids through its piece table
    /// exactly as `tokenizers` decodes it from the file: random windows of up to 12 ids, drawn from
    /// every id the tokenizer has and two it has not, keeping and skipping special tokens. Byte runs
    /// that are valid UTF-8, cut short, and invalid all come up. No window's text is longer than
    /// its ids at [`Tokenizer::longest_render`] each.
    fn decodes_as_the_file_does(json: &serde_json::Value, ids: u32) {
        let file = Tokenizer::from_hf_tokenizer(json.to_string().parse().unwrap());
        let baked = make_baked_tokenizer(json);
        assert!(
            matches!(baked.inner, Inner::Baked(_, Some(_))),
            "the bake has a piece table"
        );
        let longest = baked
            .longest_render()
            .expect("a piece table states its longest render");
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut draw = |n: u32| {
            state = (state.wrapping_mul(6_364_136_223_846_793_005))
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32 % n
        };
        let (mut run, mut out) = (Vec::new(), String::new());
        for _ in 0..4000 {
            let len = draw(13);
            let window: Vec<u32> = (0..len).map(|_| draw(ids + 2)).collect();
            for skip in [false, true] {
                let want = file.decode(&window, skip).expect("tokenizers decodes");
                baked
                    .decode_into(&window, skip, &mut run, &mut out)
                    .expect("the pieces decode");
                assert_eq!(out, want, "ids {window:?}, skip_special_tokens {skip}");
                assert!(
                    out.len() <= window.len() * longest,
                    "ids {window:?}: {} bytes past {longest} a token",
                    out.len()
                );
            }
        }
    }

    #[test]
    fn a_byte_level_window_decodes_as_the_file_does() {
        decodes_as_the_file_does(&test_tokenizer_with_added_json(), 259);
    }

    #[test]
    fn a_byte_fallback_window_decodes_as_the_file_does() {
        let ids = 258 + SENTENCEPIECE_WORDS.len() as u32;
        for strip in [true, false] {
            decodes_as_the_file_does(&test_sentencepiece_json(strip), ids);
        }
    }

    /// A tokenizer loaded from its file has no piece table, nor does a compiled-in one whose
    /// decoder does not join pieces end to end: both decode through `tokenizers`.
    #[test]
    fn only_a_baked_end_to_end_decoder_has_a_table() {
        assert!(matches!(make_test_tokenizer().inner, Inner::File(_)));
        let json = serde_json::json!({
            "version": "1.0",
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        });
        let baked = make_baked_tokenizer(&json);
        assert!(matches!(baked.inner, Inner::Baked(_, None)));
        let (mut run, mut out) = (Vec::new(), String::new());
        baked
            .decode_into(&[0, 1], false, &mut run, &mut out)
            .unwrap();
        assert_eq!(out, baked.decode(&[0, 1], false).unwrap());
    }

    /// Special tokens registered after the bake drop its piece table: it was baked for the tokens
    /// the build saw.
    #[test]
    fn registering_special_tokens_drops_the_baked_table() {
        let mut baked = make_baked_tokenizer(&test_tokenizer_with_added_json());
        assert!(matches!(baked.inner, Inner::Baked(_, Some(_))));
        baked.register_additional_special_tokens(&["<|image_pad|>".to_string()]);
        assert!(matches!(baked.inner, Inner::Baked(_, None)));
    }

    /// Every token of `tokenizer`, as its [`TokenizerGrammar`] reads it.
    fn grammar_tokens(tokenizer: Tokenizer) -> Vec<String> {
        let tokens = TokenizerGrammar::of(&tokenizer).expect("a piece table");
        (0..tokens.vocab_size())
            .map(|id| format!("{:?}", tokens.token(id)))
            .collect()
    }

    /// A byte-fallback tokenizer's grammar tokens are the bytes each decodes to: a `<0xNN>`
    /// token its byte, `▁` a space; its added tokens by name. A tokenizer the build baked reads
    /// them from the baked table, one it did not from the table built at load, alike.
    #[test]
    fn a_byte_fallback_tokenizers_grammar_tokens_are_what_its_tokens_decode_to() {
        let json = test_sentencepiece_json(false);
        let baked = make_baked_tokenizer(&json);
        assert!(matches!(baked.inner, Inner::Baked(_, Some(_))));
        let tokens = TokenizerGrammar::of(&baked).unwrap();
        assert!(matches!(tokens.pieces, PieceTable::Baked(_)));
        assert_eq!(tokens.token(0x41), GrammarToken::Text(b"A"));
        assert_eq!(tokens.token(257), GrammarToken::Text(b" the"));
        assert_eq!(tokens.token(261), GrammarToken::Text(b"a b"));
        let added = |name: &'static str, special| GrammarToken::Added {
            name: name.into(),
            special,
            text: name.as_bytes(),
        };
        assert_eq!(tokens.token(265), added("<s>", true));
        assert_eq!(tokens.token(266), added("<extra>", false));

        let file = Tokenizer::from_hf_tokenizer(json.to_string().parse().unwrap());
        assert_eq!(
            grammar_tokens(file),
            grammar_tokens(make_baked_tokenizer(&json))
        );
    }

    /// A byte-level tokenizer's grammar tokens are the bytes its byte map spells (`Ġ` a space),
    /// and a special token registered after the bake is one of them, by name: the table its
    /// registration outdated is built again at load.
    #[test]
    fn a_byte_level_tokenizers_grammar_tokens_follow_registered_special_tokens() {
        let mut baked = make_baked_tokenizer(&test_tokenizer_with_added_json());
        let space = baked.token_to_id("Ġ").unwrap();
        let e_acute = baked.token_to_id("é").unwrap();
        baked.register_additional_special_tokens(&["<|image_pad|>".to_string()]);
        let pad = baked.token_to_id("<|image_pad|>").unwrap();
        let tokens = TokenizerGrammar::of(&baked).unwrap();
        assert!(matches!(tokens.pieces, PieceTable::Built(_)));
        assert_eq!(tokens.token(space), GrammarToken::Text(b" "));
        // `é` is a character of the byte map: the byte 0xE9, as the decode reads it.
        assert_eq!(
            tokens.token(e_acute),
            GrammarToken::Added {
                name: "é".into(),
                special: false,
                text: &[0xE9],
            }
        );
        assert!(matches!(
            tokens.token(pad),
            GrammarToken::Added { name, special: true, .. } if name == "<|image_pad|>"
        ));
    }

    /// A decoder that spells byte-level or byte-fallback tokens but joins them some way no piece
    /// table follows still spells every token for a grammar, and decodes through `tokenizers`:
    /// `ByteLevel` inside a `Sequence`; a lone `ByteFallback`; `Replace` and `ByteFallback` with no
    /// `Fuse` after them.
    #[test]
    fn a_grammar_spells_the_tokens_of_a_decoder_no_table_joins() {
        let spelled = |json: &serde_json::Value| {
            let baked = make_baked_tokenizer(json);
            let Inner::Baked(_, Some(pieces)) = &baked.inner else {
                panic!("a piece table for {}", json["decoder"]);
            };
            assert!(pieces.joined().is_none(), "{}", json["decoder"]);
            let (mut run, mut out) = (Vec::new(), String::new());
            let ids: Vec<u32> = (0..baked.vocab_size() as u32).collect();
            baked.decode_into(&ids, false, &mut run, &mut out).unwrap();
            assert_eq!(out, baked.decode(&ids, false).unwrap());
            TokenizerGrammar::of(&baked).unwrap()
        };

        let mut byte_level = test_tokenizer_json();
        byte_level["decoder"] = serde_json::json!({
            "type": "Sequence",
            "decoders": [{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}],
        });
        let space = make_test_tokenizer().token_to_id("Ġ").unwrap();
        assert_eq!(spelled(&byte_level).token(space), GrammarToken::Text(b" "));

        let mut lone = test_sentencepiece_json(false);
        lone["decoder"] = serde_json::json!({"type": "ByteFallback"});
        let tokens = spelled(&lone);
        assert_eq!(tokens.token(0x41), GrammarToken::Text(b"A"));
        assert_eq!(tokens.token(257), GrammarToken::Text("▁the".as_bytes()));

        let mut other = test_sentencepiece_json(false);
        other["decoder"] = serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
        ]});
        let tokens = spelled(&other);
        assert_eq!(tokens.token(0x41), GrammarToken::Text(b"A"));
        assert_eq!(tokens.token(257), GrammarToken::Text(b" the"));
    }
}
