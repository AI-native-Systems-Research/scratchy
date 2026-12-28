// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! The tokenizer of the model being served.
//!
//! It is compiled into the binary ([`scratchy_core_model::compiled_tokenizer`]): there is no
//! `tokenizer.json` to load, and a model whose tokenizer the build did not compile in is not
//! served.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use scratchy_core_model::compiled_tokenizer::CompiledTokenizer;
use scratchy_serving_engine::grammar_vocab::{GrammarToken, GrammarTokens};
use scratchy_tokenizer::{Length, Scratch, Specials};

use crate::error::{ServeError, ServeResult};

/// A compiled-in tokenizer as serving uses it.
pub struct Tokenizer {
    compiled: &'static dyn scratchy_tokenizer::Tokenizer,
    special_ids: HashSet<u32>,
    eos_token_id: Option<u32>,
    scratches: Scratches,
}

/// What encoding keeps between texts, one for each text encoded at once: the words each has met,
/// which a prompt that repeats an earlier one is mostly made of. The one put back last is the
/// next taken, so prompts in turn all meet the same words.
#[derive(Default)]
struct Scratches(Mutex<Vec<Scratch>>);

impl Scratches {
    fn with<T>(&self, encode: impl FnOnce(&mut Scratch) -> T) -> T {
        let kept = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut scratch = kept().pop().unwrap_or_default();
        let encoded = encode(&mut scratch);
        kept().push(scratch);
        encoded
    }
}

impl Tokenizer {
    /// The tokenizer of the checkpoint in `dir`, which this binary has compiled in or refuses.
    pub fn of_checkpoint(dir: &Path) -> ServeResult<Self> {
        let compiled = CompiledTokenizer::of(dir).map_err(|e| ServeError::Engine(e.to_string()))?;
        tracing::info!("Tokenizer compiled in (tokenizer.json {})", compiled.sha256);
        Ok(Self::new(compiled.tokenizer))
    }

    pub fn new(compiled: &'static dyn scratchy_tokenizer::Tokenizer) -> Self {
        // The token it ends a text with: the first of these it has.
        let end = (compiled.id("</s>"))
            .or_else(|| compiled.id("<|endoftext|>"))
            .or_else(|| compiled.id("<|end_of_text|>"));
        Self {
            compiled,
            special_ids: (compiled.added_tokens().iter())
                .map(|token| token.id)
                .filter(|id| compiled.is_special(*id))
                .map(u32::from)
                .collect(),
            eos_token_id: end.map(u32::from),
            scratches: Scratches::default(),
        }
    }

    /// Encode text into token IDs: all of it, however long. How long a prompt may be is the
    /// serving layer's to decide, which can refuse one, and a `tokenizer.json`'s own `truncation`
    /// would cut it without a word (`RedHatAI/granite-3.1-8b-instruct-FP8-dynamic` states 2048
    /// tokens): it is not compiled in.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        self.encode_through(text, add_special_tokens, &[]).0
    }

    /// Encode text into token IDs, and for each byte offset of `marks`, the tokens before the first
    /// one that ends past it: the prompt length that reaches that point of the text and no further
    /// (a special token a post-processor appends comes after every mark).
    pub fn encode_through(
        &self,
        text: &str,
        add_special_tokens: bool,
        marks: &[usize],
    ) -> (Vec<u32>, Vec<u32>) {
        let mut ids = Vec::new();
        let specials = match add_special_tokens {
            true => Specials::With,
            false => Specials::Without,
        };
        let through = (self.scratches).with(|scratch| match marks {
            [] => {
                (self.compiled).encode_with(text, specials, scratch, &mut ids);
                Vec::new()
            }
            _ => (self.compiled).encode_through(text, specials, marks, scratch, &mut ids),
        });
        (ids, through.into_iter().map(|count| count as u32).collect())
    }

    /// A chat prompt the template rendered, encoded as [`Self::encode_through`] does, with the
    /// post-processor's special tokens: the one rule for every path that encodes one, so
    /// `/tokenize` counts the ids the prefill reads.
    pub fn encode_chat(&self, text: &str, marks: &[usize]) -> (Vec<u32>, Vec<u32>) {
        self.encode_through(text, true, marks)
    }

    /// Decode token IDs back into text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut text = String::new();
        self.decode_into(ids, skip_special_tokens, &mut text);
        text
    }

    /// [`Self::decode`] into `out`, in place of what it holds: it allocates only the room `out`
    /// has not.
    pub fn decode_into(&self, ids: &[u32], skip_special_tokens: bool, out: &mut String) {
        out.clear();
        let specials = match skip_special_tokens {
            true => Specials::Without,
            false => Specials::With,
        };
        (self.compiled).decode_into(ids, specials, out);
    }

    /// The most bytes one token adds to the text [`Self::decode_into`] decodes.
    pub fn longest_render(&self) -> Length {
        self.compiled.longest()
    }

    /// Get the string representation of a single token ID, as `tokenizer.json` writes it.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.compiled.name(id.into())
    }

    /// Get the token ID for a string token, as `tokenizer.json` writes it.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.compiled.id(token).map(u32::from)
    }

    /// Get the vocabulary size: every token ID is below it.
    pub fn vocab_size(&self) -> usize {
        self.compiled.ids().len()
    }

    /// How many special tokens encoding a text adds.
    pub fn num_special_tokens_to_add(&self) -> usize {
        let (before, after) = self.compiled.frame();
        before.len() + after.len()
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
        self.compiled.is_special(id.into())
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

/// A [`Tokenizer`] as guided grammars read it ([`GrammarTokens`]).
pub struct TokenizerGrammar {
    compiled: &'static dyn scratchy_tokenizer::Tokenizer,
    scratches: Scratches,
}

impl TokenizerGrammar {
    /// `tokenizer`'s grammar tokens.
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Self {
            compiled: tokenizer.compiled,
            scratches: Scratches::default(),
        }
    }
}

impl GrammarTokens for TokenizerGrammar {
    fn vocab_size(&self) -> u32 {
        self.compiled.ids().end
    }

    fn token(&self, id: u32) -> GrammarToken<'_> {
        let id = id.into();
        let text = self.compiled.piece(id).unwrap_or_default();
        let mut added = self.compiled.added_tokens().iter();
        match added.find(|token| token.id == id) {
            Some(token) => GrammarToken::Added {
                name: Cow::Borrowed(token.content),
                special: token.special,
                text,
            },
            None if text.is_empty() => GrammarToken::Absent,
            None => GrammarToken::Text(text),
        }
    }

    /// The trie encodes the text a reply goes on with, mid-reply, where the space some tokenizers
    /// put before a prompt does not belong.
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        (self.scratches).with(|scratch| self.compiled.encode_on(text, scratch, &mut ids));
        ids
    }
}

/// The small tokenizers serving's tests encode with, compiled in as a served one is.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::Tokenizer;
    use scratchy_tokenizer::tokenizer;

    // Every byte a token of its own, split as GPT-2 splits, and no merges.
    tokenizer!(static BYTES = file("tests/data/tokenizers/bytes.json"));
    // The same with a `<s>` (256) its post-processor puts in front of every text.
    tokenizer!(static BYTES_BOS = file("tests/data/tokenizers/bytes_bos.json"));
    // The same with a special `<|endoftext|>` (256), and two plain added tokens the byte-level
    // decode reads differently: `é` (257) is in its alphabet, so it is the one byte `0xE9`, and
    // `中` (258) is not, so it is its own UTF-8.
    tokenizer!(static BYTES_ADDED = file("tests/data/tokenizers/bytes_added.json"));
    // Byte tokens (0..=255), `SENTENCEPIECE_WORDS` from 256, a special `<s>` (265) and a plain
    // `<extra>` (266), decoded as Gemma's are; and as Llama 2's, without the text's first space.
    tokenizer!(static SENTENCEPIECE = file("tests/data/tokenizers/sentencepiece.json"));
    tokenizer!(static SENTENCEPIECE_STRIP = file("tests/data/tokenizers/sentencepiece_strip.json"));
    // Byte tokens (0..=255), and `H`, `i`, `x`, `y`.
    tokenizer!(static BYTE_FALLBACK = file("tests/data/tokenizers/byte_fallback.json"));
    // A special `</s>` (0) and a token for each printable ASCII character.
    #[cfg(feature = "guided-decoding")]
    tokenizer!(static ASCII = file("tests/data/tokenizers/ascii.json"));
    // Little but `<|im_start|>` (248045) and `<|im_end|>` (248046).
    tokenizer!(static TURNS = file("tests/data/tokenizers/turns.json"));
    // Little but `</s>` (2).
    tokenizer!(static EOS = file("tests/data/tokenizers/eos.json"));

    /// [`SENTENCEPIECE`]'s words, from id 256: whole words, spaces alone and doubled, a `▁` inside a
    /// word, and two that only look like byte tokens: `<0x+A>`, which `ByteFallback`'s own parse
    /// reads as byte `0x0A`, and `<0xé>`, which it cannot read.
    pub(crate) const SENTENCEPIECE_WORDS: [&str; 9] = [
        "▁", "▁the", "▁quick", "é", "▁▁", "a▁b", "▁中", "<0x+A>", "<0xé>",
    ];

    pub(crate) fn make_test_tokenizer() -> Tokenizer {
        Tokenizer::new(&BYTES)
    }
    pub(crate) fn bytes_bos() -> Tokenizer {
        Tokenizer::new(&BYTES_BOS)
    }
    pub(crate) fn bytes_added() -> Tokenizer {
        Tokenizer::new(&BYTES_ADDED)
    }
    pub(crate) fn sentencepiece(strip: bool) -> Tokenizer {
        match strip {
            true => Tokenizer::new(&SENTENCEPIECE_STRIP),
            false => Tokenizer::new(&SENTENCEPIECE),
        }
    }
    pub(crate) fn byte_fallback() -> Tokenizer {
        Tokenizer::new(&BYTE_FALLBACK)
    }
    #[cfg(feature = "guided-decoding")]
    pub(crate) fn ascii() -> Tokenizer {
        Tokenizer::new(&ASCII)
    }
    pub(crate) fn turns() -> Tokenizer {
        Tokenizer::new(&TURNS)
    }
    pub(crate) fn eos() -> Tokenizer {
        Tokenizer::new(&EOS)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;

    /// `encode_through` counts, for each byte offset, the tokens that end at or before it: the
    /// prompt length that reaches that point and no further.
    #[test]
    fn test_tokenizer_encode_through_counts_the_tokens_before_a_mark() {
        let tok = make_test_tokenizer();
        let text = "hello world";
        let (ids, through) = tok.encode_through(text, false, &[0, 5, 11]);
        assert_eq!(ids, tok.encode(text, false));
        assert_eq!(through, vec![0, 5, 11]);
        let reached = tok.decode(&ids[..through[1] as usize], false);
        assert_eq!(reached, "hello");
    }

    /// The BOS fixture's post-processor puts `<s>` in front, and `<s>` in the text reads as that
    /// one special token: what a template that writes `{{ bos_token }}` gives such a tokenizer.
    #[test]
    fn test_tokenizer_with_bos_posts_and_reads_its_bos() {
        let tok = bytes_bos();
        let bos_hi = [&[256], &tok.encode("hi", false)[..]].concat();
        assert_eq!(tok.encode("hi", true), bos_hi);
        assert_eq!(tok.encode("<s>hi", false), bos_hi);
        assert_eq!(tok.num_special_tokens_to_add(), 1);
        assert_eq!(tok.eos_token_id(), None);
    }

    #[test]
    fn test_tokenizer_encode_decode_roundtrip() {
        let tok = make_test_tokenizer();
        for text in ["Hello, world!", "こんにちは世界", ""] {
            let ids = tok.encode(text, false);
            assert_eq!(ids.len(), text.len());
            assert_eq!(tok.decode(&ids, false), text);
        }
    }

    #[test]
    fn test_tokenizer_vocab_size() {
        assert_eq!(make_test_tokenizer().vocab_size(), 256);
        assert_eq!(bytes_added().vocab_size(), 259);
    }

    #[test]
    fn test_tokenizer_debug() {
        let tok = make_test_tokenizer();
        let debug_str = format!("{tok:?}");
        assert!(debug_str.contains("Tokenizer"));
        assert!(debug_str.contains("vocab_size"));
    }

    /// `decode_into` leaves the text of its ids alone in a buffer that held another.
    #[test]
    fn decoding_into_a_buffer_replaces_what_it_holds() {
        let (tok, mut out) = (bytes_added(), "earlier".to_string());
        tok.decode_into(&[256, 257, 258], false, &mut out);
        assert_eq!(out, "<|endoftext|>\u{fffd}中");
        tok.decode_into(&[256, 258], true, &mut out);
        assert_eq!(out, "中");
    }

    /// A byte-fallback tokenizer's grammar tokens are the bytes each decodes to: a `<0xNN>`
    /// token its byte, `▁` a space; its added tokens by name.
    #[test]
    fn a_byte_fallback_tokenizers_grammar_tokens_are_what_its_tokens_decode_to() {
        let tokens = TokenizerGrammar::of(&sentencepiece(false));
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
        assert_eq!(tokens.token(267), GrammarToken::Absent);
    }

    /// A byte-level tokenizer's grammar tokens are the bytes its alphabet spells (`Ġ` a space).
    #[test]
    fn a_byte_level_tokenizers_grammar_tokens_are_its_bytes() {
        let tok = bytes_added();
        let tokens = TokenizerGrammar::of(&tok);
        let space = tok.token_to_id("Ġ").unwrap();
        assert_eq!(tokens.token(space), GrammarToken::Text(b" "));
        // `é` is a character of the alphabet: the byte 0xE9, as the decode reads it.
        assert_eq!(
            tokens.token(tok.token_to_id("é").unwrap()),
            GrammarToken::Added {
                name: "é".into(),
                special: false,
                text: &[0xE9],
            }
        );
    }
}
