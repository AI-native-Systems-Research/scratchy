// SPDX-License-Identifier: Apache-2.0
//! The stages a tokenizer is composed of, and [`Pipeline`], the composition.
//!
//! This crate is what `scratchy_tokenizer::tokenizer!` expands to: the macro reads one
//! `tokenizer.json` and writes a `static` [`Pipeline`] naming the stages that file uses, each
//! holding the tables the macro built for it. Use it through `scratchy-tokenizer`.
#![forbid(unsafe_code)]

pub mod added;
pub mod bpe;
pub mod data;
pub mod decode;
pub mod dfa;
pub mod normalizer;
pub mod pre;

use std::cell::RefCell;
use std::marker::PhantomData;

use added::{Added, AddedToken, AddedTokens, Segment};
use data::{Bits, Pieces};

/// A model: the tokens of one word.
pub trait Model {
    type Alphabet;
    fn tokenize(&self, word: &str, scratch: &mut bpe::Scratch, ids: &mut Vec<u32>);
    /// Ready `scratch` for a text.
    fn begin(&self, scratch: &mut bpe::Scratch);
    /// [`Self::tokenize`] a word of `text`.
    fn tokenize_in(&self, text: &str, word: &str, scratch: &mut bpe::Scratch, ids: &mut Vec<u32>);
    /// [`Self::tokenize`] the word that is `text[from..to]`.
    fn tokenize_part(
        &self,
        text: &str,
        from: usize,
        to: usize,
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    );
    /// [`Self::tokenize`] the words of `text` that end at each byte from `base` on that has
    /// its bit in `starts`, the first of them starting at `from`.
    fn tokenize_between(
        &self,
        text: &str,
        from: (usize, usize),
        starts: u64,
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    );
    /// [`Self::tokenize`] the words of `text` that start at `from` and end, one after another,
    /// `from` and each of `ends`.
    fn tokenize_parts(
        &self,
        text: &str,
        from: usize,
        ends: &[bitcannon::Span],
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    );
}

/// Everything encoding needs besides the text and the ids: the normalized text, where a
/// normalizer changes it, and the word being merged.
///
/// It also remembers words and their tokens, for the tokenizer that last used it: a word seen
/// again is not merged again. A word is remembered as its bytes, so remembering changes no
/// answer, only how soon it comes. That memory is about fourteen megabytes of address space, of which
/// the system gives only the pages that words land on.
///
/// Encoding allocates nothing else, and this only grows, up to a bound: keep one (per thread)
/// and, once it has seen your longest text, [`Tokenizer::encode_with`] does not allocate at all.
#[derive(Default)]
pub struct Scratch {
    normalized: String,
    model: bpe::Scratch,
}

impl<T: bpe::Tables> Model for bpe::Bpe<T> {
    type Alphabet = <T::Atoms as bpe::Atoms>::Alphabet;
    #[inline]
    fn tokenize(&self, word: &str, scratch: &mut bpe::Scratch, ids: &mut Vec<u32>) {
        bpe::Bpe::tokenize(self, word, scratch, ids)
    }
    #[inline]
    fn begin(&self, scratch: &mut bpe::Scratch) {
        bpe::Bpe::begin(self, scratch)
    }
    #[inline(always)]
    fn tokenize_in(&self, text: &str, word: &str, scratch: &mut bpe::Scratch, ids: &mut Vec<u32>) {
        bpe::Bpe::tokenize_in(self, text, word, scratch, ids)
    }
    #[inline(always)]
    fn tokenize_between(
        &self,
        text: &str,
        from: (usize, usize),
        starts: u64,
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    ) {
        bpe::Bpe::tokenize_between(self, text, from, starts, scratch, ids)
    }
    #[inline(always)]
    fn tokenize_parts(
        &self,
        text: &str,
        from: usize,
        ends: &[bitcannon::Span],
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    ) {
        bpe::Bpe::tokenize_parts(self, text, from, ends, scratch, ids)
    }
    #[inline(always)]
    fn tokenize_part(
        &self,
        text: &str,
        from: usize,
        to: usize,
        scratch: &mut bpe::Scratch,
        ids: &mut Vec<u32>,
    ) {
        bpe::Bpe::tokenize_part(self, text, from, to, scratch, ids)
    }
}

/// What one tokenizer's ids are, as the macro writes it out.
pub trait Vocabulary {
    /// The tokens a `post_processor` puts around a text: `[PREFIX…, text…, SUFFIX…]`.
    const PREFIX: &'static [u32];
    const SUFFIX: &'static [u32];
    /// What each token decodes to.
    const PIECES: Pieces;
    /// The ids of the special tokens.
    const SPECIAL: Bits;
    /// The ids of the `<0xNN>` tokens, whose piece is a byte of a character.
    const RAW: Bits;
    /// Every table the tokenizer reads, as the binary holds them.
    const TABLES: &'static [&'static [u8]];
}

/// Whether special tokens take part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Specials {
    /// Encoding: the text is framed (a `<bos>` before it, say). Decoding: special tokens are text.
    With,
    /// Encoding: the text alone. Decoding: special tokens are left out.
    Without,
}

/// One `tokenizer.json`, as the stages it names. It holds nothing: what the file says is in
/// the types the macro wrote for it, and this is compiled once for each.
pub struct Pipeline<V, A, N, P, M, D> {
    pub vocabulary: PhantomData<fn() -> V>,
    pub added: Added<A>,
    pub normalizer: N,
    pub pre: P,
    pub model: M,
    pub decoder: D,
}

/// A tokenizer: text to token ids and back.
pub trait Tokenizer: Sync {
    /// The ids of `text`, appended to `ids`, with no memory of its own: all it needs is in
    /// `scratch`.
    ///
    /// An added token written out in `text` (`<|im_start|>`) is that token, as it is for
    /// Hugging Face's `tokenizers`: text from someone you do not trust needs them taken out first.
    fn encode_with(
        &self,
        text: &str,
        specials: Specials,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    );

    /// [`Self::encode_with`] the scratch this thread keeps for it.
    fn encode_into(&self, text: &str, specials: Specials, ids: &mut Vec<u32>) {
        thread_local! {
            static SCRATCH: RefCell<Scratch> = RefCell::default();
        }
        SCRATCH.with(|scratch| match scratch.try_borrow_mut() {
            Ok(mut scratch) => self.encode_with(text, specials, &mut scratch, ids),
            Err(_) => self.encode_with(text, specials, &mut Scratch::default(), ids),
        });
    }

    /// Reads the tokenizer's tables into memory, and says how many bytes they are.
    ///
    /// Nothing has to call this: the tables are part of the binary, and the system reads a
    /// page of them from it when a text first needs that page. But then the first texts wait
    /// for those reads, megabytes of them. A program that would rather wait once, before its
    /// first text, calls this as it starts.
    fn load(&self) -> usize;

    /// The text of `ids`, appended to `text`. An id that is no token is skipped.
    fn decode_into(&self, ids: &[u32], specials: Specials, text: &mut String);

    /// The bytes token `id` decodes to. Not always text: a token may be part of a character.
    fn piece(&self, id: u32) -> Option<&'static [u8]>;

    /// Whether `id` is a special token.
    fn is_special(&self, id: u32) -> bool;

    /// One past the largest token id.
    fn vocab_size(&self) -> usize;

    /// The tokens added beside the model's own.
    fn added_tokens(&self) -> &'static [AddedToken];

    /// The ids of `text`, framed as the tokenizer frames a text.
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.encode_into(text, Specials::With, &mut ids);
        ids
    }

    /// The text of `ids`, special tokens included.
    fn decode(&self, ids: &[u32]) -> String {
        let mut text = String::new();
        self.decode_into(ids, Specials::With, &mut text);
        text
    }

    /// The id of the added token written `content`.
    fn added_token(&self, content: &str) -> Option<u32> {
        self.added_tokens()
            .iter()
            .find(|token| token.content == content)
            .map(|token| token.id)
    }
}

impl<V, A, N, P, M, D> Tokenizer for Pipeline<V, A, N, P, M, D>
where
    V: Vocabulary,
    A: AddedTokens,
    N: normalizer::Normalize + Sync,
    P: pre::PreTokenize<Alphabet = M::Alphabet> + Sync,
    M: Model + Sync,
    D: decode::Decode<Alphabet = M::Alphabet> + Sync,
{
    fn encode_with(
        &self,
        text: &str,
        specials: Specials,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        if specials == Specials::With {
            ids.extend_from_slice(V::PREFIX);
        }
        let Scratch { normalized, model } = scratch;
        self.model.begin(model);
        self.added.split(text, &mut |segment| match segment {
            Segment::Token(id) => ids.push(id),
            Segment::Text(text) => {
                let text = self.normalizer.normalize(text, normalized);
                let mut words = Tokenized {
                    model: &self.model,
                    text,
                    scratch: &mut *model,
                    ids: &mut *ids,
                };
                self.pre.split(text, &mut words);
            }
        });
        if specials == Specials::With {
            ids.extend_from_slice(V::SUFFIX);
        }
    }

    fn load(&self) -> usize {
        // The smallest page there is: a larger one is read more than once, and no slower.
        const PAGE: usize = 4096;
        V::TABLES
            .iter()
            .map(|table| {
                let read: usize = table.iter().step_by(PAGE).map(|byte| *byte as usize).sum();
                std::hint::black_box(read);
                table.len()
            })
            .sum()
    }

    fn decode_into(&self, ids: &[u32], specials: Specials, text: &mut String) {
        let pieces = ids
            .iter()
            .filter(|id| specials == Specials::With || !V::SPECIAL.get(**id))
            .filter_map(|id| {
                let (start, end) = V::PIECES.span(*id)?;
                Some((start, end, V::RAW.get(*id)))
            });
        self.decoder.decode_spans(V::PIECES.pool, pieces, text);
    }

    fn piece(&self, id: u32) -> Option<&'static [u8]> {
        V::PIECES.get(id)
    }

    fn is_special(&self, id: u32) -> bool {
        V::SPECIAL.get(id)
    }

    fn vocab_size(&self) -> usize {
        V::PIECES.len()
    }

    fn added_tokens(&self) -> &'static [AddedToken] {
        A::TOKENS
    }
}

/// The words of a text, each turned into its tokens as it is found.
struct Tokenized<'s, 'a, M> {
    model: &'s M,
    text: &'a str,
    scratch: &'s mut bpe::Scratch,
    ids: &'s mut Vec<u32>,
}

impl<'a, M: Model> pre::Words<'a> for Tokenized<'_, 'a, M> {
    #[inline(always)]
    fn word(&mut self, word: &'a str) {
        self.model
            .tokenize_in(self.text, word, self.scratch, self.ids)
    }

    #[inline(always)]
    fn part(&mut self, text: &'a str, from: usize, to: usize) {
        self.model
            .tokenize_part(text, from, to, self.scratch, self.ids)
    }

    #[inline(always)]
    fn between(&mut self, text: &'a str, from: usize, base: usize, starts: u64) {
        self.model
            .tokenize_between(text, (from, base), starts, self.scratch, self.ids)
    }

    #[inline(always)]
    fn parts(&mut self, text: &'a str, from: usize, ends: &[bitcannon::Span]) {
        self.model
            .tokenize_parts(text, from, ends, self.scratch, self.ids)
    }
}
