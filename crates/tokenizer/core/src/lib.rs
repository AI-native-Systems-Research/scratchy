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
pub mod keyed;
pub mod kind;
pub mod layout;
pub mod names;
pub mod normalizer;
pub mod pre;
pub mod search;
pub mod units;

use std::any::Any;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::Range;

use added::{Added, AddedToken, AddedTokens, Segment};
use data::{Bits, Pieces};
use names::Piece;
use normalizer::{Normalize, Place};
use units::{At, Length, Marked, TokenId};

/// A model: the tokens of words.
pub trait Model {
    type Alphabet;
    /// What the model keeps between words, and between texts.
    type Memory: Default + Send + 'static;
    /// The tokens of the words of `text`, of which `K` is known, that start at the first of `within` and end, one
    /// after another, at each of `ends`, none of which is past the second.
    fn words<K: pre::Known>(
        &self,
        text: &[u8],
        within: (usize, usize),
        ends: impl Iterator<Item = usize>,
        memory: &mut Self::Memory,
        out: &mut bpe::Out<'_>,
    );
}

/// Everything encoding needs besides the text and the ids: the normalized text, where a
/// normalizer changes it, and what the model keeps.
///
/// A model keeps the words it has worked out, each with its tokens, for the tokenizer that
/// last used this: a word seen again is not worked out again. A word is kept as its bytes, so
/// keeping changes no answer, only how soon it comes. That is some megabytes of address space,
/// of which the system gives only the pages that words land on.
///
/// Encoding allocates nothing else, and this only grows, up to a bound: keep one (per thread)
/// and, once it has seen your longest text, [`Tokenizer::encode_with`] does not allocate at all.
#[derive(Default)]
pub struct Scratch {
    normalized: String,
    memory: Option<Box<dyn Any + Send>>,
}

/// `with` what a model of memory `M` keeps in `memory`: what another model kept there is forgotten.
#[inline(always)]
fn keeping<M: Default + Send + 'static>(
    memory: &mut Option<Box<dyn Any + Send>>,
    with: impl FnOnce(&mut M),
) {
    let kept = memory.take().and_then(|kept| kept.downcast::<M>().ok());
    let mut kept = kept.unwrap_or_default();
    with(&mut kept);
    *memory = Some(kept);
}

/// What one tokenizer's ids are, as the macro writes it out.
pub trait Vocabulary {
    /// The tokens a `post_processor` puts around a text: `[PREFIX…, text…, SUFFIX…]`.
    const PREFIX: &'static [u32];
    const SUFFIX: &'static [u32];
    /// The tokens added beside the model's own.
    const ADDED: &'static [AddedToken];
    /// What each token decodes to.
    const PIECES: Pieces;
    /// The ids of the special tokens.
    const SPECIAL: Bits;
    /// The ids of the `<0xNN>` tokens, whose piece is a byte of a character.
    const RAW: Bits;
    /// How the file writes its tokens, and those it writes otherwise.
    const NAMES: names::Names;
    const OTHERWISE: &'static [names::Named];
    /// The most bytes one token adds to a text.
    const LONGEST: usize;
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
pub struct Pipeline<V, A, N, B, P, M, D> {
    pub vocabulary: PhantomData<fn() -> V>,
    /// The added tokens looked for in the text as it came.
    pub added: Added<A>,
    pub normalizer: N,
    /// The added tokens looked for in the text once it is normalized (`"normalized": true`).
    pub normalized: Added<B>,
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

    /// [`Self::encode_with`], and for each of `marks`, which are places in `text` by its bytes, how
    /// many of the ids it appended come before the first token that reaches past the mark: as
    /// many ids as are of the text up to there and no further, or all of them where none does.
    fn encode_through(
        &self,
        text: &str,
        specials: Specials,
        marks: &[usize],
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) -> Vec<usize>;

    /// The ids of `text` as it goes on from other text, appended to `ids`: with nothing around it,
    /// and without the space some tokenizers put before a text they read (`Prepend`, `Metaspace`).
    fn encode_on(&self, text: &str, scratch: &mut Scratch, ids: &mut Vec<u32>);

    /// The tokens [`Specials::With`] puts before a text, and those it puts after.
    fn frame(&self) -> (&'static [u32], &'static [u32]);

    /// The most bytes one token adds to the text it is decoded into, whatever is beside it.
    fn longest(&self) -> Length;

    /// Token `id` as the `tokenizer.json` writes it (`Ġthe`), which is not the text it is.
    fn name(&self, id: TokenId) -> Option<String>;

    /// The id of the token the `tokenizer.json` writes `name`: a search of the vocabulary, which is
    /// for a name now and then and not for encoding.
    fn id(&self, name: &str) -> Option<TokenId>;

    /// Reads the tokenizer's tables into memory, and says how large they are.
    ///
    /// Nothing has to call this: the tables are part of the binary, and the system reads a
    /// page of them from it when a text first needs that page. But then the first texts wait
    /// for those reads, megabytes of them. A program that would rather wait once, before its
    /// first text, calls this as it starts.
    fn load(&self) -> Length;

    /// The text of `ids`, appended to `text`. An id that is no token is skipped.
    fn decode_into(&self, ids: &[u32], specials: Specials, text: &mut String);

    /// The bytes token `id` decodes to. Not always text: a token may be part of a character.
    fn piece(&self, id: TokenId) -> Option<&'static [u8]>;

    /// Whether `id` is a special token.
    fn is_special(&self, id: TokenId) -> bool;

    /// The numbers every id is one of. One of them may still be no token's.
    fn ids(&self) -> Range<u32>;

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
    fn added_token(&self, content: &str) -> Option<TokenId> {
        self.added_tokens()
            .iter()
            .find(|token| token.content == content)
            .map(|token| token.id)
    }
}

impl<V, A, N, B, P, M, D> Tokenizer for Pipeline<V, A, N, B, P, M, D>
where
    V: Vocabulary,
    A: AddedTokens,
    N: Normalize + Sync,
    B: AddedTokens,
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
        self.tokens(text, Place::of, scratch, ids);
        if specials == Specials::With {
            ids.extend_from_slice(V::SUFFIX);
        }
    }

    fn encode_on(&self, text: &str, scratch: &mut Scratch, ids: &mut Vec<u32>) {
        self.tokens(text, |_| Place::On, scratch, ids);
    }

    fn frame(&self) -> (&'static [u32], &'static [u32]) {
        (V::PREFIX, V::SUFFIX)
    }

    fn longest(&self) -> Length {
        V::LONGEST.into()
    }

    fn name(&self, id: TokenId) -> Option<String> {
        if let Some(token) = V::ADDED.iter().find(|token| token.id == id) {
            return Some(token.content.to_string());
        }
        if let Some(token) = V::OTHERWISE.iter().find(|token| token.id == id) {
            return Some(token.name.to_string());
        }
        let id = id.into();
        let piece = V::PIECES.get(id).filter(|piece| !piece.is_empty())?;
        V::NAMES.name(match V::RAW.get(id) {
            true => Piece::Byte(piece),
            false => Piece::Whole(piece),
        })
    }

    fn id(&self, name: &str) -> Option<TokenId> {
        if let Some(id) = self.added_token(name) {
            return Some(id);
        }
        if let Some(token) = V::OTHERWISE.iter().find(|token| token.name == name) {
            return Some(token.id);
        }
        let piece = V::NAMES.piece(name)?;
        (self.ids())
            .filter(|id| V::PIECES.get(*id) == Some(&piece[..]))
            .map(TokenId::from)
            .find(|id| self.name(*id).as_deref() == Some(name))
    }

    fn encode_through(
        &self,
        text: &str,
        specials: Specials,
        marks: &[usize],
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) -> Vec<usize> {
        let first = ids.len();
        if specials == Specials::With {
            ids.extend_from_slice(V::PREFIX);
        }
        let Scratch { normalized, memory } = scratch;
        let mut before = String::new();
        let mut through: Vec<Option<usize>> = vec![None; marks.len()];
        self.added.split(text, &mut |segment| {
            let from = ids.len();
            // The marks no token has reached past yet, which one of this stretch does.
            let passed = |end: usize| {
                move |(mark, through): &(&usize, &mut Option<usize>)| {
                    through.is_none() && **mark < end
                }
            };
            let (stretch, start) = match segment {
                Segment::Token(id, end) => {
                    ids.push(id.into());
                    for (_, through) in marks.iter().zip(&mut through).filter(passed(end)) {
                        *through = Some(from);
                    }
                    return;
                }
                Segment::Text(stretch, start) => (stretch, start),
            };
            let read = self
                .normalizer
                .normalize(stretch, Place::of(start), normalized);
            keeping::<M::Memory>(memory, |memory| {
                let mut out = bpe::Out::new(ids);
                self.stretch(read, memory, &mut out);
                out.finish();
            });
            let end = start + stretch.len();
            for (mark, through) in marks.iter().zip(&mut through).filter(passed(end)) {
                let mut upto = mark.saturating_sub(start);
                while !stretch.is_char_boundary(upto) {
                    upto -= 1;
                }
                // The mark in the text as it is read.
                let upto =
                    (self.normalizer).normalize(&stretch[..upto], Place::of(start), &mut before);
                // Tokens are the bytes they decode to, in the order they are in the text. What
                // is between two of them is of no token: a byte the vocabulary does not have.
                // One that is not in what is left before the mark reaches past it, as does,
                // for all that is known, one that stands for a character no token spells.
                let (read, upto) = (V::NAMES.decoded(read), V::NAMES.decoded(upto));
                let mut left = read.as_bytes()[..upto.len().min(read.len())].iter();
                let fits = ids[from..].iter().take_while(|id| {
                    let mut piece = V::PIECES.get(**id).unwrap_or(&[]).iter();
                    piece.all(|byte| left.any(|other| other == byte))
                });
                *through = Some(from + fits.count());
            }
        });
        if specials == Specials::With {
            ids.extend_from_slice(V::SUFFIX);
        }
        let all = ids.len();
        (through.iter())
            .map(|through| through.unwrap_or(all) - first)
            .collect()
    }

    fn load(&self) -> Length {
        // The smallest page there is: a larger one is read more than once, and no slower.
        const PAGE: usize = 4096;
        let read = V::TABLES.iter().map(|table| {
            let read: usize = table.iter().step_by(PAGE).map(|byte| *byte as usize).sum();
            std::hint::black_box(read);
            table.len()
        });
        read.sum::<usize>().into()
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

    fn piece(&self, id: TokenId) -> Option<&'static [u8]> {
        V::PIECES.get(id.into())
    }

    fn is_special(&self, id: TokenId) -> bool {
        V::SPECIAL.get(id.into())
    }

    fn ids(&self) -> Range<u32> {
        0..V::PIECES.len() as u32
    }

    fn added_tokens(&self) -> &'static [AddedToken] {
        V::ADDED
    }
}

impl<V, A, N, B, P, M, D> Pipeline<V, A, N, B, P, M, D>
where
    A: AddedTokens,
    N: Normalize,
    B: AddedTokens,
    P: pre::PreTokenize<Alphabet = M::Alphabet>,
    M: Model,
{
    /// The ids of `text` alone, appended to `ids`; `place` says where a stretch of it is by where
    /// it starts.
    #[inline(always)]
    fn tokens(
        &self,
        text: &str,
        place: impl Fn(usize) -> Place,
        scratch: &mut Scratch,
        ids: &mut Vec<u32>,
    ) {
        let Scratch { normalized, memory } = scratch;
        keeping::<M::Memory>(memory, |memory| {
            let mut out = bpe::Out::new(ids);
            self.added.split(text, &mut |segment| match segment {
                Segment::Token(id, _) => out.push(id),
                Segment::Text(text, start) => {
                    let text = self.normalizer.normalize(text, place(start), normalized);
                    self.stretch(text, memory, &mut out);
                }
            });
            out.finish();
        });
    }

    /// Writes the ids of `text`, which is normalized, to `out`.
    #[inline(always)]
    fn stretch(&self, text: &str, memory: &mut M::Memory, out: &mut bpe::Out<'_>) {
        self.normalized.split(text, &mut |segment| match segment {
            Segment::Token(id, _) => out.push(id),
            Segment::Text(text, _) => {
                let mut words = Tokenized {
                    model: &self.model,
                    text,
                    memory,
                    out,
                };
                self.pre.split(text, &mut words);
            }
        });
    }
}

/// The words of a text, each turned into its tokens as it is found.
struct Tokenized<'s, 'a, 'v, M: Model> {
    model: &'s M,
    text: &'a str,
    memory: &'s mut M::Memory,
    out: &'s mut bpe::Out<'v>,
}

impl<'a, M: Model> pre::Words<'a> for Tokenized<'_, 'a, '_, M> {
    #[inline(always)]
    fn word(&mut self, word: &'a str) {
        let (text, word) = (self.text.as_bytes(), word.as_bytes());
        let at = word.as_ptr().addr().wrapping_sub(text.as_ptr().addr());
        // `len` bytes at `at` of the text are at the word's own address: they are the word,
        // and where the word lies in the text it is read there, which is quicker.
        let (text, at) = match at.checked_add(word.len()) {
            Some(end) if end <= text.len() => (text, at),
            _ => (word, 0),
        };
        let to = at + word.len();
        let ends = std::iter::once(to);
        (self.model).words::<pre::Any>(text, (at, to), ends, self.memory, self.out)
    }

    #[inline(always)]
    fn part(&mut self, text: &'a str, from: At, to: At) {
        let (from, to) = (from.into(), to.max(from).into());
        let ends = std::iter::once(to);
        (self.model).words::<pre::Any>(text.as_bytes(), (from, to), ends, self.memory, self.out)
    }

    #[inline(always)]
    fn between<K: pre::Known>(&mut self, text: &'a str, from: At, base: At, starts: Marked) {
        let (from, base) = (from.into(), usize::from(base));
        let ends = starts.map(|start| base + start);
        // Every start is within 64 bytes of `base`.
        let to = base + 64;
        (self.model).words::<K>(text.as_bytes(), (from, to), ends, self.memory, self.out)
    }

    #[inline(always)]
    fn parts(&mut self, text: &'a str, from: At, ends: &[bitcannon::Span]) {
        let from = usize::from(from);
        let to = from + ends.last().map_or(0, |span| span.end as usize);
        let ends = ends.iter().map(|span| from + span.end as usize);
        (self.model).words::<pre::Any>(text.as_bytes(), (from, to), ends, self.memory, self.out)
    }
}
