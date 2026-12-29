// SPDX-License-Identifier: Apache-2.0
//! The tokens a `tokenizer.json` adds beside its model (`added_tokens`), which are found in the
//! text as they are written, before anything else reads it.

use std::marker::PhantomData;

use crate::data::{Bits, U32s};
use crate::dfa::Dfa;
use crate::units::{Marked, TokenId};

pub struct AddedToken {
    pub content: &'static str,
    pub id: TokenId,
    /// A token decoding may leave out, and that the frame around a text is made of.
    pub special: bool,
    /// The token takes the whitespace before it.
    pub lstrip: bool,
    /// The token takes the whitespace after it.
    pub rstrip: bool,
}

/// The added tokens of one tokenizer, as the macro writes them out: constants, which the
/// search below is compiled around.
pub trait AddedTokens {
    /// One pattern per token, the longer first: of two tokens that start at one place, the
    /// longer is the one that is there.
    const DFA: &'static Dfa;
    /// Of sixty-four bytes, the first sixty-two at most, those that tokens start with: compared to
    /// the text as code.
    fn maybe(block: &[u8; 64]) -> Marked;
    /// A bit for each two bytes a token starts with, the first of them the low byte, and the
    /// second zero where the text ends after the first.
    const PAIRS: Bits;
    /// In the order of the automaton's patterns.
    const TOKENS: &'static [AddedToken];
}

/// No tokens to look for.
pub struct NoTokens;

impl AddedTokens for NoTokens {
    const DFA: &'static Dfa = &Dfa::of::<1, 0, 0>([0; 256], U32s::of::<4>(&[]), U32s::of::<4>(&[]));
    fn maybe(_: &[u8; 64]) -> Marked {
        Marked::default()
    }
    const PAIRS: Bits = Bits::of(&[]);
    const TOKENS: &'static [AddedToken] = &[];
}

/// The search of a text for the added tokens `T`.
pub struct Added<T>(PhantomData<fn() -> T>);

impl<T> Added<T> {
    pub const NEW: Self = Self(PhantomData);
}

/// A stretch of text between two added tokens, or an added token.
pub enum Segment<'a> {
    /// The stretch, and where in the text it starts.
    Text(&'a str, usize),
    /// The token's id, and where in the text what it took ends.
    Token(TokenId, usize),
}

impl<T: AddedTokens> Added<T> {
    #[inline]
    pub fn split<'a, F: FnMut(Segment<'a>)>(&self, text: &'a str, each: &mut F) {
        let bytes = text.as_bytes();
        let (mut from, mut at) = (0, 0);
        while at < bytes.len() && !T::TOKENS.is_empty() {
            // Sixty-two bytes at once while no token starts in them: where one may, it is
            // looked for there, and the block is passed if none does.
            let mut found = None;
            while found.is_none()
                && let Some(block) = bytes[at..].first_chunk::<64>()
            {
                let mut maybe = T::maybe(block);
                while found.is_none()
                    && let Some(here) = maybe.next()
                {
                    let here = at + here;
                    let pair = [bytes[here], bytes.get(here + 1).copied().unwrap_or(0)];
                    if T::PAIRS.get(u16::from_le_bytes(pair) as u32) {
                        found = Some(here).zip(T::DFA.match_at(bytes, here).filter(|m| m.0 > here));
                    }
                }
                at = found.map_or(at + 62, |(here, _)| here);
            }
            // What is left of the text is shorter than a block.
            if found.is_none() {
                let Some(byte) = bytes.get(at) else { break };
                let pair = [*byte, bytes.get(at + 1).copied().unwrap_or(0)];
                if T::PAIRS.get(u16::from_le_bytes(pair) as u32) {
                    found = Some(at).zip(T::DFA.match_at(bytes, at).filter(|m| m.0 > at));
                }
            }
            let Some((_, (mut end, token))) = found else {
                at += 1;
                continue;
            };
            let token = &T::TOKENS[token as usize];
            let mut start = at;
            if token.lstrip {
                start = from + text[from..start].trim_end().len();
            }
            if token.rstrip {
                end = text.len() - text[end..].trim_start().len();
            }
            if from < start {
                each(Segment::Text(&text[from..start], from));
            }
            each(Segment::Token(token.id, end));
            (from, at) = (end, end);
        }
        if from < bytes.len() {
            each(Segment::Text(&text[from..], from));
        }
    }
}
