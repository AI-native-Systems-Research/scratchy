// SPDX-License-Identifier: Apache-2.0
//! Each token's piece of text, baked beside the tokenizer: what a serving tokenizer decodes
//! through without allocating, read in place from the binary (#1269).
//!
//! `tokenizers`' decode builds a `String` per token, a `Vec` of them, the decoder's own buffers and
//! a joined result on every call, and a streaming detokenizer decodes twice per token. A byte-level
//! decoder (GPT-2's, Llama 3's, Qwen's, Granite's) and SentencePiece's byte fallback (Llama 2's,
//! Mistral's, Gemma's) turn each token into a piece that depends on that token alone and then join
//! the pieces, so [`bake`](super::bake) works the pieces out once, at build time, and a decode
//! walks them into the caller's buffers.
//!
//! A piece is how its decoder spells the token ([`Spelling`]), which a guided grammar's trie reads
//! token by token; a decode joins them only where the decoder is one of the two end-to-end joins
//! ([`Join`]), proved decode-exact by the bake. A decoder that spells byte-level or byte-fallback
//! tokens inside some other shape has a table of pieces and decodes through `tokenizers`. Any other
//! decoder has no table.
//!
//! The layout, in little-endian `u32` words and then bytes: `MAGIC`; the join (0 byte-level,
//! 1 byte fallback, 2 none: pieces only); the leading spaces a byte-fallback decode strips; the id
//! count `n`; then for each id the end of its piece in the text, its flags (`SPECIAL`, `BYTE`,
//! `ABSENT`) in the top bits; then the text.

use std::collections::HashMap;

use scratchy_core_common::Bound;

use tokenizers::decoders::DecoderWrapper;
use tokenizers::normalizers::Replace;
use tokenizers::{Model, Normalizer, PostProcessor, PreTokenizer, TokenizerImpl};

const MAGIC: u32 = u32::from_le_bytes(*b"TKP1");
/// The header's words: magic, join, strip, id count.
const HEADER: usize = 4;
/// A token `skip_special_tokens` drops.
const SPECIAL: u32 = 1 << 31;
/// A byte-fallback `<0xNN>` token: its piece is its one byte.
const BYTE: u32 = 1 << 30;
/// An id that names no token, which `tokenizers`' decode drops.
const ABSENT: u32 = 1 << 29;
/// The bits of an entry that are its piece's end.
const END: u32 = ABSENT - 1;

/// How a decoder joins its tokens' pieces into text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Join {
    /// Byte-level BPE (`ByteLevel`): every piece is bytes, and the text is the bytes of all of
    /// them read as UTF-8, each invalid run one U+FFFD (`String::from_utf8_lossy`).
    ByteLevel,
    /// SentencePiece byte fallback, the chain `Replace("▁", " ")`, `ByteFallback`, `Fuse`, then a
    /// `Strip` of up to `strip_start` leading spaces: a run of byte tokens is its UTF-8 text, or one
    /// U+FFFD per byte when it is not valid UTF-8, and any other token is its own text.
    ByteFallback { strip_start: u32 },
}

impl Join {
    fn of(decoder: &DecoderWrapper) -> Option<Self> {
        match decoder {
            DecoderWrapper::ByteLevel(_) => Some(Self::ByteLevel),
            DecoderWrapper::Sequence(seq) => {
                let [
                    DecoderWrapper::Replace(replace),
                    DecoderWrapper::ByteFallback(_),
                    DecoderWrapper::Fuse(_),
                    strip @ ..,
                ] = seq.get_decoders()
                else {
                    return None;
                };
                if *replace != Replace::new("▁", " ").ok()? {
                    return None;
                }
                let strip_start = match strip {
                    [] => 0,
                    [DecoderWrapper::Strip(s)] if s.content == ' ' && s.stop == 0 => {
                        u32::try_from(s.start).ok()?
                    }
                    _ => return None,
                };
                Some(Self::ByteFallback { strip_start })
            }
            _ => None,
        }
    }
}

/// How a decoder spells one token as bytes, whatever it then does with the pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spelling {
    /// GPT-2's byte map: each character of the token is one byte (a token with a character
    /// outside the map is its own UTF-8, as `ByteLevel`'s decode leaves it).
    ByteLevel,
    /// SentencePiece byte fallback: a `<0xNN>` token is its byte, any other its text, `space` read
    /// as a space.
    ByteFallback { space: char },
}

impl Spelling {
    /// The spelling of a decoder tree: byte fallback where a `ByteFallback` is anywhere in it, its
    /// space the one character a `Replace` with a space puts back (none, `' '`); else byte level
    /// where a `ByteLevel` is. toktrie's reading of a decoder (`toktrie_hf_tokenizers` 1.9.1
    /// `check_decoder`), so a guided grammar spells every token of every decoder it spelled. Both
    /// [`Join`]s are spelled as they join: `ByteLevel` byte level, the byte-fallback chain with its
    /// `Replace("▁", " ")`.
    fn of(decoder: &DecoderWrapper) -> Option<Self> {
        #[derive(Default)]
        struct Seen {
            byte_fallback: bool,
            byte_level: bool,
            space: Option<char>,
        }
        fn walk(d: &DecoderWrapper, seen: &mut Seen) {
            match d {
                DecoderWrapper::ByteFallback(_) => seen.byte_fallback = true,
                DecoderWrapper::ByteLevel(_) => seen.byte_level = true,
                DecoderWrapper::Replace(r) if r.content == " " => {
                    // `Replace`'s pattern is private; its serde form carries it.
                    let pattern = serde_json::to_value(r).ok();
                    let single = (pattern.as_ref())
                        .and_then(|v| v["pattern"]["String"].as_str())
                        .and_then(|s| {
                            let mut chars = s.chars();
                            chars.next().filter(|_| chars.next().is_none())
                        });
                    if let Some(c) = single {
                        seen.space = Some(c);
                    }
                }
                DecoderWrapper::Sequence(seq) => {
                    seq.get_decoders().iter().for_each(|d| walk(d, seen))
                }
                _ => {}
            }
        }
        let mut seen = Seen::default();
        walk(decoder, &mut seen);
        match seen {
            Seen {
                byte_fallback: true,
                space,
                ..
            } => Some(Self::ByteFallback {
                space: space.unwrap_or(' '),
            }),
            Seen {
                byte_level: true, ..
            } => Some(Self::ByteLevel),
            _ => None,
        }
    }
}

/// The piece table of the ids `0..ids`, in this module's layout, when `decoder` spells its tokens
/// ([`Spelling`]): `token` names each id's token as `tokenizers`' decode reads it, and `special`
/// says whether that token is one `skip_special_tokens` drops. Its join is the decoder's [`Join`],
/// none when it joins its pieces some other way.
pub fn build(
    decoder: Option<&DecoderWrapper>,
    ids: u32,
    token: impl Fn(u32) -> Option<String>,
    special: impl Fn(&str) -> bool,
) -> Option<Vec<u8>> {
    let decoder = decoder?;
    let spelling = Spelling::of(decoder)?;
    let join = Join::of(decoder);
    let byte_of = byte_level_bytes();
    let mut ends: Vec<u32> = Vec::with_capacity(ids as usize);
    let mut text: Vec<u8> = Vec::new();
    for id in 0..ids {
        let Some(token) = token(id) else {
            ends.push(end(&text)? | ABSENT);
            continue;
        };
        let mut flags = if special(&token) { SPECIAL } else { 0 };
        match spelling {
            Spelling::ByteLevel => {
                let start = text.len();
                // A character outside the byte map leaves the token's own UTF-8, as `ByteLevel`'s
                // decode does.
                let mapped =
                    (token.chars()).try_for_each(|c| byte_of.get(&c).map(|&b| text.push(b)));
                if mapped.is_none() {
                    text.truncate(start);
                    text.extend_from_slice(token.as_bytes());
                }
            }
            Spelling::ByteFallback { space } => {
                let piece = token.replace(space, " ");
                match fallback_byte(&piece) {
                    Some(byte) => {
                        text.push(byte);
                        flags |= BYTE;
                    }
                    None => text.extend_from_slice(piece.as_bytes()),
                }
            }
        }
        ends.push(end(&text)? | flags);
    }
    let (join, strip) = match join {
        Some(Join::ByteLevel) => (0, 0),
        Some(Join::ByteFallback { strip_start }) => (1, strip_start),
        None => (2, 0),
    };
    let header = [MAGIC, join, strip, ids];
    let mut blob: Vec<u8> = (header.iter().chain(&ends))
        .flat_map(|w| w.to_le_bytes())
        .collect();
    blob.extend_from_slice(&text);
    Some(blob)
}

/// [`build`] over `tokenizer`, every id of its vocabulary, its added vocabulary's special tokens
/// the ones `skip_special_tokens` drops: the piece table of a tokenizer as it stands, whether the
/// build bakes it or a tokenizer the build did not bake is read at load.
pub fn of<M, N, PT, PP>(tokenizer: &TokenizerImpl<M, N, PT, PP, DecoderWrapper>) -> Option<Vec<u8>>
where
    M: Model,
    N: Normalizer,
    PT: PreTokenizer,
    PP: PostProcessor,
{
    // Every id that names a token is in the vocabulary, the added tokens with it.
    let ids = (tokenizer.get_vocab(true).into_values().max()).map_or(0, |id| id + 1);
    build(
        tokenizer.get_decoder(),
        ids,
        |id| tokenizer.id_to_token(id),
        |token| tokenizer.get_added_vocabulary().is_special_token(token),
    )
}

/// The text's length as a piece's end, `None` past what an entry holds.
fn end(text: &[u8]) -> Option<u32> {
    u32::try_from(text.len()).ok().filter(|&e| e <= END)
}

/// A piece table ([`build`]'s layout), read in place.
#[derive(Clone, Copy, Debug)]
pub struct Pieces<'a> {
    /// How a decode joins the pieces; `None` when it joins them no way this table follows.
    join: Option<Join>,
    ends: &'a [u8],
    text: &'a [u8],
}

/// A piece table whose decoder joins its pieces end to end ([`Join`]): what a decode walks.
#[derive(Clone, Copy, Debug)]
pub struct Joined<'a> {
    join: Join,
    pieces: Pieces<'a>,
}

impl<'a> Pieces<'a> {
    /// The table `blob` holds. Reads only its header: a piece whose span is not in the text reads
    /// as absent.
    pub fn parse(blob: &'a [u8]) -> Result<Self, String> {
        let word = |i: usize| {
            let bytes = blob.get(4 * i..4 * i + 4)?;
            Some(u32::from_le_bytes(<[u8; 4]>::try_from(bytes).ok()?))
        };
        let header = (0..HEADER).map(word).collect::<Option<Vec<u32>>>();
        let Some([magic, join, strip, ids]) = header.as_deref() else {
            return Err("a piece table shorter than its header".into());
        };
        if *magic != MAGIC {
            return Err("not a piece table".into());
        }
        let join = match join {
            0 => Some(Join::ByteLevel),
            1 => Some(Join::ByteFallback {
                strip_start: *strip,
            }),
            2 => None,
            _ => return Err(format!("a piece table of join {join}")),
        };
        let body = 4 * (HEADER + *ids as usize);
        let (Some(ends), Some(text)) = (blob.get(4 * HEADER..body), blob.get(body..)) else {
            return Err("a piece table shorter than its id count".into());
        };
        Ok(Self { join, ends, text })
    }

    /// Token `id`'s bytes, as its decoder spells it (a `<0xNN>` byte token's, its one byte);
    /// `None` when the id names no token.
    pub fn bytes(&self, id: u32) -> Option<&'a [u8]> {
        self.piece(id).map(|(bytes, _)| bytes)
    }

    /// The table as a decode walks it, when its decoder joins the pieces end to end.
    pub fn joined(self) -> Option<Joined<'a>> {
        self.join.map(|join| Joined { join, pieces: self })
    }

    /// Token `id`'s piece and its entry's flags; `None` when the id names no token.
    fn piece(&self, id: u32) -> Option<(&'a [u8], u32)> {
        let entry = |i: usize| {
            let bytes = self.ends.get(4 * i..4 * i + 4)?;
            Some(u32::from_le_bytes(<[u8; 4]>::try_from(bytes).ok()?))
        };
        let i = id as usize;
        let e = entry(i)?;
        if e & ABSENT != 0 {
            return None;
        }
        let start = match i {
            0 => 0,
            _ => entry(i - 1)? & END,
        };
        Some((self.text.get(start as usize..(e & END) as usize)?, e))
    }
}

impl Joined<'_> {
    /// The most bytes one token adds to a decode's text, in any context. Where a decode reads
    /// bytes as UTF-8, each invalid sequence is one U+FFFD: a byte-level piece's ASCII byte stays
    /// one byte and any other may become a U+FFFD of its own; a byte token's one byte may become
    /// a U+FFFD even when ASCII ([`flush`]); any other byte-fallback piece is its own text.
    pub fn longest_render(&self) -> usize {
        let fffd = char::REPLACEMENT_CHARACTER.len_utf8();
        let ids = (self.pieces.ends.len() / 4) as u32;
        (0..ids)
            .filter_map(|id| self.pieces.piece(id))
            .map(|(bytes, flags)| match self.join {
                Join::ByteLevel => (bytes.iter())
                    .map(|b| if b.is_ascii() { 1 } else { fffd })
                    .sum(),
                Join::ByteFallback { .. } if flags & BYTE != 0 => fffd * bytes.len(),
                Join::ByteFallback { .. } => bytes.len(),
            })
            .max()
            .unwrap_or(0)
    }

    /// `ids` decoded as `tokenizers`' decode would, into `out` (cleared first), `run` the scratch
    /// a byte run gathers in: allocates only to grow `run` or `out` past what they hold.
    pub fn decode_into(
        &self,
        ids: &[u32],
        skip_special: bool,
        run: &mut Vec<u8>,
        out: &mut String,
    ) {
        out.clear();
        run.clear();
        let kept = (ids.iter())
            .filter_map(|&id| self.pieces.piece(id))
            .filter(|&(_, flags)| !(skip_special && flags & SPECIAL != 0));
        match self.join {
            Join::ByteLevel => {
                for (bytes, _) in kept {
                    run.extend_from_slice(bytes);
                }
                lossy_into(run, out);
            }
            Join::ByteFallback { strip_start } => {
                for (bytes, flags) in kept {
                    if flags & BYTE != 0 {
                        run.extend_from_slice(bytes);
                    } else {
                        flush(run, out);
                        // Always UTF-8: the bake wrote a `String`.
                        lossy_into(bytes, out);
                    }
                }
                flush(run, out);
                let lead = (out.chars().take(strip_start as usize))
                    .take_while(|&c| c == ' ')
                    .count();
                out.drain(..lead);
            }
        }
    }
}

/// ⭐ A STREAMING DECODE PAST A WHOLE-CHARACTER PREFIX: what `tokenizers`' `step_decode_stream`
/// emits for each next token, once the text it last emitted renders on its own to a prefix that
/// is not empty and does not end in U+FFFD ([`Joined::resume`]). From there that stream's render of
/// its window is the prefix followed by the render of the tokens since, so a token's bytes are
/// copied once, into the text, and a stream holds only the bytes of a character not yet whole.
///
/// What it can not follow it says so ([`Next::Window`]): a byte-fallback emission whose own
/// render its `Strip` empties, after which the window's strip reaches the next tokens.
pub struct Past {
    /// Byte fallback: the byte run the last emission's tokens end on, whole characters (empty
    /// when they end on a text piece). A run that continues it is one run with it in the window's
    /// render.
    tail: Vec<u8>,
    /// Byte fallback: the text of the tokens since the last emission, up to their open byte run.
    text: String,
    /// The bytes since the last emission not yet in `text`: byte level, every kept piece's; byte
    /// fallback, the open run's.
    run: Vec<u8>,
    /// Byte fallback: a text piece came since the last emission, so `run` no longer continues
    /// `tail`.
    cut: bool,
    /// A run that continued `tail` is not UTF-8: the window renders it, `tail` with it, as
    /// U+FFFDs, so no later render starts with the prefix and the stream emits nothing again.
    stuck: bool,
}

/// Whether a [`Past`] stream keeps the special tokens or drops them, as `skip_special_tokens`
/// says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Specials {
    /// Every token is decoded.
    Kept,
    /// The tokens flagged special decode to nothing.
    Skipped,
}

impl Specials {
    /// Whether a token of `flags` decodes to nothing.
    fn drops(self, flags: u32) -> bool {
        self == Specials::Skipped && flags & SPECIAL != 0
    }
}

/// What a token did to a [`Past`] stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// It emitted nothing: its text is not yet a whole character, or renders none.
    Held,
    /// It emitted the text since the last emission.
    Emitted,
    /// It emitted, and that emission's own render is what a byte-fallback `Strip` takes whole:
    /// the window's next render strips the tokens after it, which only the window follows. The
    /// caller resumes the window over the tokens of this emission, with an empty prefix.
    Window,
}

impl Joined<'_> {
    /// An idle [`Past`] stream, with room for `room` bytes of a character not yet whole: what
    /// [`Self::resume`] sets going.
    pub fn past(&self, room: Bound) -> Past {
        Past {
            tail: Vec::with_capacity(room.get()),
            text: String::with_capacity(room.get()),
            run: Vec::with_capacity(room.get()),
            cut: false,
            stuck: false,
        }
    }

    /// `past`, set going past the emission of `ids`: the tokens whose render the window last
    /// locked as its prefix, which is not empty and does not end in U+FFFD.
    pub fn resume(&self, past: &mut Past, ids: &[u32], specials: Specials) {
        past.tail.clear();
        past.text.clear();
        past.run.clear();
        past.cut = false;
        past.stuck = false;
        if let Join::ByteFallback { .. } = self.join {
            let kept = (ids.iter().rev())
                .filter_map(|&id| self.pieces.piece(id))
                .filter(|&(_, flags)| !specials.drops(flags));
            for (bytes, flags) in kept {
                if flags & BYTE == 0 {
                    break;
                }
                past.tail.extend_from_slice(bytes);
            }
            past.tail.reverse();
        }
    }

    /// The newest of `since`, the stream's tokens since its last emission, on a [`Past`] stream:
    /// its text, once it ends a whole character, appended to `out`, as the window's render past
    /// its prefix would be.
    pub fn next(
        &self,
        past: &mut Past,
        since: &[u32],
        specials: Specials,
        out: &mut String,
    ) -> Next {
        let Some((bytes, flags)) = since.last().and_then(|&id| self.pieces.piece(id)) else {
            return Next::Held;
        };
        if past.stuck || specials.drops(flags) {
            return Next::Held;
        }
        let start = out.len();
        match self.join {
            Join::ByteLevel => {
                // A piece that is whole characters on its own, after none held: its text.
                if past.run.is_empty()
                    && let Ok(text) = std::str::from_utf8(bytes)
                    && !text.is_empty()
                    && !text.ends_with(char::REPLACEMENT_CHARACTER)
                {
                    out.push_str(text);
                    return Next::Emitted;
                }
                past.run.extend_from_slice(bytes);
                if past.run.is_empty() || lossy_ends_in_fffd(&past.run) {
                    return Next::Held;
                }
                lossy_into(&past.run, out);
                past.run.clear();
                Next::Emitted
            }
            Join::ByteFallback { strip_start } => {
                if flags & BYTE != 0 {
                    past.run.extend_from_slice(bytes);
                } else {
                    if !past.run.is_empty() {
                        if past.continues_tail() && std::str::from_utf8(&past.run).is_err() {
                            past.stuck = true;
                            return Next::Held;
                        }
                        flush(&mut past.run, &mut past.text);
                    }
                    past.cut = true;
                    // Always UTF-8 (the bake wrote a `String`), read as `decode_into` reads it.
                    match std::str::from_utf8(bytes) {
                        // A piece that is whole characters, after none held: its text.
                        Ok(piece)
                            if past.text.is_empty()
                                && !piece.is_empty()
                                && !piece.ends_with(char::REPLACEMENT_CHARACTER) =>
                        {
                            out.push_str(piece);
                            return past.emitted(&out[start..], strip_start);
                        }
                        Ok(piece) => past.text.push_str(piece),
                        Err(_) => lossy_into(bytes, &mut past.text),
                    }
                }
                let run = match std::str::from_utf8(&past.run) {
                    Ok(run) => run,
                    Err(e) => {
                        // A run that is not UTF-8 and never will be, continuing the tail.
                        past.stuck = past.continues_tail() && e.error_len().is_some();
                        return Next::Held;
                    }
                };
                let last = run.chars().next_back().or(past.text.chars().next_back());
                if last.is_none_or(|c| c == char::REPLACEMENT_CHARACTER) {
                    return Next::Held;
                }
                out.push_str(&past.text);
                out.push_str(run);
                past.text.clear();
                past.emitted(&out[start..], strip_start)
            }
        }
    }
}

impl Past {
    /// Byte fallback: the open run continues the last emission's run.
    fn continues_tail(&self) -> bool {
        !self.cut && !self.tail.is_empty()
    }

    /// A byte-fallback emission of `text`: the run it ends on, if any, is the next one's tail.
    fn emitted(&mut self, text: &str, strip_start: u32) -> Next {
        self.tail.clear();
        if !self.run.is_empty() {
            self.tail.extend_from_slice(&self.run);
            self.run.clear();
        }
        self.cut = false;
        // The emission's own render, past the `Strip` of up to `strip_start` leading spaces.
        let spaces = text.len() - text.trim_start_matches(' ').len();
        if spaces == text.len() && spaces <= strip_start as usize {
            Next::Window
        } else {
            Next::Emitted
        }
    }
}

/// Whether `bytes` read as `String::from_utf8_lossy` reads them end in U+FFFD.
fn lossy_ends_in_fffd(bytes: &[u8]) -> bool {
    match bytes.utf8_chunks().last() {
        Some(chunk) if chunk.invalid().is_empty() => {
            chunk.valid().ends_with(char::REPLACEMENT_CHARACTER)
        }
        Some(_) => true,
        None => false,
    }
}

/// A piece table this process built ([`of`], for a tokenizer the build did not bake), owning its
/// bytes.
pub struct PieceBuf {
    blob: Box<[u8]>,
    join: Option<Join>,
    /// Where the text starts: past the header and the id entries.
    body: usize,
}

impl PieceBuf {
    /// The table `blob` holds, checked as [`Pieces::parse`] checks it.
    pub fn new(blob: Vec<u8>) -> Result<Self, String> {
        let pieces = Pieces::parse(&blob)?;
        let (join, body) = (pieces.join, 4 * HEADER + pieces.ends.len());
        Ok(Self {
            blob: blob.into_boxed_slice(),
            join,
            body,
        })
    }

    /// The table, read in place.
    pub fn pieces(&self) -> Pieces<'_> {
        let (ends, text) = self.blob[4 * HEADER..].split_at(self.body - 4 * HEADER);
        Pieces {
            join: self.join,
            ends,
            text,
        }
    }
}

/// `bytes` as `String::from_utf8_lossy` reads them, pushed onto `out`.
fn lossy_into(bytes: &[u8], out: &mut String) {
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push(char::REPLACEMENT_CHARACTER);
        }
    }
}

/// A byte run as `ByteFallback` emits it: its text when it is valid UTF-8, else one U+FFFD per
/// byte.
fn flush(run: &mut Vec<u8>, out: &mut String) {
    match std::str::from_utf8(run) {
        Ok(s) => out.push_str(s),
        Err(_) => out.extend(std::iter::repeat_n(char::REPLACEMENT_CHARACTER, run.len())),
    }
    run.clear();
}

/// The byte a `<0xNN>` token stands for, by `ByteFallback`'s own test.
fn fallback_byte(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(token.get(3..5)?, 16).ok()
    } else {
        None
    }
}

/// GPT-2's byte-to-character map, inverted: the byte each character of a byte-level token stands
/// for. `tokenizers`' own (`pre_tokenizers::byte_level::bytes_char`) is private to it; this is its
/// body.
fn byte_level_bytes() -> HashMap<char, u8> {
    let mut bytes: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut chars: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0;
    for b in 0..=u8::MAX {
        if !bytes.contains(&b) {
            bytes.push(b);
            chars.push(256 + n);
            n += 1;
        }
    }
    (bytes.into_iter().zip(chars))
        .filter_map(|(b, c)| Some((char::from_u32(c)?, b)))
        .collect()
}
