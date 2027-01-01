// SPDX-License-Identifier: Apache-2.0
//! How tokens become text again: a `tokenizer.json`'s `decoder`.
//!
//! Whatever a decoder does to one token on its own (a `Replace`, the byte-level alphabet) the
//! macro has already done: a token's piece is the bytes it decodes to. What is left for the
//! program is how pieces join, which is the one thing these differ in. Both write straight into
//! the text they are given: decoding allocates nothing but that text.

use crate::pre;

/// A decoder: the text of a run of pieces. `raw` marks a piece that is one byte of a character
/// (a `<0xNN>` token), as opposed to text.
pub trait Decode {
    type Alphabet;
    fn decode<I: Iterator<Item = (&'static [u8], bool)>>(&self, pieces: I, text: &mut String);

    /// [`Self::decode`] pieces given as where they are in `pool`: `(start, end, raw)`, each
    /// within the pool.
    fn decode_spans<I: Iterator<Item = (usize, usize, bool)>>(
        &self,
        pool: &'static [u8],
        spans: I,
        text: &mut String,
    ) {
        self.decode(
            spans.map(|(start, end, raw)| (&pool[start..end], raw)),
            text,
        );
    }
}

/// Bytes that arrive a piece at a time, written out as the text they are.
///
/// A piece may end in the middle of a character, so its last bytes are held until the next
/// piece completes them: at most three, which is why this holds them itself and allocates
/// nothing. Bytes that are no text become U+FFFD exactly as [`String::from_utf8_lossy`] of all
/// the pieces end to end would have them.
#[derive(Default, Clone)]
pub struct Stream {
    held: [u8; 4],
    len: usize,
    /// Some byte so far was no text. A replacement character in what is written does not say
    /// so: bytes may spell one.
    broken: bool,
}

impl Stream {
    /// Add one piece, and append to `text` all that is now known to be text.
    pub fn push(&mut self, mut piece: &[u8], text: &mut String) {
        // Finish the character that was held, a byte at a time.
        while self.len > 0 && !piece.is_empty() {
            self.held[self.len] = piece[0];
            self.len += 1;
            piece = &piece[1..];
            self.settle(text);
        }
        while !piece.is_empty() {
            match std::str::from_utf8(piece) {
                Ok(characters) => {
                    text.push_str(characters);
                    return;
                }
                Err(error) => {
                    let (valid, rest) = piece.split_at(error.valid_up_to());
                    text.push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match error.error_len() {
                        Some(bad) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            self.broken = true;
                            piece = &rest[bad..];
                        }
                        // The start of a character: at most three bytes, held for the rest.
                        None => {
                            self.held[..rest.len()].copy_from_slice(rest);
                            self.len = rest.len();
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Write out what the held bytes are known to be, and keep the start of a character.
    fn settle(&mut self, text: &mut String) {
        while self.len > 0 {
            let done = match std::str::from_utf8(&self.held[..self.len]) {
                Ok(characters) => {
                    text.push_str(characters);
                    self.len
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    text.push_str(std::str::from_utf8(&self.held[..valid]).unwrap_or_default());
                    match error.error_len() {
                        // Bytes no later byte can make a character of.
                        Some(bad) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            self.broken = true;
                            valid + bad
                        }
                        None if valid == 0 => return,
                        None => valid,
                    }
                }
            };
            self.held.copy_within(done..self.len, 0);
            self.len -= done;
        }
    }

    /// The end of the pieces: what is still held is a character that never completed.
    pub fn finish(&mut self, text: &mut String) {
        if self.len > 0 {
            text.push(char::REPLACEMENT_CHARACTER);
            self.broken = true;
            self.len = 0;
        }
    }
}

/// `{"type": "ByteLevel"}`: the pieces are bytes, and the text is those bytes, read leniently.
pub struct ByteLevel;

impl Decode for ByteLevel {
    type Alphabet = pre::Bytes;
    fn decode<I: Iterator<Item = (&'static [u8], bool)>>(&self, pieces: I, text: &mut String) {
        // The pieces are gathered and read as text many at a time: reading is quick by the
        // kilobyte, and slow by the piece.
        let mut stream = Stream::default();
        let mut gathered = [0u8; 1024];
        let mut len = 0;
        for (piece, _) in pieces {
            if piece.len() > gathered.len() - len {
                stream.push(&gathered[..len], text);
                len = 0;
                if piece.len() > gathered.len() {
                    stream.push(piece, text);
                    continue;
                }
            }
            gathered[len..len + piece.len()].copy_from_slice(piece);
            len += piece.len();
        }
        stream.push(&gathered[..len], text);
        stream.finish(text);
    }

    fn decode_spans<I: Iterator<Item = (usize, usize, bool)>>(
        &self,
        pool: &'static [u8],
        spans: I,
        text: &mut String,
    ) {
        // As `decode`, and a short piece is copied as sixteen bytes whatever its length, of
        // which only its own are kept: how long a piece is is as hard to predict as the text.
        const WIDE: usize = 16;
        let mut stream = Stream::default();
        let mut gathered = [0u8; 1024];
        let mut len = 0;
        for (start, end, _) in spans {
            let piece = end - start;
            if let (Some(wide), Some(to), true) = (
                pool.get(start..start + WIDE),
                gathered.get_mut(len..len + WIDE),
                piece <= WIDE,
            ) {
                to.copy_from_slice(wide);
                len += piece;
                continue;
            }
            let piece = &pool[start..end];
            if piece.len() > gathered.len() - len {
                stream.push(&gathered[..len], text);
                len = 0;
                if piece.len() > gathered.len() {
                    stream.push(piece, text);
                    continue;
                }
            }
            gathered[len..len + piece.len()].copy_from_slice(piece);
            len += piece.len();
        }
        stream.push(&gathered[..len], text);
        stream.finish(text);
    }
}

/// `[…, {"type": "ByteFallback"}, {"type": "Fuse"}]`: the pieces are text, but for runs of
/// `<0xNN>` tokens, each run the bytes of some characters. A run that is not text is one
/// replacement character per token.
pub struct ByteFallback;

/// `[…, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]`: the text `D`
/// decodes to, without the space it starts with, if it does.
pub struct SpaceStripped<D>(D);

impl<D> SpaceStripped<D> {
    pub const fn of(decoder: D) -> Self {
        Self(decoder)
    }
}

impl<D: Decode> Decode for SpaceStripped<D> {
    type Alphabet = D::Alphabet;
    fn decode<I: Iterator<Item = (&'static [u8], bool)>>(&self, mut pieces: I, text: &mut String) {
        let first = pieces.next();
        if let Some((piece @ [_, ..], false)) = first {
            // The text starts with this piece, which is text of its own whatever is after it.
            let piece = piece.strip_prefix(b" ").unwrap_or(piece);
            text.push_str(std::str::from_utf8(piece).unwrap_or_default());
            return self.0.decode(pieces, text);
        }
        let start = text.len();
        self.0.decode(first.into_iter().chain(pieces), text);
        if text[start..].starts_with(' ') {
            text.remove(start);
        }
    }
}

/// A run of `<0xNN>` tokens being decoded: where its text starts, and how many tokens it is.
struct Run {
    start: usize,
    tokens: usize,
    bytes: Stream,
}

impl Run {
    /// The run is over: if it was not text, it is unwritten and written again as one
    /// replacement character per token.
    fn close(self, text: &mut String) {
        if self.bytes.broken || self.bytes.len > 0 {
            text.truncate(self.start);
            text.extend(std::iter::repeat_n(
                char::REPLACEMENT_CHARACTER,
                self.tokens,
            ));
        }
    }
}

impl Decode for ByteFallback {
    type Alphabet = pre::Text;
    fn decode<I: Iterator<Item = (&'static [u8], bool)>>(&self, pieces: I, text: &mut String) {
        let mut run: Option<Run> = None;
        for (piece, raw) in pieces {
            if !raw {
                if let Some(run) = run.take() {
                    run.close(text);
                }
                // A piece that is not a byte is a token's text, and a token's text is text.
                text.push_str(std::str::from_utf8(piece).unwrap_or_default());
                continue;
            }
            let run = run.get_or_insert_with(|| Run {
                start: text.len(),
                tokens: 0,
                bytes: Stream::default(),
            });
            run.tokens += 1;
            run.bytes.push(piece, text);
        }
        if let Some(run) = run {
            run.close(text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However bytes are cut into pieces, the stream writes what `from_utf8_lossy` makes of
    /// them whole.
    #[test]
    fn a_stream_is_lossy_decoding_however_it_is_cut() {
        let texts: [&[u8]; 8] = [
            "plain".as_bytes(),
            "caf\u{e9} \u{4f60}\u{597d} \u{1f600}!".as_bytes(),
            b"\xE2a",
            b"\xF0\x9Fa\xF0\x9F\x98",
            b"\xFF\xFE\x80ok\xC3",
            b"\xE2\x96",
            b"a\xF0\x9F\x98\x80\xF0\x9F\x98\x80\x80z",
            b"\xED\xA0\x80\xC0\xAF",
        ];
        for bytes in texts {
            let whole = String::from_utf8_lossy(bytes);
            // Every way of cutting the bytes in up to three places.
            for a in 0..=bytes.len() {
                for b in a..=bytes.len() {
                    for c in b..=bytes.len() {
                        let mut stream = Stream::default();
                        let mut text = String::new();
                        for piece in [&bytes[..a], &bytes[a..b], &bytes[b..c], &bytes[c..]] {
                            stream.push(piece, &mut text);
                        }
                        stream.finish(&mut text);
                        assert_eq!(text, whole, "{bytes:?} cut at {a}, {b}, {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_run_of_bytes_that_is_not_text_is_a_replacement_per_token() {
        let decode = |pieces: &[(&'static [u8], bool)]| {
            let mut text = String::new();
            ByteFallback.decode(pieces.iter().copied(), &mut text);
            text
        };
        let raw = |byte: &'static [u8]| (byte, true);
        assert_eq!(
            decode(&[(b"a", false), raw(b"\xC3"), raw(b"\xA9"), (b"b", false)]),
            "a\u{e9}b"
        );
        // `é` then half of one: the whole run of three tokens is replaced, its good start too.
        assert_eq!(
            decode(&[
                (b"a", false),
                raw(b"\xC3"),
                raw(b"\xA9"),
                raw(b"\xC3"),
                (b"b", false)
            ]),
            "a\u{fffd}\u{fffd}\u{fffd}b"
        );
        assert_eq!(decode(&[raw(b"\xFF"), raw(b"a")]), "\u{fffd}\u{fffd}");
        assert_eq!(decode(&[raw(b"\xE2"), raw(b"\x96")]), "\u{fffd}\u{fffd}");
        // Bytes that spell a replacement character are text.
        assert_eq!(
            decode(&[raw(b"\xEF"), raw(b"\xBF"), raw(b"\xBD")]),
            "\u{fffd}"
        );
    }
}
