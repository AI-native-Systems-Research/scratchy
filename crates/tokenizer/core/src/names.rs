// SPDX-License-Identifier: Apache-2.0
//! How a `tokenizer.json` writes a token, which is seldom as the token's own bytes: ` the` is
//! `Ġthe` in one file and `▁the` in another.

use std::borrow::Cow;

use crate::units::TokenId;

/// The character the byte-level alphabet writes each byte as: itself where that is a printable
/// character, and the characters from U+0100 on, in order, where it is not.
pub const ALPHABET: [char; 256] = {
    let mut alphabet = ['\0'; 256];
    let (mut byte, mut next) = (0, 256u32);
    while byte < 256 {
        let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if printable { byte as u32 } else { next };
        next += !printable as u32;
        alphabet[byte] = match char::from_u32(code) {
            Some(character) => character,
            None => panic!("below U+0200"),
        };
        byte += 1;
    }
    alphabet
};

/// The bytes a token written `name` in the byte-level alphabet is, if it is written in it.
pub fn bytes_of(name: &str) -> Option<Vec<u8>> {
    let byte_of = |c: char| ALPHABET.iter().position(|other| *other == c);
    name.chars().map(|c| Some(byte_of(c)? as u8)).collect()
}

/// What a token decodes to.
pub enum Piece<'p> {
    /// Text of its own, or, of a byte-level model, any bytes.
    Whole(&'p [u8]),
    /// A byte of a character, which a model of characters falls back to.
    Byte(&'p [u8]),
}

/// A token a file does not write as [`Names`] says it writes its tokens.
pub struct Named {
    pub id: TokenId,
    pub name: &'static str,
}

/// How a file writes its tokens.
pub enum Names {
    /// Each byte as a character of [`ALPHABET`].
    Bytes,
    /// As text, with the second of these characters for the first, and a token that is a byte of a
    /// character as `<0xNN>`.
    Text(Option<(char, char)>),
}

impl Names {
    /// A text the model reads as the tokens it is made of are decoded: `▁the` as ` the`, where
    /// nothing that reads the text before the model has done so.
    pub fn decoded<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self {
            Names::Text(Some((from, to))) if text.contains(*to) => {
                text.replace(*to, from.encode_utf8(&mut [0; 4])).into()
            }
            _ => text.into(),
        }
    }

    /// The name of the token that decodes to `piece`. Most tokens are so named, and the macro lists
    /// those that are not.
    pub fn name(&self, piece: Piece<'_>) -> Option<String> {
        match (self, piece) {
            (Names::Bytes, Piece::Whole(piece) | Piece::Byte(piece)) => {
                Some(piece.iter().map(|byte| ALPHABET[*byte as usize]).collect())
            }
            (Names::Text(_), Piece::Byte([byte])) => Some(format!("<0x{byte:02X}>")),
            (Names::Text(written), Piece::Whole(piece) | Piece::Byte(piece)) => {
                let text = std::str::from_utf8(piece).ok()?;
                Some(match written {
                    Some((from, to)) => text.replace(*from, to.encode_utf8(&mut [0; 4])),
                    None => text.to_string(),
                })
            }
        }
    }

    /// The piece [`Self::name`] names `name`, if it names any so.
    pub fn piece(&self, name: &str) -> Option<Vec<u8>> {
        match self {
            Names::Bytes => bytes_of(name),
            Names::Text(_) => {
                let byte = name
                    .strip_prefix("<0x")
                    .and_then(|rest| rest.strip_suffix('>'));
                let byte = byte.filter(|digits| digits.len() == 2);
                if let Some(byte) = byte.and_then(|digits| u8::from_str_radix(digits, 16).ok()) {
                    return Some(vec![byte]);
                }
                Some(self.decoded(name).into_owned().into_bytes())
            }
        }
    }
}
