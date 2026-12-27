// SPDX-License-Identifier: Apache-2.0
//! What is done to text before it is split: a `tokenizer.json`'s `normalizer`.

use std::marker::PhantomData;

/// A normalizer. `scratch` is where a changed text is written; text that needs no change is
/// returned as it came.
pub trait Normalize {
    fn normalize<'a>(&self, text: &'a str, scratch: &'a mut String) -> &'a str;
}

/// No normalizer: `"normalizer": null`.
pub struct Identity;

impl Normalize for Identity {
    #[inline(always)]
    fn normalize<'a>(&self, text: &'a str, _: &'a mut String) -> &'a str {
        text
    }
}

/// `{"type": "Replace", "pattern": {"String": from}, "content": to}`.
pub struct Replace<R>(PhantomData<fn() -> R>);

impl<R> Replace<R> {
    pub const NEW: Self = Self(PhantomData);
}

/// Where `what` first is in `text`. Where it does not start with an ASCII byte it is looked
/// for by its second byte, which fewer characters share than share its first, thirty-two
/// bytes at a time: it is seldom there.
#[inline]
fn find(text: &str, what: &str) -> Option<usize> {
    let (bytes, what) = (text.as_bytes(), what.as_bytes());
    let [0x80..=0xFF, second, ..] = *what else {
        return text.find(std::str::from_utf8(what).ok()?);
    };
    let is_at = |at: &usize| bytes[*at..].starts_with(what);
    let (ahead, _) = bytes.as_chunks::<32>();
    let other = ahead
        .iter()
        .enumerate()
        .filter(|(_, ahead)| {
            ahead
                .iter()
                .fold(false, |any, byte| any | (*byte == second))
        })
        .find_map(|(chunk, _)| ((chunk * 32).saturating_sub(1)..chunk * 32 + 31).find(is_at));
    other.or_else(|| ((ahead.len() * 32).saturating_sub(1)..bytes.len()).find(is_at))
}

/// What one [`Replace`] replaces and with what, as the macro writes it out.
pub trait Replacement {
    const FROM: &'static str;
    const TO: &'static str;
}

impl<R: Replacement> Normalize for Replace<R> {
    fn normalize<'a>(&self, text: &'a str, scratch: &'a mut String) -> &'a str {
        let Some(first) = find(text, R::FROM) else {
            return text;
        };
        scratch.clear();
        if let [from @ ..0x80] = R::FROM.as_bytes() {
            // One byte to look for, which is every pattern in use: no search to set up at
            // each one found.
            // The byte is ASCII, so what lies between two of them is text. They are near each
            // other (the pattern in use is a space), so each is looked for a byte at a time.
            let mut rest = text;
            while let Some(at) = rest.as_bytes().iter().position(|byte| byte == from) {
                scratch.push_str(&rest[..at]);
                scratch.push_str(R::TO);
                rest = &rest[at + 1..];
            }
            scratch.push_str(rest);
            return scratch;
        }
        scratch.push_str(&text[..first]);
        let mut rest = &text[first..];
        while let Some(at) = find(rest, R::FROM) {
            scratch.push_str(&rest[..at]);
            scratch.push_str(R::TO);
            rest = &rest[at + R::FROM.len()..];
        }
        scratch.push_str(rest);
        scratch
    }
}

/// Where the first byte of `bytes` that is not ASCII is. Most text is ASCII, which is passed
/// thirty-two bytes at a time.
#[cfg(feature = "nfc")]
fn other(bytes: &[u8]) -> Option<usize> {
    let (ahead, rest) = bytes.as_chunks::<32>();
    let plain = ahead
        .iter()
        .take_while(|ahead| ahead.iter().fold(0, |any, byte| any | byte) < 0x80)
        .count();
    let from = plain * 32;
    let within = if plain < ahead.len() {
        &bytes[from..from + 32]
    } else {
        rest
    };
    Some(from + within.iter().position(|byte| *byte >= 0x80)?)
}

/// Which characters are composed whatever is beside them: a bit for each, the characters two
/// hundred and fifty-six to a block, the blocks that are alike kept once. First each block's
/// place among the blocks kept, two bytes each, and then those blocks. What the test
/// `the_composed_alone_are_the_crates` makes of `unicode-normalization-alignments`'s own tables, and
/// holds to them.
#[cfg(feature = "nfc")]
static COMPOSED_ALONE: &[u8] = include_bytes!("composed_alone.bin");
#[cfg(feature = "nfc")]
const BLOCKS: usize = 0x11_0000 >> 8;

/// `character` is composed, and stays so beside any other: the quick check says yes of it, and
/// it is no mark that is put in order with the marks beside it.
#[cfg(feature = "nfc")]
#[inline(always)]
fn composed_alone(character: char) -> bool {
    let character = character as usize;
    let block = COMPOSED_ALONE[(character >> 8) * 2] as usize
        | (COMPOSED_ALONE[(character >> 8) * 2 + 1] as usize) << 8;
    COMPOSED_ALONE[BLOCKS * 2 + block * 32 + ((character & 0xFF) >> 3)] >> (character & 7) & 1 == 1
}

#[cfg(all(test, feature = "nfc"))]
mod tests {
    use super::*;
    use unicode_normalization_alignments::char::canonical_combining_class;
    use unicode_normalization_alignments::{IsNormalized, is_nfc_quick};

    /// The table as `unicode-normalization-alignments` has it. Where the kept one differs, the new one
    /// is written beside it, to be moved over it.
    #[test]
    fn the_composed_alone_are_the_crates() {
        let alone = |character: char| {
            is_nfc_quick(std::iter::once(character)) == IsNormalized::Yes
                && canonical_combining_class(character) == 0
        };
        let (mut places, mut blocks): (Vec<u8>, Vec<[u8; 32]>) = (Vec::new(), Vec::new());
        for block in 0..BLOCKS {
            let mut bits = [0u8; 32];
            for low in 0..256 {
                let character = char::from_u32((block << 8 | low) as u32);
                bits[low >> 3] |= (character.is_some_and(alone) as u8) << (low & 7);
            }
            let place = blocks
                .iter()
                .position(|kept| *kept == bits)
                .unwrap_or_else(|| {
                    blocks.push(bits);
                    blocks.len() - 1
                });
            places.extend_from_slice(&(place as u16).to_le_bytes());
        }
        places.extend(blocks.iter().flatten());
        if places != COMPOSED_ALONE {
            let new = concat!(env!("CARGO_MANIFEST_DIR"), "/src/composed_alone.bin.new");
            std::fs::write(new, &places).expect("the new table is written");
            panic!("the table differs from unicode-normalization-alignments's: see {new}");
        }
    }
}

/// `{"type": "NFC"}`.
#[cfg(feature = "nfc")]
pub struct NFC;

#[cfg(feature = "nfc")]
impl Normalize for NFC {
    fn normalize<'a>(&self, text: &'a str, scratch: &'a mut String) -> &'a str {
        use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};
        // Nothing composes with what is before an ASCII character, and nothing in ASCII needs
        // composing. So the text is composed a stretch at a time, a stretch being a run of other
        // characters and the ASCII character before it, which a mark may compose with; and
        // nearly every stretch is composed already, which the quick check sees without
        // building anything.
        let bytes = text.as_bytes();
        let (mut composed, mut at) = (None, 0);
        while let Some(run) = other(&bytes[at..]) {
            let start = (at + run).saturating_sub(1);
            let end = bytes[at + run..]
                .iter()
                .position(|byte| *byte < 0x80)
                .map_or(bytes.len(), |ascii| at + run + ascii);
            let stretch = &text[start..end];
            // Most stretches are of characters that are composed whatever is beside them, which
            // one table says of each.
            if !stretch.chars().all(composed_alone)
                && is_nfc_quick(stretch.chars()) != IsNormalized::Yes
            {
                let kept = composed.unwrap_or_else(|| {
                    scratch.clear();
                    0
                });
                scratch.push_str(&text[kept..start]);
                scratch.extend(stretch.nfc().map(|(character, _)| character));
                composed = Some(end);
            }
            at = end;
        }
        let Some(kept) = composed else {
            return text;
        };
        scratch.push_str(&text[kept..]);
        scratch
    }
}
