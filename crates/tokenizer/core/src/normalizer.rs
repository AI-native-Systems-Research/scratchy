// SPDX-License-Identifier: Apache-2.0
//! What is done to text before it is split: a `tokenizer.json`'s `normalizer`.

use std::marker::PhantomData;

/// Where in the text being encoded a stretch of it is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// At its start.
    Start,
    /// After an added token.
    After,
    /// Anywhere, of a text that goes on from another.
    On,
}

impl Place {
    /// The place of a stretch that starts at `start` of a text that is all there is.
    #[inline(always)]
    pub(crate) fn of(start: usize) -> Self {
        match start {
            0 => Place::Start,
            _ => Place::After,
        }
    }
}

/// A normalizer. `text` is a stretch of the text being encoded, which is at `place` in it.
/// `scratch` is where a changed text is written; text that needs no change is returned as it
/// came.
pub trait Normalize {
    fn normalize<'a>(&self, text: &'a str, place: Place, scratch: &'a mut String) -> &'a str;
}

/// No normalizer: `"normalizer": null`.
pub struct Identity;

impl Normalize for Identity {
    #[inline(always)]
    fn normalize<'a>(&self, text: &'a str, _: Place, _: &'a mut String) -> &'a str {
        text
    }
}

/// `{"type": "Replace", "pattern": {"String": from}, "content": to}`, and with it what a `Prepend`
/// or a `Metaspace` beside it writes before a text.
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
    /// What is written before a stretch of text that has any text in it, if anything is.
    const BEFORE: Option<(&'static str, Before)>;
}

/// Which stretches of text something is written before.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Before {
    /// Every one: `Prepend`.
    Every,
    /// Those that do not start with it: `Metaspace`, its `prepend_scheme` being `always`.
    Without,
    /// The one the whole text starts with, if it does not start with it: `first`.
    FirstWithout,
}

impl<R: Replacement> Normalize for Replace<R> {
    fn normalize<'a>(&self, text: &'a str, place: Place, scratch: &'a mut String) -> &'a str {
        // What is written before a text only where it is not there already is what the text is
        // read as having where it has `FROM`.
        let there = || text.starts_with(R::FROM) || text.starts_with(R::TO);
        let before = match R::BEFORE {
            _ if text.is_empty() || place == Place::On => "",
            Some((before, Before::Every)) => before,
            Some((before, Before::Without)) if !there() => before,
            Some((before, Before::FirstWithout)) if place == Place::Start && !there() => before,
            _ => "",
        };
        let first = match find(text, R::FROM) {
            Some(first) => first,
            None if before.is_empty() => return text,
            None => text.len(),
        };
        scratch.clear();
        scratch.push_str(before);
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

/// By a character's first byte and the low bits of its second: every character that starts so
/// is composed whatever is beside it. A character of two bytes is those two bytes.
#[cfg(feature = "nfc")]
static ALL_ALONE: [u64; 64] = {
    let mut all = [0u64; 64];
    let mut lead = 0xC2;
    while lead <= 0xF4 {
        let mut second = 0;
        while second < 64 {
            let (from, count) = match lead {
                0xF0.. => ((lead & 0x07) << 18 | second << 12, 4096),
                0xE0.. => ((lead & 0x0F) << 12 | second << 6, 64),
                _ => ((lead & 0x1F) << 6 | second, 1),
            };
            let (mut alone, mut at) = (from < 0x11_0000, from);
            while alone && at < from + count {
                // Eight characters to a byte of the table, where the count is that or more.
                let block = COMPOSED_ALONE[(at >> 8) * 2] as usize
                    | (COMPOSED_ALONE[(at >> 8) * 2 + 1] as usize) << 8;
                let bits = COMPOSED_ALONE[BLOCKS * 2 + block * 32 + ((at & 0xFF) >> 3)];
                (alone, at) = match count {
                    1 => (bits >> (at & 7) & 1 == 1, at + 1),
                    _ => (bits == 0xFF, at + 8),
                };
            }
            all[lead - 0xC0] |= (alone as u64) << second;
            second += 1;
        }
        lead += 1;
    }
    all
};

/// Where the first character of `bytes` at or after `from` is that [`ALL_ALONE`] does not say
/// is composed whatever is beside it. Text nearly never has one: the bytes that start a
/// character of several are found sixty-four at a time, and only those are asked about.
#[cfg(feature = "nfc")]
fn doubt(bytes: &[u8], from: usize) -> Option<usize> {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let mut at = from;
    while at < bytes.len() {
        let mut padded = [0u8; 64];
        let block = bytes[at..].first_chunk::<64>().unwrap_or_else(|| {
            padded[..bytes.len() - at].copy_from_slice(&bytes[at..]);
            &padded
        });
        let (eights, _) = block.as_chunks::<8>();
        let eights: [u64; 8] = std::array::from_fn(|eight| u64::from_le_bytes(eights[eight]));
        if eights.iter().fold(0, |any, eight| any | eight) & HIGH == 0 {
            at += 64;
            continue;
        }
        // A bit for each byte whose two high bits are set.
        let mut leads = eights.iter().rev().fold(0u64, |leads, eight| {
            let both = eight & eight << 1 & HIGH;
            leads << 8 | (both >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
        });
        while leads != 0 {
            let lead = at + leads.trailing_zeros() as usize;
            let second = *bytes.get(lead + 1)?;
            if ALL_ALONE[(bytes[lead] & 0x3F) as usize] >> (second & 0x3F) & 1 == 0 {
                return Some(lead);
            }
            leads &= leads - 1;
        }
        at += 64;
    }
    None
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
    fn normalize<'a>(&self, text: &'a str, _: Place, scratch: &'a mut String) -> &'a str {
        use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};
        // Nothing composes with what is before an ASCII character, and nothing in ASCII needs
        // composing. So the text is composed a stretch at a time, a stretch being a run of other
        // characters and the ASCII character before it, which a mark may compose with; and
        // only a stretch with a character in doubt is looked at.
        let bytes = text.as_bytes();
        let (mut composed, mut at) = (None, 0);
        while let Some(doubt) = doubt(bytes, at) {
            let start = bytes[..doubt]
                .iter()
                .rposition(|byte| *byte < 0x80)
                .unwrap_or(0);
            let end = bytes[doubt..]
                .iter()
                .position(|byte| *byte < 0x80)
                .map_or(bytes.len(), |ascii| doubt + ascii);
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
