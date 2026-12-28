// SPDX-License-Identifier: Apache-2.0
//! What the code `tokenizer!` writes for a model is written in terms of: how the bytes of a
//! word are read, what a model keeps, and where ids are written.
//!
//! Nothing here is a model. The compiler writes one for each grammar, as the code that is
//! its tokenizer.

/// The text from where a word starts on. A word is that and how long it is, so where it is
/// in the text is asked of once, and not by each read of it.
#[inline(always)]
pub fn from(text: &[u8], at: usize) -> &[u8] {
    text.get(at..).unwrap_or(&[])
}

/// Byte `index` of the word that is the first `len` bytes of `on`: zero past its end.
#[inline(always)]
pub fn byte(on: &[u8], len: u64, index: u64) -> u64 {
    match on.get(index as usize) {
        Some(byte) if index < len => *byte as u64,
        _ => 0,
    }
}

/// The eight bytes from `index` of the word that is the first `len` bytes of `on`, as a
/// register, the first the lowest: zeros for those past its end. They are read from the text,
/// which mostly goes on past the word, and those that are not the word's are cut off: so
/// eight bytes are read whether the word has them or not, and nothing is asked of how long it
/// is that a text could not foretell.
#[inline(always)]
pub fn eight(on: &[u8], len: u64, index: u64) -> u64 {
    let at = index as usize;
    let read = match on.get(at..).and_then(|rest| rest.first_chunk::<8>()) {
        Some(eight) => u64::from_le_bytes(*eight),
        None => last(on, at),
    };
    match len.saturating_sub(index) {
        8.. => read,
        bytes => read & ((1u64 << (8 * bytes)) - 1),
    }
}

/// [`eight`] at `index` and at eight more, read at once and cut by the one shift: how many
/// bits of an eight are the word's is the same number for both, less a whole eight.
#[inline(always)]
pub fn sixteen(on: &[u8], len: u64, index: u64) -> (u64, u64) {
    let at = index as usize;
    let read = match on.get(at..).and_then(|rest| rest.first_chunk::<16>()) {
        Some(sixteen) => u128::from_le_bytes(*sixteen),
        None => last(on, at) as u128 | (last(on, at.saturating_add(8)) as u128) << 64,
    };
    let bytes = len.saturating_sub(index);
    let cut = !u64::MAX.wrapping_shl(8 * bytes as u32);
    let first = if bytes < 8 { cut } else { u64::MAX };
    let second = if bytes < 16 { cut } else { u64::MAX };
    let second = if bytes < 8 { 0 } else { second };
    (read as u64 & first, (read >> 64) as u64 & second)
}

/// The bytes of `text` from `place`, as many as eight: zeros for those it does not have.
#[cold]
#[inline(never)]
fn last(text: &[u8], place: usize) -> u64 {
    let mut eight = [0u8; 8];
    for (to, byte) in eight.iter_mut().zip(text.get(place..).unwrap_or(&[])) {
        *to = *byte;
    }
    u64::from_le_bytes(eight)
}

/// The least of `lanes`.
#[inline(always)]
pub fn least<const N: usize>(lanes: &[u32; N]) -> u64 {
    lanes.iter().fold(u32::MAX, |least, lane| least.min(*lane)) as u64
}

/// As many zeros as a memory is: asked of the system as zeros, which hands such memory out a
/// page at a time as each page is first written, so a text of ten words pays for ten places.
pub fn zeroed<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    match vec![T::default(); N].into_boxed_slice().try_into() {
        Ok(zeros) => zeros,
        Err(_) => unreachable!("a vector of N is N long"),
    }
}

/// Where ids are written: a `Vec` whose length is kept ahead of what has been written to it.
/// [`Self::finish`] cuts it to what was written.
///
/// A model is given [`Self::room`] for all the words of a stretch of text at once, and writes
/// their ids there with [`push`] and [`give`]: with nothing asked of the `Vec`, and how far it
/// is written a number that goes from word to word in a register.
pub struct Out<'v> {
    ids: &'v mut Vec<u32>,
    at: usize,
}

/// How many ids more than a stretch of text has bytes there is room for: [`give`] writes
/// that many more than it gives, at most.
const SPARE: usize = 64;

impl<'v> Out<'v> {
    pub fn new(ids: &'v mut Vec<u32>) -> Self {
        let at = ids.len();
        Out { ids, at }
    }

    /// Room for the ids of `bytes` bytes of text, and how far it is written already: what is
    /// written after is told by [`Self::written`].
    #[inline(always)]
    pub fn room(&mut self, bytes: usize) -> (&mut [u32], usize) {
        let to = self.at + bytes + SPARE;
        if self.ids.len() < to {
            self.grow(to);
        }
        (self.ids, self.at)
    }

    #[inline(always)]
    pub fn written(&mut self, to: usize) {
        self.at = to;
    }

    /// Makes the `Vec` at least `to` long, and as much longer as it has been written to: it
    /// is seldom asked. A `Vec` that has the room already is not made to find more.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, to: usize) {
        let more = to + to.max(1024);
        let room = self.ids.capacity();
        self.ids
            .resize(if room >= to { more.min(room) } else { more }, 0);
    }

    #[inline(always)]
    pub fn push(&mut self, id: u32) {
        let (ids, at) = self.room(1);
        self.at = push(ids, at, id);
    }

    /// Cuts the `Vec` to the ids that were written.
    pub fn finish(self) {
        self.ids.truncate(self.at);
    }
}

/// Writes `id` at `at` of `ids`: how far they are then written.
#[inline(always)]
pub fn push(ids: &mut [u32], at: usize, id: u32) -> usize {
    match ids.get_mut(at) {
        Some(to) => {
            *to = id;
            at + 1
        }
        None => at,
    }
}

/// Writes the first `count` of `all` at `at` of `ids`: how far they are then written. All are
/// written, whatever `count` is, and those past it are written over by what comes next.
#[inline(always)]
pub fn give<const N: usize>(ids: &mut [u32], at: usize, all: [u32; N], count: usize) -> usize {
    const { assert!(N <= SPARE) };
    match ids.get_mut(at..).and_then(|ids| ids.first_chunk_mut::<N>()) {
        Some(to) => {
            *to = all;
            at + count
        }
        None => at,
    }
}
