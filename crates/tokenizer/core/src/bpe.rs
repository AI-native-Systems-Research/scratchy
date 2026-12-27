// SPDX-License-Identifier: Apache-2.0
//! What the code `tokenizer!` writes for a model is written in terms of: how the bytes of a
//! word are read, what a model keeps, and where ids are written.
//!
//! Nothing here is a model. The compiler writes one for each grammar, as the code that is
//! its tokenizer.

/// The eight bytes of `bytes` from `at`, as a register: zeros for those past its end.
#[inline(always)]
pub fn ahead(bytes: &[u8], at: usize) -> u64 {
    let rest = bytes.get(at..).unwrap_or(&[]);
    match rest.first_chunk::<8>() {
        Some(eight) => u64::from_le_bytes(*eight),
        None => {
            let mut eight = [0u8; 8];
            for (to, byte) in eight.iter_mut().zip(rest) {
                *to = *byte;
            }
            u64::from_le_bytes(eight)
        }
    }
}

/// As many zeros as a memory is: asked of the system as zeros, which hands such memory out a
/// page at a time as each page is first written, so a text of ten words pays for ten places.
pub fn zeroed<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    match vec![T::default(); N].into_boxed_slice().try_into() {
        Ok(zeros) => zeros,
        Err(_) => unreachable!("a vector of N is N long"),
    }
}

/// Where ids are written: a `Vec` whose length is kept ahead of what has been written to it,
/// so that the ids of a word are stored where they belong with nothing asked of the `Vec`, and
/// how many there are is counted in a register. [`Self::finish`] cuts it to what was written.
pub struct Out<'v> {
    ids: &'v mut Vec<u32>,
    at: usize,
}

impl<'v> Out<'v> {
    pub fn new(ids: &'v mut Vec<u32>) -> Self {
        let at = ids.len();
        Out { ids, at }
    }

    /// Room for `N` ids after the first `at`: more than the ids of one word may be written
    /// there, and those past its last are written over by the next.
    #[inline(always)]
    pub fn room<const N: usize>(&mut self, at: usize) -> Option<&mut [u32; N]> {
        if self.ids.len() < at + N {
            self.grow(at + N);
        }
        self.ids.get_mut(at..)?.first_chunk_mut::<N>()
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
        if let Some([to]) = self.room::<1>(self.at) {
            *to = id;
            self.at += 1;
        }
    }

    /// Cuts the `Vec` to the ids that were written.
    pub fn finish(self) {
        self.ids.truncate(self.at);
    }
}
