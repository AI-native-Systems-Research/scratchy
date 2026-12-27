// SPDX-License-Identifier: Apache-2.0
//! The tables a tokenizer reads, as the bytes they are in the binary.
//!
//! A table is a byte string the macro wrote, read in place: nothing is copied or built when a
//! program starts. Integers are little-endian and read a byte at a time, so a table needs no
//! alignment and reading one needs no `unsafe`.

/// The slot of a table that holds nothing, and the id of a token that does not exist.
pub const EMPTY: u32 = u32::MAX;

/// An array of `u32`s.
#[derive(Clone, Copy)]
pub struct U32s(pub &'static [u8]);

impl U32s {
    #[inline(always)]
    pub fn get(&self, index: usize) -> u32 {
        let at = index * 4;
        let bytes = &self.0[at..at + 4];
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    pub fn len(&self) -> usize {
        self.0.len() / 4
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// One bit per token id. An id past the end is a clear bit.
#[derive(Clone, Copy)]
pub struct Bits(pub &'static [u8]);

impl Bits {
    #[inline(always)]
    pub fn get(&self, index: u32) -> bool {
        self.0
            .get(index as usize >> 3)
            .is_some_and(|byte| byte >> (index & 7) & 1 == 1)
    }
}

impl Bits {
    /// How many bits there are.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.0.len() * 8
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Each token's bytes: `ends[id]..ends[id + 1]` of `pool`.
#[derive(Clone, Copy)]
pub struct Pieces {
    pub ends: U32s,
    pub pool: &'static [u8],
}

impl Pieces {
    /// How many ids there are.
    pub fn len(&self) -> usize {
        self.ends.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> Option<&'static [u8]> {
        let (start, end) = self.span(id)?;
        Some(&self.pool[start..end])
    }

    /// Where in the pool the bytes of token `id` are.
    #[inline(always)]
    pub fn span(&self, id: u32) -> Option<(usize, usize)> {
        // One read of eight bytes: where this token ends and where the one before it did.
        let both = self.ends.0.get(id as usize * 4..)?.first_chunk::<8>()?;
        let (start, end) = (
            u64::from_le_bytes(*both) as u32,
            (u64::from_le_bytes(*both) >> 32) as u32,
        );
        (start <= end && end as usize <= self.pool.len()).then_some((start as usize, end as usize))
    }
}

/// The `u32` at `index` of a table of them whose size the compiler wrote down: an index it
/// also cut to the table is read with nothing asked.
#[inline(always)]
pub fn u32_at<const N: usize>(table: &[u8; N], index: usize) -> u32 {
    match table
        .get(index * 4..)
        .and_then(|rest| rest.first_chunk::<4>())
    {
        Some(bytes) => u32::from_le_bytes(*bytes),
        None => EMPTY,
    }
}

/// [`u32_at`] for a table of `u64`s; one past its end is every bit set.
#[inline(always)]
pub fn u64_at<const N: usize>(table: &[u8; N], index: usize) -> u64 {
    match table
        .get(index * 8..)
        .and_then(|rest| rest.first_chunk::<8>())
    {
        Some(bytes) => u64::from_le_bytes(*bytes),
        None => u64::MAX,
    }
}

/// Where a hash lands in a table of `slots`.
#[inline(always)]
pub fn slot(hash: u64, slots: usize) -> usize {
    (((hash >> 32) * slots as u64) >> 32) as usize
}

/// The hash a vocabulary is laid out by. It decides where a token is looked for, never whether it
/// is found: a lookup compares the token's bytes.
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0x9E37_79B9_7F4A_7C15 ^ bytes.len() as u64;
    let (chunks, rest) = bytes.as_chunks::<8>();
    for chunk in chunks {
        hash = (hash ^ u64::from_le_bytes(*chunk)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        hash ^= hash >> 32;
    }
    let mut tail = 0u64;
    for (at, byte) in rest.iter().enumerate() {
        tail |= (*byte as u64) << (8 * at);
    }
    hash = (hash ^ tail).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^ (hash >> 29)
}

/// Where the merge of `left` and `right` is looked for first among the slots the compiler laid
/// the merge list out in, before that is cut to the table, and the mark of the pair: never zero.
#[inline(always)]
pub fn pair_place(left: u32, right: u32) -> (usize, u8) {
    let hash = ((left as u64) << 32 | right as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((hash >> 36) as usize, (hash >> 29 & 0x7F) as u8 + 1)
}

/// Token bytes to token id, exactly: an open-addressed table of ids, each confirmed against the
/// token's own bytes.
#[derive(Clone, Copy)]
pub struct Lookup {
    /// An id, or [`EMPTY`].
    pub slots: U32s,
    /// A byte for each slot: zero for a free one, and else [`Self::mark`] of the token in it.
    /// A word that is no token is mostly told so by this byte, and no token's bytes are read.
    pub marks: &'static [u8],
    pub pieces: Pieces,
}

impl Lookup {
    /// The mark of the token whose bytes hash to `hash` ([`hash_bytes`]): never zero.
    #[inline(always)]
    pub fn mark(hash: u64) -> u8 {
        (hash & 0x7F) as u8 + 1
    }

    #[inline]
    pub fn find(&self, bytes: &[u8]) -> Option<u32> {
        let slots = self.slots.len();
        if slots == 0 {
            return None;
        }
        let hash = hash_bytes(bytes);
        let (mut at, mark) = (slot(hash, slots), Self::mark(hash));
        loop {
            match self.marks.get(at) {
                None | Some(0) => return None,
                Some(other) if *other != mark => {}
                _ => {
                    let id = self.slots.get(at);
                    if self.pieces.get(id) == Some(bytes) {
                        return Some(id);
                    }
                }
            }
            at = if at + 1 == slots { 0 } else { at + 1 };
        }
    }
}
