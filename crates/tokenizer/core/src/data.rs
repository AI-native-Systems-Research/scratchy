// SPDX-License-Identifier: Apache-2.0
//! The tables a tokenizer reads, as the bytes they are in the binary.
//!
//! A table is a byte string the macro wrote, read in place: nothing is copied or built when a
//! program starts. Integers are little-endian and read a byte at a time, so reading one needs
//! no `unsafe`.

/// The slot of a table that holds nothing, and the id of a token that does not exist.
pub const EMPTY: u32 = u32::MAX;

/// The bytes of a table, starting where a line of the cache does: an entry the compiler
/// laid out to be within one line of the table is then within one line of the cache, and
/// is one read of memory and not two.
#[repr(C, align(64))]
pub struct Lined<const N: usize>(pub [u8; N]);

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
