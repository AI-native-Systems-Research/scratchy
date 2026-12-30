// SPDX-License-Identifier: Apache-2.0
//! The tables a tokenizer reads, as the bytes they are in the binary.
//!
//! A table is a byte string the macro wrote, read in place: nothing is copied or built when a
//! program starts. Integers are little-endian and read a byte at a time, so reading one needs
//! no `unsafe`.

use crate::units::Length;

/// The slot of a table that holds nothing. It is a table's alone: what reads a slot says with an
/// `Option` whether there was something in it ([`held`]).
pub const EMPTY: u32 = u32::MAX;

/// What a slot holds.
#[inline(always)]
pub(crate) const fn held(slot: u32) -> Option<u32> {
    match slot {
        EMPTY => None,
        held => Some(held),
    }
}

/// The bytes of a table, starting where a line of the cache does: an entry the compiler
/// laid out to be within one line of the table is then within one line of the cache, and
/// is one read of memory and not two.
#[repr(C, align(64))]
pub struct Lined<const N: usize>([u8; N]);

impl<const N: usize> Lined<N> {
    pub const fn of(table: [u8; N]) -> Self {
        Self(table)
    }

    #[inline(always)]
    pub const fn bytes(&self) -> &[u8; N] {
        &self.0
    }
}

/// How many bytes a number of a table is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Width {
    One,
    Two,
    Three,
    Four,
}

impl Width {
    /// The least that has every one of `numbers`.
    pub fn of(numbers: &[u32]) -> Self {
        match numbers.iter().copied().max().unwrap_or(0) {
            ..0x100 => Self::One,
            0x100..0x1_0000 => Self::Two,
            0x1_0000..0x100_0000 => Self::Three,
            _ => Self::Four,
        }
    }

    #[inline(always)]
    pub const fn bytes(self) -> Length {
        Length::new(self as usize + 1)
    }
}

/// An array of numbers, each of as few bytes as the largest of them has.
///
/// The table is a constant of the code that reads it, and so is how wide a number is: a read
/// of one is compiled for that width.
#[derive(Clone, Copy)]
pub struct U32s {
    table: &'static [u8],
    width: Width,
}

impl U32s {
    /// How many bytes follow the last number of three bytes: one is read as the first three of
    /// four, and two as the first six of eight.
    pub const AFTER: usize = 2;

    /// The numbers of `table`, `width` each.
    pub const fn of(table: &'static [u8], width: Width) -> Self {
        Self { table, width }
    }

    #[inline(always)]
    pub(crate) fn get(&self, index: usize) -> u32 {
        let at = index * self.width.bytes().get();
        match self.width {
            Width::One => self.table[at].into(),
            Width::Two => {
                let bytes = &self.table[at..at + 2];
                u16::from_le_bytes([bytes[0], bytes[1]]).into()
            }
            Width::Three | Width::Four => {
                let bytes = &self.table[at..at + 4];
                let read = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                read & (u32::MAX >> (32 - 8 * self.width.bytes().get()))
            }
        }
    }

    /// The number at `index` and the one after it, in one read; or nothing, where there are
    /// not both.
    #[inline(always)]
    pub(crate) fn two(&self, index: usize) -> Option<(u32, u32)> {
        let from = self.table.get(index * self.width.bytes().get()..)?;
        let both = match self.width {
            Width::One => u16::from_le_bytes(*from.first_chunk()?).into(),
            Width::Two => u32::from_le_bytes(*from.first_chunk()?).into(),
            Width::Three | Width::Four => u64::from_le_bytes(*from.first_chunk()?),
        };
        let bits = 8 * self.width.bytes().get();
        let mask = u32::MAX >> (32 - bits);
        Some((both as u32 & mask, (both >> bits) as u32 & mask))
    }

    pub(crate) const fn len(&self) -> usize {
        self.table.len() / self.width.bytes().get()
    }
}

/// One bit per token id. An id past the end is a clear bit.
#[derive(Clone, Copy)]
pub struct Bits(&'static [u8]);

impl Bits {
    pub const fn of(table: &'static [u8]) -> Self {
        Self(table)
    }

    #[inline(always)]
    pub(crate) fn get(&self, index: u32) -> bool {
        self.0
            .get(index as usize >> 3)
            .is_some_and(|byte| byte >> (index & 7) & 1 == 1)
    }

    /// How many bits there are.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.0.len() * 8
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
    pub(crate) fn len(&self) -> usize {
        self.ends.len().saturating_sub(1)
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: u32) -> Option<&'static [u8]> {
        let (start, end) = self.span(id)?;
        Some(&self.pool[start..end])
    }

    /// Where in the pool the bytes of token `id` are.
    #[inline(always)]
    pub(crate) fn span(&self, id: u32) -> Option<(usize, usize)> {
        // Where the token before it ends, and where this one does.
        let (start, end) = self.ends.two(id as usize)?;
        (start <= end && end as usize <= self.pool.len()).then_some((start as usize, end as usize))
    }
}
