// SPDX-License-Identifier: Apache-2.0
//! What keys are mixed by, so that where one is kept is spread evenly: worked out here when a
//! table is written, and by the program when it is read.
//!
//! A multiplier takes a register, or as many operations as it has parts to be made again, so
//! there is the one, and values are told apart by how far they are turned before it. What two
//! values mix to is one expression wherever it is asked for, and is worked out once. How far
//! they are turned is what mixes fewest of the keys there are alike.

use crate::ir::{Expr, c};

pub const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// How far the second eight bytes of each two of a unit are turned, and how far what each two
/// mix to is turned from the two before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turns {
    pub second: u32,
    pub pairs: u32,
}

impl Turns {
    /// How many units are asked, at most, and of how many of the highest bits of what they
    /// mix to: those say where a unit is kept and how it is marked.
    const ASKED: usize = 1 << 16;
    const HIGHEST: u32 = 24;

    /// Those that mix fewest of `units` alike.
    pub fn of<'u>(units: impl Iterator<Item = &'u [u8]>) -> Self {
        // No other has a second eight bytes.
        let long: Vec<&[u8]> = units.filter(|unit| unit.len() > 8).collect();
        let step = long.len().div_ceil(Self::ASKED).max(1);
        let long: Vec<Vec<u64>> = (long.into_iter().step_by(step))
            .map(|unit| eights(unit).collect())
            .collect();
        let alike = |turns: Turns| {
            let mut all: Vec<u32> = (long.iter())
                .map(|unit| (turns.mixed(unit) >> (u64::BITS - Self::HIGHEST)) as u32)
                .collect();
            all.sort_unstable();
            all.windows(2).filter(|two| two[0] == two[1]).count()
        };
        let mut best = Turns {
            second: 1,
            pairs: 1,
        };
        for _ in 0..2 {
            let ways = (1..u64::BITS).map(|second| Turns { second, ..best });
            best = ways.min_by_key(|turns| alike(*turns)).unwrap_or(best);
            let ways = (1..u64::BITS).map(|pairs| Turns { pairs, ..best });
            best = ways.min_by_key(|turns| alike(*turns)).unwrap_or(best);
        }
        best
    }

    /// What the eights of a unit mix to: [`Self::mix`] is the program that works it out.
    fn mixed(self, eights: &[u64]) -> u64 {
        (eights.chunks(2).zip(0..)).fold(0, |mixed, (pair, at)| {
            let second = pair.get(1).copied().unwrap_or(0);
            mixed ^ two(pair[0], second, self.second).rotate_left(at * self.pairs % u64::BITS)
        })
    }

    pub fn mix(self, eights: &[Expr]) -> Expr {
        let pairs = eights.chunks(2).zip(0..).map(|(pair, at)| {
            let second = pair.get(1).cloned().unwrap_or(c(0));
            let pair = mix_two(pair[0].clone(), second, self.second);
            match at * self.pairs % u64::BITS {
                0 => pair,
                by => pair.turned(by),
            }
        });
        pairs.reduce(|mixed, pair| mixed ^ pair).unwrap_or(c(0))
    }
}

/// The bytes of a unit eight at a time, with zeros after its last.
pub fn eights(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes.chunks(8).map(|chunk| {
        let mut eight = [0u8; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        u64::from_le_bytes(eight)
    })
}

pub fn two(first: u64, second: u64, by: u32) -> u64 {
    (first ^ second.rotate_left(by)).wrapping_mul(MIX)
}

/// [`two`], as the program works it out.
pub fn mix_two(first: Expr, second: Expr, by: u32) -> Expr {
    match second {
        Expr::Const(0) => first * c(MIX),
        second => (first ^ second.turned(by)) * c(MIX),
    }
}
