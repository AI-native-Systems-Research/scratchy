// SPDX-License-Identifier: Apache-2.0
//! What keys are mixed by, so that where one is kept is spread evenly: worked out here when a
//! table is written, and by the program when it is read.
//!
//! A multiplier takes a register, or as many operations as it has parts to be made again, so
//! there is the one, and values are told apart by how far they are turned before it. What two
//! values mix to is one expression wherever it is asked for, and is worked out once.

use crate::ir::{Expr, c};

pub const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// How far the second of two values is turned, where nothing else is asked of it.
pub const TURNED: u32 = 29;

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
