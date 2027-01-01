// SPDX-License-Identifier: Apache-2.0
//! What bytes are known by.

use std::fmt;

/// The 128-bit FNV-1a hash of some bytes.
///
/// It tells the few tokenizers and tables of a build apart, and is no proof of what the bytes are:
/// who has a file made to have the digest of another gets the other's tokenizer, and no more.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Digest(u128);

impl Digest {
    /// That of no bytes.
    pub const EMPTY: Self = Self(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d);

    /// The digest that is `N`, as a build writes one out.
    pub const fn constant<const N: u128>() -> Self {
        Self(N)
    }

    pub fn of(bytes: &[u8]) -> Self {
        Self::EMPTY.then(bytes)
    }

    /// That of the bytes this is of and then `bytes`.
    #[must_use]
    pub fn then(self, bytes: &[u8]) -> Self {
        const PRIME: u128 = 0x0100_0000_0000_0000_0000_013b;
        Self((bytes.iter()).fold(self.0, |hash, &byte| {
            (hash ^ u128::from(byte)).wrapping_mul(PRIME)
        }))
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(to, "{:032x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values FNV's authors give for these.
    #[test]
    fn it_is_fnv_1a() {
        for (bytes, digest) in [
            ("", "6c62272e07bb014262b821756295c58d"),
            ("a", "d228cb696f1a8caf78912b704e4a8964"),
            ("foobar", "343e1662793c64bf6f0d3597ba446f18"),
        ] {
            assert_eq!(Digest::of(bytes.as_bytes()).to_string(), digest);
        }
        assert_eq!(Digest::of(b"foo").then(b"bar"), Digest::of(b"foobar"));
    }
}
