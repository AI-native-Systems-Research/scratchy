// SPDX-License-Identifier: Apache-2.0
//! The quantities that pass from one part of a tokenizer to another, each a type of its own, so
//! that a place in a text is never taken for the id of a token.

/// A quantity: a number made one, and made a number again, only by saying so.
macro_rules! quantity {
    ($($(#[$doc:meta])* $name:ident of $number:ty;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
        pub struct $name($number);

        impl From<$number> for $name {
            #[inline(always)]
            fn from(number: $number) -> Self {
                Self(number)
            }
        }

        impl From<$name> for $number {
            #[inline(always)]
            fn from(quantity: $name) -> Self {
                quantity.0
            }
        }
    )*};
}

quantity! {
    /// The id of a token, as the vocabulary numbers it and as a model is given it.
    TokenId of u32;
    /// A place in a text: how many of its bytes are before it.
    At of usize;
    /// How far a run of ids is written.
    Written of usize;
    /// A number of bytes.
    Length of usize;
    /// A bit for each of sixty-four bytes, the first byte's the lowest: those that are marked. As
    /// an iterator, which of the sixty-four each of them is, in order.
    Marked of u64;
}

impl TokenId {
    /// The token of the id `ID`, as a constant of the program.
    pub const fn constant<const ID: u32>() -> Self {
        Self(ID)
    }
}

impl Length {
    /// `BYTES` bytes, as a constant of the program.
    pub const fn constant<const BYTES: usize>() -> Self {
        Self(BYTES)
    }

    pub(crate) const fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    pub(crate) const fn get(self) -> usize {
        self.0
    }
}

/// The number a model knows a token by, which says when it is made: one of [`Self::BITS`] bits.
/// Two of them and what they make are one entry of a table, so a number of more does not exist.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Number(u32);

impl Number {
    pub const BITS: u32 = 21;

    /// The number `NUMBER`, as a constant of the program, which does not compile if it is not one.
    pub const fn constant<const NUMBER: u32>() -> Self {
        const {
            assert!(
                NUMBER >> Self::BITS == 0,
                "a token's number has more bits than `Number::BITS`"
            )
        };
        Self(NUMBER)
    }

    #[inline(always)]
    pub(crate) const fn get(self) -> u32 {
        self.0
    }
}

/// A number of more than [`Number::BITS`] bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TooWide;

impl TryFrom<u32> for Number {
    type Error = TooWide;

    fn try_from(number: u32) -> Result<Self, TooWide> {
        match number >> Self::BITS {
            0 => Ok(Self(number)),
            _ => Err(TooWide),
        }
    }
}

impl From<Number> for u32 {
    #[inline(always)]
    fn from(number: Number) -> Self {
        number.0
    }
}

impl Iterator for Marked {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        let next = (self.0 != 0).then(|| self.0.trailing_zeros() as usize);
        self.0 &= self.0.wrapping_sub(1);
        next
    }
}
