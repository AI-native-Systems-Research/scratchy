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
    /// The number a model knows a token by, which says when it is made.
    Number of u32;
    /// How far the second eight bytes of a word are turned before they are mixed with the first.
    Turn of u64;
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
    /// The token of id `ID`.
    pub const fn of<const ID: u32>() -> Self {
        Self(ID)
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
