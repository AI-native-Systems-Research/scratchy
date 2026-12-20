// SPDX-License-Identifier: Apache-2.0
//! ⭐ METAL'S PACKED-CODE KERNEL FAMILIES, ONE ROW EACH ([`codes!`]): the scheme facts each
//! family's kernels compute (its [`Row`]), stated once, beside what its kernels make of them —
//! whether they read codes rewritten, how the NAX and W4A8 expert GEMMs load
//! them.
//!
//! A weight of packed codes is read through the first family whose row computes its scheme
//! ([`CodesFormat::instantiate`]), as a [`Codes`]: that family at the scheme's code width and
//! group, each a value its kernels are instantiated for. Its symbol, its function constants and
//! its scale's binding read that one value.

use scratchy_tensors::stored::{Block, CodesElem, Extent, Number, Row, ScaleElem, Scheme};

use super::ids::{PackedBits, PackedGroupSize};
use super::kernel_constants::{NaxLoader, W4a8Weights};

/// How a family's per-group scale is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodesScale {
    /// A float, in the checkpoint's scale dtype (`ScaleDtype`).
    Float,
    /// An OCP E8M0 exponent byte: the scale is `2^(byte - 127)`.
    E8m0,
}

/// A family's scales as its kernels are instantiated at: the checkpoint's float dtype, or E8M0
/// exponents (the `_s_<scale>` of a symbol, `build_declare.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelScale {
    F16,
    Bf16,
    E8m0,
}

/// The scale binding of a family's `row`: a checkpoint-dtype float, or an unsigned E8M0
/// exponent. Read in a const item, so a row of any other scale fails the build.
const fn scale_of(row: Row) -> CodesScale {
    match row.scale {
        Some(scratchy_tensors::stored::BlockRow {
            elem: ScaleElem::Checkpoint,
            ..
        }) => CodesScale::Float,
        Some(scratchy_tensors::stored::BlockRow {
            elem:
                ScaleElem::Stated(Number::Float {
                    signed: false,
                    exp: 8,
                    man: 0,
                }),
            ..
        }) => CodesScale::E8m0,
        _ => panic!("a packed-code family's scale is a checkpoint float or an E8M0 exponent"),
    }
}

/// Declares the families: each one's row of
/// schemes it computes, and what its kernels make of its codes.
macro_rules! codes {
    ($(
        $(#[$doc:meta])*
        $name:ident {
            row: $row:expr,
            rewritable: $rewritable:literal,
            nax: $nax:expr,
            w4a8: $w4a8:expr $(,)?
        }
    )+) => {
        /// A packed-code kernel family ([`codes!`]'s rows).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum CodesFormat {
            $($(#[$doc])* $name,)+
        }

        impl CodesFormat {
            /// Every family, in the order a scheme is matched against their rows.
            pub const ALL: &'static [Self] = &[$(Self::$name),+];

            /// Every family's row, in [`Self::ALL`]'s order.
            pub const ROWS: [Row; Self::ALL.len()] = [$($row),+];

            /// Every family's scale binding, read off its row.
            const SCALES: [CodesScale; Self::ALL.len()] = [$(scale_of($row)),+];

            /// Its row's name, as Rust spells the variant.
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$name => stringify!($name),)+
                }
            }

            /// The schemes its kernels compute.
            pub const fn row(self) -> Row {
                Self::ROWS[self as usize]
            }

            /// How its per-group scale is stored.
            pub const fn scale(self) -> CodesScale {
                Self::SCALES[self as usize]
            }

            /// Its scales as its kernels are instantiated at, for a model whose float scales are
            /// `scale`.
            pub const fn kernel_scale(self, scale: scratchy_tensors::ScaleDtype) -> KernelScale {
                match (self.scale(), scale) {
                    (CodesScale::Float, scratchy_tensors::ScaleDtype::F16) => KernelScale::F16,
                    (CodesScale::Float, scratchy_tensors::ScaleDtype::Bf16) => KernelScale::Bf16,
                    (CodesScale::E8m0, _) => KernelScale::E8m0,
                }
            }

            /// Whether it stores a per-group offset beside each scale.
            pub const fn has_biases(self) -> bool {
                self.row().offset.is_some()
            }

            /// Whether its kernels may read its codes stored otherwise than written (offset-8,
            /// planes: [`super::kernel_constants::CodesLayoutTarget::for_bits`]).
            pub const fn rewritable(self) -> bool {
                match self {
                    $(Self::$name => $rewritable,)+
                }
            }

            /// How its NAX expert GEMM fills a W tile.
            pub const fn nax(self) -> NaxLoader {
                match self {
                    $(Self::$name => $nax,)+
                }
            }

            /// How its W4A8 expert GEMM (int8 activations, the matrix unit's int8 lane) reads its
            /// codes.
            pub const fn w4a8(self) -> W4a8Weights {
                match self {
                    $(Self::$name => $w4a8,)+
                }
            }
        }
    };
}

codes! {
    /// MLX-affine: unsigned codes in groups of `group` inputs, each group's value
    /// `scale * q + bias`.
    Affine {
        row: super::typed::AFFINE_ROW,
        rewritable: true,
        nax: NaxLoader::Block,
        w4a8: W4a8Weights::Int4Offset8,
    }
    /// MXFP4 (OCP microscaling FP4): E2M1 codes, two a byte, in groups of 32 inputs, each group's
    /// value `2^(e - 127) * e2m1(q)` for its E8M0 exponent byte `e`. No bias.
    Mxfp4 {
        row: super::typed::MXFP4_ROW,
        rewritable: false,
        nax: NaxLoader::Producer,
        w4a8: W4a8Weights::StagedE2m1,
    }
}

/// A weight's packed codes as a family reads them: the family, at the scheme's code width and
/// group. Minted by [`CodesFormat::instantiate`] alone, from a scheme the family's row computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Codes {
    format: CodesFormat,
    bits: PackedBits,
    group: PackedGroupSize,
}

impl CodesFormat {
    /// `scheme`'s codes as this family reads them, where its row computes the scheme: its code
    /// width and its scale's group, each one its kernels are instantiated for.
    pub fn instantiate(self, scheme: &Scheme) -> Option<Codes> {
        if !self.row().accepts(scheme) {
            return None;
        }
        let (
            CodesElem::Stated { elem, .. },
            Some(Block {
                block: [_, Extent::Count(group)],
                ..
            }),
        ) = (scheme.codes, scheme.scale)
        else {
            return None;
        };
        Some(Codes {
            format: self,
            bits: PackedBits::new(elem.bits())?,
            group: PackedGroupSize::new(group)?,
        })
    }

    /// `scheme`'s codes as the first family whose row computes it reads them.
    pub fn first_of(scheme: &Scheme) -> Option<Codes> {
        Self::ALL.iter().find_map(|f| f.instantiate(scheme))
    }
}

impl Codes {
    pub const fn format(self) -> CodesFormat {
        self.format
    }

    pub const fn bits(self) -> PackedBits {
        self.bits
    }

    pub const fn group(self) -> PackedGroupSize {
        self.group
    }
}

/// MLX-affine codes at `bits` in groups of `group`, as a test's weight states them.
#[cfg(test)]
pub(crate) fn affine_at(bits: u8, group: u32) -> Codes {
    let block = Block {
        elem: ScaleElem::Checkpoint,
        block: [Extent::Count(1), Extent::Count(group)],
    };
    let scheme = Scheme {
        codes: CodesElem::Stated {
            elem: Number::Uint(bits),
            word: Number::Uint(32),
        },
        scale: Some(block),
        offset: Some(block),
        act: None,
    };
    CodesFormat::Affine
        .instantiate(&scheme)
        .expect("an affine kernel is instantiated at this width and group")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family reads a scheme its row computes, at a width and group its kernels are
    /// instantiated for, and no other; a scheme two rows could read goes to the first.
    #[test]
    fn a_family_reads_only_the_schemes_its_row_computes() {
        let at = |bits: u8, group: u32| {
            let block = Block {
                elem: ScaleElem::Checkpoint,
                block: [Extent::Count(1), Extent::Count(group)],
            };
            Scheme {
                codes: CodesElem::Stated {
                    elem: Number::Uint(bits),
                    word: Number::Uint(32),
                },
                scale: Some(block),
                offset: Some(block),
                act: None,
            }
        };
        let b3 = CodesFormat::first_of(&at(3, 64)).expect("affine at 3 bits, group 64");
        assert_eq!(b3.format(), CodesFormat::Affine);
        assert_eq!((b3.bits().get(), b3.group().get()), (3, 64));
        assert!(CodesFormat::first_of(&at(5, 64)).is_none());
        assert!(CodesFormat::first_of(&at(4, 16)).is_none());
        assert!(CodesFormat::Mxfp4.instantiate(&at(4, 32)).is_none());
        let mx = (CodesFormat::Mxfp4.row().only())
            .and_then(|scheme| CodesFormat::first_of(&scheme))
            .expect("MXFP4's one scheme");
        assert_eq!(mx.format(), CodesFormat::Mxfp4);
        assert_eq!((mx.bits().get(), mx.group().get()), (4, 32));
        assert_eq!(mx.format().scale(), CodesScale::E8m0);
        assert!(!mx.format().has_biases());
        assert_eq!(CodesFormat::Affine.scale(), CodesScale::Float);
        assert!(CodesFormat::Affine.has_biases());
    }
}
