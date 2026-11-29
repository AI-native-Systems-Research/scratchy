// SPDX-License-Identifier: Apache-2.0
//! MLX's weight storage formats, one row each ([`codes!`]).
//!
//! A quantized weight is stored as codes plus per-group scales (and, for some formats, per-group
//! biases). Every layer that reads one — the compiler choosing a kernel, the loader naming its
//! tensors, the device monomorphizing a dequant — reads the same [`Codes`] value, so a format is
//! one row here and its dequant shader, never a match arm per crate.

/// How a format's per-group scale is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodesScale {
    /// A float, in the checkpoint's scale dtype (`ScaleDtype`).
    Float,
    /// An OCP E8M0 exponent byte: the scale is `2^(byte - 127)`.
    E8m0,
}

/// Declares the storage formats: each row's MLX `mode` spelling, the code widths and groups it
/// is written at, how its scale is stored, and whether it carries per-group biases.
macro_rules! codes {
    ($(
        $(#[$doc:meta])*
        $name:ident {
            mode: $mode:literal,
            bits: [$($bits:literal),+],
            groups: [$($group:literal),+],
            scale: $scale:ident,
            biases: $biases:literal $(,)?
        }
    )+) => {
        /// A storage format ([`codes!`]'s rows).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum CodesFormat {
            $($(#[$doc])* $name,)+
        }

        impl CodesFormat {
            /// Every format.
            pub const ALL: &'static [Self] = &[$(Self::$name),+];

            /// Its row's name, as Rust spells the variant.
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$name => stringify!($name),)+
                }
            }

            /// Its MLX config spelling (`quantization.mode`).
            pub const fn mode(self) -> &'static str {
                match self {
                    $(Self::$name => $mode,)+
                }
            }

            /// How its per-group scale is stored.
            pub const fn scale(self) -> CodesScale {
                match self {
                    $(Self::$name => CodesScale::$scale,)+
                }
            }

            /// Whether it stores a per-group bias beside each scale.
            pub const fn has_biases(self) -> bool {
                match self {
                    $(Self::$name => $biases,)+
                }
            }

            /// Whether it is written at `bits`-wide codes in groups of `group`.
            pub const fn takes(self, bits: u32, group: u32) -> bool {
                self.takes_bits(bits) && self.takes_group(group)
            }

            /// Whether it is written at `bits`-wide codes (in some group).
            pub const fn takes_bits(self, bits: u32) -> bool {
                match self {
                    $(Self::$name => matches!(bits, $($bits)|+),)+
                }
            }

            /// Whether it is written in groups of `group` (at some width).
            pub const fn takes_group(self, group: u32) -> bool {
                match self {
                    $(Self::$name => matches!(group, $($group)|+),)+
                }
            }
        }
    };
}

codes! {
    /// MLX-affine: `bits`-wide unsigned codes in groups of `group` inputs, each group's value
    /// `scale * q + bias`.
    Affine { mode: "affine", bits: [2, 3, 4, 8], groups: [32, 64, 128], scale: Float, biases: true }
    /// MXFP4 (OCP microscaling FP4): E2M1 codes, two a byte, in groups of 32 inputs, each group's
    /// value `2^(e - 127) * e2m1(q)` for its E8M0 exponent byte `e`. No bias.
    Mxfp4 { mode: "mxfp4", bits: [4], groups: [32], scale: E8m0, biases: false }
}

/// A quantized weight's storage: its format and the code width and group it is written at — one
/// of the [`CodesFormat`] rows' combinations, nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Codes {
    format: CodesFormat,
    bits: u32,
    group: u32,
}

impl Codes {
    /// `format` at `bits`-wide codes in groups of `group`, when the format is written so.
    pub const fn new(format: CodesFormat, bits: u32, group: u32) -> Option<Self> {
        if format.takes(bits, group) {
            Some(Self {
                format,
                bits,
                group,
            })
        } else {
            None
        }
    }

    /// The storage an MLX config states (`mode`, `bits`, `group_size`).
    pub fn from_mlx(mode: &str, bits: u32, group: u32) -> Option<Self> {
        let format = CodesFormat::ALL.iter().find(|f| f.mode() == mode)?;
        Self::new(*format, bits, group)
    }

    pub const fn format(self) -> CodesFormat {
        self.format
    }

    pub const fn bits(self) -> u32 {
        self.bits
    }

    pub const fn group(self) -> u32 {
        self.group
    }

    /// MLX-affine at `bits` in groups of `group`, as an affine checkpoint states it.
    pub const fn affine(bits: u32, group: u32) -> Option<Self> {
        Self::new(CodesFormat::Affine, bits, group)
    }

    /// Whether this is MLX-affine storage.
    pub const fn is_affine(self) -> bool {
        matches!(self.format, CodesFormat::Affine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A format is written only at its own widths and groups; an MLX `mode` names its row.
    #[test]
    fn a_format_takes_only_its_own_widths_and_groups() {
        assert!(Codes::affine(3, 64).is_some());
        assert!(Codes::affine(5, 64).is_none());
        assert!(Codes::affine(4, 16).is_none());
        let mx = Codes::from_mlx("mxfp4", 4, 32).expect("MXFP4 at 4 bits, group 32");
        assert_eq!(mx.format(), CodesFormat::Mxfp4);
        assert_eq!(mx.format().scale(), CodesScale::E8m0);
        assert!(!mx.format().has_biases());
        assert!(Codes::from_mlx("mxfp4", 4, 64).is_none());
        assert!(Codes::from_mlx("nvfp4", 4, 16).is_none());
        assert_eq!(Codes::from_mlx("affine", 8, 64), Codes::affine(8, 64));
    }
}
