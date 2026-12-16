// SPDX-License-Identifier: Apache-2.0
//! A stored weight's tensors, by the role its storage gives each.
//!
//! A quantized weight's storage (`crates/models/quantization/schemes.json`) states which tensors
//! it holds: its codes, a scale and an optional offset per block of the weight, a stored
//! activation scale. `#[forward]` generates one struct per storage a model uses, a field per
//! role it states, and implements [`Stored`] for it. A target binds the struct's tensors by
//! role, never by its format.

use crate::{DType, GpuTensor};

/// A number format, as a storage's `elem` / `word` states it: `e<E>m<M>` a signed float of `E`
/// exponent and `M` mantissa bits (`ue<E>m<M>` unsigned), `u<N>` / `i<N>` an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Number {
    Float { signed: bool, exp: u8, man: u8 },
    Uint(u8),
    Int(u8),
}

impl Number {
    /// Its width in bits.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Float { signed, exp, man } => signed as u32 + exp as u32 + man as u32,
            Self::Uint(n) | Self::Int(n) => n as u32,
        }
    }

    /// The dtype a tensor of this number is held as; `None` for one no dtype holds.
    pub const fn dtype(self) -> Option<DType> {
        Some(match self {
            Self::Uint(8)
            | Self::Float {
                signed: false,
                exp: 8,
                man: 0,
            } => DType::U8,
            Self::Uint(32) => DType::U32,
            Self::Int(32) => DType::I32,
            Self::Int(64) => DType::I64,
            Self::Float {
                signed: true,
                exp: 4,
                man: 3,
            } => DType::Fp8E4m3,
            Self::Float {
                signed: true,
                exp: 5,
                man: 10,
            } => DType::F16,
            Self::Float {
                signed: true,
                exp: 8,
                man: 7,
            } => DType::BF16,
            Self::Float {
                signed: true,
                exp: 8,
                man: 23,
            } => DType::F32,
            _ => return None,
        })
    }
}

/// A tensor a stored weight holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// Its codes: one per weight element, packed into words where the storage states a word
    /// wider than the code.
    Codes,
    /// One scale per block of the weight.
    Scale,
    /// One offset per block of the weight, added after the scale.
    Offset,
    /// The calibrated scale of the activation it multiplies.
    ActScale,
    /// The linear's own bias, added to its output.
    Bias,
}

/// A weight held as its storage's tensors.
pub trait Stored {
    /// Its tensor at `role`; `None` for a role its storage states no tensor for.
    fn tensor(&self, role: Role) -> Option<GpuTensor>;

    /// Whether its codes are packed several to a word.
    fn packed_codes(&self) -> bool;
}

/// A tensor a bundle holds as it is (a dense weight, a norm's gain, a router's correction): a
/// weight held as its codes alone.
impl Stored for GpuTensor {
    fn tensor(&self, role: Role) -> Option<GpuTensor> {
        (role == Role::Codes).then_some(*self)
    }

    fn packed_codes(&self) -> bool {
        false
    }
}

/// A weight bundle, each of its roles held as a weight: an expert projection as a bank at its
/// storage (every expert stacked `[E, N, K']`, one tensor per role its storage states), any other
/// role as the tensor its op reads.
pub trait Bundle {
    /// Its weight at `role`; `None` for a role it does not hold.
    fn role(&self, role: crate::bundle_roles::BundleRole) -> Option<&dyn Stored>;
}
