// SPDX-License-Identifier: Apache-2.0
//! A stored weight's tensors, by the role its storage gives each.
//!
//! A quantized weight's storage (`crates/models/quantization/schemes.json`) states which tensors
//! it holds: its codes, a scale and an optional offset per block of the weight, a stored
//! activation scale. `#[forward]` generates one struct per storage a model uses, a field per
//! role it states, and implements [`Stored`] for it. A target binds the struct's tensors by
//! role, never by its format.

use crate::GpuTensor;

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
