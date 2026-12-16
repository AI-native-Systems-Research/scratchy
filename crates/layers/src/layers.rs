// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral model layer TYPE DEFINITIONS + pure accessors.
//!
//! Weights are stored as `GpuTensor<H>` (raw GPU pointers / metadata, placed at the loading
//! allocator's home `H`). The
//! struct/enum definitions and their *pure* shape/accessor methods live here so
//! every target crate can name them without a circular dependency. Every layer is
//! loaded by the code `#[forward]` generates per model; a linear, an embedding
//! table and a bundle (a MoE block, a recurrent mixer) are held at the structs it
//! generates (`__stored`).

use scratchy_tensors::{GpuTensor, Home, Unplaced};

impl<H: Home> scratchy_tensors::typed::Extents<1> for RmsNorm<H> {
    fn extents(&self) -> [usize; 1] {
        [self.hidden_size()]
    }
}

/// A LayerNorm's declared shape is its width: its weight's, which its load took its bias at too.
impl<H: Home> scratchy_tensors::typed::Extents<1> for LayerNorm<H> {
    fn extents(&self) -> [usize; 1] {
        [self.weight.numel()]
    }
}

// ---------------------------------------------------------------------------
// RmsNorm
// ---------------------------------------------------------------------------

/// Root Mean Square Layer Normalization.
///
/// `y = x / sqrt(mean(x^2) + eps) * weight`
///
/// Weight shape: `[hidden_size]`.
pub struct RmsNorm<H: Home = Unplaced> {
    pub weight: GpuTensor<H>, // [hidden_size]
    pub eps: f32,
}

impl<H: Home> RmsNorm<H> {
    pub fn new(weight: GpuTensor<H>, eps: f32) -> Self {
        debug_assert_eq!(weight.ndim(), 1);
        Self { weight, eps }
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(0)
    }
}

/// Standard `nn.LayerNorm`, its affine weight and bias (a centred norm without a bias is an
/// [`RmsNorm`] of a centred input).
///
/// Computes: `(x - mean) / sqrt(var + eps) * weight + bias`
pub struct LayerNorm<H: Home = Unplaced> {
    pub weight: GpuTensor<H>, // [hidden_size]
    pub bias: GpuTensor<H>,   // [hidden_size]
    pub eps: f32,
}

impl<H: Home> LayerNorm<H> {
    pub fn new(weight: GpuTensor<H>, bias: GpuTensor<H>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(0)
    }
}
