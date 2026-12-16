// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral quant payload TYPE DEFINITION for the affine-quantized embedding.
//!
//! These are pure data (`GpuTensor` / primitives) every target names, so they live in a
//! backend-neutral crate. Their `load()` constructors (against
//! the `WeightSource` seam) and the `e4m3_to_f32` decode stay in
//! the target that owns the runtime; this crate names no backend.

use scratchy_tensors::GpuTensor;

// ---------------------------------------------------------------------------
// AffineQuantEmbedding — MLX-affine int4 quantized token embedding
// ---------------------------------------------------------------------------

/// MLX-affine quantized token-embedding table. Mirrors
/// a stored MLX-affine linear but for an embedding's
/// `[vocab_size, hidden_size]` layout. Stored as packed U32 weights
/// (`[vocab, ceil(hidden*bits/32)]`) plus per-group `scales` /
/// `affine_biases` (`[vocab, hidden / group_size]` F16). MLX
/// terminology: "biases" is the per-group affine offset, NOT a
/// linear-layer bias — embeddings have no fp bias term at all.
///
/// Read by the forward-time gather + dequant `affine_embed_<dtype>_gs_<gs>_b_<bits>`. The macro emits this
/// type instead of `Embedding` when `model.embed_tokens` carries
/// `(weight=U32, scales, biases)` safetensors keys. Tied lm_head reuses
/// the same buffer triple (GpuTensor is Copy — it's a thin
/// pointer wrapper) as the head's stored linear.
pub struct AffineQuantEmbedding {
    /// Packed quantized weights, shape `[vocab_size, ceil(hidden*bits/32)]`,
    /// dtype `U32`.
    pub weight: GpuTensor,
    /// Per-group scales, shape `[vocab_size, hidden_size / group_size]`,
    /// dtype `F16`.
    pub scales: GpuTensor,
    /// Per-group affine offsets, shape `[vocab_size, hidden_size / group_size]`,
    /// dtype `F16`. NOT a linear-layer bias — MLX-terminology naming.
    pub affine_biases: GpuTensor,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub group_size: u32,
    pub bits: u32,
}

impl AffineQuantEmbedding {
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

/// A packed embedding's declared shape, as its `Q2` holds it: `[hidden, vocab]`, the hidden dim
/// first since its codes' groups tile it (the orientation a head tied to the table reads).
impl scratchy_tensors::typed::Extents<2> for AffineQuantEmbedding {
    fn extents(&self) -> [usize; 2] {
        [self.hidden_size, self.vocab_size]
    }
}

/// A packed embedding's MLX-affine codes: its bits and group.
impl scratchy_tensors::typed::AffineCodes for AffineQuantEmbedding {
    fn affine_codes(&self) -> (u32, u32) {
        (self.bits, self.group_size)
    }
}
