// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral quant payload TYPE DEFINITIONS for the MLX-affine linear
//! and the affine-quantized embedding.
//!
//! These are pure data (`GpuTensor` / primitives) every target names, so they live in a
//! backend-neutral crate. Their `load()` constructors (against
//! the `WeightSource` seam) and the `e4m3_to_f32` decode stay in
//! the target that owns the runtime; this crate names no backend.

use scratchy_tensors::GpuTensor;

// ---------------------------------------------------------------------------
// AffineQuantLinear (MLX-native int4 affine)
// ---------------------------------------------------------------------------

/// MLX-native affine INT4 quantized linear layer.
///
/// Storage layout matches `mlx-community` affine checkpoints exactly:
/// weights packed `[N, ceil(K*bits/32)]` U32 (bits=3 packs a continuous
/// LSB-first bitstream, 8 elements per 3 bytes); per-group affine offset
/// (`scales`, `biases`) stored `[N, K / group_size]` F16. Activation dtype
/// is bf16 or f16 per `torch_dtype`. The kernel reads scales/biases as
/// `T_scale = half` and casts to float in registers.
///
/// "biases" here is MLX's per-group affine offset, NOT the linear-layer
/// bias. The optional fp linear-layer bias (when models like Phi-3 / some
/// Qwen2 variants ship it) lives in `linear_bias` separately.
///
/// No `forward()` method on this type — a target's baked tape binds its tensors.
pub struct AffineQuantLinear {
    /// Packed quantized weights, shape `[N, ceil(K*bits/32)]`, dtype `U32`.
    pub weight: GpuTensor,
    /// Per-group scales, shape `[N, K / group_size]`, dtype `F16`.
    pub scales: GpuTensor,
    /// Per-group affine offsets ("biases" in MLX terminology — NOT the
    /// linear-layer bias). Shape `[N, K / group_size]`, dtype `F16`.
    pub affine_biases: GpuTensor,
    /// Optional fp linear-layer bias `[N]` (when present in the
    /// safetensors as `<prefix>.bias`; absent on Llama-3.2 family).
    pub linear_bias: Option<GpuTensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub group_size: u32,
    pub bits: u32,
}

impl AffineQuantLinear {
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }
}

/// A linear's declared shape is `[in, out]` (the DSL's `W2<K, N>`).
impl scratchy_tensors::typed::Extents<2> for AffineQuantLinear {
    fn extents(&self) -> [usize; 2] {
        [self.in_features, self.out_features]
    }
}

/// A packed linear's MLX-affine codes: its bits and group.
impl scratchy_tensors::typed::AffineCodes for AffineQuantLinear {
    fn affine_codes(&self) -> (u32, u32) {
        (self.bits, self.group_size)
    }
}

// ---------------------------------------------------------------------------
// AffineQuantEmbedding — MLX-affine int4 quantized token embedding
// ---------------------------------------------------------------------------

/// MLX-affine quantized token-embedding table. Mirrors
/// `AffineQuantLinear` (the quantized Linear) but for an embedding's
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
/// pointer wrapper) as an `AffineQuantLinear`.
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
