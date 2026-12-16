// SPDX-License-Identifier: Apache-2.0
//! Metal-only quantized embedding LOADERS (MLX-affine).
//!
//! The payload TYPE (`AffineQuantEmbedding`) + its
//! pure accessors live in the `scratchy-quantizations` crate. Their `load()`
//! constructors stay here as metal-local extension traits — they `load()` against the neutral
//! [`WeightSource`] seam so they need not name `GpuWeights`.

use anyhow::Result;
use scratchy_layers::Embedding;
use scratchy_quantizations::{AffineQuantEmbedding, affine_dequant_b4_to_dtype};
use scratchy_tensors::{DType, GpuTensor, WeightSource};

use crate::weights::GpuWeights;

// ---------------------------------------------------------------------------
// MLX-affine int4 dequantize-at-load helper (WeightSource-generic, Metal-only)
// ---------------------------------------------------------------------------

/// CPU-dequantize one MLX-affine int4 weight prefix to a dense `[N, K]`
/// `dtype_out` device tensor, through the neutral [`WeightSource`] seam.
///
/// Reads `<prefix>.{weight,scales,biases}` to host (`take_cpu`), validates the
/// layout (`U32` packed weight `[N, K/8]`; `F16`/`BF16` scales/biases
/// `[N, K/group_size]`), runs the pure [`affine_dequant_b4_to_dtype`] math, then
/// `alloc_packed_from_host`s the dense `[N, K]` result. Returns
/// `(weight, n, k)`.
///
/// Uses ONLY the frozen `WeightSource` vocabulary (`take_cpu` +
/// `alloc_packed_from_host`); the dequant arithmetic is byte-for-byte the math
/// that used to live in `GpuWeights::take_affine_dequant_b4_bytes`. NOTE: the
/// `take_cpu` read copies the small packed 4-bit weight (vs the old zero-copy
/// mmap read) — one extra small copy at load, correctness-preserving.
/// Number of u32 columns MLX-affine packing produces for `k` elements at
/// `bits` width: a continuous LSB-first bitstream, `ceil(k * bits / 32)`
/// columns. bits=2 packs 4 codes per byte; bits=3 packs 8 elements per 3
/// bytes (24 bits) — the group is byte-anchored since group_size ∈
/// {32, 64, 128} is a multiple of 8; bits=4 and bits=8 give the familiar
/// `k / (32 / bits)` exact division.
pub(crate) const fn affine_packed_cols(k: usize, bits: u32) -> usize {
    (k * bits as usize).div_ceil(32)
}

fn affine_dequant_b4_bytes<W: WeightSource + ?Sized>(
    weights: &mut W,
    prefix: &str,
    group_size: u32,
    bits: u32,
    dtype_out: DType,
) -> Result<(Vec<u8>, usize, usize)> {
    anyhow::ensure!(
        matches!(bits, 2 | 3 | 4 | 8),
        "affine_dequant_b4: only bits=2, bits=3, bits=4 or bits=8 supported, got bits={bits}"
    );
    anyhow::ensure!(
        matches!(dtype_out, DType::F16 | DType::BF16),
        "affine_dequant_b4: dtype_out must be F16 or BF16, got {dtype_out}"
    );

    let (w_bytes, w_shape, w_dtype) = weights.take_cpu(&format!("{prefix}.weight"))?;
    let (s_bytes, s_shape, s_dtype) = weights.take_cpu(&format!("{prefix}.scales"))?;
    let (b_bytes, b_shape, b_dtype) = weights.take_cpu(&format!("{prefix}.biases"))?;

    anyhow::ensure!(
        w_dtype == DType::U32,
        "affine_dequant_b4: `{prefix}.weight` dtype is {w_dtype} (expected U32)",
    );
    // mlx-community 4bit repos ship scales/biases as either F16
    // (older Llama / Mixtral) or BF16 (newer Qwen3-MoE). Both are
    // 2 bytes per element; the dequant loop decodes the right f16/bf16
    // bit pattern based on the actual dtype.
    anyhow::ensure!(
        matches!(s_dtype, DType::F16 | DType::BF16),
        "affine_dequant_b4: `{prefix}.scales` dtype is {s_dtype} (expected F16 or BF16)",
    );
    anyhow::ensure!(
        b_dtype == s_dtype,
        "affine_dequant_b4: `{prefix}.biases` dtype is {b_dtype} (expected same as scales {s_dtype})",
    );
    anyhow::ensure!(
        w_shape.len() == 2,
        "affine_dequant_b4: packed weight shape rank {} (expected 2)",
        w_shape.len(),
    );

    // Recover K from the packed width. MLX packs a continuous LSB-first
    // bitstream, so packed cols = ceil(K * bits / 32) — with K a multiple of
    // group_size (hence of 32) the division is exact and K = cols * 32 / bits
    // (8 for bits=4 nibbles, 4 for bits=8 bytes, 3-byte groups of 8 for
    // bits=3). The round-trip check below rejects a checkpoint quantized at a
    // different width than this build's preset.
    let packed_cols = w_shape[1];
    let n = w_shape[0];
    let k = packed_cols * 32 / bits as usize;
    anyhow::ensure!(
        packed_cols * 32 % bits as usize == 0 && affine_packed_cols(k, bits) == packed_cols,
        "affine_dequant_b4: packed `.weight` width {packed_cols} is not an exact \
         bits={bits} packing of a K that is a multiple of group_size={group_size}"
    );
    anyhow::ensure!(
        k.is_multiple_of(group_size as usize),
        "affine_dequant_b4: K={k} not divisible by group_size={group_size}"
    );
    anyhow::ensure!(
        s_shape == [n, k / group_size as usize],
        "affine_dequant_b4: scales shape {:?} != [{n}, {}]",
        s_shape,
        k / group_size as usize,
    );
    anyhow::ensure!(
        b_shape == s_shape,
        "affine_dequant_b4: biases shape {:?} != scales shape {:?}",
        b_shape,
        s_shape,
    );

    let out_bytes = affine_dequant_b4_to_dtype(
        &w_bytes, &s_bytes, &b_bytes, n, k, group_size, bits, s_dtype, dtype_out,
    )?;
    Ok((out_bytes, n, k))
}

/// Dequantize one MLX-affine int4 prefix into a dense `[N, K]` device tensor.
/// Wraps [`affine_dequant_b4_bytes`] + `alloc_packed_from_host`.
///
/// `pub` so the cuda-crate `GpuWeights::take_affine_dequant_b4` thin wrapper
/// (used by the metal-cfg `AffineFusedMoELayer` router-gate load, which still
/// names `GpuWeights`) can delegate here through the `WeightSource` seam.
pub fn affine_dequant_b4<W: WeightSource + ?Sized>(
    weights: &mut W,
    prefix: &str,
    group_size: u32,
    bits: u32,
    dtype_out: DType,
) -> Result<GpuTensor> {
    let (out_bytes, n, k) = affine_dequant_b4_bytes(weights, prefix, group_size, bits, dtype_out)?;
    weights.alloc_packed_from_host(&out_bytes, &[n, k], dtype_out)
}

/// Affine `scales` / `biases` the model's quantized kernels cannot read as stored: they read
/// them as the model's `SCALE_DTYPE`, which the generated loader pins
/// (`GpuWeights::set_rmsnorm_scale_dtype`), and bind them uncast.
#[derive(Debug)]
pub enum AffineScaleError {
    Unpinned {
        tensor: String,
    },
    Mismatch {
        tensor: String,
        on_disk: DType,
        compiled: DType,
    },
}

impl std::fmt::Display for AffineScaleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unpinned { tensor } => write!(f, "`{tensor}`: no scale dtype pinned"),
            Self::Mismatch {
                tensor,
                on_disk,
                compiled,
            } => write!(
                f,
                "`{tensor}` is {on_disk:?} on disk; this build's quantized kernels read {compiled:?}"
            ),
        }
    }
}

impl std::error::Error for AffineScaleError {}

/// `name` as stored, refused unless it is the pinned scale dtype ([`AffineScaleError`]).
fn take_affine_scales(weights: &mut GpuWeights, name: String) -> Result<GpuTensor> {
    let Some(compiled) = weights.rmsnorm_scale_dtype() else {
        return Err(AffineScaleError::Unpinned { tensor: name }.into());
    };
    let t = weights.take_keep_dtype(&name)?;
    if t.dtype() != compiled {
        let on_disk = t.dtype();
        return Err(AffineScaleError::Mismatch {
            tensor: name,
            on_disk,
            compiled,
        }
        .into());
    }
    Ok(t)
}

// ---------------------------------------------------------------------------
// AffineQuantEmbedding loader — MLX-affine int4 quantized token embedding
// ---------------------------------------------------------------------------

/// Load extension trait on the neutral [`AffineQuantEmbedding`].
pub trait MetalAffineEmbedOps {
    fn load(weights: &mut GpuWeights, prefix: &str, group_size: u32, bits: u32) -> Result<Self>
    where
        Self: Sized;
}

impl MetalAffineEmbedOps for AffineQuantEmbedding {
    /// Load from `GpuWeights` by prefix. Reads `<prefix>.weight`
    /// (`U32`, `[vocab, ceil(hidden*bits/32)]`), `<prefix>.scales`
    /// (`F16`, `[vocab, hidden / group_size]`), `<prefix>.biases`
    /// (`F16`, same shape).
    ///
    /// `group_size` and `bits` come from the model's
    /// scheme (read at compile time by the macro);
    /// `vocab_size` / `hidden_size` are derived from the weight
    /// tensor's shape.
    fn load(weights: &mut GpuWeights, prefix: &str, group_size: u32, bits: u32) -> Result<Self> {
        let weight = weights.take(&format!("{prefix}.weight"))?;
        // The affine_embed kernel reads scales and biases as the model's
        // `SCALE_DTYPE` and casts to `T_act` in-register. hidden_size is
        // recovered from the packed width via the ceil(K*bits/32) law.
        let scales = take_affine_scales(weights, format!("{prefix}.scales"))?;
        let affine_biases = take_affine_scales(weights, format!("{prefix}.biases"))?;
        let vocab_size = weight.dim(0);
        let hidden_size = weight.dim(1) * 32 / bits as usize;
        Ok(Self {
            weight,
            scales,
            affine_biases,
            vocab_size,
            hidden_size,
            group_size,
            bits,
        })
    }
}

// ---------------------------------------------------------------------------
// MetalEmbeddingOps — metal-only `Embedding` dequant-at-load constructor
// ---------------------------------------------------------------------------

/// Metal-only dequant-at-load constructor on the neutral [`Embedding`] type.
/// Defined + impl'd here (orphan rule) since `Embedding` lives in
/// `scratchy-layers`. Re-exported so any macro-emitted / compiler
/// `Embedding::load_affine_dequant(...)` path-syntax call resolves.
pub trait MetalEmbeddingOps {
    fn load_affine_dequant<W: WeightSource + ?Sized>(
        weights: &mut W,
        prefix: &str,
        group_size: u32,
        bits: u32,
    ) -> Result<Self>
    where
        Self: Sized;
}

impl MetalEmbeddingOps for Embedding {
    /// MLX-affine int4 → BF16 dequantize-at-load (Metal-only).
    ///
    /// For quantized token embeddings the model keeps dense. CPU-dequantizes `<prefix>.{weight,scales,
    /// biases}` via the neutral [`affine_dequant_b4`] helper and wraps the
    /// resulting `[vocab_size, hidden_size]` BF16 tensor in an `Embedding`.
    fn load_affine_dequant<W: WeightSource + ?Sized>(
        weights: &mut W,
        prefix: &str,
        group_size: u32,
        bits: u32,
    ) -> Result<Self> {
        let weight = affine_dequant_b4(weights, prefix, group_size, bits, DType::BF16)?;
        Ok(Self::new(weight))
    }
}
