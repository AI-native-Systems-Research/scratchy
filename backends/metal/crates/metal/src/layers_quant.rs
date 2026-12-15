// SPDX-License-Identifier: Apache-2.0
//! Metal-only quantized linear / embedding LOADERS (MLX-affine).
//!
//! The payload TYPES (`AffineQuantLinear` / `AffineQuantEmbedding`) + their
//! pure accessors live in the `scratchy-quantizations` crate. Their `load()`
//! constructors stay here as metal-local extension traits — they `load()` against the neutral
//! [`WeightSource`] seam so they need not name `GpuWeights`.

use anyhow::Result;
use scratchy_layers::Embedding;
use scratchy_quantizations::{AffineQuantEmbedding, AffineQuantLinear, affine_dequant_b4_to_dtype};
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

// ---------------------------------------------------------------------------
// AffineQuantLinear loader (MLX-native int4 affine — Metal-only)
// ---------------------------------------------------------------------------

/// Load extension trait on the neutral [`AffineQuantLinear`]. Defined +
/// impl'd here (orphan rule) since the type lives in `scratchy-layers`.
pub trait MetalAffineQuantOps {
    fn load(
        weights: &mut GpuWeights,
        prefix: &str,
        group_size: u32,
        bits: u32,
        expected_in_features: u32,
    ) -> Result<Self>
    where
        Self: Sized;

    /// One projection of several on-disk projections' rows, in order, still packed: Splash's
    /// fused QKV (`runtime/model/DraftCheckpoint.cpp`, `Builder::projection` over q, k and v).
    fn load_rows_concat(
        weights: &mut GpuWeights,
        prefixes: &[&str],
        group_size: u32,
        bits: u32,
        expected_in_features: u32,
    ) -> Result<Self>
    where
        Self: Sized;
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

impl MetalAffineQuantOps for AffineQuantLinear {
    /// Load from `GpuWeights` by prefix. Reads `<prefix>.weight`
    /// (`U32`, `[N, ceil(K*bits/32)]`), `<prefix>.scales` (`F16`,
    /// `[N, K/group_size]`), `<prefix>.biases` (`F16`, same shape),
    /// and optional `<prefix>.bias` (model dtype, `[N]`).
    ///
    /// `group_size` and `bits` come from the model's
    /// `quantization_config` (parsed at compile time by the macro);
    /// `in_features` / `out_features` are derived from the weight
    /// tensor's shape, then aligned against `expected_in_features` (K
    /// from the arch manifest) so a checkpoint quantized at different
    /// bits/group_size than this build's preset is rejected rather than
    /// silently mis-shaped.
    fn load(
        weights: &mut GpuWeights,
        prefix: &str,
        group_size: u32,
        bits: u32,
        expected_in_features: u32,
    ) -> Result<Self> {
        // A per-head matmul's blocks (`[heads, out, packed]`, MLX's `MultiLinear`) load as one
        // linear of every head's rows in order: an affine group runs along K, so each row
        // dequantizes from its own codes, scale and bias wherever it sits.
        let rows = |t: GpuTensor| match t.ndim() {
            3 => {
                let (banks, out, cols) = (t.dim(0), t.dim(1), t.dim(2));
                t.reshape(&[banks * out, cols])
            }
            _ => t,
        };
        let weight = rows(weights.take(&format!("{prefix}.weight"))?);
        // The qmv / qmm_t / qvm / qmm_n kernels read scales and biases as
        // the model's `SCALE_DTYPE` and cast to `T_act` in-register. Here the
        // weight stays packed: in_features is recovered from the packed width
        // via the ceil(K*bits/32) law (exact when K is a multiple of
        // group_size; the round-trip check rejects a checkpoint quantized at
        // a different width than this build's preset).
        let scales = rows(take_affine_scales(weights, format!("{prefix}.scales"))?);
        let affine_biases = rows(take_affine_scales(weights, format!("{prefix}.biases"))?);
        let bias_name = format!("{prefix}.bias");
        let linear_bias = if weights.contains(&bias_name) {
            Some(weights.take(&bias_name)?)
        } else {
            None
        };
        let packed_cols = weight.dim(1);
        let out_features = weight.dim(0);
        let in_features = packed_cols * 32 / bits as usize;
        let pack_factor = 32f64 / bits as f64;
        // Alignment check: the on-disk packed `.weight` must be an exact
        // bits-packing of the compiled `bits`. If it isn't, the checkpoint is
        // quantized at a different bit-width than this build's quantization
        // preset — reject it instead of running the qmv kernel against a
        // mis-derived in_features (silent garbage).
        anyhow::ensure!(
            packed_cols * 32 % bits as usize == 0
                && affine_packed_cols(in_features, bits) == packed_cols,
            "affine quant checkpoint/preset mismatch at `{prefix}`: packed `.weight` is \
             [{out_features}, {packed_cols}], implying in_features={in_features} at bits={bits} \
             (pack_factor={pack_factor}); this build expects in_features={expected_in_features}. \
             The checkpoint is quantized at a different bit-width than this build's preset.",
        );
        anyhow::ensure!(
            in_features == expected_in_features as usize,
            "affine quant checkpoint/preset mismatch at `{prefix}`: packed `.weight` implies \
             in_features={in_features} at bits={bits}, but this build expects \
             in_features={expected_in_features}",
        );
        Ok(Self {
            weight,
            scales,
            affine_biases,
            linear_bias,
            in_features,
            out_features,
            group_size,
            bits,
        })
    }

    /// Each prefix's packed rows, scales and biases appended along dim 0: an MLX-affine group
    /// runs along K, so a row dequantizes from its own codes, scale and bias wherever it sits,
    /// and the fused projection's rows are its parts' rows in order. A part's linear bias is
    /// refused, not dropped. A part stays in the store: another fused projection may pack it too.
    fn load_rows_concat(
        weights: &mut GpuWeights,
        prefixes: &[&str],
        group_size: u32,
        bits: u32,
        expected_in_features: u32,
    ) -> Result<Self> {
        anyhow::ensure!(
            !prefixes.is_empty(),
            "AffineQuantLinear::load_rows_concat: empty prefix list"
        );
        let compiled = weights
            .rmsnorm_scale_dtype()
            .ok_or_else(|| AffineScaleError::Unpinned {
                tensor: format!("{}.scales", prefixes[0]),
            })?;
        let (mut codes, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
        let mut out_features = 0usize;
        let mut widths: Option<(usize, usize)> = None;
        for prefix in prefixes {
            anyhow::ensure!(
                !weights.contains(&format!("{prefix}.bias")),
                "affine rows concat: `{prefix}.bias` present — a fused projection carries no bias"
            );
            let (w, w_shape, w_dtype) = weights.copy_cpu(&format!("{prefix}.weight"))?;
            let (s, s_shape, s_dtype) = weights.copy_cpu(&format!("{prefix}.scales"))?;
            let (b, b_shape, b_dtype) = weights.copy_cpu(&format!("{prefix}.biases"))?;
            anyhow::ensure!(
                w_dtype == DType::U32 && w_shape.len() == 2,
                "affine rows concat: `{prefix}.weight` is {w_dtype} {w_shape:?} (expected U32 rank 2)"
            );
            for (name, dtype) in [("scales", s_dtype), ("biases", b_dtype)] {
                if dtype != compiled {
                    return Err(AffineScaleError::Mismatch {
                        tensor: format!("{prefix}.{name}"),
                        on_disk: dtype,
                        compiled,
                    }
                    .into());
                }
            }
            let (rows, packed_cols) = (w_shape[0], w_shape[1]);
            let in_features = packed_cols * 32 / bits as usize;
            anyhow::ensure!(
                affine_packed_cols(in_features, bits) == packed_cols
                    && in_features == expected_in_features as usize,
                "affine rows concat: `{prefix}.weight` [{rows}, {packed_cols}] is not a bits={bits} \
                 packing of in_features={expected_in_features}"
            );
            let groups = in_features / group_size as usize;
            anyhow::ensure!(
                s_shape == [rows, groups] && b_shape == s_shape,
                "affine rows concat: `{prefix}` scales {s_shape:?} / biases {b_shape:?} are not \
                 [{rows}, {groups}]"
            );
            match widths {
                Some(w) => anyhow::ensure!(
                    w == (packed_cols, groups),
                    "affine rows concat: `{prefix}` row width differs from the first part's"
                ),
                None => widths = Some((packed_cols, groups)),
            }
            codes.extend_from_slice(&w);
            scales.extend_from_slice(&s);
            biases.extend_from_slice(&b);
            out_features += rows;
        }
        let (packed_cols, groups) = widths.expect("at least one prefix");
        let weight =
            weights.alloc_packed_from_host(&codes, &[out_features, packed_cols], DType::U32)?;
        let scales = weights.alloc_packed_from_host(&scales, &[out_features, groups], compiled)?;
        let affine_biases =
            weights.alloc_packed_from_host(&biases, &[out_features, groups], compiled)?;
        Ok(Self {
            weight,
            scales,
            affine_biases,
            linear_bias: None,
            in_features: expected_in_features as usize,
            out_features,
            group_size,
            bits,
        })
    }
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
    /// `quantization_config` (parsed at compile time by the macro);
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
