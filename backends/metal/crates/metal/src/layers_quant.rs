// SPDX-License-Identifier: Apache-2.0
//! Metal-only MLX-affine dequantize-at-load, through the neutral [`WeightSource`] seam: the
//! routers an MoE layer reads dense (`take_affine_dequant_b4`).

use anyhow::Result;
use scratchy_quantizations::affine_dequant_b4_to_dtype;
use scratchy_tensors::{DType, GpuTensor, WeightSource};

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
