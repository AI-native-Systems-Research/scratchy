// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral model layer TYPE DEFINITIONS + pure accessors.
//!
//! Weights are stored as `GpuTensor` (raw GPU pointers / metadata only). The
//! struct/enum definitions and their *pure* shape/accessor methods live here so
//! every target crate can name them without a circular dependency. The
//! kernel-calling `forward` passes live in the target crates as `*Ops`
//! extension traits; the **backend-neutral** `GpuWeights`-bound `load_*` logic
//! (which names only neutral `GpuWeights` access methods) lives here as shared
//! free fns every target delegates to — only genuinely backend-divergent loads
//! (direct-write packing, the RmsNorm keep-dtype split) stay in the target crates.

use anyhow::Result;
use scratchy_tensors::{DType, DeviceAllocator, GpuTensor};

use crate::weights::GpuWeights;

// ---------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------

/// Dense linear layer: y = x @ W^T + b
///
/// Weight is stored in `[out_features, in_features]` layout (NOT pre-transposed);
/// the GEMM kernel handles the transpose, which is cheaper than a separate copy.
pub struct Linear {
    pub weight: GpuTensor,       // [out_features, in_features]
    pub bias: Option<GpuTensor>, // [out_features]
}

impl Linear {
    /// Create from explicit weight and bias tensors.
    pub fn new(weight: GpuTensor, bias: Option<GpuTensor>) -> Self {
        debug_assert_eq!(weight.ndim(), 2);
        if let Some(ref b) = bias {
            debug_assert_eq!(b.ndim(), 1);
            debug_assert_eq!(b.dim(0), weight.dim(0));
        }
        Self { weight, bias }
    }

    pub fn out_features(&self) -> usize {
        self.weight.dim(0)
    }

    pub fn in_features(&self) -> usize {
        self.weight.dim(1)
    }
}

// ---------------------------------------------------------------------------
// Fp8Linear (FP8 E4M3 quantized)
// ---------------------------------------------------------------------------

/// FP8 (E4M3) quantized linear layer.
///
/// Weights stored as FP8 `[out_features, in_features]` with a per-tensor
/// f32 weight scale on GPU. Activations are dynamically quantized to FP8
/// per-token at runtime (or statically if `input_scale` is provided).
///
/// Forward: quantize(x) → FP8 GEMM → BF16 output.
/// Matches Python vLLM's `Fp8LinearMethod`.
pub struct Fp8Linear {
    /// FP8 E4M3 weights `[out_features, in_features]`.
    pub weight: GpuTensor,
    /// Per-tensor weight scale: single f32 scalar on GPU.
    pub weight_scale: GpuTensor,
    /// Pre-calibrated input scale (static activation quantization).
    /// If `None`, uses dynamic per-token quantization.
    pub input_scale: Option<GpuTensor>,
    /// Optional bias `[out_features]` in output dtype (BF16/F16).
    pub bias: Option<GpuTensor>,
    /// Output dtype (BF16 or F16) — determines GEMM output and bias dtype.
    pub output_dtype: DType,
}

impl Fp8Linear {
    pub fn out_features(&self) -> usize {
        self.weight.dim(0)
    }

    pub fn in_features(&self) -> usize {
        self.weight.dim(1)
    }
}

/// A linear's declared shape is `[in, out]` (the DSL's `W2<K, N>`).
impl scratchy_tensors::typed::Extents<2> for Linear {
    fn extents(&self) -> [usize; 2] {
        [self.in_features(), self.out_features()]
    }
}

/// A recurrent mixer's roles' extents, read off its tensors: the conv's `[channels, taps]` (its
/// on-disk singleton dim dropped, as the kernels drop it), and each vector's length. A role of a
/// mixer kind it does not hold (a GDN's conv bias or `D`, any expert role) is `None`.
impl scratchy_tensors::typed::RoleExtents for GatedDeltaNetLayer {
    fn role_extents(&self, role: scratchy_tensors::bundle_roles::BundleRole) -> Option<Vec<usize>> {
        use scratchy_tensors::bundle_roles::BundleRole as R;
        let vector = |t: &GpuTensor| vec![t.numel()];
        match role {
            R::Conv => {
                let shape = self.conv1d.shape();
                let channels = *shape.first()? as usize;
                Some(vec![channels, self.conv1d.numel() / channels.max(1)])
            }
            R::ConvBias => self.conv_bias.as_ref().map(vector),
            R::ALog => Some(vector(&self.a_log)),
            R::DtBias => Some(vector(&self.dt_bias)),
            R::D => self.d.as_ref().map(vector),
            R::Norm => Some(vector(&self.norm)),
            R::Router
            | R::GptOssRouter
            | R::RouterBias
            | R::Correction
            | R::Gate
            | R::Up
            | R::Down
            | R::GateBias
            | R::UpBias
            | R::DownBias
            | R::SharedGate
            | R::SharedUp
            | R::SharedDown
            | R::SharedScale
            | R::Proj
            | R::Scale
            | R::PerExpertScale => None,
        }
    }
}

/// An embedding's declared shape is its table's, `[vocab, hidden]`.
impl scratchy_tensors::typed::Extents<2> for Embedding {
    fn extents(&self) -> [usize; 2] {
        [self.vocab_size(), self.hidden_size()]
    }
}

impl scratchy_tensors::typed::Extents<1> for RmsNorm {
    fn extents(&self) -> [usize; 1] {
        [self.hidden_size()]
    }
}

/// A LayerNorm's declared shape is its width: its weight's, which its bias (when it has one) is
/// too — a bias of another width has no width (zero, which no declared shape is).
impl scratchy_tensors::typed::Extents<1> for LayerNorm {
    fn extents(&self) -> [usize; 1] {
        let width = self.weight.numel();
        match self.bias {
            Some(bias) if bias.numel() != width => [0],
            _ => [width],
        }
    }
}

// ---------------------------------------------------------------------------
// Fp8BlockLinear (FP8 E4M3 with per-block scales, e.g. DeepSeek-V3)
// ---------------------------------------------------------------------------

/// FP8 block-quantized linear layer with per-block weight scales.
///
/// Weights are stored as FP8 `[out_features, in_features]` with per-block
/// scales `[ceil(N/block_n), ceil(K/block_k)]`.
///
/// Matches Python vLLM's `Fp8LinearMethod` with `weight_block_size`.
pub struct Fp8BlockLinear {
    /// FP8 E4M3 weights `[out_features, in_features]`.
    pub weight: GpuTensor,
    /// Per-block weight scale inverse: `[ceil(N/block_n), ceil(K/block_k)]` f32.
    pub weight_scale_inv: GpuTensor,
    /// Block quantization block size `[block_n, block_k]`.
    pub block_size: [usize; 2],
    /// Optional bias `[out_features]`.
    pub bias: Option<GpuTensor>,
    /// Output dtype (BF16 or F16).
    pub output_dtype: DType,
}

impl Fp8BlockLinear {
    pub fn out_features(&self) -> usize {
        self.weight.dim(0)
    }

    pub fn in_features(&self) -> usize {
        self.weight.dim(1)
    }
}

// ---------------------------------------------------------------------------
// Fp8AnyLinear (per-tensor / per-channel `Fp8Linear` ⨁ blockwise `Fp8BlockLinear`)
// ---------------------------------------------------------------------------

/// Storage-uniform wrapper around the two FP8 linear variants. Lets
/// the codegen pick a single `weight_fn` Rust type for FP8 GEMM Impls
/// — every claim of an FP8 Impl in a model's Weights struct holds an
/// `Fp8AnyLinear`, regardless of whether that specific tile's
/// `quantization_config` declared per-tensor / per-channel scales
/// (`Std`) or per-block scales (`Block`).
///
/// `forward` matches both inner `forward`s' signature, so the
/// per-arch interpreter arm calls `(weight_fn)(wm, layer).forward(..)`
/// without caring which variant is inside.
pub enum Fp8AnyLinear {
    Std(Fp8Linear),
    Block(Fp8BlockLinear),
}

/// An fp8 linear's declared shape is `[in, out]` (the DSL's `W2<K, N>`), whichever scale layout
/// it holds: its handle is the dense rank-2 one, since it carries no MLX-affine codes.
impl scratchy_tensors::typed::Extents<2> for Fp8AnyLinear {
    fn extents(&self) -> [usize; 2] {
        [self.in_features(), self.out_features()]
    }
}

impl Fp8AnyLinear {
    pub fn out_features(&self) -> usize {
        match self {
            Self::Std(l) => l.out_features(),
            Self::Block(l) => l.out_features(),
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::Std(l) => l.in_features(),
            Self::Block(l) => l.in_features(),
        }
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

/// Token embedding lookup table.
///
/// Weight shape: `[vocab_size, hidden_size]`.
/// Forward gathers rows by token IDs.
pub struct Embedding {
    pub weight: GpuTensor, // [vocab_size, hidden_size]
}

impl Embedding {
    pub fn new(weight: GpuTensor) -> Self {
        debug_assert_eq!(weight.ndim(), 2);
        Self { weight }
    }

    pub fn vocab_size(&self) -> usize {
        self.weight.dim(0)
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(1)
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
pub struct RmsNorm {
    pub weight: GpuTensor, // [hidden_size]
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(weight: GpuTensor, eps: f32) -> Self {
        debug_assert_eq!(weight.ndim(), 1);
        Self { weight, eps }
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(0)
    }
}

/// Standard LayerNorm with weight and optional bias.
///
/// Computes: `(x - mean) / sqrt(var + eps) * weight + bias`
pub struct LayerNorm {
    pub weight: GpuTensor,       // [hidden_size]
    pub bias: Option<GpuTensor>, // [hidden_size] or None
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(weight: GpuTensor, bias: Option<GpuTensor>, eps: f32) -> Self {
        debug_assert_eq!(weight.ndim(), 1);
        if let Some(ref b) = bias {
            debug_assert_eq!(b.ndim(), 1);
            debug_assert_eq!(b.dim(0), weight.dim(0));
        }
        Self { weight, bias, eps }
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(0)
    }
}

// ---------------------------------------------------------------------------
// CohereLayerNorm
// ---------------------------------------------------------------------------

/// Cohere LayerNorm: full LayerNorm with mean subtraction, weight only (no bias).
///
/// `y = weight * (x - mean(x)) / sqrt(var(x) + eps)`
///
/// Used by Command R (CohereForCausalLM).
/// Weight shape: `[hidden_size]`.
pub struct CohereLayerNorm {
    pub weight: GpuTensor, // [hidden_size]
    pub eps: f32,
}

impl CohereLayerNorm {
    pub fn new(weight: GpuTensor, eps: f32) -> Self {
        debug_assert_eq!(weight.ndim(), 1);
        Self { weight, eps }
    }

    pub fn hidden_size(&self) -> usize {
        self.weight.dim(0)
    }
}

// ---------------------------------------------------------------------------
// LayerNormBias — standard PyTorch nn.LayerNorm
// ---------------------------------------------------------------------------

/// Standard `nn.LayerNorm` with both affine weight AND bias.
///
/// `y = weight * (x - mean(x)) / sqrt(var(x) + eps) + bias`
///
/// Used by every CLIP/ViT-style vision tower (Qwen2-VL, Qwen2.5-VL,
/// SigLIP, BERT, …) where the layer-norm sites carry both gamma and
/// beta. Sibling of [`CohereLayerNorm`] (which is bias-free).
pub struct LayerNormBias {
    pub weight: GpuTensor, // [hidden]
    pub bias: GpuTensor,   // [hidden]
    pub eps: f32,
}

impl LayerNormBias {
    pub fn new(weight: GpuTensor, bias: GpuTensor, eps: f32) -> Self {
        debug_assert_eq!(weight.ndim(), 1);
        debug_assert_eq!(bias.ndim(), 1);
        debug_assert_eq!(weight.dim(0), bias.dim(0));
        Self { weight, bias, eps }
    }
}

// ---------------------------------------------------------------------------
// GatedDeltaNetLayer
// ---------------------------------------------------------------------------

/// Per-layer weight bundle for a recurrent mixer of a hybrid model: a
/// Gated-DeltaNet (linear-attention) layer (Qwen3.5 / Qwen3-Next) or a
/// Mamba-2 layer (Nemotron-H). The non-projection weights the mixer op
/// consumes; the in/out projections are plain `gemm`s in the DSL (so
/// quantization applies to them normally) and are NOT part of this bundle.
///
/// Both mixers run a causal depthwise conv, a softplus(`dt_bias`)-gated decay
/// of base `-exp(A_log)` and a gated RMSNorm over the same one-slot-per-
/// sequence state; Mamba-2 adds the conv bias and the `D` skip.
///
/// Tensors are kept in their on-disk dtype unless a kernel binds them `float`
/// (see [`gated_delta_net_load`]). This mirrors the `DeepSeekV2MoELayer`
/// typed-bundle pattern: one DSL weight accessor (`linear_attn[layer]`,
/// `mamba[layer]`) resolves to one of these via `required_weights`.
pub struct GatedDeltaNetLayer {
    /// Causal depthwise conv1d weight. HF on-disk shape `[conv_dim, 1, kernel]`
    /// (mlx: `[conv_dim, kernel, 1]` — the same elements in the same order;
    /// the singleton dim is dropped at use → `[conv_dim, kernel]`).
    pub conv1d: GpuTensor,
    /// Causal conv1d bias `[conv_dim]` — Mamba-2 (`use_conv_bias`); GDN has none.
    pub conv_bias: Option<GpuTensor>,
    /// Per-value-head log-decay base `A_log`, shape `[num_v_heads]`.
    pub a_log: GpuTensor,
    /// Per-value-head softplus bias `dt_bias`, shape `[num_v_heads]`.
    pub dt_bias: GpuTensor,
    /// Per-head skip `D` `[num_heads]` (f32) — Mamba-2; GDN has none.
    pub d: Option<GpuTensor>,
    /// Gated-RMSNorm weight: `[head_v_dim]` for GDN (norm per value head),
    /// `[d_inner]` for Mamba-2 (norm per group of `d_inner / n_groups`).
    pub norm: GpuTensor,
}

// ---------------------------------------------------------------------------
// Neutral load helpers
// ---------------------------------------------------------------------------
//
// Backend-agnostic weight-load logic shared by both targets' `*Ops` trait
// impls. They name only the neutral `GpuWeights<A>` access methods, so the
// load logic lives once here instead of being copied into each target crate.
// Genuinely-divergent loads (direct-write packing, the RmsNorm
// keep-dtype split) stay in the target crates.

/// Packed-source fallback: when `{prefix}.weight` is missing, detect the
/// packed-source convention (`qkv_proj` / `gate_up_proj`) by `prefix`'s last
/// segment and synthesize even row-wise per-slice entries before the take.
pub fn try_synthesize_packed_slice<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
) -> Result<()> {
    let (parent, suffix) = match prefix.rsplit_once('.') {
        Some(split) => split,
        None => return Ok(()),
    };
    let (packed_suffix, targets): (&str, &[&str]) = match suffix {
        "q_proj" | "k_proj" | "v_proj" => ("qkv_proj", &["q_proj", "k_proj", "v_proj"]),
        "gate_proj" | "up_proj" => ("gate_up_proj", &["gate_proj", "up_proj"]),
        _ => return Ok(()),
    };
    let packed_prefix = format!("{parent}.{packed_suffix}");
    weights.synthesize_packed_row_split(&packed_prefix, targets)?;
    Ok(())
}

/// Load a dense [`Linear`] by prefix (with packed-source fallback + bias).
pub fn linear_load<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
) -> Result<Linear> {
    let weight_name = format!("{prefix}.weight");
    let bias_name = format!("{prefix}.bias");

    if !weights.contains(&weight_name) {
        try_synthesize_packed_slice(weights, prefix)?;
    }

    let weight = weights.take(&weight_name)?;
    let bias = if weights.contains(&bias_name) {
        Some(weights.take(&bias_name)?)
    } else {
        None
    };
    Ok(Linear::new(weight, bias))
}

/// Load an `nn.Parameter`-style weight by its verbatim safetensors key (no
/// `.weight`/`.bias` suffix). Transposes the matmul-natural `[K, N]` on-disk
/// layout to the gemm `[N, K]` convention. No bias.
pub fn linear_load_raw<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    key: &str,
) -> Result<Linear> {
    weights.transpose_2d_in_place(key)?;
    let weight = weights.take(key)?;
    Ok(Linear::new(weight, None))
}

/// Load an [`Embedding`] table by prefix.
pub fn embedding_load<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
) -> Result<Embedding> {
    let weight_name = format!("{prefix}.weight");
    let weight = weights.take(&weight_name)?;
    Ok(Embedding::new(weight))
}

/// Load a [`LayerNorm`] by prefix (bias if present).
pub fn layer_norm_load<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
    eps: f32,
) -> Result<LayerNorm> {
    let weight = weights.take(&format!("{prefix}.weight"))?;
    let bias_name = format!("{prefix}.bias");
    let bias = if weights.contains(&bias_name) {
        Some(weights.take(&bias_name)?)
    } else {
        None
    };
    Ok(LayerNorm::new(weight, bias, eps))
}

/// Load a [`GatedDeltaNetLayer`] by mixer prefix. `A_log`, `D` and
/// `norm.weight` are upcast to f32 because the kernels bind them as `float*`
/// (Python `.float()`s A_log at use). A bf16-only repack (mlx OptiQ ships the
/// WHOLE checkpoint bf16, no fp32) would otherwise have the kernel read 2-byte
/// bf16 as 4-byte f32 → garbage A_log → `exp()` overflow → NaN gate → NaN'd
/// state. Older fp32-A_log repacks (e.g. the uniform 4bit checkpoint)
/// round-trip through f32 unchanged. `dt_bias` and the conv weight/bias keep
/// their on-disk dtype — their kernel params are model-dtype `T*`. The conv
/// bias and `D` are present on a Mamba-2 mixer only. Every tensor's name is
/// the bundle table's (`scratchy_tensors::bundle_roles`).
pub fn gated_delta_net_load<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
) -> Result<GatedDeltaNetLayer> {
    use scratchy_tensors::bundle_roles::{BundleRole as R, const_leaf};
    const CONV: &str = const_leaf(R::Conv);
    const CONV_BIAS: &str = const_leaf(R::ConvBias);
    const A_LOG: &str = const_leaf(R::ALog);
    const D: &str = const_leaf(R::D);
    const DT_BIAS: &str = const_leaf(R::DtBias);
    const NORM: &str = const_leaf(R::Norm);
    let conv_bias = format!("{prefix}.{CONV_BIAS}");
    let d = format!("{prefix}.{D}");
    Ok(GatedDeltaNetLayer {
        conv1d: weights.take_keep_dtype(&format!("{prefix}.{CONV}.weight"))?,
        conv_bias: if weights.contains(&conv_bias) {
            Some(weights.take_keep_dtype(&conv_bias)?)
        } else {
            None
        },
        a_log: weights.take_as_f32(&format!("{prefix}.{A_LOG}"))?,
        dt_bias: weights.take_keep_dtype(&format!("{prefix}.{DT_BIAS}"))?,
        d: if weights.contains(&d) {
            Some(weights.take_as_f32(&d)?)
        } else {
            None
        },
        norm: weights.take_as_f32(&format!("{prefix}.{NORM}"))?,
    })
}

/// Validate a `load_dense_concat_packed` prefix set: synthesize missing
/// per-slice entries, then check every `{p}.weight` is rank-2 with a uniform
/// `in_features` (`hidden`) and `dtype`. Returns
/// `(total_out_features, hidden, dtype, total_bytes)` for the packed buffer.
/// The neutral preamble shared by both backends' direct-pack loaders (only the
/// per-tensor byte-copy into the packed buffer differs, e.g. a
/// target's direct write into device memory).
pub fn concat_packed_plan<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefixes: &[&str],
) -> Result<(usize, usize, DType, usize)> {
    if prefixes.is_empty() {
        anyhow::bail!("load_dense_concat_packed: empty prefix list");
    }
    for p in prefixes {
        if !weights.contains(&format!("{p}.weight")) {
            try_synthesize_packed_slice(weights, p)?;
        }
    }
    let mut shapes_dtypes: Vec<(Vec<usize>, DType)> = Vec::with_capacity(prefixes.len());
    for p in prefixes {
        let weight_name = format!("{p}.weight");
        let (shape, dtype) = weights
            .tensor_info(&weight_name)
            .ok_or_else(|| anyhow::anyhow!("weight not found: {weight_name}"))?;
        anyhow::ensure!(
            shape.len() == 2,
            "load_dense_concat_packed: `{weight_name}` has rank {}, expected 2",
            shape.len(),
        );
        shapes_dtypes.push((shape.to_vec(), dtype));
    }
    let hidden = shapes_dtypes[0].0[1];
    let dtype = shapes_dtypes[0].1;
    for (i, (shape, dt)) in shapes_dtypes.iter().enumerate() {
        anyhow::ensure!(
            shape[1] == hidden,
            "load_dense_concat_packed: `{}` has in_features {}, expected {}",
            prefixes[i],
            shape[1],
            hidden,
        );
        anyhow::ensure!(
            *dt == dtype,
            "load_dense_concat_packed: `{}` has dtype {:?}, expected {:?}",
            prefixes[i],
            dt,
            dtype,
        );
    }
    let total_out: usize = shapes_dtypes.iter().map(|(s, _)| s[0]).sum();
    let total_bytes = total_out * hidden * dtype.size_bytes();
    Ok((total_out, hidden, dtype, total_bytes))
}

/// Load + pack the all-or-none biases for a `load_dense_concat_packed` set.
/// Returns `None` when no prefix carries a bias; errors if some-but-not-all do.
pub fn concat_packed_bias<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefixes: &[&str],
    dtype: DType,
) -> Result<Option<GpuTensor>> {
    let bias_names: Vec<String> = prefixes.iter().map(|p| format!("{p}.bias")).collect();
    let any_bias = bias_names.iter().any(|n| weights.contains(n));
    let all_bias = bias_names.iter().all(|n| weights.contains(n));
    anyhow::ensure!(
        !any_bias || all_bias,
        "load_dense_concat_packed: inconsistent biases across prefixes {:?}",
        prefixes,
    );
    if !all_bias {
        return Ok(None);
    }
    let mut bias_bytes: Vec<u8> = Vec::new();
    let mut total_bias_elems: usize = 0;
    for bn in &bias_names {
        let (data, shape, bdt) = weights.take_cpu(bn)?;
        anyhow::ensure!(
            bdt == dtype,
            "load_dense_concat_packed: bias `{bn}` dtype {:?} != weight dtype {:?}",
            bdt,
            dtype,
        );
        total_bias_elems += shape.iter().product::<usize>();
        bias_bytes.extend_from_slice(&data);
    }
    Ok(Some(weights.alloc_packed_from_host(
        &bias_bytes,
        &[total_bias_elems],
        dtype,
    )?))
}
