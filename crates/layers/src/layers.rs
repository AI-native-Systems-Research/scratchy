// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral model layer TYPE DEFINITIONS + pure accessors.
//!
//! Weights are stored as `GpuTensor<H>` (raw GPU pointers / metadata, placed at the loading
//! allocator's home `H`). The
//! struct/enum definitions and their *pure* shape/accessor methods live here so
//! every target crate can name them without a circular dependency. The
//! kernel-calling `forward` passes live in the target crates as `*Ops`
//! extension traits; the **backend-neutral** `GpuWeights`-bound `load_*` logic
//! (which names only neutral `GpuWeights` access methods) lives here as shared
//! free fns every target delegates to — only a genuinely backend-divergent load
//! (the RmsNorm keep-dtype split) stays in its target crate. A linear or an embedding table is
//! held at its storage, generated per model (`__stored`).

use anyhow::Result;
use scratchy_tensors::{DeviceAllocator, GpuTensor, Home, Unplaced};

use crate::weights::GpuWeights;

/// A recurrent mixer's roles' extents, read off its tensors: the conv's `[channels, taps]` (its
/// on-disk singleton dim dropped, as the kernels drop it), and each vector's length. A role of a
/// mixer kind it does not hold (a GDN's conv bias or `D`, any expert role) is `None`.
impl<H: Home> scratchy_tensors::typed::RoleExtents for GatedDeltaNetLayer<H> {
    fn role_extents(&self, role: scratchy_tensors::bundle_roles::BundleRole) -> Option<Vec<usize>> {
        use scratchy_tensors::bundle_roles::BundleRole as R;
        let vector = |t: &GpuTensor<H>| vec![t.numel()];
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
            | R::CorrectedRouter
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

impl<H: Home> scratchy_tensors::typed::Extents<1> for RmsNorm<H> {
    fn extents(&self) -> [usize; 1] {
        [self.hidden_size()]
    }
}

/// A LayerNorm's declared shape is its width: its weight's, which its bias (when it has one) is
/// too — a bias of another width has no width (zero, which no declared shape is).
impl<H: Home> scratchy_tensors::typed::Extents<1> for LayerNorm<H> {
    fn extents(&self) -> [usize; 1] {
        let width = self.weight.numel();
        match self.bias {
            Some(bias) if bias.numel() != width => [0],
            _ => [width],
        }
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

/// Standard LayerNorm with weight and optional bias.
///
/// Computes: `(x - mean) / sqrt(var + eps) * weight + bias`
pub struct LayerNorm<H: Home = Unplaced> {
    pub weight: GpuTensor<H>,       // [hidden_size]
    pub bias: Option<GpuTensor<H>>, // [hidden_size] or None
    pub eps: f32,
}

impl<H: Home> LayerNorm<H> {
    pub fn new(weight: GpuTensor<H>, bias: Option<GpuTensor<H>>, eps: f32) -> Self {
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
pub struct CohereLayerNorm<H: Home = Unplaced> {
    pub weight: GpuTensor<H>, // [hidden_size]
    pub eps: f32,
}

impl<H: Home> CohereLayerNorm<H> {
    pub fn new(weight: GpuTensor<H>, eps: f32) -> Self {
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
pub struct LayerNormBias<H: Home = Unplaced> {
    pub weight: GpuTensor<H>, // [hidden]
    pub bias: GpuTensor<H>,   // [hidden]
    pub eps: f32,
}

impl<H: Home> LayerNormBias<H> {
    pub fn new(weight: GpuTensor<H>, bias: GpuTensor<H>, eps: f32) -> Self {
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
/// (see [`gated_delta_net_load`]). One DSL weight accessor (`linear_attn[layer]`,
/// `mamba[layer]`) resolves to one of these via `required_weights`.
pub struct GatedDeltaNetLayer<H: Home = Unplaced> {
    /// Causal depthwise conv1d weight. HF on-disk shape `[conv_dim, 1, kernel]`
    /// (mlx: `[conv_dim, kernel, 1]` — the same elements in the same order;
    /// the singleton dim is dropped at use → `[conv_dim, kernel]`).
    pub conv1d: GpuTensor<H>,
    /// Causal conv1d bias `[conv_dim]` — Mamba-2 (`use_conv_bias`); GDN has none.
    pub conv_bias: Option<GpuTensor<H>>,
    /// Per-value-head log-decay base `A_log`, shape `[num_v_heads]`.
    pub a_log: GpuTensor<H>,
    /// Per-value-head softplus bias `dt_bias`, shape `[num_v_heads]`.
    pub dt_bias: GpuTensor<H>,
    /// Per-head skip `D` `[num_heads]` (f32) — Mamba-2; GDN has none.
    pub d: Option<GpuTensor<H>>,
    /// Gated-RMSNorm weight: `[head_v_dim]` for GDN (norm per value head),
    /// `[d_inner]` for Mamba-2 (norm per group of `d_inner / n_groups`).
    pub norm: GpuTensor<H>,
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

/// Load a [`LayerNorm`] by prefix (bias if present).
pub fn layer_norm_load<A: DeviceAllocator>(
    weights: &mut GpuWeights<A>,
    prefix: &str,
    eps: f32,
) -> Result<LayerNorm<A::Home>> {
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
) -> Result<GatedDeltaNetLayer<A::Home>> {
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
