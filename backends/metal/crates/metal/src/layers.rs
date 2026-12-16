// SPDX-License-Identifier: Apache-2.0
//! Metal layer runtime surface.
//!
//! Re-exports the backend-neutral layer TYPE DEFINITIONS from `scratchy-layers`
//! and provides the metal `*Ops` load traits the `#[forward]`-emitted metal
//! `load` body calls as `crate::__gpu::layers::…`. The neutral load logic is
//! shared from `scratchy_layers::layers` (both backends delegate to it); only
//! the `RmsNorm` keep-dtype load is metal-specific. A linear or an embedding
//! table is held at its generated storage (`__stored`), loaded through the
//! neutral `scratchy_layers::stored` take.

use anyhow::Result;

use crate::weights::GpuWeights;

// Neutral layer types + the shared neutral load free fns.
pub use scratchy_layers::layers::*;

/// Metal load surface for [`RmsNorm`].
pub trait RmsNormOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self>;
}
impl RmsNormOps for RmsNorm<crate::MetalHome> {
    /// Metal: route through `take_keep_dtype` so the on-disk gain dtype (F16 on
    /// every sampled mlx-community / Llama-3.x checkpoint) reaches the device
    /// verbatim — the `<T_act, T_scale>` rmsnorm kernel casts the gain to the
    /// activation dtype in registers (vs cuda's load-time cast to bf16).
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self> {
        let weight_name = format!("{prefix}.weight");
        // The `_s_<scale>_` rmsnorm kernel binds the gain through a
        // `device const T_scale*` whose dtype is fixed at compile time from
        // `W::SCALE_DTYPE` — NOT the on-disk dtype. mlx-community 4bit Llama
        // ships F16 gains (matches the F16 default), but a standard HF bf16
        // checkpoint (e.g. unsloth/Llama-3.2-1B-Instruct) ships BF16 gains;
        // reading those as F16 mis-scales every gain → garbage output. When
        // the model pinned a scale dtype, `take_as_dtype` converts only on a
        // genuine mismatch (the mlx zero-copy path is untouched). A backend
        // that casts the gain at load itself never pins it.
        let weight = match weights.rmsnorm_scale_dtype() {
            Some(dt) => weights
                .take_as_dtype(&weight_name, dt)
                .or_else(|_| weights.take_as_dtype(prefix, dt))?,
            None => weights
                .take_keep_dtype(&weight_name)
                .or_else(|_| weights.take_keep_dtype(prefix))?,
        };
        Ok(RmsNorm::new(weight, eps))
    }
}

/// Metal load surface for [`LayerNorm`].
pub trait LayerNormOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self>;
}
impl LayerNormOps for LayerNorm<crate::MetalHome> {
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self> {
        scratchy_layers::layers::layer_norm_load(weights, prefix, eps)
    }
}

/// Metal load surface for [`GatedDeltaNetLayer`].
pub trait GatedDeltaNetOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self>;
}
impl GatedDeltaNetOps for GatedDeltaNetLayer<crate::MetalHome> {
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self> {
        scratchy_layers::layers::gated_delta_net_load(weights, prefix)
    }
}
