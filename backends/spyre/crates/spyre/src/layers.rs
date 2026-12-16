// SPDX-License-Identifier: Apache-2.0
//! Spyre layer runtime surface.
//!
//! Re-exports the backend-neutral layer TYPE DEFINITIONS from `scratchy-layers`,
//! then provides the spyre `*Ops` load traits the `#[forward]`-emitted spyre `load` body calls as
//! `crate::__gpu::layers::…`.
//!
//! Spyre is a HOST backend (fp16) — loading a weight is "read the bytes out of
//! `GpuWeights<SpyreAllocator>` and construct the neutral struct". Every load is
//! therefore allocator-generic: it delegates to the shared neutral free fns in
//! `scratchy_layers::layers` (the same ones every target uses) — no GPU kernels, no
//! stream. A linear or an embedding table is held at its generated storage
//! (`__stored`), loaded through the neutral `scratchy_layers::stored` take.

use anyhow::Result;

use crate::weights::GpuWeights;

// Neutral layer TYPE DEFINITIONS + the shared neutral load free fns. The spyre
// `crate::__gpu::layers::*` field-type surface (RmsNorm, LayerNorm,
// GatedDeltaNetLayer, GpuTensor handles, …) resolves through this
// glob — it formerly lived inline in `lib.rs`, moved here so the whole layer
// surface is in one place, peer to every other target's `layers.rs`.
pub use scratchy_layers::layers::*;

// ---------------------------------------------------------------------------
// RmsNorm — load (keep on-disk dtype, mirroring the GPU target)
// ---------------------------------------------------------------------------

/// Spyre load surface for [`RmsNorm`].
pub trait RmsNormOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self>;
}

impl RmsNormOps for RmsNorm {
    /// Route through `take_keep_dtype` so the on-disk gain dtype (F16 on every
    /// sampled mlx-community / Llama-3.x checkpoint) reaches the host verbatim
    /// — spyre is fp16 like the GPU target, so it mirrors its keep-dtype choice
    /// rather than cuda's load-time bf16 cast. Falls back to the bare `<prefix>`
    /// key (Gemma's per-layer scalar gain ships with no `.weight` suffix).
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self> {
        let weight_name = format!("{prefix}.weight");
        let weight = weights
            .take_keep_dtype(&weight_name)
            .or_else(|_| weights.take_keep_dtype(prefix))?;
        Ok(RmsNorm::new(weight, eps))
    }
}

// ---------------------------------------------------------------------------
// LayerNorm — load
// ---------------------------------------------------------------------------

/// Spyre load surface for [`LayerNorm`].
pub trait LayerNormOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self>;
}

impl LayerNormOps for LayerNorm {
    /// Load `<prefix>.weight` + optional `<prefix>.bias` as 1D tensors.
    fn load(weights: &mut GpuWeights, prefix: &str, eps: f32) -> Result<Self> {
        scratchy_layers::layers::layer_norm_load(weights, prefix, eps)
    }
}

// ---------------------------------------------------------------------------
// GatedDeltaNetLayer — load
// ---------------------------------------------------------------------------

/// Spyre load surface for [`GatedDeltaNetLayer`].
pub trait GatedDeltaNetOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self>;
}

impl GatedDeltaNetOps for GatedDeltaNetLayer {
    /// Load the linear-attn bundle. Tensors keep their on-disk dtype except
    /// `norm.weight` (upcast to f32) — same neutral logic every target's arms
    /// use.
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self> {
        scratchy_layers::layers::gated_delta_net_load(weights, prefix)
    }
}
