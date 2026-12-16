// SPDX-License-Identifier: Apache-2.0
//! Spyre layered-load helper surface.
//!
//! The forward-compiler macro emits `crate::__gpu::load_layered_*` per layered
//! accessor. The fully-neutral loaders (every per-item load is a neutral free
//! fn) are shared from `scratchy_layers::loaders`; this module supplies the
//! spyre-divergent one — the `RmsNorm` keep-dtype load — calling the spyre `*Ops` load
//! traits in `crate::layers`.
//!
//! Spyre is a HOST backend (fp16), so these helpers are allocator-generic over
//! `A: DeviceAllocator` (the host `SpyreAllocator` is the concrete `A`), exactly
//! like the neutral `scratchy_layers::loaders`. RmsNorm mirrors the GPU target's
//! keep-dtype choice (spyre is fp16 like it).

use anyhow::Result;
use scratchy_tensors::{layer_weight_path_with_root, vision_block_weight_path};

use crate::layers::{RmsNorm, RmsNormOps};
use crate::weights::GpuWeights;

// Fully-neutral layered loaders shared from scratchy-layers (every backend).
pub use scratchy_layers::loaders::{load_layered_layer_norm, load_layered_layer_norm_vision};

/// Spyre-divergent layered RMSNorm load: `RmsNorm::load` routes through
/// `take_keep_dtype` so the on-disk gain dtype reaches the host verbatim
/// (mirroring the GPU target — spyre is fp16; the cuda variant load-time-casts to bf16),
/// so it cannot be neutral.
pub fn load_layered_rms_norm(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffix: &str,
    eps: f32,
) -> Result<Vec<RmsNorm>> {
    (0..n_layers)
        .map(|layer| RmsNorm::load(gw, &layer_weight_path_with_root(root, layer, suffix), eps))
        .collect()
}

/// Vision-tower analogue of [`load_layered_rms_norm`]:
/// `visual.blocks.<L>.<suffix>` per-block prefix instead of
/// `model.layers.<L>.<suffix>`. Used by Qwen2.5-VL's `norm1` / `norm2`
/// per-block RMSNorms (Qwen2-VL uses LayerNorm-with-bias via the
/// `MeanSubRmsNormBiasAdd` matcher chain instead).
pub fn load_layered_rms_norm_vision(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffix: &str,
    eps: f32,
) -> Result<Vec<RmsNorm>> {
    (0..n_layers)
        .map(|layer| RmsNorm::load(gw, &vision_block_weight_path(root, layer, suffix), eps))
        .collect()
}
