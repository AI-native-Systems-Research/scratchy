// SPDX-License-Identifier: Apache-2.0
//! Metal layered-load helper surface.
//!
//! The forward-compiler macro emits `crate::__gpu::load_layered_*` per layered
//! accessor. The fully-neutral loaders (every per-item load is a neutral free
//! fn) are shared from `scratchy_layers::loaders`; this module supplies the
//! metal-divergent one — the `RmsNorm` keep-dtype load — calling the metal
//! `*Ops` upload traits in `crate::layers`.

use anyhow::Result;
use scratchy_tensors::{layer_weight_path_with_root, vision_block_weight_path};

use crate::layers::RmsNorm;
use crate::layers::RmsNormOps;
use crate::weights::GpuWeights;

// Fully-neutral layered loaders shared from scratchy-layers (both backends).
pub use scratchy_layers::loaders::{load_layered_layer_norm, load_layered_layer_norm_vision};

/// Metal-divergent layered RMSNorm load: `RmsNorm::load` routes through
/// `take_keep_dtype` so the on-disk gain dtype reaches the device verbatim
/// (the cuda variant load-time-casts to bf16), so it cannot be neutral.
pub fn load_layered_rms_norm(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffix: &str,
    eps: f32,
) -> Result<Vec<RmsNorm<crate::MetalHome>>> {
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
) -> Result<Vec<RmsNorm<crate::MetalHome>>> {
    (0..n_layers)
        .map(|layer| RmsNorm::load(gw, &vision_block_weight_path(root, layer, suffix), eps))
        .collect()
}
