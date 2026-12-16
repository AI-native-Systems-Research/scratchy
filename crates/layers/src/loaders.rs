// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral layered-load helpers.
//!
//! Each folds the per-accessor `(0..N).map(|layer| Type::load(gw, &path, …))`
//! loop the codegen used to inline into a single fn call. Only the loaders whose
//! every per-item load is a **neutral** free fn live here (generic over
//! `A: DeviceAllocator`); every target crate re-exports them at its crate root
//! so the forward-compiler macro's emitted `crate::__gpu::load_layered_*`
//! resolves under any backend.
//!
//! A genuinely backend-divergent loader (the RmsNorm keep-dtype split) stays in its target crate.

use anyhow::Result;
use scratchy_tensors::DeviceAllocator;
use scratchy_tensors::{layer_weight_path_with_root, vision_block_weight_path};

use crate::layers::LayerNorm;
use crate::layers::layer_norm_load;
use crate::weights::GpuWeights;

/// Layered LayerNorm load — pulls `<prefix>.weight` AND optional
/// `<prefix>.bias` together. Used by the `MeanSubRmsNormBiasAddImpl`
/// 4-tile fusion (encoder models like ModernBERT). The `bias` field
/// is `Option<GpuTensor>`; the eval path consumes `Some(bias)` when
/// the fusion fires (the matcher only claims the pattern when a
/// `bias_add` tile is downstream of the rmsnorm, so the loader must
/// have produced the bias — see `MeanSubRmsNormBiasAdd` instr).
pub fn load_layered_layer_norm<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    n_layers: u32,
    root: &str,
    suffix: &str,
    eps: f32,
) -> Result<Vec<LayerNorm<A::Home>>> {
    (0..n_layers)
        .map(|layer| layer_norm_load(gw, &layer_weight_path_with_root(root, layer, suffix), eps))
        .collect()
}

/// Vision-tower analogue of [`load_layered_layer_norm`]:
/// `visual.blocks.<L>.<suffix>` per-block prefix. Routed by the
/// codegen when the `LayerNorm`-typed accessor sits on the vision-
/// prelude (Qwen2-VL norm1 / norm2). Returns the same `LayerNorm`
/// wrapper (weight + optional bias + eps) so the
/// `MeanSubRmsNormBiasAddImpl` eval path is shared with the text
/// encoders.
pub fn load_layered_layer_norm_vision<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    n_layers: u32,
    root: &str,
    suffix: &str,
    eps: f32,
) -> Result<Vec<LayerNorm<A::Home>>> {
    (0..n_layers)
        .map(|layer| layer_norm_load(gw, &vision_block_weight_path(root, layer, suffix), eps))
        .collect()
}
