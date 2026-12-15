// SPDX-License-Identifier: Apache-2.0
//! Metal layered-load helper surface.
//!
//! The forward-compiler macro emits `crate::__gpu::load_layered_*` per layered
//! accessor. The fully-neutral loaders (every per-item load is a neutral free
//! fn) are shared from `scratchy_layers::loaders`; this module supplies the
//! metal-divergent ones — the `RmsNorm` keep-dtype load, the direct-write
//! `load_dense_concat_packed`, and the metal-only MLX-affine loaders — calling
//! the metal `*Ops` upload traits in `crate::layers`.

use anyhow::Result;
use scratchy_tensors::{layer_weight_path_with_root, vision_block_weight_path};

use crate::layers::{AffineQuantLinear, Linear, MetalAffineQuantOps, RmsNorm};
use crate::layers::{LinearOps, RmsNormOps};
use crate::weights::GpuWeights;

// Fully-neutral layered loaders shared from scratchy-layers (both backends).
pub use scratchy_layers::loaders::{
    load_layered_embedding, load_layered_layer_norm, load_layered_layer_norm_vision,
    load_layered_linear_dense, load_layered_linear_dense_vision,
};

/// Build a `Vec<&str>` of fully-qualified weight paths for a
/// concat-style accessor at one specific layer. The returned `paths`
/// owns the `String`s the `&str` borrows point into; the caller
/// must keep `paths` alive for the duration of the borrow.
#[inline]
fn concat_paths_for_layer(root: &str, layer: u32, suffixes: &[&str]) -> Vec<String> {
    suffixes
        .iter()
        .map(|s| layer_weight_path_with_root(root, layer, s))
        .collect()
}

#[inline]
fn as_str_refs(paths: &[String]) -> Vec<&str> {
    paths.iter().map(|s| s.as_str()).collect()
}

/// Metal-divergent layered RMSNorm load: `RmsNorm::load` routes through
/// `take_keep_dtype` so the on-disk gain dtype reaches the device verbatim
/// (the cuda variant load-time-casts to bf16), so it cannot be neutral.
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

/// Stream-free CPU-concat then one direct-write pack per layer via
/// [`Linear::load_dense_concat_packed`]. The metal pack streams each source
/// tensor's bytes straight into a pre-allocated `MTLBuffer`, so it's
/// metal-divergent and stays per-target.
pub fn load_layered_linear_dense_concat_packed(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffixes: &[&str],
) -> Result<Vec<Linear>> {
    (0..n_layers)
        .map(|layer| {
            let paths = concat_paths_for_layer(root, layer, suffixes);
            let refs = as_str_refs(&paths);
            Linear::load_dense_concat_packed(gw, &refs)
        })
        .collect()
}

/// MLX-affine layered linear load (Metal-only). Reads the
/// `<root>.<layer>.<suffix>.{weight,scales,biases,bias?}` triple per
/// decoder layer, kept packed for the qmv / qmm_t kernels.
pub fn load_layered_linear_affine_quant(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffix: &str,
    group_size: u32,
    bits: u32,
    in_features: u32,
) -> Result<Vec<AffineQuantLinear>> {
    (0..n_layers)
        .map(|layer| {
            AffineQuantLinear::load(
                gw,
                &layer_weight_path_with_root(root, layer, suffix),
                group_size,
                bits,
                in_features,
            )
        })
        .collect()
}

/// Fused-rows sibling of [`load_layered_linear_affine_quant`]: one packed linear per layer, the
/// per-layer prefixes' rows in order (Splash's fused QKV).
pub fn load_layered_linear_affine_quant_rows_concat(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffixes: &[&str],
    group_size: u32,
    bits: u32,
    in_features: u32,
) -> Result<Vec<AffineQuantLinear>> {
    (0..n_layers)
        .map(|layer| {
            let paths = concat_paths_for_layer(root, layer, suffixes);
            let refs = as_str_refs(&paths);
            AffineQuantLinear::load_rows_concat(gw, &refs, group_size, bits, in_features)
        })
        .collect()
}

/// Per-layer mixed-bit sibling of [`load_layered_linear_affine_quant`].
/// MLX-native dynamic quant (OptiQ) ships different numbered layers at
/// different bit-widths; `bits_per_layer[l]` is layer `l`'s on-disk width
/// (4 or 8) at the shared `group_size`. The uniform helper stays the fast
/// path — this is only emitted for a heterogeneous layered group.
pub fn load_layered_linear_affine_quant_mixed(
    gw: &mut GpuWeights,
    n_layers: u32,
    root: &str,
    suffix: &str,
    group_size: u32,
    bits_per_layer: &[u32],
    in_features: u32,
) -> Result<Vec<AffineQuantLinear>> {
    (0..n_layers)
        .map(|layer| {
            AffineQuantLinear::load(
                gw,
                &layer_weight_path_with_root(root, layer, suffix),
                group_size,
                bits_per_layer[layer as usize],
                in_features,
            )
        })
        .collect()
}
