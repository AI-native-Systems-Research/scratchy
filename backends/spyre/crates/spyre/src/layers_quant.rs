// SPDX-License-Identifier: Apache-2.0
//! Spyre (host) quantized-embedding LOADER surface.
//!
//! The payload TYPE (`AffineQuantEmbedding`) is NEUTRAL. An inherent `impl` here would be an
//! orphan (E0116), so its `GpuWeights`-bound loader is an extension trait method on the neutral
//! type, with the name and signature the macro's emitted call has. A quantized linear needs none:
//! its load is generated from its storage (`scratchy_layers::stored`).

use anyhow::Result;

use crate::weights::GpuWeights;
use scratchy_quantizations::AffineQuantEmbedding;

/// Load extension trait on the neutral [`AffineQuantEmbedding`] — the MLX-affine
/// int4 token embedding the `#[forward]` macro's `qembed` variant constructs via
/// `AffineQuantEmbedding::load(gw, prefix, group_size, bits)`. The host int4
/// embedding path is not yet wired, so it `bail!`s — the signature exists so the
/// qembed variant's load body type-checks (a bf16 checkpoint never calls it).
pub trait AffineQuantEmbeddingOps {
    fn load(gw: &mut GpuWeights, prefix: &str, group_size: u32, bits: u32) -> Result<Self>
    where
        Self: Sized;
}

impl AffineQuantEmbeddingOps for AffineQuantEmbedding {
    fn load(_gw: &mut GpuWeights, _prefix: &str, _group_size: u32, _bits: u32) -> Result<Self> {
        anyhow::bail!("scratchy-target-spyre: AffineQuantEmbedding load not yet implemented")
    }
}
