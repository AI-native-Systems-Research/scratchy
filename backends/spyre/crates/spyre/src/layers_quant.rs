// SPDX-License-Identifier: Apache-2.0
//! Spyre (host) quantized-linear LOADER surface.
//!
//! The payload TYPES (`Fp8Linear` / `Fp8BlockLinear`) are NEUTRAL — they live in
//! `scratchy-layers` and hold `GpuTensor` handles that, under `-Fspyre`, wrap host
//! pointers behind [`crate::SpyreAllocator`]. An inherent `impl <Type>` here would
//! be an orphan (E0116), so the `GpuWeights`-bound loaders are extension trait
//! methods on the neutral types (`Fp8LoadOps` / `Fp8BlockLoadOps`), with method
//! names and signatures matching the macro's emitted calls so the `#[forward]` macro's shared
//! `Weights::load` body type-checks under spyre with no special-casing.
//!
//! Spyre is a host fp16 backend that loads weights allocator-generically
//! (read bytes from `GpuWeights<SpyreAllocator>` + construct the neutral
//! struct — no GPU kernels). The dense / RmsNorm / Embedding loads are real;
//! the QUANT packers below (FP8, FP8-block) are kernel-bound repack pipelines
//! that aren't wired for the Spyre AIU yet, so
//! every method here is a clean recoverable `anyhow::bail!` — the SIGNATURES
//! exist so a bf16/fp16 checkpoint's load body compiles (such a checkpoint
//! never reaches these arms), and a quantized checkpoint fails at runtime with
//! a precise "not yet implemented" message rather than a compile error.

use anyhow::Result;

use crate::weights::GpuWeights;
use scratchy_layers::layers::{Fp8BlockLinear, Fp8Linear};
use scratchy_quantizations::AffineQuantEmbedding;
use scratchy_tensors::DType;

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

// ---------------------------------------------------------------------------
// FP8 (per-tensor / per-channel) loaders on Fp8Linear.
// ---------------------------------------------------------------------------

/// FP8 (per-tensor / per-channel) loaders on [`Fp8Linear`]. Method names +
/// signatures match the macro's emitted calls.
pub trait Fp8LoadOps {
    fn load(weights: &mut GpuWeights, prefix: &str, output_dtype: DType) -> Result<Self>
    where
        Self: Sized;
    fn load_concat(
        weights: &mut GpuWeights,
        prefixes: &[&str],
        output_dtype: DType,
    ) -> Result<Self>
    where
        Self: Sized;
}

impl Fp8LoadOps for Fp8Linear {
    /// Load a compressed-tensors fp8-DYNAMIC linear (e.g. RedHatAI granite-3.1-2b-FP8-dynamic):
    /// `{prefix}.weight` = F8_E4M3 `[out,in]` kept PACKED 1-byte (SEN143_FP8 resident = ½ f16 = the ÷2
    /// decode-bandwidth win; NO host dequant — that would be the rejected dequant-on-load), and
    /// `{prefix}.weight_scale` = BF16 `[out,1]` PER-CHANNEL (consumed on-card as `Fp8W8A8Dequant`'s
    /// `w_scale[n]`). Activations are per-token DYNAMIC ⇒ no `input_scale` in the checkpoint. The
    /// `ensure!`s validate the external checkpoint (recoverable `Err`, like the dense loader) — a bf16
    /// checkpoint never reaches this arm.
    fn load(weights: &mut GpuWeights, prefix: &str, output_dtype: DType) -> Result<Self> {
        let weight_name = format!("{prefix}.weight");
        let weight = weights.take(&weight_name)?;
        anyhow::ensure!(
            weight.ndim() == 2,
            "spyre Fp8Linear: {weight_name} must be 2-D [out,in], got {}-D",
            weight.ndim()
        );
        anyhow::ensure!(
            weight.dtype() == DType::Fp8E4m3,
            "spyre Fp8Linear expects a serialized F8_E4M3 checkpoint for {weight_name} (got {}); \
             online BF16→fp8 weight quant is not wired on the host SDSC path",
            weight.dtype()
        );
        let weight_scale = weights.take(&format!("{prefix}.weight_scale"))?;
        let input_scale = {
            let n = format!("{prefix}.input_scale");
            if weights.contains(&n) {
                Some(weights.take(&n)?) // static-activation ckpts; absent for fp8-DYNAMIC (per-token)
            } else {
                None
            }
        };
        let bias = {
            let n = format!("{prefix}.bias");
            if weights.contains(&n) {
                Some(weights.take(&n)?)
            } else {
                None
            }
        };
        Ok(Fp8Linear {
            weight,
            weight_scale,
            input_scale,
            bias,
            output_dtype,
        })
    }

    fn load_concat(
        _weights: &mut GpuWeights,
        _prefixes: &[&str],
        _output_dtype: DType,
    ) -> Result<Self> {
        anyhow::bail!("scratchy-target-spyre: Fp8Linear::load_concat load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// FP8 block-scaled loaders on Fp8BlockLinear.
// ---------------------------------------------------------------------------

/// FP8 block-scaled loaders on [`Fp8BlockLinear`]. Method names + signatures
/// match the macro's emitted calls.
pub trait Fp8BlockLoadOps {
    fn load(weights: &mut GpuWeights, prefix: &str, output_dtype: DType) -> Result<Self>
    where
        Self: Sized;
    fn load_concat(
        weights: &mut GpuWeights,
        prefixes: &[&str],
        output_dtype: DType,
    ) -> Result<Self>
    where
        Self: Sized;
}

impl Fp8BlockLoadOps for Fp8BlockLinear {
    fn load(_weights: &mut GpuWeights, _prefix: &str, _output_dtype: DType) -> Result<Self> {
        anyhow::bail!("scratchy-target-spyre: Fp8BlockLinear::load load not yet implemented")
    }

    fn load_concat(
        _weights: &mut GpuWeights,
        _prefixes: &[&str],
        _output_dtype: DType,
    ) -> Result<Self> {
        anyhow::bail!("scratchy-target-spyre: Fp8BlockLinear::load_concat load not yet implemented")
    }
}
