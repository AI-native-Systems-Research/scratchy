// SPDX-License-Identifier: Apache-2.0
// The MoE loader `*Ops` mirror the GPU target's multi-arg `load` signatures.
#![allow(clippy::too_many_arguments)]
//! Spyre (KTIR) MoE (Mixture of Experts) load surface.
//!
//! Spyre is a host fp16 backend with no MoE GEMM / topk kernels yet, so every
//! MoE *load* here is a clean runtime `bail!` — a bf16 (non-MoE) checkpoint
//! never reaches these methods, but the `#[forward]` macro's shared
//! `Weights::load` body names them by exact path for every model variant, so
//! they must compile with the GPU target's trait + method *signatures* verbatim.
//!
//! The MoE type *definitions* (bare field bags) + the pure `MoeRouting` borrow
//! bundle + `select_moe_block_m` live in the cfg-free `scratchy-layers` crate;
//! re-exported here via the glob below so `crate::__gpu::layers_moe::<T>` paths
//! resolve. The kernel-bound `load_*` runtime methods are per-type `*Ops`
//! extension traits, matching the GPU target's `layers_moe.rs`.
//!
//! Trait + method names/signatures are kept identical to the GPU peer
//! (the macro emits `crate::__gpu::layers_moe::<Type>::<method>(...)` by exact
//! path) — the only divergence is the body, which bails instead of allocating
//! and stacking expert weights.

pub use scratchy_layers::layers_moe::*;

// ---------------------------------------------------------------------------
// FusedMoELayer (enum: Affine on a GPU — not built here)
// ---------------------------------------------------------------------------

pub trait FusedMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn load_affine(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: ExpertBits,
        gate_bits: u32,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl FusedMoEOps for FusedMoELayer {
    /// Macro-emitted load entry for Dense BF16 MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _intermediate_size: usize,
        _hidden_size: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: FusedMoELayer load not yet implemented")
    }

    /// Macro-emitted load entry for MLX-affine int4 MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load_affine(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _intermediate_size: usize,
        _hidden_size: usize,
        _group_size: u32,
        _bits: ExpertBits,
        _gate_bits: u32,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: FusedMoELayer affine load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// SharedFusedMoELayer (enum: Dense or Affine, per target)
// ---------------------------------------------------------------------------

pub trait SharedFusedMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn load_affine(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: ExpertBits,
        gate_bits: u32,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl SharedFusedMoEOps for SharedFusedMoELayer {
    /// Macro-emitted load entry for Dense BF16 Qwen-MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _shared_expert_intermediate_size: usize,
        _hidden_size: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: SharedFusedMoELayer load not yet implemented")
    }

    /// Macro-emitted load entry for MLX-affine int4 Qwen-MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load_affine(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _shared_expert_intermediate_size: usize,
        _hidden_size: usize,
        _group_size: u32,
        _bits: ExpertBits,
        _gate_bits: u32,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: SharedFusedMoELayer affine load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// GemmaRouterLayer (Gemma-4 MoE router bundle)
// ---------------------------------------------------------------------------

pub trait Gemma4RouterOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        hidden_size: usize,
        // `Some((group_size, bits))` when `router.proj` is MLX-affine;
        // `None` when the merged config leaves it dense — the fp8
        // checkpoints that skip the router, and verbatim bf16.
        affine: Option<(u32, u32)>,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl Gemma4RouterOps for GemmaRouterLayer {
    /// Macro-emitted load entry for the Gemma-4 router bundle (spyre).
    ///
    /// Two on-disk layouts, picked by the layout the COMPILED VARIANT's
    /// config resolved for `router.proj` (through `affine_role_widths` on
    /// the accessor's `{prefix}.proj` role — the same resolution the
    /// fingerprint's affine bit map uses, so the two cannot disagree):
    ///
    /// * **dense bf16** (`None` — `RedHatAI gemma-4-26B-A4B-it-FP8-dynamic`:
    ///   the router is never quantized on this checkpoint, its own
    ///   `quantization_config.ignore` says so): `router.proj.weight` is a
    ///   DENSE BF16 `[E, hidden]` tensor plus `per_expert_scale` `[E]` and
    ///   `scale` (the RMSNorm gain) `[hidden]`, all BF16. Everything is taken
    ///   VERBATIM (`take_keep_dtype`) — the staging path narrows bf16→f16 and
    ///   the launch binds it like every other gemm weight.
    /// * **MLX-affine 8-bit** (`Some` — mlx-community 4bit): `router.proj` is
    ///   an affine `{weight, scales, biases}` triple, dequantized to dense
    ///   `[E, hidden]` via the shared `affine_dequant_b4_to_dtype` (the same
    ///   numerics the GPU target's `take_affine_dequant_b4` uses) and packed from
    ///   host.
    ///
    /// A checkpoint whose disk layout disagrees with the compiled variant
    /// refuses HERE, loudly: the dense branch's shape guard rejects an
    /// affine-packed `[E, hidden/div]` weight, and the affine branch's
    /// `.scales` take fails on a dense checkpoint. (The old runtime probe on
    /// `{prefix}.proj.weight` could not tell the two apart — the packed
    /// affine weight ships under the same name — so the layout now comes from
    /// the config, which the fingerprint already verified against the disk.)
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        hidden_size: usize,
        affine: Option<(u32, u32)>,
    ) -> anyhow::Result<Self> {
        let gate = match affine {
            // fp8 checkpoint: dense bf16 gate, kept verbatim (the staging
            // path narrows).
            None => {
                let gate = gw.take_keep_dtype(&format!("{prefix}.proj.weight"))?;
                gemma_router_gate_check(&gate, num_experts, hidden_size, "fp8")?;
                gate
            }
            // MLX-affine 8-bit: dequant {prefix}.proj to dense [E, hidden] bf16.
            Some((group_size, bits)) => {
                let (w_bytes, w_dt, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.weight"))?;
                let (s_bytes, s_dt, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.scales"))?;
                let (b_bytes, _, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.biases"))?;
                anyhow::ensure!(
                    matches!(
                        w_dt,
                        scratchy_tensors::DType::U32 | scratchy_tensors::DType::U8
                    ),
                    "GemmaRouterLayer (spyre): {prefix}.proj.weight must be packed U32/U8, got {w_dt:?}"
                );
                anyhow::ensure!(
                    matches!(
                        s_dt,
                        scratchy_tensors::DType::F16 | scratchy_tensors::DType::BF16
                    ),
                    "GemmaRouterLayer (spyre): {prefix}.proj.scales must be F16/BF16, got {s_dt:?}"
                );
                let dense = scratchy_quantizations::affine::affine_dequant_b4_to_dtype(
                    &w_bytes,
                    &s_bytes,
                    &b_bytes,
                    num_experts,
                    hidden_size,
                    group_size,
                    bits,
                    s_dt,
                    scratchy_tensors::DType::BF16,
                )
                .map_err(|e| {
                    anyhow::anyhow!("GemmaRouterLayer (spyre): {prefix}.proj dequant failed: {e}")
                })?;
                gw.alloc_packed_from_host(
                    &dense,
                    &[num_experts, hidden_size],
                    scratchy_tensors::DType::BF16,
                )?
            }
        };
        let per_expert_scale = gw.take_keep_dtype(&format!("{prefix}.per_expert_scale"))?;
        let scale = gw.take_keep_dtype(&format!("{prefix}.scale"))?;
        Ok(GemmaRouterLayer {
            gate,
            per_expert_scale,
            scale,
            num_experts,
            hidden_size,
        })
    }
}

/// Shape guard for the router's dense-gate layout: `[E, hidden]` exactly, or
/// the manifest's staged extents disagree with the buffer and staging would
/// silently misindex. (The affine path derives its shape from the same
/// `(num_experts, hidden_size)` pair, so it cannot disagree.)
fn gemma_router_gate_check(
    gate: &scratchy_tensors::GpuTensor,
    num_experts: usize,
    hidden_size: usize,
    layout: &str,
) -> anyhow::Result<()> {
    let shape = gate.shape();
    anyhow::ensure!(
        shape == [num_experts as u32, hidden_size as u32],
        "GemmaRouterLayer (spyre, {layout}): router.proj is {shape:?}, expected \
         [{num_experts}, {hidden_size}] — the checkpoint and the config disagree"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// DeepSeekV2MoELayer (BF16 routed + shared experts)
// ---------------------------------------------------------------------------

pub trait DeepSeekV2MoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl DeepSeekV2MoEOps for DeepSeekV2MoELayer {
    /// Macro-emitted load entry for DeepSeek-V2/V3-family BF16 MoE (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _n_routed_experts: usize,
        _n_shared_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _hidden_size: usize,
        _norm_topk_prob: bool,
        _routed_scaling_factor: f32,
        _use_sigmoid: bool,
        _n_expert_group: usize,
        _topk_group: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: DeepSeekV2MoELayer load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// DeepSeekV2Fp8BlockMoELayer (FP8 E4M3 block-quantized routed + shared)
// ---------------------------------------------------------------------------

pub trait DeepSeekV2Fp8BlockMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
        output_dtype: crate::dtype::DType,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl DeepSeekV2Fp8BlockMoEOps for DeepSeekV2Fp8BlockMoELayer {
    /// Macro-emitted load entry for DeepSeek-V3/Kimi-K2 FP8-block MoE (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _n_routed_experts: usize,
        _n_shared_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _hidden_size: usize,
        _norm_topk_prob: bool,
        _routed_scaling_factor: f32,
        _use_sigmoid: bool,
        _n_expert_group: usize,
        _topk_group: usize,
        _output_dtype: crate::dtype::DType,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: DeepSeekV2Fp8BlockMoELayer load not yet implemented")
    }
}
