// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral MoE (Mixture of Experts) layer TYPE DEFINITIONS.
//!
//! Weights are stored as `GpuTensor` (raw GPU pointers / metadata only). The
//! struct definitions live here so every target crate can name them without a
//! circular dependency. The `GpuWeights`-bound `load_*` constructors live in the
//! target crates as per-type `*Ops` extension traits — this crate names no
//! backend. Every other MoE bundle is the struct `#[forward]` generates for its
//! roles' storages (`__stored`).

use scratchy_tensors::GpuTensor;

// ---------------------------------------------------------------------------
// GptOssMoELayer (gptoss_moe op): biased router + SwiGLU-OAI experts with
// per-expert LINEAR biases
// ---------------------------------------------------------------------------

/// gpt-oss (20b / 120b) fused MoE weight bundle (base `mlp`).
///
/// Distinct from a routed MoE bundle — which it otherwise mirrors in its
/// expert storage — in three ways the gpt-oss forward needs:
/// * the router is linear WITH bias: `router_gate` `[E, hidden]` (dequantized
///   from the affine `{prefix}.router` at load, at the router's own bit width)
///   plus `router_bias` F32 `[E]` added to the logits before top-k, with the
///   BIASED values read back as the gathered scores;
/// * the experts are SwiGLU-OAI (`y = (clamp(u, ±7) + 1) · min(g, 7) ·
///   sigmoid(1.702 · g)`) with per-expert LINEAR biases — the checkpoint ships
///   dense `mlp.experts.{gate,up,down}_proj.bias`, concatenated here into
///   `gate_up_linear_bias` `[E, 2*inter]` (gate rows then up rows) and
///   `down_linear_bias` `[E, hidden]`, added inside the gather kernels;
/// * the expert stacks arrive as SINGLE pre-stacked 2-D tensors
///   `[(E·N), K/div]` on disk, which the loader restacks (zero-copy view)
///   into the `[E, N, K/div]` reading order the shaders walk.
///
/// `top_k` picks; the post-gather normalizer is a softmax over the top-4
/// (no renorm), matching HF's `GptOssSparseMoeBlock`.
pub struct GptOssMoELayer {
    /// Dense router projection `[num_experts, hidden_size]`, dequantized
    /// from the affine `{prefix}.router` at load.
    pub router_gate: GpuTensor,
    /// F32 `[num_experts]` router linear bias (converted from the
    /// checkpoint's BF16 at load). Added to the logits before top-k AND
    /// read back as the gathered score.
    pub router_bias: GpuTensor,

    /// Each projection's codes, scales and — for a format that has them (MLX-affine; not
    /// MXFP4) — biases, `[E, out, ..]`, as `codes` states.
    pub expert_gate_w: GpuTensor,
    pub expert_gate_scales: GpuTensor,
    pub expert_gate_biases: Option<GpuTensor>,

    pub expert_up_w: GpuTensor,
    pub expert_up_scales: GpuTensor,
    pub expert_up_biases: Option<GpuTensor>,

    pub expert_down_w: GpuTensor,
    pub expert_down_scales: GpuTensor,
    pub expert_down_biases: Option<GpuTensor>,

    /// Dense `[E, 2*intermediate_size]` per-expert gate/up LINEAR biases,
    /// gate rows then up rows — added by the gate/up gather kernel.
    pub gate_up_linear_bias: GpuTensor,
    /// Dense `[E, hidden_size]` per-expert down-proj LINEAR biases — added
    /// by the down/combine gather kernel.
    pub down_linear_bias: GpuTensor,

    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate_size: usize,
    pub hidden_size: usize,
    /// The experts' storage.
    pub codes: scratchy_tensors::Codes,
}

// ---------------------------------------------------------------------------
// Each bundle's roles' extents, read off its tensors (`scratchy_tensors::typed::Wb`'s mint)
// ---------------------------------------------------------------------------

use scratchy_tensors::bundle_roles::BundleRole;

/// An MLX-affine expert bank's `[experts, in, out]`, read off its scales `[experts, out, in /
/// group]`.
fn affine_bank(scales: &GpuTensor, group_size: u32) -> Option<Vec<usize>> {
    match *scales.shape() {
        [e, out, groups] => Some(vec![
            e as usize,
            groups as usize * group_size as usize,
            out as usize,
        ]),
        _ => None,
    }
}

/// A dense `[out, in]` projection's `[in, out]`.
fn transposed(t: &GpuTensor) -> Option<Vec<usize>> {
    match *t.shape() {
        [out, input] => Some(vec![input as usize, out as usize]),
        _ => None,
    }
}

/// gpt-oss's roles: its biased router, its SwiGLU bank and the bank's per-expert biases (the
/// gate's and up's halves of their fused `[experts, 2·inner]`).
impl scratchy_tensors::typed::RoleExtents for GptOssMoELayer {
    fn role_extents(&self, role: BundleRole) -> Option<Vec<usize>> {
        let gs = self.codes.group();
        let fused = match *self.gate_up_linear_bias.shape() {
            [e, two_inner] => Some(vec![e as usize, two_inner as usize / 2]),
            _ => None,
        };
        let shape = |t: &GpuTensor| t.shape().iter().map(|&d| d as usize).collect();
        match role {
            BundleRole::GptOssRouter => transposed(&self.router_gate),
            BundleRole::RouterBias => Some(vec![self.router_bias.numel()]),
            BundleRole::Gate => affine_bank(&self.expert_gate_scales, gs),
            BundleRole::Up => affine_bank(&self.expert_up_scales, gs),
            BundleRole::Down => affine_bank(&self.expert_down_scales, gs),
            BundleRole::GateBias | BundleRole::UpBias => fused,
            BundleRole::DownBias => Some(shape(&self.down_linear_bias)),
            _ => None,
        }
    }
}
