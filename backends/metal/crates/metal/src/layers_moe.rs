// SPDX-License-Identifier: Apache-2.0
//! Metal MoE (Mixture of Experts) runtime layers using `GpuTensor`.
//!
//! The routed forward pass is dispatched via the lowered dispatch tape, so this
//! file only owns the *load* surface the forward-compiler macro emits as
//! `crate::__gpu::layers_moe::…` for gpt-oss's bundle; every other MoE bundle
//! is the struct `#[forward]` generates for its roles' storages.
//!
//! The MoE type *definitions* (bare field bags) live in the cfg-free
//! `scratchy-layers` crate; re-exported here via the glob below so
//! `crate::__gpu::layers_moe::<T>` paths resolve.

pub use scratchy_layers::layers_moe::*;

// `take_into_metal` / `metal_allocator` / `take_affine_dequant_b4` are on the
// metal weight-load extension trait; `take` / `take_keep_dtype` / `contains`
// / `tensor_info` / `target_dtype` are inherent on the neutral `GpuWeights`.
use crate::weights_metal::MetalWeightsExt;
// Every bundle tensor's name is the bundle table's: this loader spells none of its own.
use scratchy_tensors::bundle_roles::{BundleRole as R, ExpertNaming, PER_EXPERT_INFIX, const_leaf};

const GPT_OSS_ROUTER: &str = const_leaf(R::GptOssRouter);
const ROUTER_BIAS: &str = const_leaf(R::RouterBias);
const GATE_BIAS: &str = const_leaf(R::GateBias);
const UP_BIAS: &str = const_leaf(R::UpBias);
const DOWN_BIAS: &str = const_leaf(R::DownBias);

/// A tensor of a routed-expert projection, as its storage names it.
#[derive(Clone, Copy)]
enum ExpertTensor {
    /// The packed codes.
    Weight,
    /// The per-group scales, as the checkpoint stores them (a float, or MXFP4's E8M0 bytes).
    Scales,
    /// The per-group biases, in a format that stores them ([`scratchy_tensors::CodesFormat`]).
    Biases,
}

impl ExpertTensor {
    fn kind(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Scales => "scales",
            Self::Biases => "biases",
        }
    }
}

/// Where a routed-expert projection's tensors are, each taken expert-major `[E, n_out, k_in /
/// div]` with the codes packed `bits` wide (the ceil(k·bits/32) law, exact: `k_in` is a multiple
/// of the group size).
///
/// The projection `role` of a bank named `naming` (the bundle table's
/// [`scratchy_tensors::bundle_roles::Layout::ExpertProj`]): its pre-stacked
/// `{prefix}[.{infix}].{proj}.*` tensors are taken zero-copy, their shapes verified by
/// [`restack_expert_tensor`] (which also views gpt-oss's 2-D `[(E·N), K/div]` export as the 3-D
/// stack); without them, each expert's own `{prefix}.experts.{e}.{proj}.*` is stacked into one
/// buffer per tensor. Experts are WEIGHTS: they go to the weight pool, not the wired activation
/// arena (`alloc_uninit` once pinned mixtral's 23.62 GiB of experts as "scratch").
struct ExpertProjAt {
    layout: ExpertLayout,
    num_experts: usize,
    n_out: usize,
    packed: usize,
    groups: usize,
}

/// How a store holds a projection's tensors: pre-stacked, each at `{stem}.{kind}`, or per expert,
/// expert `e`'s at `{stem}.{e}.{proj}.{kind}` — the scales' dtype read off expert 0's.
enum ExpertLayout {
    Stacked {
        stem: String,
    },
    PerExpert {
        stem: String,
        proj: &'static str,
        scales_dtype: crate::dtype::DType,
    },
}

impl ExpertProjAt {
    fn new(
        gw: &crate::weights::GpuWeights,
        prefix: &str,
        naming: ExpertNaming,
        role: R,
        (num_experts, n_out, k_in): (usize, usize, usize),
        codes: scratchy_tensors::Codes,
    ) -> anyhow::Result<Self> {
        let (bits, group_size) = (codes.bits(), codes.group());
        let proj = naming.proj(role).ok_or_else(|| {
            anyhow::anyhow!("MoE `{prefix}`: a {naming:?} bank holds no {role:?} projection")
        })?;
        anyhow::ensure!(
            k_in.is_multiple_of(group_size as usize),
            "MoE `{prefix}` {proj}: in-width {k_in} not divisible by group_size={group_size}"
        );
        let stem = match naming.stacked_infix() {
            Some(infix) => format!("{prefix}.{infix}.{proj}"),
            None => format!("{prefix}.{proj}"),
        };
        let layout = if gw.contains(&format!("{stem}.weight")) {
            ExpertLayout::Stacked { stem }
        } else {
            // Per-expert naming: mlx `SwitchMLP`'s own `fc1`/`fc2`, but a conversion that keeps
            // nvidia's per-expert names spells them `up_proj`/`down_proj` (Nemotron-3 Super's
            // OptiQ MTP sidecar — its main shards' pre-stacked `switch_mlp.*` tensors use
            // fc1/fc2, and the two layouts never mix in one file). Probe expert 0 for whichever
            // this store holds.
            let stem = format!("{prefix}.{PER_EXPERT_INFIX}");
            let proj = match naming.per_expert(role) {
                Some(other) if !gw.contains(&format!("{stem}.0.{proj}.scales")) => other,
                _ => proj,
            };
            let scales = format!("{stem}.0.{proj}.scales");
            let (_, scales_dtype) = gw
                .tensor_info(&scales)
                .ok_or_else(|| anyhow::anyhow!("MoE: weight not found: {scales}"))?;
            ExpertLayout::PerExpert {
                stem,
                proj,
                scales_dtype,
            }
        };
        Ok(Self {
            layout,
            num_experts,
            n_out,
            packed: crate::layers_quant::affine_packed_cols(k_in, bits),
            groups: k_in / group_size as usize,
        })
    }

    /// Its `tensor`, stacked `[E, n_out, cols]`.
    fn take(
        &self,
        gw: &mut crate::weights::GpuWeights,
        tensor: ExpertTensor,
    ) -> anyhow::Result<crate::tensor::GpuTensor> {
        use crate::dtype::DType;
        let (num_experts, n_out, kind) = (self.num_experts, self.n_out, tensor.kind());
        let cols = match tensor {
            ExpertTensor::Weight => self.packed,
            ExpertTensor::Scales | ExpertTensor::Biases => self.groups,
        };
        let (stem, proj, scales_dtype) = match &self.layout {
            ExpertLayout::Stacked { stem } => {
                let name = format!("{stem}.{kind}");
                let t = match tensor {
                    ExpertTensor::Weight => gw.take(&name)?,
                    ExpertTensor::Scales | ExpertTensor::Biases => gw.take_keep_dtype(&name)?,
                };
                return restack_expert_tensor(t, &name, num_experts, n_out, cols);
            }
            ExpertLayout::PerExpert {
                stem,
                proj,
                scales_dtype,
            } => (stem, proj, *scales_dtype),
        };
        let dtype = match tensor {
            ExpertTensor::Weight => DType::U32,
            ExpertTensor::Scales | ExpertTensor::Biases => scales_dtype,
        };
        let per_expert = n_out * cols * dtype.size_bytes();
        let bytes = num_experts * per_expert;
        let ptr = gw
            .metal_allocator()
            .alloc_uninit_weights(bytes)
            .map_err(|e| anyhow::anyhow!("alloc_uninit_weights({bytes}) failed: {e}"))?;
        for e in 0..num_experts {
            // SAFETY: `ptr` holds `num_experts` slabs of `per_expert` bytes, expert `e`'s
            // tensor exactly one of them.
            unsafe {
                gw.take_into_metal(
                    &format!("{stem}.{e}.{proj}.{kind}"),
                    ptr.add(e * per_expert),
                )?
            };
        }
        // SAFETY: the buffer was sized for exactly this shape and filled above.
        Ok(unsafe { crate::tensor::GpuTensor::new(ptr, &[num_experts, n_out, cols], dtype) })
    }
}

// ---------------------------------------------------------------------------
// GptOssMoELayer (gpt-oss 20b/120b: biased router + SwiGLU-OAI experts)
// ---------------------------------------------------------------------------

/// Metal load extension trait on the neutral [`GptOssMoELayer`].
pub trait GptOssMoEOps {
    #[allow(clippy::too_many_arguments)]
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        // The experts' storage.
        codes: scratchy_tensors::Codes,
        // The router's MLX-affine storage, when it is quantized.
        router: scratchy_tensors::Codes,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

/// A pre-stacked expert tensor, verified `[e, out, packed]`. The gpt-oss
/// checkpoint ships each one 2-D `[(E·N), K/div]` (mlx-lm's converter
/// flattens the expert axis); the
/// shaders walk `[E, N, K/div]`. Row-major, those are the same bytes — so
/// the restack is a metadata-only reshape, guarded by a REAL shape assert
/// (a silent mismatch here is fluent garbage, per the `AffineInt4::mint`
/// law). A genuinely 3-D checkpoint (the Qwen3-MoE convention) passes
/// through with its dims verified.
fn restack_expert_tensor(
    t: crate::tensor::GpuTensor,
    name: &str,
    e: usize,
    out: usize,
    packed: usize,
) -> anyhow::Result<crate::tensor::GpuTensor> {
    let expected = e * out * packed;
    anyhow::ensure!(
        t.numel() == expected,
        "affine MoE: `{name}` holds {} elements (expected {e}·{out}·{packed} = {expected})",
        t.numel(),
    );
    if t.ndim() == 3 {
        anyhow::ensure!(
            t.dim(0) == e && t.dim(1) == out && t.dim(2) == packed,
            "affine MoE: `{name}` shape {:?} (expected [{e}, {out}, {packed}])",
            t.shape(),
        );
        Ok(t)
    } else {
        anyhow::ensure!(
            t.ndim() == 2 && t.dim(0) == e * out && t.dim(1) == packed,
            "affine MoE: `{name}` shape {:?} (expected 2-D [{}, {packed}] — the \
             pre-stacked gpt-oss layout — or 3-D [{e}, {out}, {packed}])",
            t.shape(),
            e * out,
        );
        Ok(t.reshape(&[e, out, packed]))
    }
}

impl GptOssMoEOps for GptOssMoELayer {
    /// Load the gpt-oss MoE bundle from `{prefix}` (= `...layers.N.mlp`):
    /// * `{prefix}.router` → dequantized affine `[E, hidden]` dense gate at
    ///   `gate_bits` — the jesusoctavioas 2-bit checkpoints quantize the
    ///   router at the preset's own width, so `gate_bits` is the live path.
    ///   A dense `{prefix}.router.weight` (no scales sibling) is taken as-is.
    /// * `{prefix}.router.bias` → `[E]`, converted to F32: the routing
    ///   kernels read `const device float*` (buffer 4 of the route command,
    ///   buffer 13 of the gathered expert kernels) — the same ABI as GLM's
    ///   F32 `e_score_correction_bias`, but gpt-oss ships BF16 so the
    ///   conversion happens here rather than on disk.
    /// * `{prefix}.experts.{gate,up,down}_proj.*` → the pre-stacked affine
    ///   experts (Qwen proj names + the `experts` infix), each restacked
    ///   2-D→3-D by [`restack_expert_tensor`].
    /// * `{prefix}.experts.{gate,up}_proj.bias` → the per-expert LINEAR
    ///   biases, interleaved per expert (expert e's `inter` gate rows then
    ///   its `inter` up rows) into one `[E, 2·inter]` buffer;
    ///   `{prefix}.experts.down_proj.bias` → `[E, hidden]`.
    #[allow(clippy::too_many_arguments)]
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        codes: scratchy_tensors::Codes,
        router: scratchy_tensors::Codes,
    ) -> anyhow::Result<Self> {
        use crate::dtype::DType;

        let group_size = codes.group();
        anyhow::ensure!(
            hidden_size.is_multiple_of(group_size as usize),
            "GptOssMoELayer: hidden_size={hidden_size} not divisible by group_size={group_size}"
        );
        anyhow::ensure!(
            intermediate_size.is_multiple_of(group_size as usize),
            "GptOssMoELayer: intermediate_size={intermediate_size} not divisible by \
             group_size={group_size}"
        );

        // Router gate: quantized on the 2-bit checkpoints (uniform affine
        // incl. the router); a dense export (no scales sibling) is taken
        // as-is. Probing `.weight` alone would hand the routing gemm raw
        // nibbles, so the scales sibling discriminates.
        let router_dtype = gw.target_dtype().unwrap_or(DType::BF16);
        anyhow::ensure!(
            matches!(router_dtype, DType::BF16 | DType::F16),
            "GptOssMoELayer: router dequant target must be BF16 or F16, got {router_dtype}"
        );
        let router_is_dense = !gw.contains(&format!("{prefix}.{GPT_OSS_ROUTER}.scales"));
        let router_gate = if router_is_dense {
            gw.take(&format!("{prefix}.{GPT_OSS_ROUTER}.weight"))?
        } else {
            gw.take_affine_dequant_b4(
                &format!("{prefix}.{GPT_OSS_ROUTER}"),
                router.group(),
                router.bits(),
                router_dtype,
            )?
        };

        // Router bias: F32 `[E]` on the device, converted from the
        // checkpoint's BF16/F16/F32 — `take_to_cpu_f32` handles every
        // on-disk float width, and `alloc_packed_from_host` re-uploads as
        // F32. The kernels' `const device float*` ABI is unchanged from
        // GLM's (see the e_score_correction_bias note above).
        let router_bias_f32 = gw.take_to_cpu_f32(&format!("{prefix}.{ROUTER_BIAS}"))?;
        anyhow::ensure!(
            router_bias_f32.len() == num_experts,
            "GptOssMoELayer: `{prefix}.{ROUTER_BIAS}` holds {} elements (expected {num_experts})",
            router_bias_f32.len(),
        );
        let mut router_bias_bytes = Vec::with_capacity(num_experts * 4);
        for v in &router_bias_f32 {
            router_bias_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let router_bias =
            gw.alloc_packed_from_host(&router_bias_bytes, &[num_experts], DType::F32)?;

        // Experts: the pre-stacked layout under the `experts` infix with
        // Qwen proj names — exactly `mlp.experts.{gate,up,down}_proj.*`.
        let (n, inter, hidden) = (num_experts, intermediate_size, hidden_size);
        let naming = ExpertNaming::GptOss;
        // Each projection's codes and scales, and its biases where the format stores them.
        let proj = |gw: &mut crate::weights::GpuWeights, role, n_out, k_in| {
            let at = ExpertProjAt::new(gw, prefix, naming, role, (n, n_out, k_in), codes)?;
            let biases = codes.format().has_biases();
            anyhow::Ok((
                at.take(gw, ExpertTensor::Weight)?,
                at.take(gw, ExpertTensor::Scales)?,
                biases
                    .then(|| at.take(gw, ExpertTensor::Biases))
                    .transpose()?,
            ))
        };
        let (expert_gate_w, expert_gate_scales, expert_gate_biases) =
            proj(gw, R::Gate, inter, hidden)?;
        let (expert_up_w, expert_up_scales, expert_up_biases) = proj(gw, R::Up, inter, hidden)?;
        let (expert_down_w, expert_down_scales, expert_down_biases) =
            proj(gw, R::Down, hidden, inter)?;

        // Per-expert gate/up LINEAR biases → one `[E, 2·inter]` buffer,
        // expert e's gate rows then its up rows. `take_cpu` hands back
        // target-dtype bytes (floats only are cast), so the 2-byte element
        // interleave is dtype-agnostic between F16 and BF16.
        let (g_bytes, g_shape, g_dt) = gw.take_cpu(&format!("{prefix}.{GATE_BIAS}"))?;
        let (u_bytes, u_shape, u_dt) = gw.take_cpu(&format!("{prefix}.{UP_BIAS}"))?;
        anyhow::ensure!(
            g_dt == u_dt && matches!(g_dt, DType::F16 | DType::BF16),
            "GptOssMoELayer: expert linear biases must be F16/BF16 (got gate {g_dt}, up {u_dt})"
        );
        let elems = |shape: &[usize]| shape.iter().product::<usize>();
        anyhow::ensure!(
            elems(&g_shape) == num_experts * intermediate_size,
            "GptOssMoELayer: `{prefix}.{GATE_BIAS}` holds {} elements (expected \
             {num_experts}·{intermediate_size})",
            elems(&g_shape),
        );
        anyhow::ensure!(
            elems(&u_shape) == num_experts * intermediate_size,
            "GptOssMoELayer: `{prefix}.{UP_BIAS}` holds {} elements (expected \
             {num_experts}·{intermediate_size})",
            elems(&u_shape),
        );
        let esz = g_dt.size_bytes();
        let per_expert = intermediate_size * esz;
        let mut gate_up_bytes = Vec::with_capacity(num_experts * 2 * intermediate_size * esz);
        for e in 0..num_experts {
            let at = e * per_expert;
            gate_up_bytes.extend_from_slice(&g_bytes[at..at + per_expert]);
            gate_up_bytes.extend_from_slice(&u_bytes[at..at + per_expert]);
        }
        let gate_up_linear_bias =
            gw.alloc_packed_from_host(&gate_up_bytes, &[num_experts, 2 * intermediate_size], g_dt)?;

        // Down-proj LINEAR bias → `[E, hidden]`, same bytes expert-major.
        let (d_bytes, d_shape, d_dt) = gw.take_cpu(&format!("{prefix}.{DOWN_BIAS}"))?;
        anyhow::ensure!(
            d_dt == g_dt,
            "GptOssMoELayer: down bias dtype {d_dt} differs from gate/up {g_dt}"
        );
        anyhow::ensure!(
            elems(&d_shape) == num_experts * hidden_size,
            "GptOssMoELayer: `{prefix}.{DOWN_BIAS}` holds {} elements (expected \
             {num_experts}·{hidden_size})",
            elems(&d_shape),
        );
        let down_linear_bias =
            gw.alloc_packed_from_host(&d_bytes, &[num_experts, hidden_size], d_dt)?;

        Ok(GptOssMoELayer {
            router_gate,
            router_bias,
            expert_gate_w,
            expert_gate_scales,
            expert_gate_biases,
            expert_up_w,
            expert_up_scales,
            expert_up_biases,
            expert_down_w,
            expert_down_scales,
            expert_down_biases,
            gate_up_linear_bias,
            down_linear_bias,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            codes,
        })
    }
}
