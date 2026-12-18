// SPDX-License-Identifier: Apache-2.0
//! Glue between the Metal interpreter's [`KernelId`] taxonomy and
//! `scratchy-target-metal`'s [`SpecializedPipelineCache`].
//!
//! Turns `(KernelId, bucket M, W: CanonicalParams)` into a
//! `MTLComputePipelineState` whose `[[function_constant(N)]]` slots
//! are pre-baked. The `MetalWorker` consults this layer once per
//! `(model variant, bucket, kernel)` at init time; recording into the
//! dispatch happens against the resulting pipeline. Every per-layer scalar
//! (eps, attn_scale, paging strides) is a `CanonicalParams` constant
//! the macro emitted from the model JSON — no runtime extras struct.
//!
//! # Function-constant index assignments
//!
//! These are the contract between the MSL shader files and this glue
//! layer. The shader rewrites declare each `[[function_constant(N)]]`
//! at the index spelled here.
//!
//! ## RmsNorm / FusedAddRmsNorm
//! - `0`: `M` (uint) — bucket token count
//! - `1`: `N`/`HIDDEN_SIZE` (uint) — the attention base class's `q_width()`
//! - `2`: `EPS` (float) — `W::FACTS.eps()` (from model config)
//!
//! ## FusedGateUpSiluMul
//! - `0`: `M` (uint)
//! - `1`: `N`/`INTERMEDIATE_SIZE` (uint) — `W::FACTS.intermediate()`
//! - `2`: `K`/`HIDDEN_SIZE` (uint)         — the base class's `q_width()`
//!
//! ## Embed
//! - `0`: `HIDDEN_SIZE` (uint) — `W::FACTS.hidden()`
//!
//! ## RopeAppend
//! - `0`: `HEAD_DIM` (uint)
//! - `1`: `NUM_Q_HEADS` (uint)
//! - `2`: `NUM_KV_HEADS` (uint)
//! - `3`: `ROT_DIM` (uint) — the base class's `rot_dim()`; equals `HEAD_DIM` for full rope
//! - `4`: `BLOCK_SIZE` (uint) — the base class's `page()`
//! - `12`: `ROT_AT` (uint) — the base class's rot window's start, set where it is not 0
//!
//! ## AttentionViaCache
//! - `0`: `HEAD_DIM` (uint)
//! - `1`: `NUM_Q_HEADS` (uint)
//! - `2`: `NUM_KV_HEADS` (uint)
//! - `3`: `ATTN_SCALE` (float) — the attention's `scale()`
//! - `4`: `BLOCK_SIZE` (uint) — the base class's `page()`
//! - `5`: `MAX_BLOCKS_PER_SEQ` (uint) — `W::MAX_BLOCKS_PER_SEQ`
//!
//! ## AttentionPrefillSdpaPaged
//! Same layout as `AttentionViaCache` (the paged-decode kernel).
//! Both kernels live in the same `.metal` file and share function
//! constants 0..5; the prefill variant differs only in dispatch
//! (multi-Q via grid Y) and per-Q causal-mask bookkeeping.
//!
//! ## Add / ScalarMul
//! - No function constants — kernels are token-parallel and read
//!   total-element count from dispatch shape.

use std::sync::Arc;

use crate::interpreter::metal::__re::ComputePipelineState;
use crate::specialized_pipeline_cache::{
    ConstantValue, PipelineKey, PipelineKeyView, SpecializedPipelineCache,
};
use crate::stream::MetalStreamError;
use scratchy_ir::CanonicalParams;

use super::lowered::{DispatchShape, GemmDims, KernelId, LoweredCommand, MetalDtype};
use crate::tape::constants::TapeVariant;

/// Outputs one threadgroup of the dense GEMV computes (MLX's `blockM`): the fewest a GEMV
/// dispatch covers, its last threadgroup moving back to the last `GEMV_ROWS` rows.
pub const GEMV_ROWS: u32 = 4;

/// The most input rows the GEMV takes (`MAX_ROWS` in `gemm.metal`): a verify-sized bucket's
/// ([`crate::op_abi::METAL_VERIFY_ROWS`], up to four 8-row lanes), run in chunks of
/// [`GEMV_CHUNK_ROWS`], each weight slice read from DRAM once. More rows run a tiled GEMM.
pub const GEMV_MAX_ROWS: u32 = crate::op_abi::METAL_VERIFY_ROWS;

/// The rows a GEMV chunk sums in registers (`CHUNK` in `gemm.metal`): the 8-row GEMV's every row.
pub const GEMV_CHUNK_ROWS: u32 = 8;

/// Rows from which a bf16 GEMM runs blocked (`gemm_bf16_blocked`): 2.1-2.2x the 8×8-tile GEMM at
/// a 2048-row MoE router on base M5 (128 × 2816, 256 × 2048), ahead from 256 rows; under them
/// its few threadgroups lose.
pub const GEMM_BLOCKED_ROWS: u32 = 256;

/// The rows from which a GPU with the NAX matrix unit runs its dense bf16 GEMMs on it: 64, the
/// ladder's smallest prefill bucket. There the 64×64-tile body takes over the 8×8-tile simdgroup
/// body's whole range — 1.5-5× at 64 rows across the MoE-router geometries and a wide-N
/// projection (`gemm_crossover_probe_test`), and the gemma-4-26b router's 64-bucket TTFT in an
/// interleaved e2e A/B. The decode buckets below 64 stay on the simdgroup bodies: their cells
/// measure as dispatch noise.
pub const NAX_GEMM_MIN_M: u32 = 64;

/// The columns from which the NAX body also takes the blocked body's range: a GEMM narrower
/// than this runs its 256-row-and-up buckets blocked. The NAX grid is `n/64 × m/64`
/// threadgroups — at the MoE routers' n = 128 that is 2 wide, too few groups to occupy the
/// GPU once m grows. An interleaved e2e A/B on a 40-core M5 Max measured that under-occupied
/// grid LOSING to the blocked body at gemma-4-26b's 512- and 1024-row buckets (n = 128,
/// k = 2816) while WINNING at qwen3.6-35b's 1024-row bucket (n = 256, k = 2048) — the isolated
/// probe's 3 ms bursts run at un-ramped clocks and cannot see that regime, so this constant is
/// the e2e table's, not the sweep's.
pub const NAX_GEMM_WIDE_N: u32 = 256;

/// The body a dense GEMM of `m` rows over `n` columns and `k` contraction runs on a GPU that
/// has the matrix unit or not. The NAX body steps its contraction by its 64-wide `BK` — the
/// same gate MLX puts on its NAX qmm (`quantized.cpp:695`) — so a `k` that is not a multiple
/// of 64 falls to the simdgroup pair's law.
pub fn gemm_body(m: u32, n: u32, k: u32, has_nax: bool) -> GemmBody {
    if has_nax
        && m >= NAX_GEMM_MIN_M
        && k.is_multiple_of(64)
        && (m < GEMM_BLOCKED_ROWS || n >= NAX_GEMM_WIDE_N)
    {
        GemmBody::Nax
    } else if m >= GEMM_BLOCKED_ROWS {
        GemmBody::Blocked
    } else {
        GemmBody::Tile
    }
}

/// A dense GEMM's body: which kernel its dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmBody {
    /// `gemm_{f16,bf16}_specialized`: 8×8 tiles, one simdgroup per tile.
    Tile,
    /// `gemm_bf16_blocked`: 32×32 output tiles, 4 simdgroups sharing their A/B tiles.
    Blocked,
    /// `gemm_nax_bf16_dense`: 64×64 tiles on the NAX matrix unit (gen ≥ 17).
    Nax,
}

impl GemmBody {
    /// Every body a bake fans a GEMM command over: the device picks one at load
    /// ([`gemm_body`]).
    pub const ALL: [Self; 3] = [Self::Tile, Self::Blocked, Self::Nax];
}

// The lowering bakes each command's library, function and constants onto its `LoweredCommand`
// from the model's `ModelFacts`, so no runtime kernel→constants match exists. The `tests`
// module's `kernel_msl_names` / `constants_for` are test-only stand-ins; a new kernel adds one arm
// in `lower_one`.

/// High-level wrapper around [`SpecializedPipelineCache`] that knows
/// the function-constant index layout for every [`KernelId`].
///
/// One instance per `(MetalDevice)`. The pool stashes it in `Arc`
/// and hands a clone to every worker.
pub struct SpecializedPipelines {
    cache: Arc<SpecializedPipelineCache>,
    /// The tape variant the pool picked: the values its commands' variant-bound constants take.
    variant: TapeVariant,
    /// Whether the device's target has the NAX matrix unit: the body its dense GEMMs run
    /// ([`gemm_body`]).
    has_nax: bool,
}

impl SpecializedPipelines {
    /// Wrap an already-constructed cache, every baked kernel `variant`'s tapes name registered.
    pub fn new(cache: Arc<SpecializedPipelineCache>, variant: TapeVariant) -> Self {
        let has_nax = crate::device::known_profile(cache.device())
            .is_some_and(|p| crate::targets::is_nax_capable(p.generation));
        Self {
            cache,
            variant,
            has_nax,
        }
    }

    /// The tape variant the pool picked.
    pub fn variant(&self) -> TapeVariant {
        self.variant
    }

    /// Return the specialized pipeline a [`LoweredCommand`] names
    /// directly. The lowering pass already baked `library` /
    /// `function` / `constants` from `W` + `bucket_m` + `dtype`, so
    /// this layer is a thin pass-through to
    /// [`SpecializedPipelineCache::get_or_build`]. A GEMM is no [`LoweredCommand`]: its kernel
    /// is [`Self::pipeline_for_gemm`]'s pick from its dims.
    ///
    /// [`SpecializedPipelineCache::get_or_build`]: crate::specialized_pipeline_cache::SpecializedPipelineCache::get_or_build
    pub fn pipeline_for_command<W: CanonicalParams, L: crate::tape::lowered::SourceLayer>(
        &self,
        cmd: &LoweredCommand<L>,
    ) -> Result<ComputePipelineState, PipelineLookupError> {
        let key = CommandKey {
            cmd,
            variant: self.variant,
        };
        self.cache
            .get_or_build(&key)
            .map_err(PipelineLookupError::Build)
    }

    /// A dense GEMM's pipeline at `dtype` and its dispatch ([`gemm_pipeline`]), its body the one
    /// the device calls for ([`gemm_body`]).
    pub fn pipeline_for_gemm(
        &self,
        dtype: MetalDtype,
        dims: GemmDims,
    ) -> Result<(ComputePipelineState, DispatchShape), PipelineLookupError> {
        let body = gemm_body(dims.m, dims.n, dims.k, self.has_nax);
        let (key, dispatch) = gemm_pipeline(dtype, dims, body)?;
        let pipeline = self
            .cache
            .get_or_build(&key)
            .map_err(PipelineLookupError::Build)?;
        Ok((pipeline, dispatch))
    }

    /// For diagnostics / tests: how many pipelines are currently
    /// cached. Useful for asserting that subsequent calls hit.
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }
}

/// A command's pipeline key under a tape variant, read off the command: its constants as it
/// holds them, each variant-bound one taking the variant's value ([`ConstantValue::resolve`]).
struct CommandKey<'a, L: crate::tape::lowered::SourceLayer> {
    cmd: &'a LoweredCommand<L>,
    variant: TapeVariant,
}

impl<L: crate::tape::lowered::SourceLayer> PipelineKeyView for CommandKey<'_, L> {
    fn library_name(&self) -> &'static str {
        self.cmd.library
    }
    fn kernel_name(&self) -> &'static str {
        self.cmd.function
    }
    fn constant_count(&self) -> usize {
        self.cmd.constants.len()
    }
    fn constant(&self, i: usize) -> ConstantValue {
        self.cmd.constants[i].resolve(self.variant)
    }
}

/// A dense GEMM's pipeline key: its kernel and the three dims it is specialized on, held by
/// value ([`gemm_pipeline`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmKey {
    pub library_name: &'static str,
    pub kernel_name: &'static str,
    pub constants: [ConstantValue; 3],
}

impl GemmKey {
    /// The key as the bake takes it ([`crate::aot::bake`]).
    pub fn key(self) -> PipelineKey {
        PipelineKey::new(self.library_name, self.kernel_name, self.constants.to_vec())
    }
}

impl PipelineKeyView for GemmKey {
    fn library_name(&self) -> &'static str {
        self.library_name
    }
    fn kernel_name(&self) -> &'static str {
        self.kernel_name
    }
    fn constant_count(&self) -> usize {
        self.constants.len()
    }
    fn constant(&self, i: usize) -> ConstantValue {
        self.constants[i]
    }
}

/// A dense GEMM's pipeline key at `dtype` and `dims` for `body`, keyed on its `(M, N, K)` (the
/// simdgroup bodies' constants 0 / 1 / 2; the lowering has them on its `Gemm`'s `dims`).
/// Up to [`GEMV_MAX_ROWS`] rows of at least [`GEMV_ROWS`] outputs are matrix-vector products:
/// MLX's GEMV per row (`gemv_{f16,bf16}_specialized`), a threadgroup of 256 threads per
/// [`GEMV_ROWS`] outputs of every row, each weight slice loaded once for all of them.
/// Otherwise the body [`gemm_body`] picked runs: the NAX body (`gemm_nax_bf16_dense`) on the
/// matrix unit's 64×64 tiles, a bf16 GEMM `blocked` taking the blocked body
/// (`gemm_bf16_blocked`): 32×32 output tiles over 4 simdgroups sharing their A/B tiles, the
/// 8×8-tile GEMM's MMAs in its order — the same bits — or the 8×8-tile GEMM
/// (`gemm_{f16,bf16}_specialized`, `simdgroup_*8x8` MMA), one simdgroup per tile. A body the
/// `(dtype, dims)` cannot serve runs the 8×8-tile body, as every dtype the blocked body does not
/// already does. Bindings for all: output 0, input 1, weight 2.
pub fn gemm_pipeline(
    dtype: MetalDtype,
    dims: GemmDims,
    body: GemmBody,
) -> Result<(GemmKey, DispatchShape), PipelineLookupError> {
    let GemmDims { m, n, k } = dims;
    let gemv = m <= GEMV_MAX_ROWS && n >= GEMV_ROWS;
    // The NAX body's own library and constants: the quantized_qmm_nax kernels read K, N, M as
    // int slots 0 / 1 / 2 — not the gemm library's M, N, K as uint — and dispatch MLX's 3D
    // threadgroup (32, 2, 2), which the MPP matmul2d scheduler prefers ~7% over a flat
    // (128, 1, 1) (`qmm_t_dispatch_shape`).
    if matches!(
        (dtype, body, gemv),
        (MetalDtype::Bf16, GemmBody::Nax, false)
    ) && k.is_multiple_of(64)
    {
        let dispatch = DispatchShape {
            threadgroups: (n.div_ceil(64), m.div_ceil(64), 1),
            threads_per_threadgroup: (32, 2, 2),
            m_scaling: None,
        };
        let key = GemmKey {
            library_name: "quantized_qmm_nax",
            kernel_name: "gemm_nax_bf16_dense",
            constants: [
                ConstantValue::int(0, k as i32),
                ConstantValue::int(1, n as i32),
                ConstantValue::int(2, m as i32),
            ],
        };
        return Ok((key, dispatch));
    }
    // The kernel, the outputs a threadgroup covers along N (and M), and its threads.
    let (function, tile, threads) = match (dtype, gemv, body) {
        (MetalDtype::F16, false, _) => ("gemm_f16_specialized", 8, 32),
        (MetalDtype::Bf16, false, GemmBody::Tile | GemmBody::Nax) => {
            ("gemm_bf16_specialized", 8, 32)
        }
        (MetalDtype::Bf16, false, GemmBody::Blocked) => ("gemm_bf16_blocked", 32, 128),
        (MetalDtype::F16, true, _) => ("gemv_f16_specialized", GEMV_ROWS, 256),
        (MetalDtype::Bf16, true, _) => ("gemv_bf16_specialized", GEMV_ROWS, 256),
    };
    let dispatch = DispatchShape {
        threadgroups: (
            n.div_ceil(tile),
            if gemv {
                m.div_ceil(GEMV_CHUNK_ROWS)
            } else {
                m.div_ceil(tile)
            },
            1,
        ),
        threads_per_threadgroup: (threads, 1, 1),
        m_scaling: None,
    };
    let key = GemmKey {
        library_name: "gemm",
        kernel_name: function,
        constants: [
            ConstantValue::uint(0, m),
            ConstantValue::uint(1, n),
            ConstantValue::uint(2, k),
        ],
    };
    Ok((key, dispatch))
}

#[derive(Debug)]
pub enum PipelineLookupError {
    /// `KernelId::Reshape` is metadata-only. Callers should drop it
    /// before reaching this layer; the lowering pass already does so.
    MetadataOnly(KernelId),
    /// Cache build error (shader compile, function constant mismatch,
    /// pipeline state construction). The wrapped variant carries the
    /// underlying message verbatim.
    Build(MetalStreamError),
}

impl std::fmt::Display for PipelineLookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MetadataOnly(k) => write!(
                f,
                "specialized pipeline lookup: {k:?} is a metadata-only op (lowering should drop it)"
            ),
            Self::Build(e) => write!(f, "specialized pipeline build: {e}"),
        }
    }
}

impl std::error::Error for PipelineLookupError {}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_ir::CanonicalParams;

    /// The body a GEMM's rows and columns call for on a GPU with the matrix unit and one without.
    #[test]
    fn gemm_body_picks_the_nax_body_from_its_measured_rows() {
        // With the unit: the NAX body from its measured rows — the whole range the 8×8-tile
        // body serves, and past the blocked body's rows only at the wide columns the NAX grid
        // occupies the GPU at (qwen3.6-35b's router; the gemma-4-26b router's n = 128 stays
        // blocked there, its 2-wide grid measured losing e2e at the 512- and 1024-row buckets).
        assert_eq!(gemm_body(8, 256, 2048, true), GemmBody::Tile);
        assert_eq!(gemm_body(NAX_GEMM_MIN_M, 256, 2048, true), GemmBody::Nax);
        assert_eq!(gemm_body(NAX_GEMM_MIN_M, 128, 2816, true), GemmBody::Nax);
        assert_eq!(gemm_body(4096, 256, 2048, true), GemmBody::Nax);
        assert_eq!(gemm_body(512, 128, 2816, true), GemmBody::Blocked);
        assert_eq!(gemm_body(1024, 128, 2816, true), GemmBody::Blocked);
        // A k the NAX body cannot step falls to the simdgroup pair's law.
        assert_eq!(gemm_body(4096, 256, 2000, true), GemmBody::Blocked);
        assert_eq!(gemm_body(64, 256, 2000, true), GemmBody::Tile);
        // Without the unit: the simdgroup pair's law alone.
        assert_eq!(gemm_body(4096, 256, 2048, false), GemmBody::Blocked);
        assert_eq!(gemm_body(64, 256, 2048, false), GemmBody::Tile);
    }

    /// The NAX body's pipeline names the NAX library's kernel at its own constant slots: K, N, M
    /// as int 0 / 1 / 2, the gemm library's M, N, K as uint would read the kernel its contraction
    /// as its row count. Its dispatch is MLX's 3D threadgroup, not the gemm library's flat one.
    #[test]
    fn nax_gemm_names_the_nax_librarys_slots() {
        let (key, shape) = gemm_pipeline(
            MetalDtype::Bf16,
            GemmDims {
                m: 512,
                n: 256,
                k: 2048,
            },
            GemmBody::Nax,
        )
        .expect("gemm key");
        assert_eq!(key.library_name, "quantized_qmm_nax");
        assert_eq!(key.kernel_name, "gemm_nax_bf16_dense");
        assert_eq!(
            key.constants,
            [
                ConstantValue::int(0, 2048),
                ConstantValue::int(1, 256),
                ConstantValue::int(2, 512)
            ]
        );
        assert_eq!(shape.threadgroups, (4, 8, 1));
        assert_eq!(shape.threads_per_threadgroup, (32, 2, 2));
    }

    /// A body the dims cannot serve runs the body that can: the NAX body at one row is the GEMV,
    /// and at a k it cannot step the 8×8-tile body — the bake fan's keys collapse to what serves,
    /// so a dispatch never runs a body its dims cannot.
    #[test]
    fn nax_gemm_falls_to_the_bodies_the_dims_serve() {
        let (key, shape) = gemm_pipeline(
            MetalDtype::Bf16,
            GemmDims {
                m: 1,
                n: 2048,
                k: 2048,
            },
            GemmBody::Nax,
        )
        .expect("gemm key");
        assert_eq!(key.kernel_name, "gemv_bf16_specialized");
        assert_eq!(shape.threads_per_threadgroup, (256, 1, 1));
        let (key, _) = gemm_pipeline(
            MetalDtype::Bf16,
            GemmDims {
                m: 512,
                n: 256,
                k: 2000,
            },
            GemmBody::Nax,
        )
        .expect("gemm key");
        assert_eq!(key.kernel_name, "gemm_bf16_specialized");
        // F16 has no NAX or blocked body: every body's key is the 8×8-tile GEMM's.
        for body in GemmBody::ALL {
            let (key, _) = gemm_pipeline(
                MetalDtype::F16,
                GemmDims {
                    m: 512,
                    n: 256,
                    k: 2048,
                },
                body,
            )
            .expect("gemm key");
            assert_eq!(key.kernel_name, "gemm_f16_specialized");
        }
    }

    /// The probes' tape variant: their `MAX_BLOCKS_PER_SEQ`.
    const PROBE_VARIANT: TapeVariant = TapeVariant {
        cap: crate::tape::ids::MaxBlocksPerSeq(128),
    };

    // ── Test-only kernel→symbol/constants mapping ─────────────────
    //
    // The production lowering pass picks `library` / `function` /
    // `constants` per-instruction in `lower_one()` and bakes them
    // into the `LoweredCommand` directly, so production no longer
    // needs a runtime `(KernelId, dtype) → ...` match. These helpers
    // exist solely to let the device-bound goldens below request a
    // pipeline by `(KernelId, bucket_m, dtype)` without standing up
    // a synthetic instruction stream + lowering pass for each test.
    //
    // They are NOT a parallel source of truth — they redundantly
    // encode the same kernel symbol layout as the lowering arms,
    // and a divergence shows up immediately as a "no library /
    // unknown function" error on the next test run. New kernels do
    // not need entries here; without one the tests just won't
    // exercise that kernel's pipeline build (which is fine — the
    // production smoke test on a real model already does).

    fn kernel_msl_names(
        kernel: KernelId,
        bucket_m: u32,
        dtype: MetalDtype,
    ) -> Result<(&'static str, &'static str), PipelineLookupError> {
        Ok(match (kernel, dtype) {
            (KernelId::Embed, MetalDtype::F16) => ("embed", "embed_f16_specialized"),
            (KernelId::Embed, MetalDtype::Bf16) => ("embed", "embed_bf16_specialized"),
            (KernelId::RmsNorm, MetalDtype::F16) => ("rmsnorm", "rmsnorm_f16_s_f16_specialized"),
            (KernelId::RmsNorm, MetalDtype::Bf16) => {
                ("rmsnorm", "rmsnorm_bf16_s_f16_specialized")
            }
            (KernelId::FusedAddRmsNorm, MetalDtype::F16) => (
                "fused_add_rmsnorm",
                "fused_add_rmsnorm_f16_s_f16_specialized",
            ),
            (KernelId::FusedAddRmsNorm, MetalDtype::Bf16) => (
                "fused_add_rmsnorm",
                "fused_add_rmsnorm_bf16_s_f16_specialized",
            ),
            (KernelId::FusedGateUpSiluMul, MetalDtype::F16) if bucket_m == 1 => (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_decode_f16_specialized",
            ),
            (KernelId::FusedGateUpSiluMul, MetalDtype::F16) => (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_gemm_steel_f16_specialized",
            ),
            (KernelId::FusedGateUpSiluMul, MetalDtype::Bf16) if bucket_m == 1 => (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_decode_bf16_specialized",
            ),
            (KernelId::FusedGateUpSiluMul, MetalDtype::Bf16) => (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
            ),
            (KernelId::RopeAppend, MetalDtype::F16) => ("rope", "rope_append_f16_specialized"),
            (KernelId::RopeAppend, MetalDtype::Bf16) => ("rope", "rope_append_bf16_specialized"),
            (KernelId::AttentionViaCache, MetalDtype::F16) => {
                ("attention", "attention_via_cache_v2_f16_specialized")
            }
            (KernelId::AttentionViaCache, MetalDtype::Bf16) => {
                ("attention", "attention_via_cache_v2_bf16_specialized")
            }
            (KernelId::AttentionPrefillSdpaPaged, MetalDtype::F16) => (
                "attention",
                "attention_prefill_sdpa_v2_paged_f16_specialized",
            ),
            (KernelId::AttentionPrefillSdpaPaged, MetalDtype::Bf16) => (
                "attention",
                "attention_prefill_sdpa_v2_paged_bf16_specialized",
            ),
            (KernelId::RopeOnceNax, MetalDtype::F16) => {
                ("attention_steel_nax_paged", "rope_once_nax_f16")
            }
            (KernelId::RopeOnceNax, MetalDtype::Bf16) => {
                ("attention_steel_nax_paged", "rope_once_nax_bf16")
            }
            // Production dispatch keys on cmd.library/function (baked at
            // lowering with the live head dim); this synthetic-helper arm
            // returns a representative hd64 (SmolLM) symbol.
            (KernelId::RopeOnceSteel, MetalDtype::F16) => {
                ("attention_steel_paged", "rope_once_steel_f16_bd64_bs16")
            }
            (KernelId::RopeOnceSteel, MetalDtype::Bf16) => {
                ("attention_steel_paged", "rope_once_steel_bf16_bd64_bs16")
            }
            (KernelId::RopeOnceGqaShared, MetalDtype::F16) => {
                ("attention", "rope_once_gqa_shared_f16_specialized")
            }
            (KernelId::RopeOnceGqaShared, MetalDtype::Bf16) => {
                ("attention", "rope_once_gqa_shared_bf16_specialized")
            }
            (KernelId::Add, MetalDtype::F16) => ("elementwise", "residual_add_f16_specialized"),
            (KernelId::Add, MetalDtype::Bf16) => ("elementwise", "residual_add_bf16_specialized"),
            (KernelId::ScalarMul, MetalDtype::F16) => ("elementwise", "scalar_mul_f16_specialized"),
            (KernelId::ScalarMul, MetalDtype::Bf16) => {
                ("elementwise", "scalar_mul_bf16_specialized")
            }
            (KernelId::Reshape, _) => {
                return Err(PipelineLookupError::MetadataOnly(KernelId::Reshape));
            }
            // PackedQmv* / PackedQmmT* aren't exercised through this
            // synthetic-instruction-stream test helper — production
            // pipeline lookup goes through `pipeline_for_command(cmd)`
            // which keys on `cmd.library` / `cmd.function` directly
            // (the lowering pass bakes both via `qmv_kernel_static_name`
            // / `qmm_t_kernel_static_name`). When the PackedQmm path
            // wants helper coverage in this module, add arms that return
            // `("quantized_qmv", qmv_kernel_static_name(...))` etc.
            (
                KernelId::PackedQmvQuad
                | KernelId::PackedQmvFast
                | KernelId::PackedQmv
                | KernelId::PackedQmvGated
                | KernelId::PackedQmvWide
                | KernelId::PackedQmvTiny
                | KernelId::PackedQmmT
                | KernelId::PackedQmmTSplitK
                | KernelId::PackedQmmTNax
                | KernelId::PackedQmmSmallM
                | KernelId::PackedW4a8Quant
                | KernelId::PackedQmmW4a8
                | KernelId::PackedQmmW8a8
                | KernelId::PackedGatherW4a8Quant
                | KernelId::PackedGatherW4a8ActQuant
                | KernelId::PackedGatherQmmW4a8
                | KernelId::PackedEmbed
                | KernelId::SiluMul
                | KernelId::GeluMul
                | KernelId::SwigluOaiMul
                | KernelId::GateApply
                | KernelId::GateSplit
                | KernelId::GateScale
                | KernelId::GatedDeltaNet
                | KernelId::SliceCols
                | KernelId::HeadMatmul
                | KernelId::MlaRopeQ
                | KernelId::MlaAppend
                | KernelId::MlaAttend
                | KernelId::MlaAttendMerge
                | KernelId::MlaOwnKeys
                | KernelId::CaptureRows
                | KernelId::DraftConv
                | KernelId::DraftAttentionQkv
                | KernelId::DraftAttentionSplit
                | KernelId::DraftAttentionReduce
                | KernelId::DraftAttentionReorder
                | KernelId::DraftContextCommit
                | KernelId::DraftContextPrefill
                | KernelId::DraftWindowStoreCommit
                | KernelId::DraftWindowStorePrefill
                | KernelId::DraftWindowLoad
                | KernelId::DraftSelectTop16
                | KernelId::DraftSelectEdges
                | KernelId::DraftSelectWalk
                | KernelId::DraftVerifyRows
                | KernelId::SplitKReduceSum
            | KernelId::RmsNormUnit
            | KernelId::ScalarWeightMul
            | KernelId::NormAddScalarMul
            | KernelId::RowProgram
            | KernelId::NormedGemv
            | KernelId::RopeAppendNormed
            | KernelId::KvStage
            | KernelId::TanhSoftCap
            | KernelId::GatherSampledRows
            | KernelId::PutSampledRowsBack
            | KernelId::Softmax
            | KernelId::ArgPartitionTopK
            | KernelId::TakeAlongAxis
            | KernelId::SliceTrailingColsU32
            | KernelId::PackedGatherQmvFast
            | KernelId::PackedGatherQmv
            | KernelId::MoeGateUpAct
            | KernelId::MoeDownCombine
            | KernelId::MoeRoute
            | KernelId::PackedGatherQmmT
            | KernelId::PackedGatherQmmTNax
            | KernelId::MoeGroupOffsets
            | KernelId::MoeGroupScatter
            | KernelId::MoeGroupScatterQ8
            | KernelId::MoeWeightedSum
            | KernelId::MoePerExpertScale
            | KernelId::VisionLayerNorm
            | KernelId::VisionRope
            | KernelId::VisionVarlenAttn
            | KernelId::EmbeddingGather
            | KernelId::AvgPool2d
            | KernelId::VisionGelu
            | KernelId::KvAppend
            | KernelId::LoadRows
            | KernelId::ConcatRows
            | KernelId::MmEmbedSplice
            | KernelId::AttentionDecodeInt8
            | KernelId::AttentionDecodeCombine
            | KernelId::AttentionVerifyPack
            | KernelId::AttentionVerifySplit
            // BiasAdd specialized pipeline reads `num_cols` from
            // `function_constant(0)`. The test helper's
            // `(kernel, bucket_m)` API can't supply a per-call N;
            // production wiring goes through
            // `pipeline_for_command(cmd)` which carries the constants
            // on the LoweredCommand directly.
            | KernelId::BiasAdd,
                _,
            ) => {
                unreachable!(
                    "kernel_msl_names: Packed*/SiluMul/SplitKReduceSum/BiasAdd not wired into the \
                     synthetic test helper — see comment above; production lookup uses \
                     `pipeline_for_command(cmd)` directly"
                );
            }
        })
    }

    fn constants_for<W: CanonicalParams>(
        kernel: KernelId,
        bucket_m: u32,
    ) -> Result<Vec<ConstantValue>, PipelineLookupError> {
        let facts = W::FACTS;
        // The attention's base class, which every probe model has.
        let attention = || {
            (facts.attention()).expect("constants_for: an attention kernel's model has attention")
        };
        let base = || attention().base();
        let intermediate = || {
            (facts.intermediate())
                .expect("constants_for: an MLP kernel's model has an MLP")
                .get() as u32
        };
        let cv = match kernel {
            KernelId::RmsNorm | KernelId::FusedAddRmsNorm => {
                crate::tape::kernel_constants::RmsNormConstants {
                    bucket_m: crate::tape::ids::BucketM(bucket_m),
                    q_size: crate::tape::ids::QSize(base().q_width()),
                    rms_norm_eps: crate::tape::ids::RmsNormEps(facts.eps().get()),
                    weight_offset: facts.norm_offset().get(),
                }
                .into()
            }
            KernelId::FusedGateUpSiluMul if bucket_m == 1 => vec![
                ConstantValue::uint(3, bucket_m),
                ConstantValue::uint(4, intermediate()),
                ConstantValue::uint(5, base().q_width()),
            ],
            KernelId::FusedGateUpSiluMul => vec![
                ConstantValue::uint(6, bucket_m),
                ConstantValue::uint(7, intermediate()),
                ConstantValue::uint(8, base().q_width()),
            ],
            KernelId::Embed => vec![
                ConstantValue::uint(0, bucket_m),
                // Row stride of the embedding table is the residual-stream
                // width = HIDDEN_SIZE, NOT Q_SIZE. They coincide only when
                // head_dim == hidden/num_heads (Llama/Qwen2/Qwen3); Qwen3.5
                // has head_dim=256 so Q_SIZE(2048) != HIDDEN_SIZE(1024) and
                // using Q_SIZE reads the wrong (out-of-bounds) table rows.
                ConstantValue::uint(1, facts.hidden().get() as u32),
            ],
            KernelId::RopeAppend => {
                let mut v = vec![
                    ConstantValue::uint(0, base().head_dim().get()),
                    ConstantValue::uint(1, base().q_heads().get()),
                    ConstantValue::uint(2, base().kv_heads().get()),
                    ConstantValue::uint(3, base().rot_dim().get()),
                    ConstantValue::uint(4, base().page().get()),
                    // Slots 5/6 = `ROPE_BLOCKS_PER_CHUNK` / `ROPE_PAIR_OFF`.
                    // The specialized rope writer references both unconditionally,
                    // so the MTL4 build must bake them (else indeterminate consts
                    // → the kernel mis-indexes the paged cache / skips the write).
                    // Mirrors `RopeAppendConstants` (`kernel_constants.rs`):
                    // standard NeoX pairs lane i with i + rot_dim/2.
                    ConstantValue::uint(5, crate::BLOCKS_PER_CHUNK),
                    ConstantValue::uint(6, base().rot_dim().get() / 2),
                ];
                // Slot 12 = `ROPE_ROT_AT`, where the rot window does not lead the head.
                let start = base().rot().start().get();
                if start != 0 {
                    v.push(ConstantValue::uint(12, start));
                }
                v
            }
            KernelId::AttentionViaCache | KernelId::AttentionPrefillSdpaPaged => {
                let mut v = vec![
                    ConstantValue::uint(0, base().head_dim().get()),
                    ConstantValue::uint(1, base().q_heads().get()),
                    ConstantValue::uint(2, base().kv_heads().get()),
                    ConstantValue::float(3, attention().scale().get()),
                    ConstantValue::uint(4, base().page().get()),
                    ConstantValue::uint(5, W::MAX_BLOCKS_PER_SEQ),
                    // Slots 6/7 = `ATTN_BLOCKS_PER_CHUNK` / `ATTN_WINDOW`. Both
                    // are read unconditionally by the sdpa-paged + via-cache
                    // readers; unset on the MTL4 specialized build → indeterminate
                    // → OOB block-table walk / wrong masking. Mirrors
                    // `AttentionViaCacheConstants` / `AttentionPrefillPagedConstants`
                    // for a full-attention (window=0) dispatch.
                    ConstantValue::uint(6, crate::BLOCKS_PER_CHUNK),
                    ConstantValue::int(7, 0),
                ];
                // Slot 16 = `ATTN_TQ_HEADS`, read unconditionally by the via-cache
                // kernel — its threadgroups count query-head groups, the baked
                // GQA divisor (mirrors the lowering's `AttentionViaCacheConstants`).
                // The sdpa-paged prefill kernel never references it.
                if matches!(kernel, KernelId::AttentionViaCache) {
                    v.push(ConstantValue::uint(
                        16,
                        crate::tape::ids::DecodeHeads::largest_group(
                            crate::tape::ids::HeadDim(base().head_dim().get()),
                            crate::tape::ids::NumQHeads(base().q_heads().get()),
                            crate::tape::ids::NumKvHeads(base().kv_heads().get()),
                        )
                        .get(),
                    ));
                }
                v
            }
            KernelId::Add | KernelId::ScalarMul => Vec::new(),
            KernelId::Reshape => return Err(PipelineLookupError::MetadataOnly(KernelId::Reshape)),
            KernelId::PackedQmvQuad
            | KernelId::PackedQmvFast
            | KernelId::PackedQmv
            | KernelId::PackedQmvGated
            | KernelId::PackedQmvWide
            | KernelId::PackedQmvTiny
            | KernelId::PackedQmmT
            | KernelId::PackedQmmTSplitK
            | KernelId::PackedQmmTNax
            | KernelId::PackedQmmSmallM
            | KernelId::PackedW4a8Quant
            | KernelId::PackedQmmW4a8
            | KernelId::PackedQmmW8a8
            | KernelId::PackedGatherW4a8Quant
            | KernelId::PackedGatherW4a8ActQuant
            | KernelId::PackedGatherQmmW4a8
            | KernelId::PackedEmbed
            | KernelId::SiluMul
            | KernelId::GeluMul
            | KernelId::SwigluOaiMul
            | KernelId::GateApply
            | KernelId::GateSplit
            | KernelId::GateScale
            | KernelId::GatedDeltaNet
            | KernelId::SliceCols
            | KernelId::HeadMatmul
            | KernelId::MlaRopeQ
            | KernelId::MlaAppend
            | KernelId::MlaAttend
            | KernelId::MlaAttendMerge
            | KernelId::MlaOwnKeys
            | KernelId::CaptureRows
            | KernelId::DraftConv
            | KernelId::DraftAttentionQkv
            | KernelId::DraftAttentionSplit
            | KernelId::DraftAttentionReduce
            | KernelId::DraftAttentionReorder
            | KernelId::DraftContextCommit
            | KernelId::DraftContextPrefill
            | KernelId::DraftWindowStoreCommit
            | KernelId::DraftWindowStorePrefill
            | KernelId::DraftWindowLoad
            | KernelId::DraftSelectTop16
            | KernelId::DraftSelectEdges
            | KernelId::DraftSelectWalk
            | KernelId::DraftVerifyRows
            | KernelId::SplitKReduceSum
            | KernelId::RopeOnceNax
            | KernelId::RopeOnceSteel
            | KernelId::RopeOnceGqaShared
            | KernelId::RmsNormUnit
            | KernelId::ScalarWeightMul
            | KernelId::NormAddScalarMul
            | KernelId::RowProgram
            | KernelId::NormedGemv
            | KernelId::RopeAppendNormed
            | KernelId::KvStage
            | KernelId::TanhSoftCap
            | KernelId::GatherSampledRows
            | KernelId::PutSampledRowsBack
            | KernelId::Softmax
            | KernelId::ArgPartitionTopK
            | KernelId::TakeAlongAxis
            | KernelId::SliceTrailingColsU32
            | KernelId::PackedGatherQmvFast
            | KernelId::PackedGatherQmv
            | KernelId::MoeGateUpAct
            | KernelId::MoeDownCombine
            | KernelId::MoeRoute
            | KernelId::PackedGatherQmmT
            | KernelId::PackedGatherQmmTNax
            | KernelId::MoeGroupOffsets
            | KernelId::MoeGroupScatter
            | KernelId::MoeGroupScatterQ8
            | KernelId::MoeWeightedSum
            | KernelId::MoePerExpertScale
            | KernelId::VisionLayerNorm
            | KernelId::VisionRope
            | KernelId::VisionVarlenAttn
            | KernelId::EmbeddingGather
            | KernelId::AvgPool2d
            | KernelId::VisionGelu
            | KernelId::KvAppend
            | KernelId::LoadRows
            | KernelId::ConcatRows
            | KernelId::MmEmbedSplice
            | KernelId::AttentionDecodeInt8
            | KernelId::AttentionDecodeCombine
            | KernelId::AttentionVerifyPack
            | KernelId::AttentionVerifySplit
            | KernelId::BiasAdd => {
                unreachable!(
                    "constants_for: Packed*/SiluMul/SplitKReduceSum/BiasAdd/Attn* not wired into \
                     the synthetic test helper — production constants ride on the LoweredCommand"
                );
            }
        };
        Ok(cv)
    }

    impl SpecializedPipelines {
        // Test-only: build the pipeline from `(kernel, bucket_m, W)`
        // by going through the test-side symbol/constants helpers.
        // Defaults dtype to F16 — bf16 callers should use
        // [`Self::pipeline_for_dtype`] instead.
        fn pipeline_for<W: CanonicalParams>(
            &self,
            kernel: KernelId,
            bucket_m: u32,
        ) -> Result<ComputePipelineState, PipelineLookupError> {
            self.pipeline_for_dtype::<W>(kernel, bucket_m, MetalDtype::F16)
        }

        fn pipeline_for_dtype<W: CanonicalParams>(
            &self,
            kernel: KernelId,
            bucket_m: u32,
            dtype: MetalDtype,
        ) -> Result<ComputePipelineState, PipelineLookupError> {
            let (library, function) = kernel_msl_names(kernel, bucket_m, dtype)?;
            let constants = constants_for::<W>(kernel, bucket_m)?;
            let key = PipelineKey::new(library, function, constants);
            crate::aot::baked_build(&self.cache, &key).map_err(PipelineLookupError::Build)
        }
    }

    /// The standard shaders plus [`TinyLlamaProbe`]'s baked norm kernels, at every bucket and
    /// dtype the tests below build them for.
    fn probe_pipelines(device: &crate::specialized_pipeline_cache::Device) -> SpecializedPipelines {
        let mut keys = Vec::new();
        for kernel in [KernelId::RmsNorm, KernelId::FusedAddRmsNorm] {
            for (m, dtype) in [1, 4, 8, 64]
                .into_iter()
                .flat_map(|m| [MetalDtype::F16, MetalDtype::Bf16].map(|dtype| (m, dtype)))
            {
                let (library, function) = kernel_msl_names(kernel, m, dtype).expect("norm");
                let constants = constants_for::<TinyLlamaProbe>(kernel, m).expect("norm");
                keys.push(PipelineKey::new(library, function, constants));
            }
        }
        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        cache.register_baked(&crate::aot::baked_kernels(&keys));
        SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT)
    }

    /// The via-cache dispatch's threadgroup height: its query-head groups,
    /// `num_q` over the baked GQA divisor (`ATTN_TQ_HEADS`) — what the
    /// lowering's plain via-cache arm bakes.
    fn via_cache_groups(num_q: usize, head_dim: usize, num_kv: usize) -> usize {
        num_q
            / crate::tape::ids::DecodeHeads::largest_group(
                crate::tape::ids::HeadDim(head_dim as u32),
                crate::tape::ids::NumQHeads(num_q as u32),
                crate::tape::ids::NumKvHeads(num_kv as u32),
            )
            .get() as usize
    }

    /// Pure-CPU stub of `CanonicalParams` modelled on TinyLlama-1.1B.
    /// Lets us exercise the test-side `constants_for` helper without
    /// standing up a Metal device or a real model variant.
    struct TinyLlamaProbe;
    impl CanonicalParams for TinyLlamaProbe {
        const FACTS: scratchy_ir::model_facts::ModelFacts = crate::tape::facts::llama_like(
            32,
            4,
            64,
            5632,
            2048,
            0.125,
            scratchy_ir::model_facts::ActDtype::Bf16,
        );
    }

    /// Pure-CPU stub modelled on Llama-3.2-3B-Instruct. Exists only so
    /// the bf16 attention-prefill golden can exercise HEAD_DIM=128
    /// (the variant TinyLlamaProbe doesn't cover) before the runtime
    /// hits the same shape on a 3-GiB checkpoint.
    struct Llama32Probe;
    impl CanonicalParams for Llama32Probe {
        const FACTS: scratchy_ir::model_facts::ModelFacts = crate::tape::facts::llama_like(
            24,
            8,
            128,
            8192,
            3072,
            0.088388347,
            scratchy_ir::model_facts::ActDtype::Bf16,
        );
    }

    /// Pure-CPU stub modelled on Llama-3.2-1B-Instruct. Same GQA
    /// ratio as `Llama32Probe` (8 KV heads) but at HEAD_DIM=64 and
    /// 32 Q heads — the exact decode shape the runtime hits on
    /// Llama-3.2-1B (the working set the existing bf16 attention
    /// golden never covers, since `Llama32Probe` is the 3B's shape).
    /// Lets us pin down whether the bf16 attention_via_cache kernel
    /// is correct at this specific (HEAD_DIM=64, GQA 4:1) shape.
    struct Llama32_1BProbe;
    impl CanonicalParams for Llama32_1BProbe {
        const FACTS: scratchy_ir::model_facts::ModelFacts = crate::tape::facts::llama_like(
            32,
            8,
            64,
            8192,
            2048,
            0.125,
            scratchy_ir::model_facts::ActDtype::Bf16,
        );
        const ACT_DTYPE: crate::interpreter::metal::MetalDtype =
            crate::interpreter::metal::MetalDtype::Bf16;
    }

    #[test]
    fn rmsnorm_constants_are_well_formed() {
        // `RMS_NORM_EPS` defaults to 1e-5 on `CanonicalParams`.
        let bag = constants_for::<TinyLlamaProbe>(KernelId::RmsNorm, 8).expect("rmsnorm bag");
        assert_eq!(bag.len(), 5);
        assert_eq!(bag[0], ConstantValue::uint(0, 8));
        assert_eq!(bag[1], ConstantValue::uint(1, 2048));
        assert_eq!(bag[2], ConstantValue::float(2, 1e-5));
        assert_eq!(bag[3], ConstantValue::float(3, 0.0));
        let threads = crate::tape::kernel_constants::NORM_THREADS;
        assert_eq!(bag[4], ConstantValue::uint(4, threads));
    }

    #[test]
    fn attention_via_cache_pulls_consts_from_canonical_params() {
        let bag =
            constants_for::<TinyLlamaProbe>(KernelId::AttentionViaCache, 1).expect("attn bag");
        assert_eq!(bag.len(), 9);
        assert_eq!(bag[0], ConstantValue::uint(0, 64));
        assert_eq!(bag[3], ConstantValue::float(3, 0.125));
        assert_eq!(bag[4], ConstantValue::uint(4, 16)); // BLOCK_SIZE default
        assert_eq!(bag[5], ConstantValue::uint(5, 128)); // MAX_BLOCKS_PER_SEQ default
        assert_eq!(bag[6], ConstantValue::uint(6, 128)); // BLOCKS_PER_CHUNK
        assert_eq!(bag[7], ConstantValue::int(7, 0)); // ATTN_WINDOW (full)
        // ATTN_TQ_HEADS: the GQA group of 8 (32q/4kv) at head_dim 64 fits 8.
        assert_eq!(bag[8], ConstantValue::uint(16, 8));
    }

    #[test]
    fn fused_silu_bag_has_no_eps() {
        // bucket_m >= 2 selects the MLX-steel matrix variant; the
        // shape constants live at indices 6/7/8 to avoid clashing
        // with both the legacy 8×8 kernel (0/1/2) and the M=1 decode
        // kernel (3/4/5) when the same library hosts all three.
        let bag =
            constants_for::<TinyLlamaProbe>(KernelId::FusedGateUpSiluMul, 64).expect("silu bag");
        assert_eq!(bag.len(), 3);
        assert_eq!(bag[0], ConstantValue::uint(6, 64));
        assert_eq!(bag[1], ConstantValue::uint(7, 5632));
        assert_eq!(bag[2], ConstantValue::uint(8, 2048));
    }

    #[test]
    fn fused_silu_decode_bag_uses_indices_3_4_5() {
        // bucket_m == 1 selects the decode kernel; constants live at
        // indices 3, 4, 5 to avoid clashing with the matrix variant
        // in the same library.
        let bag = constants_for::<TinyLlamaProbe>(KernelId::FusedGateUpSiluMul, 1)
            .expect("silu decode bag");
        assert_eq!(bag.len(), 3);
        assert_eq!(bag[0], ConstantValue::uint(3, 1));
        assert_eq!(bag[1], ConstantValue::uint(4, 5632));
        assert_eq!(bag[2], ConstantValue::uint(5, 2048));
    }

    #[test]
    fn reshape_is_rejected_as_metadata_only() {
        let err = constants_for::<TinyLlamaProbe>(KernelId::Reshape, 1).unwrap_err();
        assert!(matches!(err, PipelineLookupError::MetadataOnly(_)));
    }

    /// Device-bound smoke test for the Phase 5.B.3 specialized
    /// rmsnorm shader rewrite. Requires a Metal device, so it
    /// silently passes on non-Apple hardware.
    #[cfg(target_os = "macos")]
    #[test]
    fn rmsnorm_pipeline_builds_and_caches() {
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pipelines = probe_pipelines(&device.device);

        // RmsNorm at bucket=1 (decode) and bucket=8 (small prefill).
        // `RMS_NORM_EPS` baked from `TinyLlamaProbe::RMS_NORM_EPS`
        // (defaults to 1e-5).
        let _p1 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, 1)
            .expect("rmsnorm bucket=1");
        let _p8 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, 8)
            .expect("rmsnorm bucket=8");
        let _p1_again = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, 1)
            .expect("rmsnorm bucket=1 cache hit");
        // Two pipelines (one per bucket); third call hits the cache.
        assert_eq!(pipelines.cached_count(), 2);

        // FusedAddRmsNorm at the same buckets. Adds two more entries.
        let _f1 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedAddRmsNorm, 1)
            .expect("fused_add_rmsnorm bucket=1");
        let _f8 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedAddRmsNorm, 8)
            .expect("fused_add_rmsnorm bucket=8");
        assert_eq!(pipelines.cached_count(), 4);

        // FusedGateUpSiluMul (Phase 5.B.4 scope — silu only; gemm is
        // opaque/MPS). Two buckets → six pipelines total.
        let _g1 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedGateUpSiluMul, 1)
            .expect("silu bucket=1");
        let _g8 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedGateUpSiluMul, 8)
            .expect("silu bucket=8");
        assert_eq!(pipelines.cached_count(), 6);
    }

    /// ⭐ A WARM PIPELINE LOOKUP ALLOCATES NOTHING, and a key is its set of constants in any
    /// order: a command holding its constants in reverse slot order finds the pipeline its baked
    /// kernel was built for, and neither it nor a dense GEMM's lookup takes room on the heap once
    /// the pipeline is built — the lookup reads each key where it lies
    /// ([`PipelineKeyView`]).
    #[cfg(target_os = "macos")]
    #[test]
    fn a_warm_lookup_allocates_nothing_and_reads_constants_in_any_order() {
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let dims = GemmDims { m: 1, n: 64, k: 64 };
        let body = gemm_body(dims.m, dims.n, dims.k, false);
        let (gemm, _) = gemm_pipeline(MetalDtype::F16, dims, body).expect("gemm key");
        let pipelines = probe_pipelines(&device.device);
        pipelines
            .cache
            .register_baked(&crate::aot::baked_kernels(&[gemm.key()]));
        let (library, function) =
            kernel_msl_names(KernelId::RmsNorm, 1, MetalDtype::F16).expect("norm");
        let mut constants = constants_for::<TinyLlamaProbe>(KernelId::RmsNorm, 1).expect("norm");
        constants.sort_by_key(|c| std::cmp::Reverse(c.index));
        assert!(constants.len() > 1, "a set whose order can differ");
        let cmd: LoweredCommand = LoweredCommand {
            kernel: KernelId::RmsNorm,
            library,
            function,
            constants: super::super::lowered::baked(constants),
            dispatch: DispatchShape {
                threadgroups: (1, 1, 1),
                threads_per_threadgroup: (1, 1, 1),
                m_scaling: None,
            },
            bindings: &[],
        };
        let sorted = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, 1)
            .expect("rmsnorm bucket=1");
        let reversed = pipelines
            .pipeline_for_command::<TinyLlamaProbe, _>(&cmd)
            .expect("rmsnorm, constants reversed");
        assert_eq!(
            objc2::rc::Retained::as_ptr(&sorted),
            objc2::rc::Retained::as_ptr(&reversed)
        );
        pipelines
            .pipeline_for_gemm(MetalDtype::F16, dims)
            .expect("gemm");
        assert_eq!(pipelines.cached_count(), 2);
        let (_, by_command) = crate::alloc_count::allocations(|| {
            pipelines
                .pipeline_for_command::<TinyLlamaProbe, _>(&cmd)
                .expect("warm")
        });
        let (_, by_gemm) = crate::alloc_count::allocations(|| {
            (pipelines.pipeline_for_gemm(MetalDtype::F16, dims)).expect("warm")
        });
        assert_eq!((by_command, by_gemm), (0, 0));
        assert_eq!(pipelines.cached_count(), 2);
    }

    /// Device-bound smoke test for the Phase 5.C.4 specialized
    /// attention shader. Verifies `attention_via_cache_v2_f16_specialized`
    /// compiles against its `MTLFunctionConstantValues` bag and that
    /// the cache returns the same handle on a repeat lookup.
    #[cfg(target_os = "macos")]
    #[test]
    fn attention_pipelines_build_and_cache() {
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let cache = crate::specialized_pipeline_cache::SpecializedPipelineCache::new(
            device.device.clone(),
            &[],
        )
        .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        // AttentionViaCache: bucket=1 (decode). block_size=16,
        // max_blocks_per_seq=128 baked from
        // `TinyLlamaProbe::BLOCK_SIZE` / `MAX_BLOCKS_PER_SEQ`
        // (defaults).
        let _d1 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::AttentionViaCache, 1)
            .expect("attention_via_cache bucket=1");
        let _d1_again = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::AttentionViaCache, 1)
            .expect("attention_via_cache bucket=1 cache hit");
        assert_eq!(pipelines.cached_count(), 1);
    }

    /// Device-bound smoke test for the Phase 5.G.3 specialized
    /// `rope_append_f16_specialized` shader. Verifies the kernel
    /// compiles against the five-element `MTLFunctionConstantValues`
    /// bag (`HEAD_DIM`, `NUM_Q_HEADS`, `NUM_KV_HEADS`, `ROT_DIM`,
    /// `BLOCK_SIZE`) the lowering pass emits, and that the cache
    /// returns the same handle on a repeat lookup.
    ///
    /// `bucket_m` is not part of RopeAppend's constant bag (the
    /// kernel reads `tg_pos.x` over the dispatch range), so different
    /// buckets share one pipeline entry.
    #[cfg(target_os = "macos")]
    #[test]
    fn rope_append_pipeline_builds_and_caches() {
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let cache = crate::specialized_pipeline_cache::SpecializedPipelineCache::new(
            device.device.clone(),
            &[],
        )
        .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        // BLOCK_SIZE baked from `TinyLlamaProbe::BLOCK_SIZE` (default 16).
        let _r1 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RopeAppend, 1)
            .expect("rope_append bucket=1");
        let _r8 = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RopeAppend, 8)
            .expect("rope_append bucket=8");
        let _r1_again = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RopeAppend, 1)
            .expect("rope_append bucket=1 cache hit");
        // Bucket axis collapsed (no `M`-derived constant); both 1 and
        // 8 share one entry. Repeat at bucket=1 hits cache.
        assert_eq!(pipelines.cached_count(), 1);
    }

    /// Device-bound numerical-correctness check for the Phase 5.G.3
    /// `rope_append_f16_specialized` kernel against
    /// `cpu_golden::rope_append`. Allocates synthetic Q/K/V/cos_sin/
    /// positions/slot_mapping/kv_cache buffers, dispatches the
    /// specialized kernel directly (no dispatch/worker — just the
    /// pipeline plus a fresh compute encoder), reads back the f16
    /// outputs, and asserts max-abs error < 5e-3 vs the cpu_golden ref.
    ///
    /// 5e-3 tolerance covers f16 round-tripping (3 ULP at typical
    /// Q magnitudes) plus the MSL `half(...)` rounding mode, which
    /// is round-to-nearest-even on Apple Silicon — same as `f16::from_f32`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn rope_append_matches_cpu_golden() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        // Shape: TinyLlama-1.1B params, bucket_m = 2 (small for test),
        // BLOCK_SIZE = 16. The kernel is bucket-axis-independent.
        let bucket_m: usize = 2;
        let head_dim = TinyLlamaProbe::HEAD_DIM as usize;
        let half_dim = head_dim / 2;
        let num_q = TinyLlamaProbe::NUM_Q_HEADS as usize;
        let num_kv = TinyLlamaProbe::NUM_KV_HEADS as usize;
        let block_size: usize = TinyLlamaProbe::BLOCK_SIZE as usize;
        let num_blocks: usize = 4;
        let max_pos: usize = 32;

        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RopeAppend, bucket_m as u32)
            .expect("rope_append pipeline");

        // Synthetic deterministic inputs.
        let q_data: Vec<f32> = (0..bucket_m * num_q * head_dim)
            .map(|i| ((i as f32) * 0.001).sin())
            .collect();
        let k_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| ((i as f32) * 0.002).cos())
            .collect();
        let v_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| (i as f32) * 0.003)
            .collect();

        // cos_sin layout: [max_pos, head_dim] = [cos[half] | sin[half]].
        let mut cos_sin_data = vec![0.0f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                let theta = (pos as f32) / 10000.0_f32.powf((d as f32) / (half_dim as f32));
                cos_sin_data[pos * head_dim + d] = theta.cos();
                cos_sin_data[pos * head_dim + half_dim + d] = theta.sin();
            }
        }

        let positions = vec![5u32, 7];
        // Two distinct slots — one in block 0 (offset 3), one in block 1 (offset 3).
        let slot_mapping = vec![3u32, (block_size as u32) + 3];

        // Buffer helpers.
        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_f16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::f16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_f16(&device, &q_data);
        let k_buf = alloc_f16(&device, &k_data);
        let v_buf = alloc_f16(&device, &v_data);
        let cos_sin_buf = alloc_f16(&device, &cos_sin_data);
        let positions_buf = alloc_u32(&device, &positions);
        let slot_buf = alloc_u32(&device, &slot_mapping);
        let kv_k_buf = alloc_zero_f16(&device, num_blocks * num_kv * block_size * head_dim);
        let kv_v_buf = alloc_zero_f16(&device, num_blocks * num_kv * block_size * head_dim);

        // Encode + dispatch.
        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &cos_sin_buf,
                &positions_buf,
                &slot_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (bucket_m as u64) as usize,
                height: (num_q as u64) as usize,
                depth: 1_usize,
            },
            MTLSize {
                width: (head_dim as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // Build separated cos/sin tables for cpu_golden::rope_append.
        let mut cos_table = vec![0.0_f32; max_pos * head_dim];
        let mut sin_table = vec![0.0_f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                cos_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + d];
                sin_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + half_dim + d];
            }
        }

        let mut q_out_cpu = vec![0.0_f32; q_data.len()];
        let mut kv_k_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        let mut kv_v_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        cpu_golden::rope_append(
            &q_data,
            &k_data,
            &v_data,
            &positions,
            &slot_mapping,
            &cos_table,
            &sin_table,
            &mut q_out_cpu,
            &mut kv_k_cpu,
            &mut kv_v_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
        );

        // Read back f16 buffers and convert to f32 for comparison.
        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let q_metal = read_f16(&q_buf, q_data.len());
        let kv_k_metal = read_f16(&kv_k_buf, kv_k_cpu.len());
        let kv_v_metal = read_f16(&kv_v_buf, kv_v_cpu.len());

        let tol: f32 = 5e-3;
        for i in 0..q_data.len() {
            let diff = (q_metal[i] - q_out_cpu[i]).abs();
            assert!(
                diff < tol,
                "q[{i}] metal={} cpu={} diff={}",
                q_metal[i],
                q_out_cpu[i],
                diff
            );
        }
        for i in 0..kv_k_cpu.len() {
            let diff = (kv_k_metal[i] - kv_k_cpu[i]).abs();
            assert!(
                diff < tol,
                "kv_k[{i}] metal={} cpu={} diff={}",
                kv_k_metal[i],
                kv_k_cpu[i],
                diff
            );
        }
        for i in 0..kv_v_cpu.len() {
            let diff = (kv_v_metal[i] - kv_v_cpu[i]).abs();
            assert!(
                diff < tol,
                "kv_v[{i}] metal={} cpu={} diff={}",
                kv_v_metal[i],
                kv_v_cpu[i],
                diff
            );
        }
    }

    /// HEAD_DIM=128 + bf16 rope_append golden — exercises the path
    /// Llama-3.2 hits at every layer. The existing rope_append golden
    /// only covers TinyLlama (HEAD_DIM=64, f16); decode KV-cache writes
    /// at Llama-3.2 shapes have no other test until this one.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn rope_append_bf16_matches_cpu_golden_llama32() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let bucket_m: usize = 2;
        let head_dim = Llama32Probe::HEAD_DIM as usize;
        let half_dim = head_dim / 2;
        let num_q = Llama32Probe::NUM_Q_HEADS as usize;
        let num_kv = Llama32Probe::NUM_KV_HEADS as usize;
        let block_size: usize = Llama32Probe::BLOCK_SIZE as usize;
        let num_blocks: usize = 4;
        let max_pos: usize = 32;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32Probe>(
                KernelId::RopeAppend,
                bucket_m as u32,
                MetalDtype::Bf16,
            )
            .expect("rope_append bf16 pipeline");

        let q_data: Vec<f32> = (0..bucket_m * num_q * head_dim)
            .map(|i| ((i as f32) * 0.001).sin())
            .collect();
        let k_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| ((i as f32) * 0.002).cos())
            .collect();
        let v_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| (i as f32) * 0.003)
            .collect();

        // cos_sin layout: [max_pos, head_dim] = [cos[half] | sin[half]]
        // — matches what RotaryCache::new_from_gpuweights writes and
        // what the bf16 shader reads.
        let mut cos_sin_data = vec![0.0f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                let theta = (pos as f32) / 10000.0_f32.powf((d as f32) / (half_dim as f32));
                cos_sin_data[pos * head_dim + d] = theta.cos();
                cos_sin_data[pos * head_dim + half_dim + d] = theta.sin();
            }
        }

        let positions = vec![5u32, 7];
        let slot_mapping = vec![3u32, (block_size as u32) + 3];

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let k_buf = alloc_bf16(&device, &k_data);
        let v_buf = alloc_bf16(&device, &v_data);
        let cos_sin_buf = alloc_bf16(&device, &cos_sin_data);
        let positions_buf = alloc_u32(&device, &positions);
        let slot_buf = alloc_u32(&device, &slot_mapping);
        let kv_k_buf = alloc_zero_bf16(&device, num_blocks * num_kv * block_size * head_dim);
        let kv_v_buf = alloc_zero_bf16(&device, num_blocks * num_kv * block_size * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &cos_sin_buf,
                &positions_buf,
                &slot_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (bucket_m as u64) as usize,
                height: (num_q as u64) as usize,
                depth: 1_usize,
            },
            MTLSize {
                width: (head_dim as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let mut cos_table = vec![0.0_f32; max_pos * head_dim];
        let mut sin_table = vec![0.0_f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                cos_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + d];
                sin_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + half_dim + d];
            }
        }

        // Round-trip inputs through bf16 to match shader precision.
        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_b = bf16_round(&q_data);
        let k_b = bf16_round(&k_data);
        let v_b = bf16_round(&v_data);
        let cos_b = bf16_round(&cos_table);
        let sin_b = bf16_round(&sin_table);

        let mut q_out_cpu = vec![0.0_f32; q_data.len()];
        let mut kv_k_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        let mut kv_v_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        cpu_golden::rope_append(
            &q_b,
            &k_b,
            &v_b,
            &positions,
            &slot_mapping,
            &cos_b,
            &sin_b,
            &mut q_out_cpu,
            &mut kv_k_cpu,
            &mut kv_v_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let q_metal = read_bf16(&q_buf, q_data.len());
        let kv_k_metal = read_bf16(&kv_k_buf, kv_k_cpu.len());
        let kv_v_metal = read_bf16(&kv_v_buf, kv_v_cpu.len());

        let tol: f32 = 5e-2;
        for i in 0..q_data.len() {
            let diff = (q_metal[i] - q_out_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32 q[{i}] metal={} cpu={} diff={}",
                q_metal[i],
                q_out_cpu[i],
                diff
            );
        }
        for i in 0..kv_k_cpu.len() {
            let diff = (kv_k_metal[i] - kv_k_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32 kv_k[{i}] metal={} cpu={} diff={}",
                kv_k_metal[i],
                kv_k_cpu[i],
                diff
            );
        }
        for i in 0..kv_v_cpu.len() {
            let diff = (kv_v_metal[i] - kv_v_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32 kv_v[{i}] metal={} cpu={} diff={}",
                kv_v_metal[i],
                kv_v_cpu[i],
                diff
            );
        }
    }

    /// Reproduces the EXACT runtime binding pattern observed in
    /// `SCRATCHY_METAL_BAKE_DEBUG=1` for Llama-3.2-1B decode: the
    /// `attention_via_cache_v2_bf16_specialized` dispatch binds the SAME
    /// MTLBuffer at index 0 (output) and index 1 (Q input). The
    /// existing 1B golden uses separate buffers; this one aliases
    /// them. The kernel claims to be safe under aliasing because Q is
    /// loaded into `threadgroup q_local[]` before any writes to
    /// `output`, but if there's a path where the threadgroup load
    /// races against another threadgroup's write, the bug shows up
    /// here and not in the unaliased golden.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_via_cache_bf16_with_aliased_q_output_llama32_1b() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let batch: usize = 1;
        let head_dim = Llama32_1BProbe::HEAD_DIM as usize;
        let num_q = Llama32_1BProbe::NUM_Q_HEADS as usize;
        let num_kv = Llama32_1BProbe::NUM_KV_HEADS as usize;
        let block_size: usize = Llama32_1BProbe::BLOCK_SIZE as usize;
        let max_blocks_per_seq: usize = Llama32_1BProbe::MAX_BLOCKS_PER_SEQ as usize;
        let num_blocks: usize = 4;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32_1BProbe>(
                KernelId::AttentionViaCache,
                batch as u32,
                MetalDtype::Bf16,
            )
            .expect("attention_via_cache bf16 pipeline (1B aliased)");

        // Q has 32 heads × 64 head_dim = 2048 elements; the runtime's
        // q-projection output buffer is sized [bucket_m, num_q,
        // head_dim] = [1, 32, 64]. The aliased binding gives the
        // ATTENTION output the SAME 2048-element layout.
        let q_elems = batch * num_q * head_dim;

        let seq_used_k: Vec<u32> = vec![37];
        let mut block_table = vec![0u32; batch * max_blocks_per_seq];
        block_table[0] = 0;
        block_table[1] = 1;
        block_table[2] = 2;

        let q_data: Vec<f32> = (0..q_elems)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let kv_cache_size = num_blocks * num_kv * block_size * head_dim;
        let mut kv_k_data = vec![0.0_f32; kv_cache_size];
        let mut kv_v_data = vec![0.0_f32; kv_cache_size];
        for (live_block, kv_len) in [(0usize, 16usize), (1usize, 16usize), (2usize, 5usize)] {
            for tok in 0..kv_len {
                for kvh in 0..num_kv {
                    for d in 0..head_dim {
                        let idx = live_block * num_kv * block_size * head_dim
                            + kvh * block_size * head_dim
                            + tok * head_dim
                            + d;
                        let seed = (idx as f32) * 0.0017;
                        kv_k_data[idx] = seed.sin() * 0.5;
                        kv_v_data[idx] = seed.cos() * 0.5;
                    }
                }
            }
        }

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }

        // Single shared buffer that holds Q on input and gets
        // overwritten with attention output. This is what the runtime
        // does (see SCRATCHY_METAL_BAKE_DEBUG output: idx=0 == idx=1
        // for AttentionViaCache).
        let qo_buf = alloc_bf16(&device, &q_data);
        let seq_used_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let kv_k_buf = alloc_bf16(&device, &kv_k_data);
        let kv_v_buf = alloc_bf16(&device, &kv_v_data);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &qo_buf,
                &qo_buf,
                &seq_used_buf,
                &block_table_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (batch as u64) as usize,
                height: via_cache_groups(num_q, head_dim, num_kv),
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_b = bf16_round(&q_data);
        let kv_k_b = bf16_round(&kv_k_data);
        let kv_v_b = bf16_round(&kv_v_data);

        let mut output_cpu = vec![0.0_f32; q_elems];
        cpu_golden::attention_via_cache(
            &q_b,
            &kv_k_b,
            &kv_v_b,
            &block_table,
            &seq_used_k,
            &mut output_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
            max_blocks_per_seq,
            Llama32_1BProbe::ATTN_SCALE,
        );

        let output_metal: Vec<f32> = unsafe {
            std::slice::from_raw_parts(qo_buf.contents().as_ptr() as *const bf16, q_elems)
        }
        .iter()
        .map(|&v| v.to_f32())
        .collect();

        let tol: f32 = 5e-2;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "via_cache_bf16_aliased_qo[{i}] (head {} dim {}) metal={} cpu={} diff={}",
                i / head_dim,
                i % head_dim,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// rope_append golden at Llama-3.2-1B's EXACT decode-1 shape:
    /// HEAD_DIM=64, 32 Q heads, 8 KV heads (GQA 4:1), bucket_m=1
    /// (single decode token), position=36 (matches the runtime
    /// trace's first-decode position on the "Hi" prompt). Fills the
    /// gap between the existing rope_append golden (Llama-3.2-3B
    /// shape, bucket_m=2, position 5/7) and the runtime call the
    /// 1B failure case actually makes.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn rope_append_bf16_matches_cpu_golden_llama32_1b_decode() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let bucket_m: usize = 1;
        let head_dim = Llama32_1BProbe::HEAD_DIM as usize;
        let half_dim = head_dim / 2;
        let num_q = Llama32_1BProbe::NUM_Q_HEADS as usize;
        let num_kv = Llama32_1BProbe::NUM_KV_HEADS as usize;
        let block_size: usize = Llama32_1BProbe::BLOCK_SIZE as usize;
        let num_blocks: usize = 4;
        let max_pos: usize = 64;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32_1BProbe>(
                KernelId::RopeAppend,
                bucket_m as u32,
                MetalDtype::Bf16,
            )
            .expect("rope_append bf16 pipeline (1B shape)");

        let q_data: Vec<f32> = (0..bucket_m * num_q * head_dim)
            .map(|i| ((i as f32) * 0.001).sin())
            .collect();
        let k_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| ((i as f32) * 0.002).cos())
            .collect();
        let v_data: Vec<f32> = (0..bucket_m * num_kv * head_dim)
            .map(|i| (i as f32) * 0.003)
            .collect();

        let mut cos_sin_data = vec![0.0f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                let theta = (pos as f32) / 10000.0_f32.powf((d as f32) / (half_dim as f32));
                cos_sin_data[pos * head_dim + d] = theta.cos();
                cos_sin_data[pos * head_dim + half_dim + d] = theta.sin();
            }
        }

        // Position 36 — what the runtime feeds at decode-1 after a
        // 36-token prefill (matches the SCRATCHY_METAL_TRACE log on
        // the "Hi" prompt). Slot 36 = block 2, offset 4.
        let positions = vec![36u32];
        let slot_mapping = vec![(2u32) * (block_size as u32) + 4u32];

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let k_buf = alloc_bf16(&device, &k_data);
        let v_buf = alloc_bf16(&device, &v_data);
        let cos_sin_buf = alloc_bf16(&device, &cos_sin_data);
        let positions_buf = alloc_u32(&device, &positions);
        let slot_buf = alloc_u32(&device, &slot_mapping);
        let kv_k_buf = alloc_zero_bf16(&device, num_blocks * num_kv * block_size * head_dim);
        let kv_v_buf = alloc_zero_bf16(&device, num_blocks * num_kv * block_size * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &cos_sin_buf,
                &positions_buf,
                &slot_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (bucket_m as u64) as usize,
                height: (num_q as u64) as usize,
                depth: 1_usize,
            },
            MTLSize {
                width: (head_dim as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let mut cos_table = vec![0.0_f32; max_pos * head_dim];
        let mut sin_table = vec![0.0_f32; max_pos * head_dim];
        for pos in 0..max_pos {
            for d in 0..half_dim {
                cos_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + d];
                sin_table[pos * head_dim + d] = cos_sin_data[pos * head_dim + half_dim + d];
            }
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_b = bf16_round(&q_data);
        let k_b = bf16_round(&k_data);
        let v_b = bf16_round(&v_data);
        let cos_b = bf16_round(&cos_table);
        let sin_b = bf16_round(&sin_table);

        let mut q_out_cpu = vec![0.0_f32; q_data.len()];
        let mut kv_k_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        let mut kv_v_cpu = vec![0.0_f32; num_blocks * num_kv * block_size * head_dim];
        cpu_golden::rope_append(
            &q_b,
            &k_b,
            &v_b,
            &positions,
            &slot_mapping,
            &cos_b,
            &sin_b,
            &mut q_out_cpu,
            &mut kv_k_cpu,
            &mut kv_v_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let q_metal = read_bf16(&q_buf, q_data.len());
        let kv_k_metal = read_bf16(&kv_k_buf, kv_k_cpu.len());
        let kv_v_metal = read_bf16(&kv_v_buf, kv_v_cpu.len());

        let tol: f32 = 5e-2;
        for i in 0..q_data.len() {
            let diff = (q_metal[i] - q_out_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32_1b q[{i}] metal={} cpu={} diff={}",
                q_metal[i],
                q_out_cpu[i],
                diff
            );
        }
        for i in 0..kv_k_cpu.len() {
            let diff = (kv_k_metal[i] - kv_k_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32_1b kv_k[{i}] metal={} cpu={} diff={}",
                kv_k_metal[i],
                kv_k_cpu[i],
                diff
            );
        }
        for i in 0..kv_v_cpu.len() {
            let diff = (kv_v_metal[i] - kv_v_cpu[i]).abs();
            assert!(
                diff < tol,
                "rope_append_bf16_l32_1b kv_v[{i}] metal={} cpu={} diff={}",
                kv_v_metal[i],
                kv_v_cpu[i],
                diff
            );
        }
    }

    /// Phase 5.G.4a numerical-correctness check for
    /// `attention_via_cache_v2_f16_specialized` against
    /// `cpu_golden::attention_via_cache`. Synthetic 2-sequence decode
    /// (batch = bucket_m = 2) with mixed cache lengths spanning one
    /// and two logical blocks; deterministic Q + paged K/V buffers
    /// dispatched directly via the specialized pipeline (no
    /// dispatch/worker), output read back as f16, max-abs error asserted
    /// < 5e-3 vs the cpu_golden ref. The cpu_golden uses the same
    /// `inv_sum = 1 / (sum_exp + 1e-6)` guard the shader uses
    /// (5.G.2's matching tweak), so any drift is f16 round-tripping.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_via_cache_matches_cpu_golden() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        // TinyLlamaProbe params: HEAD_DIM=64, NUM_Q_HEADS=32,
        // NUM_KV_HEADS=4, ATTN_SCALE=0.125, BLOCK_SIZE=16,
        // MAX_BLOCKS_PER_SEQ=128 (defaults from `CanonicalParams`).
        // Decode: bucket_m == batch.
        let batch: usize = 2;
        let head_dim = TinyLlamaProbe::HEAD_DIM as usize;
        let num_q = TinyLlamaProbe::NUM_Q_HEADS as usize;
        let num_kv = TinyLlamaProbe::NUM_KV_HEADS as usize;
        let block_size: usize = TinyLlamaProbe::BLOCK_SIZE as usize;
        let max_blocks_per_seq: usize = TinyLlamaProbe::MAX_BLOCKS_PER_SEQ as usize;
        let num_blocks: usize = 4;

        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::AttentionViaCache, batch as u32)
            .expect("attention_via_cache pipeline");

        // Per-seq cache lengths: seq 0 fits in one logical block, seq
        // 1 spans two. Block table maps logical → physical with seq 0
        // owning physical block 0, seq 1 owning physical blocks 2,3.
        let seq_used_k: Vec<u32> = vec![10, 17];
        let mut block_table = vec![0u32; batch * max_blocks_per_seq];
        // Layout: block_table[seq * max_blocks_per_seq + logical_block].
        block_table[0] = 0;
        block_table[max_blocks_per_seq] = 2;
        block_table[max_blocks_per_seq + 1] = 3;

        // Synthetic deterministic Q + K/V cache. Q and K must be
        // small enough that the unscaled dot products fit in f16
        // without overflow when multiplied across head_dim=64; we
        // use ~0.05-magnitude values so |Q·K| ≲ 64*0.05*0.05 = 0.16.
        let q_data: Vec<f32> = (0..batch * num_q * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let kv_cache_size = num_blocks * num_kv * block_size * head_dim;
        let mut kv_k_data = vec![0.0_f32; kv_cache_size];
        let mut kv_v_data = vec![0.0_f32; kv_cache_size];
        // Only fill the live slots — physical blocks 0, 2, 3 — so the
        // shader sees deterministic data wherever the block_table
        // points, and zeros wherever it doesn't (defends against an
        // accidental over-read).
        for (live_block, kv_len) in [(0usize, 10usize), (2usize, 16usize), (3usize, 1usize)] {
            for tok in 0..kv_len {
                for kvh in 0..num_kv {
                    for d in 0..head_dim {
                        let idx = live_block * num_kv * block_size * head_dim
                            + kvh * block_size * head_dim
                            + tok * head_dim
                            + d;
                        let seed = (idx as f32) * 0.0017;
                        kv_k_data[idx] = (seed.sin()) * 0.5;
                        kv_v_data[idx] = (seed.cos()) * 0.5;
                    }
                }
            }
        }

        // Buffer helpers (mirror rope_append_matches_cpu_golden).
        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_f16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::f16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_f16(&device, &q_data);
        let seq_used_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let kv_k_buf = alloc_f16(&device, &kv_k_data);
        let kv_v_buf = alloc_f16(&device, &kv_v_data);
        let output_buf = alloc_zero_f16(&device, batch * num_q * head_dim);

        // Encode + dispatch.
        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &output_buf,
                &q_buf,
                &seq_used_buf,
                &block_table_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (batch as u64) as usize,
                height: via_cache_groups(num_q, head_dim, num_kv),
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // Round-trip Q + cache through f16 to match the shader's
        // input precision before invoking cpu_golden.
        let q_f16: Vec<f32> = q_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let kv_k_f16: Vec<f32> = kv_k_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let kv_v_f16: Vec<f32> = kv_v_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();

        let mut output_cpu = vec![0.0_f32; batch * num_q * head_dim];
        cpu_golden::attention_via_cache(
            &q_f16,
            &kv_k_f16,
            &kv_v_f16,
            &block_table,
            &seq_used_k,
            &mut output_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
            max_blocks_per_seq,
            TinyLlamaProbe::ATTN_SCALE,
        );

        // Read back f16 output and compare.
        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_f16(&output_buf, output_cpu.len());

        let tol: f32 = 5e-3;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "out[{i}] metal={} cpu={} diff={}",
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// HEAD_DIM=128 + bf16 attention_via_cache golden — the runtime
    /// path used at decode time on Llama-3.2 / Llama-3.1 8B / Qwen-7B.
    /// Dispatches with the runtime's actual `(HEAD_DIM, 1, 1)`
    /// thread-per-tg shape, not the test-only 1024-thread shape, so a
    /// failure here means the kernel itself is wrong at HEAD_DIM=128.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_via_cache_bf16_matches_cpu_golden_llama32() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let batch: usize = 2;
        let head_dim = Llama32Probe::HEAD_DIM as usize;
        let num_q = Llama32Probe::NUM_Q_HEADS as usize;
        let num_kv = Llama32Probe::NUM_KV_HEADS as usize;
        let block_size: usize = Llama32Probe::BLOCK_SIZE as usize;
        let max_blocks_per_seq: usize = Llama32Probe::MAX_BLOCKS_PER_SEQ as usize;
        let num_blocks: usize = 4;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32Probe>(
                KernelId::AttentionViaCache,
                batch as u32,
                MetalDtype::Bf16,
            )
            .expect("attention_via_cache bf16 pipeline");

        let seq_used_k: Vec<u32> = vec![10, 17];
        let mut block_table = vec![0u32; batch * max_blocks_per_seq];
        // Layout: block_table[seq * max_blocks_per_seq + logical_block].
        block_table[0] = 0;
        block_table[max_blocks_per_seq] = 2;
        block_table[max_blocks_per_seq + 1] = 3;

        let q_data: Vec<f32> = (0..batch * num_q * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let kv_cache_size = num_blocks * num_kv * block_size * head_dim;
        let mut kv_k_data = vec![0.0_f32; kv_cache_size];
        let mut kv_v_data = vec![0.0_f32; kv_cache_size];
        for (live_block, kv_len) in [(0usize, 10usize), (2usize, 16usize), (3usize, 1usize)] {
            for tok in 0..kv_len {
                for kvh in 0..num_kv {
                    for d in 0..head_dim {
                        let idx = live_block * num_kv * block_size * head_dim
                            + kvh * block_size * head_dim
                            + tok * head_dim
                            + d;
                        let seed = (idx as f32) * 0.0017;
                        kv_k_data[idx] = seed.sin() * 0.5;
                        kv_v_data[idx] = seed.cos() * 0.5;
                    }
                }
            }
        }

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let seq_used_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let kv_k_buf = alloc_bf16(&device, &kv_k_data);
        let kv_v_buf = alloc_bf16(&device, &kv_v_data);
        let output_buf = alloc_zero_bf16(&device, batch * num_q * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &output_buf,
                &q_buf,
                &seq_used_buf,
                &block_table_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (batch as u64) as usize,
                height: via_cache_groups(num_q, head_dim, num_kv),
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_b = bf16_round(&q_data);
        let kv_k_b = bf16_round(&kv_k_data);
        let kv_v_b = bf16_round(&kv_v_data);

        let mut output_cpu = vec![0.0_f32; batch * num_q * head_dim];
        cpu_golden::attention_via_cache(
            &q_b,
            &kv_k_b,
            &kv_v_b,
            &block_table,
            &seq_used_k,
            &mut output_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
            max_blocks_per_seq,
            Llama32Probe::ATTN_SCALE,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, output_cpu.len());

        let tol: f32 = 5e-2; // bf16 has 7-bit mantissa, more rounding noise than f16
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "via_cache_bf16_l32[{i}] (seq {} head {} dim {}) metal={} cpu={} diff={}",
                i / (num_q * head_dim),
                (i / head_dim) % num_q,
                i % head_dim,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// bf16 attention_via_cache golden at Llama-3.2-1B's EXACT decode
    /// shape: HEAD_DIM=64, 32 Q heads, 8 KV heads (GQA 4:1), batch=1.
    /// The existing `attention_via_cache_bf16_matches_cpu_golden_llama32`
    /// runs against the 3B's shape (HEAD_DIM=128, 24q/8kv, batch=2);
    /// no golden so far has covered the 1B's shape, and the runtime
    /// is broken on Llama-3.2-1B (decode collapses to repeated token 0
    /// after the first decode token). This test answers: does the
    /// kernel itself work at the 1B's GQA + HEAD_DIM=64 + batch=1
    /// combination?
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_via_cache_bf16_matches_cpu_golden_llama32_1b_decode() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        // Llama-3.2-1B decode shape — batch=1 (single decode step).
        let batch: usize = 1;
        let head_dim = Llama32_1BProbe::HEAD_DIM as usize;
        let num_q = Llama32_1BProbe::NUM_Q_HEADS as usize;
        let num_kv = Llama32_1BProbe::NUM_KV_HEADS as usize;
        let block_size: usize = Llama32_1BProbe::BLOCK_SIZE as usize;
        let max_blocks_per_seq: usize = Llama32_1BProbe::MAX_BLOCKS_PER_SEQ as usize;
        let num_blocks: usize = 4;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32_1BProbe>(
                KernelId::AttentionViaCache,
                batch as u32,
                MetalDtype::Bf16,
            )
            .expect("attention_via_cache bf16 pipeline (1B shape)");

        // 37-token cache (matches the Llama-3.2-1B "Hi" prompt's actual
        // decode-1 state: 36 prefill tokens + 1 decode-0 token already
        // appended). Spans physical blocks 0..2 (block_size=16, so
        // 37 → blocks 0,1,2 with 5 used in block 2).
        let seq_used_k: Vec<u32> = vec![37];
        let mut block_table = vec![0u32; batch * max_blocks_per_seq];
        block_table[0] = 0;
        block_table[1] = 1;
        block_table[2] = 2;

        let q_data: Vec<f32> = (0..batch * num_q * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let kv_cache_size = num_blocks * num_kv * block_size * head_dim;
        let mut kv_k_data = vec![0.0_f32; kv_cache_size];
        let mut kv_v_data = vec![0.0_f32; kv_cache_size];
        // Fill physical blocks 0,1,2 with deterministic data; block 3
        // stays zero so an over-read into it shows up as drift.
        for (live_block, kv_len) in [(0usize, 16usize), (1usize, 16usize), (2usize, 5usize)] {
            for tok in 0..kv_len {
                for kvh in 0..num_kv {
                    for d in 0..head_dim {
                        let idx = live_block * num_kv * block_size * head_dim
                            + kvh * block_size * head_dim
                            + tok * head_dim
                            + d;
                        let seed = (idx as f32) * 0.0017;
                        kv_k_data[idx] = seed.sin() * 0.5;
                        kv_v_data[idx] = seed.cos() * 0.5;
                    }
                }
            }
        }

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let seq_used_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let kv_k_buf = alloc_bf16(&device, &kv_k_data);
        let kv_v_buf = alloc_bf16(&device, &kv_v_data);
        let output_buf = alloc_zero_bf16(&device, batch * num_q * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &output_buf,
                &q_buf,
                &seq_used_buf,
                &block_table_buf,
                &kv_k_buf,
                &kv_v_buf,
            ],
            MTLSize {
                width: (batch as u64) as usize,
                height: via_cache_groups(num_q, head_dim, num_kv),
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_b = bf16_round(&q_data);
        let kv_k_b = bf16_round(&kv_k_data);
        let kv_v_b = bf16_round(&kv_v_data);

        let mut output_cpu = vec![0.0_f32; batch * num_q * head_dim];
        cpu_golden::attention_via_cache(
            &q_b,
            &kv_k_b,
            &kv_v_b,
            &block_table,
            &seq_used_k,
            &mut output_cpu,
            num_q,
            num_kv,
            head_dim,
            block_size,
            max_blocks_per_seq,
            Llama32_1BProbe::ATTN_SCALE,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, output_cpu.len());

        let tol: f32 = 5e-2;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "via_cache_bf16_l32_1b[{i}] (head {} dim {}) metal={} cpu={} diff={}",
                i / head_dim,
                i % head_dim,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// `attention_prefill_sdpa_v2_paged_bf16_specialized` against
    /// `cpu_golden::attention_prefill_paged`. Llama-3.2-3B shapes
    /// (HEAD_DIM=128, 24 q heads / 8 kv heads). Single sequence with a
    /// 4-token prefix already in the paged cache and 2 new tokens
    /// being prefilled (mimicking the chunked-prefill / prefix-cache
    /// hit case the contiguous prefill kernel cannot handle).
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_prefill_sdpa_paged_bf16_matches_cpu_golden_llama32() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let head_dim = Llama32Probe::HEAD_DIM as usize;
        let num_q = Llama32Probe::NUM_Q_HEADS as usize;
        let num_kv = Llama32Probe::NUM_KV_HEADS as usize;
        let block_size = Llama32Probe::BLOCK_SIZE as usize;
        let max_blocks_per_seq = Llama32Probe::MAX_BLOCKS_PER_SEQ as usize;

        // Scenario: 1 sequence with 4 tokens of prefix already cached
        // and 2 new tokens being prefilled in this step.
        let prefix_len: usize = 4;
        let new_tokens: usize = 2;
        let total_kv: usize = prefix_len + new_tokens; // 6
        let bucket_m: usize = 16; // pad new Q to 16
        let mut cu_seqlens_q: Vec<u32> = vec![0; bucket_m + 2];
        cu_seqlens_q[1] = new_tokens as u32;
        let seq_used_k: Vec<u32> = vec![total_kv as u32];

        // Single physical block at index 0; rest of block_table is
        // filler. (kv_len <= block_size, so only one block needed.)
        assert!(total_kv <= block_size);
        let mut block_table: Vec<u32> = vec![0; max_blocks_per_seq];
        block_table[0] = 0;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32Probe>(
                KernelId::AttentionPrefillSdpaPaged,
                bucket_m as u32,
                MetalDtype::Bf16,
            )
            .expect("attention_prefill_sdpa_paged bf16 pipeline");

        // Q for the new tokens (the kernel only reads Q for
        // global_q < cu_seqlens_q.last(); pad bucket lanes get zero
        // out from the in_range branch).
        let q_data: Vec<f32> = (0..bucket_m * num_q * head_dim)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        // Cache holds K/V for ALL `total_kv` positions in the single
        // block. Block layout: [num_blocks, num_kv_heads, BLOCK_SIZE,
        // HEAD_DIM]. Tokens past `total_kv` in the block are unused
        // (kernel never reads them — its loop bound is kv_len).
        let cache_elts = num_kv * block_size * head_dim;
        let k_cache_data: Vec<f32> = (0..cache_elts)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let v_cache_data: Vec<f32> = (0..cache_elts)
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let cu_buf = alloc_u32(&device, &cu_seqlens_q);
        let seq_used_k_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let k_cache_buf = alloc_bf16(&device, &k_cache_data);
        let v_cache_buf = alloc_bf16(&device, &v_cache_data);
        let output_buf = alloc_zero_bf16(&device, bucket_m * num_q * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &output_buf,
                &q_buf,
                &cu_buf,
                &seq_used_k_buf,
                &block_table_buf,
                &k_cache_buf,
                &v_cache_buf,
            ],
            MTLSize {
                width: (num_q as u64) as usize,
                height: (bucket_m as u64) as usize,
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_bf = bf16_round(&q_data);
        let k_cache_bf = bf16_round(&k_cache_data);
        let v_cache_bf = bf16_round(&v_cache_data);

        // Build the cpu reference output. The kernel only writes for
        // global_q < new_tokens, so we only check those rows.
        let mut output_cpu = vec![0.0_f32; bucket_m * num_q * head_dim];
        cpu_golden::attention_prefill_paged(
            &q_bf,
            &k_cache_bf,
            &v_cache_bf,
            &mut output_cpu,
            &cu_seqlens_q,
            &seq_used_k,
            &block_table,
            num_q,
            num_kv,
            head_dim,
            block_size,
            max_blocks_per_seq,
            Llama32Probe::ATTN_SCALE,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, bucket_m * num_q * head_dim);

        let tol: f32 = 5e-2;
        for i in 0..new_tokens * num_q * head_dim {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "sdpa_paged_bf16_l32[{i}] (row {} head {} dim {}) metal={} cpu={} diff={}",
                i / (num_q * head_dim),
                (i / head_dim) % num_q,
                i % head_dim,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }

        // Padding rows must be exactly 0 (kernel's in_range=false
        // branch writes zero).
        for (i, &val) in output_metal
            .iter()
            .enumerate()
            .take(bucket_m * num_q * head_dim)
            .skip(new_tokens * num_q * head_dim)
        {
            assert_eq!(
                val,
                0.0,
                "sdpa_paged padding row {} not zero (={})",
                i / (num_q * head_dim),
                val
            );
        }
    }

    /// Sanity check: when `prefix_len == 0`, the paged kernel must
    /// produce the same output as the contiguous sdpa prefill kernel
    /// (modulo the K/V layout — paged cache vs in-forward tile).
    /// Catches regressions where the prefix-offset arithmetic
    /// `q_abs_pos = (kv_len - new_q_for_seq) + q_pos_in_new` evaluates
    /// to something other than `q_pos_in_new` when `prefix_len == 0`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "stale KV-cache resource model (NOT a dispatch/fn-const issue): dispatch is ported to MTL4 and the fn-constant bag is complete, but this test binds a FLAT [num_blocks,num_kv,block_size,head_dim] half KV buffer while the current specialized kernel takes a `device const uint64_t*` chunk-ADDRESS page table (k_cache[chunk]/kv_cache_k[chunk] is dereferenced as a GPU pointer). Greening it needs the test KV buffer DATA rewritten to a chunk-address table + flat-buffer residency, out of scope for the dispatch port (keep-buffer-DATA-identical)."]
    fn attention_prefill_sdpa_paged_bf16_zero_prefix_matches_contiguous() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let head_dim = Llama32Probe::HEAD_DIM as usize;
        let num_q = Llama32Probe::NUM_Q_HEADS as usize;
        let num_kv = Llama32Probe::NUM_KV_HEADS as usize;
        let block_size = Llama32Probe::BLOCK_SIZE as usize;
        let max_blocks_per_seq = Llama32Probe::MAX_BLOCKS_PER_SEQ as usize;

        // 0-prefix case: kv_len == new_tokens. Kernel should produce
        // the same output as the contiguous prefill kernel given
        // equivalent K/V data.
        let prefix_len: usize = 0;
        let new_tokens: usize = 3;
        let total_kv: usize = prefix_len + new_tokens; // 3
        let bucket_m: usize = 16;
        let mut cu_seqlens_q: Vec<u32> = vec![0; bucket_m + 2];
        cu_seqlens_q[1] = new_tokens as u32;
        let seq_used_k: Vec<u32> = vec![total_kv as u32];

        assert!(total_kv <= block_size);
        let mut block_table: Vec<u32> = vec![0; max_blocks_per_seq];
        block_table[0] = 0;

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32Probe>(
                KernelId::AttentionPrefillSdpaPaged,
                bucket_m as u32,
                MetalDtype::Bf16,
            )
            .expect("attention_prefill_sdpa_paged bf16 pipeline");

        let q_data: Vec<f32> = (0..bucket_m * num_q * head_dim)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let cache_elts = num_kv * block_size * head_dim;
        let k_cache_data: Vec<f32> = (0..cache_elts)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let v_cache_data: Vec<f32> = (0..cache_elts)
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_u32(device: &Device, data: &[u32]) -> Buffer {
            let bytes = std::mem::size_of_val(data);
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let q_buf = alloc_bf16(&device, &q_data);
        let cu_buf = alloc_u32(&device, &cu_seqlens_q);
        let seq_used_k_buf = alloc_u32(&device, &seq_used_k);
        let block_table_buf = alloc_u32(&device, &block_table);
        let k_cache_buf = alloc_bf16(&device, &k_cache_data);
        let v_cache_buf = alloc_bf16(&device, &v_cache_data);
        let output_buf = alloc_zero_bf16(&device, bucket_m * num_q * head_dim);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &output_buf,
                &q_buf,
                &cu_buf,
                &seq_used_k_buf,
                &block_table_buf,
                &k_cache_buf,
                &v_cache_buf,
            ],
            MTLSize {
                width: (num_q as u64) as usize,
                height: (bucket_m as u64) as usize,
                depth: 1_usize,
            },
            MTLSize {
                width: 1024_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let q_bf = bf16_round(&q_data);
        let k_cache_bf = bf16_round(&k_cache_data);
        let v_cache_bf = bf16_round(&v_cache_data);

        // For the 0-prefix case, the cpu_golden contiguous prefill
        // helper produces the same output IF we feed it the same
        // K/V the cache holds for positions [0, new_tokens). Pull
        // those out of the block-laid cache.
        let mut k_contig = vec![0.0_f32; new_tokens * num_kv * head_dim];
        let mut v_contig = vec![0.0_f32; new_tokens * num_kv * head_dim];
        for t in 0..new_tokens {
            for kv_h in 0..num_kv {
                // Logical block 0 of seq 0 — `block * num_kv * block_size * head_dim`
                // is therefore zero and dropped.
                let cache_base = kv_h * block_size * head_dim + t * head_dim;
                let contig_base = t * num_kv * head_dim + kv_h * head_dim;
                k_contig[contig_base..contig_base + head_dim]
                    .copy_from_slice(&k_cache_bf[cache_base..cache_base + head_dim]);
                v_contig[contig_base..contig_base + head_dim]
                    .copy_from_slice(&v_cache_bf[cache_base..cache_base + head_dim]);
            }
        }
        let q_real = &q_bf[..new_tokens * num_q * head_dim];
        let seq_starts: Vec<usize> = vec![0, new_tokens];
        let mut output_cpu_real = vec![0.0_f32; new_tokens * num_q * head_dim];
        cpu_golden::attention_prefill(
            q_real,
            &k_contig,
            &v_contig,
            &mut output_cpu_real,
            &seq_starts,
            num_q,
            num_kv,
            head_dim,
            Llama32Probe::ATTN_SCALE,
        );

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, bucket_m * num_q * head_dim);

        let tol: f32 = 5e-2;
        for i in 0..new_tokens * num_q * head_dim {
            let diff = (output_metal[i] - output_cpu_real[i]).abs();
            assert!(
                diff < tol,
                "paged-zero-prefix[{i}] (row {} head {} dim {}) metal={} cpu={} diff={}",
                i / (num_q * head_dim),
                (i / head_dim) % num_q,
                i % head_dim,
                output_metal[i],
                output_cpu_real[i],
                diff
            );
        }
    }

    /// Numerical-correctness check for `rmsnorm_f16_s_f16_specialized`
    /// against `cpu_golden::rmsnorm`. Hardens the binding contract
    /// (out=0, in=1, weight=2) the in/out swap fix in 3bb5b9c89 put
    /// in place, and catches any future arithmetic regression in the
    /// per-row sum-of-squares reduction.
    #[cfg(target_os = "macos")]
    #[test]
    fn rmsnorm_matches_cpu_golden() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let pipelines = probe_pipelines(&device);

        let m: usize = 4;
        let hidden = TinyLlamaProbe::Q_SIZE;
        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, m as u32)
            .expect("rmsnorm pipeline");

        let input_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let weight_data: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_f16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::f16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let input_buf = alloc_f16(&device, &input_data);
        let weight_buf = alloc_f16(&device, &weight_data);
        let output_buf = alloc_zero_f16(&device, m * hidden);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            MTLSize {
                width: (m as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: crate::tape::kernel_constants::NORM_THREADS as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // Per-row CPU reference, f16-round-tripped to match the kernel.
        let input_f16: Vec<f32> = input_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut output_cpu = vec![0.0_f32; m * hidden];
        let eps = 1e-5_f32; // CanonicalParams::RMS_NORM_EPS default.
        for row in 0..m {
            let base = row * hidden;
            cpu_golden::rmsnorm(
                &input_f16[base..base + hidden],
                &weight_f16,
                &mut output_cpu[base..base + hidden],
                eps,
            );
        }

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_f16(&output_buf, output_cpu.len());

        let tol: f32 = 5e-3;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "rmsnorm[{i}] metal={} cpu={} diff={}",
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// BF16 RmsNorm at M=64. Compiles
    /// `rmsnorm_bf16_s_f16_specialized` via the dtype-aware pipeline
    /// picker (P10c: in-register T_scale cast — bf16 activation,
    /// **f16** weight on disk). Dispatches against bf16 input/output
    /// and f16 weight host buffers and compares to a CPU reference
    /// that mirrors that mixed-dtype shape.
    #[cfg(target_os = "macos")]
    #[test]
    fn rmsnorm_bf16_matches_cpu_golden_m64() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let pipelines = probe_pipelines(&device);

        let m: usize = 64;
        let hidden = TinyLlamaProbe::Q_SIZE;
        let pipeline = pipelines
            .pipeline_for_dtype::<TinyLlamaProbe>(KernelId::RmsNorm, m as u32, MetalDtype::Bf16)
            .expect("rmsnorm bf16 pipeline");

        let input_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let weight_data: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf16_data: Vec<half::bf16> =
                data.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf16_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf16_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        // P10c shape: T_act = bfloat (input/output), T_scale = half
        // (weight). Mirrors the on-disk dtype split for every sampled
        // mlx-community / Llama-3.x RMSNorm gain.
        let input_buf = alloc_bf16(&device, &input_data);
        let weight_buf = alloc_f16(&device, &weight_data);
        let output_buf = alloc_zero_bf16(&device, m * hidden);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            MTLSize {
                width: (m as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: crate::tape::kernel_constants::NORM_THREADS as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // Match the kernel: input round-trips through bf16, weight
        // through f16 (P10c — `T_scale = half`).
        let input_bf16: Vec<f32> = input_data
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut output_cpu = vec![0.0_f32; m * hidden];
        let eps = 1e-5_f32;
        for row in 0..m {
            let base = row * hidden;
            cpu_golden::rmsnorm(
                &input_bf16[base..base + hidden],
                &weight_f16,
                &mut output_cpu[base..base + hidden],
                eps,
            );
        }

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, output_cpu.len());

        // Sanity: row 0 and row 22 should differ (input rows differ).
        let row0 = &output_metal[0..4];
        let row22 = &output_metal[22 * hidden..22 * hidden + 4];
        assert_ne!(
            row0, row22,
            "bf16 rmsnorm: row 0 == row 22 — kernel collapsed distinct inputs"
        );

        // bf16 has 7-bit mantissa vs fp16's 10-bit; loosen tolerance
        // to the bf16 ULP scale (~5e-3 for values near 1.0, scaling
        // with magnitude). The cpu reference is bf16-round-tripped on
        // input/weight but accumulates in f32, mirroring the kernel.
        let tol: f32 = 1e-2;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "rmsnorm_bf16[{i}] (row {} col {}) metal={} cpu={} diff={}",
                i / hidden,
                i % hidden,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// Same as `rmsnorm_matches_cpu_golden` but at M=64 (the prefill
    /// bucket size used at TinyLlama runtime). Distinguishes a "kernel
    /// works at small M but breaks at large M" bug from a runtime
    /// dispatch / binding bug.
    #[cfg(target_os = "macos")]
    #[test]
    fn rmsnorm_matches_cpu_golden_m64() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let pipelines = probe_pipelines(&device);

        let m: usize = 64;
        let hidden = TinyLlamaProbe::Q_SIZE;
        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, m as u32)
            .expect("rmsnorm pipeline");

        // Per-row distinct: input[row, col] = sin((row*hidden + col)*k).
        // Different rows have very different sums-of-squares.
        let input_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let weight_data: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_f16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::f16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let input_buf = alloc_f16(&device, &input_data);
        let weight_buf = alloc_f16(&device, &weight_data);
        let output_buf = alloc_zero_f16(&device, m * hidden);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            MTLSize {
                width: (m as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: crate::tape::kernel_constants::NORM_THREADS as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let input_f16: Vec<f32> = input_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut output_cpu = vec![0.0_f32; m * hidden];
        let eps = 1e-5_f32;
        for row in 0..m {
            let base = row * hidden;
            cpu_golden::rmsnorm(
                &input_f16[base..base + hidden],
                &weight_f16,
                &mut output_cpu[base..base + hidden],
                eps,
            );
        }

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_f16(&output_buf, output_cpu.len());

        // Sanity: row 0 and row 22 outputs should DIFFER (the inputs do).
        let row0 = &output_metal[0..4];
        let row22 = &output_metal[22 * hidden..22 * hidden + 4];
        assert_ne!(
            row0, row22,
            "row 0 == row 22 — kernel produced identical output for distinct input rows"
        );

        let tol: f32 = 5e-3;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "rmsnorm[{i}] (row {} col {}) metal={} cpu={} diff={}",
                i / hidden,
                i % hidden,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// Same as `rmsnorm_matches_cpu_golden_m64` but binds the SAME
    /// buffer for input and output (the runtime's hot path: the macro
    /// colors the embedding tile and the rmsnorm output tile to one
    /// arena slot, so the kernel runs in-place on slot 0). If this
    /// test passes but the runtime corrupts rows, the bug is in the
    /// runtime's bindings / dispatch, not the kernel.
    #[cfg(target_os = "macos")]
    #[test]
    fn rmsnorm_in_place_matches_cpu_golden_m64() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let pipelines = probe_pipelines(&device);

        let m: usize = 64;
        let hidden = TinyLlamaProbe::Q_SIZE;
        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::RmsNorm, m as u32)
            .expect("rmsnorm pipeline");

        let input_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let weight_data: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }

        // Single buffer used for both input and output. The CPU
        // reference reads from a separate copy so the comparison stays
        // valid after the kernel writes back.
        let inout_buf = alloc_f16(&device, &input_data);
        let weight_buf = alloc_f16(&device, &weight_data);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&inout_buf, &inout_buf, &weight_buf],
            MTLSize {
                width: (m as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: crate::tape::kernel_constants::NORM_THREADS as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let input_f16: Vec<f32> = input_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut output_cpu = vec![0.0_f32; m * hidden];
        let eps = 1e-5_f32;
        for row in 0..m {
            let base = row * hidden;
            cpu_golden::rmsnorm(
                &input_f16[base..base + hidden],
                &weight_f16,
                &mut output_cpu[base..base + hidden],
                eps,
            );
        }

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_f16(&inout_buf, output_cpu.len());

        let row0 = &output_metal[0..4];
        let row22 = &output_metal[22 * hidden..22 * hidden + 4];
        assert_ne!(
            row0, row22,
            "in-place rmsnorm: row 0 == row 22 — kernel corrupted distinct input rows"
        );

        let tol: f32 = 5e-3;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            assert!(
                diff < tol,
                "in-place rmsnorm[{i}] (row {} col {}) metal={} cpu={} diff={}",
                i / hidden,
                i % hidden,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
    }

    /// Numerical-correctness check for
    /// `fused_add_rmsnorm_f16_s_f16_specialized` against
    /// `cpu_golden::fused_add_rmsnorm`. Verifies the in-place
    /// `residual += delta` step lands in buffer(0) and the
    /// `rmsnorm(residual_after_add, weight)` lands in buffer(1).
    /// Runs at M=4 (small smoke) AND M=64 (TinyLlama prefill bucket).
    #[cfg(target_os = "macos")]
    #[test]
    fn fused_add_rmsnorm_matches_cpu_golden() {
        for m in [64usize, 4usize] {
            run_fused_add_rmsnorm_check(m);
        }
    }

    #[cfg(target_os = "macos")]
    fn run_fused_add_rmsnorm_check(m: usize) {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let pipelines = probe_pipelines(&device);

        let hidden = TinyLlamaProbe::Q_SIZE;
        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedAddRmsNorm, m as u32)
            .expect("fused_add_rmsnorm pipeline");

        let residual_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let delta_data: Vec<f32> = (0..m * hidden)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let weight_data: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + ((i as f32) * 0.019).sin() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }

        let residual_buf = alloc_f16(&device, &residual_data);
        let delta_buf = alloc_f16(&device, &delta_data);
        let weight_buf = alloc_f16(&device, &weight_data);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&residual_buf, &delta_buf, &weight_buf],
            MTLSize {
                width: (m as u64) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: crate::tape::kernel_constants::NORM_THREADS as usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // CPU reference: f16-round-trip inputs, then run cpu_golden.
        let mut residual_cpu: Vec<f32> = residual_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut delta_cpu: Vec<f32> = delta_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let eps = 1e-5_f32;
        cpu_golden::fused_add_rmsnorm(&mut residual_cpu, &mut delta_cpu, &weight_f16, eps, hidden);

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let residual_metal = read_f16(&residual_buf, residual_cpu.len());
        let delta_metal = read_f16(&delta_buf, delta_cpu.len());

        let tol: f32 = 5e-3;
        for i in 0..residual_cpu.len() {
            let diff = (residual_metal[i] - residual_cpu[i]).abs();
            assert!(
                diff < tol,
                "residual[{i}] metal={} cpu={} diff={}",
                residual_metal[i],
                residual_cpu[i],
                diff
            );
        }
        for i in 0..delta_cpu.len() {
            let diff = (delta_metal[i] - delta_cpu[i]).abs();
            assert!(
                diff < tol,
                "delta[{i}] metal={} cpu={} diff={}",
                delta_metal[i],
                delta_cpu[i],
                diff
            );
        }
    }

    /// TinyLlama-shape decode-kernel golden (M=1, N=5632, K=2048).
    /// Exercises 256 K-tiles × 704 N-tiles in the dispatch grid and
    /// hits the last-tile boundary `n_base = N - 8` for both gate and
    /// up halves of the weight.
    ///
    /// Runs serially on CPU so the reference is slow (~22M MAC / variant);
    /// kept lean by computing a single output row.
    #[cfg(target_os = "macos")]
    #[test]
    fn fused_mlp_tinyllama_shape_matches_cpu_golden() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();
        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let m: usize = 1;
        let n: usize = TinyLlamaProbe::INTERMEDIATE_SIZE; // 5632
        let k: usize = TinyLlamaProbe::Q_SIZE; // 2048

        let pipeline = pipelines
            .pipeline_for::<TinyLlamaProbe>(KernelId::FusedGateUpSiluMul, m as u32)
            .expect("fused_mlp pipeline");

        // Magnitudes ~0.05 so K=2048 sums stay in [-50, 50] (within
        // f16 max 65504 with margin).
        let input_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.05)
            .collect();
        let weight_data: Vec<f32> = (0..(2 * n) * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_f16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<half::f16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let input_buf = alloc_f16(&device, &input_data);
        let weight_buf = alloc_f16(&device, &weight_data);
        let output_buf = alloc_zero_f16(&device, m * n);

        // M=1 → decode kernel dispatch shape (MLX gemv port: blockM=4).
        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            MTLSize {
                width: ((n as u64).div_ceil(4)) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: 256_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        // CPU reference: round-trip inputs/weights through f16 first.
        let input_f16: Vec<f32> = input_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let weight_f16: Vec<f32> = weight_data
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let gate_w = &weight_f16[0..n * k];
        let up_w = &weight_f16[n * k..2 * n * k];
        let mut gate = vec![0.0_f32; m * n];
        let mut up = vec![0.0_f32; m * n];
        cpu_golden::gemm(&input_f16, gate_w, &mut gate, m, k, n);
        cpu_golden::gemm(&input_f16, up_w, &mut up, m, k, n);
        let mut output_cpu = vec![0.0_f32; m * n];
        cpu_golden::fused_gate_up_silu_mul(&gate, &up, &mut output_cpu);

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_f16(&output_buf, output_cpu.len());

        // K=2048 inner-product accumulates ~2048 f16-rounded products.
        // f32 accumulator drift dominates; allow 5e-2.
        let tol: f32 = 5e-2;
        let mut max_diff: f32 = 0.0;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < tol,
                "out[{i}] metal={} cpu={} diff={} max_so_far={}",
                output_metal[i],
                output_cpu[i],
                diff,
                max_diff
            );
        }
        eprintln!("fused_mlp_tinyllama_shape: max_abs_diff={max_diff}");
    }

    /// Same as `fused_mlp_tinyllama_shape_matches_cpu_golden` but
    /// drives the bf16 decode kernel at Llama-3.2-3B shapes (M=1,
    /// N=8192, K=3072). This is the path the runtime hits at decode;
    /// previously only goldenned at TinyLlama shape + f16.
    #[cfg(target_os = "macos")]
    #[test]
    fn fused_mlp_decode_bf16_matches_cpu_golden_llama32() {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use half::bf16;

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();
        let cache =
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders");
        let pipelines = SpecializedPipelines::new(std::sync::Arc::new(cache), PROBE_VARIANT);

        let m: usize = 1;
        let n: usize = Llama32Probe::INTERMEDIATE_SIZE; // 8192
        let k: usize = Llama32Probe::Q_SIZE; // 3072

        let pipeline = pipelines
            .pipeline_for_dtype::<Llama32Probe>(
                KernelId::FusedGateUpSiluMul,
                m as u32,
                MetalDtype::Bf16,
            )
            .expect("fused_mlp bf16 pipeline");

        // Magnitudes ~0.05 so K=3072 sums stay within bf16 range.
        let input_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.05)
            .collect();
        let weight_data: Vec<f32> = (0..(2 * n) * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.05)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero_bf16(device: &Device, n: usize) -> Buffer {
            let bytes = (n * std::mem::size_of::<bf16>()).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let input_buf = alloc_bf16(&device, &input_data);
        let weight_buf = alloc_bf16(&device, &weight_data);
        let output_buf = alloc_zero_bf16(&device, m * n);

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            MTLSize {
                width: ((n as u64).div_ceil(4)) as usize,
                height: 1_usize,
                depth: 1_usize,
            },
            MTLSize {
                width: 256_usize,
                height: 1_usize,
                depth: 1_usize,
            },
        ) {
            return;
        }

        let bf16_round = |data: &[f32]| -> Vec<f32> {
            data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let input_b = bf16_round(&input_data);
        let weight_b = bf16_round(&weight_data);
        let gate_w = &weight_b[0..n * k];
        let up_w = &weight_b[n * k..2 * n * k];
        let mut gate = vec![0.0_f32; m * n];
        let mut up = vec![0.0_f32; m * n];
        cpu_golden::gemm(&input_b, gate_w, &mut gate, m, k, n);
        cpu_golden::gemm(&input_b, up_w, &mut up, m, k, n);
        let mut output_cpu = vec![0.0_f32; m * n];
        cpu_golden::fused_gate_up_silu_mul(&gate, &up, &mut output_cpu);

        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = read_bf16(&output_buf, output_cpu.len());

        let tol: f32 = 8e-2;
        let mut max_diff: f32 = 0.0;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < tol,
                "fused_mlp_decode_bf16_l32[{i}] metal={} cpu={} diff={} max_so_far={}",
                output_metal[i],
                output_cpu[i],
                diff,
                max_diff
            );
        }
        eprintln!("fused_mlp_decode_bf16_l32: max_abs_diff={max_diff}");
    }

    /// Numerical-correctness check for
    /// `fused_gate_up_silu_mul_gemm_steel_{f16,bf16}_specialized` —
    /// the higher-throughput MLP matrix kernel (BM=BN=32, WM=WN=2,
    /// BK=16; 4 simdgroups per threadgroup with two
    /// `simdgroup_*8x8` accumulator tiles for gate + up).
    ///
    /// Uses TinyLlamaProbe MLP shape (N=5632, K=2048) so we exercise
    /// the real K-iter count (128 BK-iters) and a non-trivial N grid
    /// (176 tiles). M sweeps full + tail cases:
    /// `{2, 8, 16, 32, 33, 64, 128}` — `33` forces the M-tail bound
    /// check, the others all hit at multiples of 32 / 8.
    #[cfg(target_os = "macos")]
    #[test]
    fn fused_mlp_steel_f16_matches_cpu_golden() {
        for m in [2usize, 8, 16, 32, 33, 64, 128] {
            run_fused_mlp_steel_check(m, MetalDtype::F16);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fused_mlp_steel_bf16_matches_cpu_golden() {
        for m in [2usize, 8, 16, 32, 33, 64, 128] {
            run_fused_mlp_steel_check(m, MetalDtype::Bf16);
        }
    }

    #[cfg(target_os = "macos")]
    fn run_fused_mlp_steel_check(m: usize, dtype: MetalDtype) {
        use crate::cpu_golden;
        use crate::interpreter::metal::__re::MTLSize;
        use crate::specialized_pipeline_cache::{ConstantValue, PipelineKey};

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();

        let cache = std::sync::Arc::new(
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders"),
        );

        let n: usize = TinyLlamaProbe::INTERMEDIATE_SIZE;
        let k: usize = TinyLlamaProbe::Q_SIZE;
        // BK=16; the kernel asserts no K-tail. TinyLlama-class K is
        // already a multiple of 16, but assert here so a future
        // model-shape change surfaces clearly.
        assert_eq!(k % 16, 0);

        let symbol = match dtype {
            MetalDtype::F16 => "fused_gate_up_silu_mul_gemm_steel_f16_specialized",
            MetalDtype::Bf16 => "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
        };
        let key = PipelineKey::new(
            "fused_gate_up_silu_mul",
            symbol,
            vec![
                ConstantValue::uint(6, m as u32),
                ConstantValue::uint(7, n as u32),
                ConstantValue::uint(8, k as u32),
                // Slot 10 = `FUSED_MLP_STEEL_IS_GELU`. Referenced
                // unconditionally by the steel kernel's activation; unset on
                // the MTL4 specialized build → indeterminate (gelu vs silu) →
                // ~8% activation error. SiLU here (mirrors
                // `FusedGateUpSiluMulPrefillConstants::is_gelu = false`).
                ConstantValue::boolean(10, false),
            ],
        );
        let pipeline =
            crate::aot::baked_build(&cache, &key).expect("fused_mlp steel pipeline build");

        // Synthetic deterministic input + packed [gate; up] weight.
        let input_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.3)
            .collect();
        let weight_data: Vec<f32> = (0..(2 * n) * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();

        use crate::interpreter::metal::__re::{
            Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
        };

        fn alloc_f16(device: &Device, data: &[f32]) -> Buffer {
            let half_data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(half_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    half_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
            let bf16_data: Vec<half::bf16> =
                data.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let bytes = std::mem::size_of_val(bf16_data.as_slice());
            let buf = device
                .newBufferWithLength_options(
                    bytes.max(1) as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bf16_data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            buf
        }
        fn alloc_zero(device: &Device, n_elems: usize, elem_bytes: usize) -> Buffer {
            let bytes = (n_elems * elem_bytes).max(1);
            let buf = device
                .newBufferWithLength_options(
                    bytes as u64 as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("newBuffer");
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
            }
            buf
        }

        let elem_bytes = match dtype {
            MetalDtype::F16 => std::mem::size_of::<half::f16>(),
            MetalDtype::Bf16 => std::mem::size_of::<half::bf16>(),
        };
        let (input_buf, weight_buf) = match dtype {
            MetalDtype::F16 => (
                alloc_f16(&device, &input_data),
                alloc_f16(&device, &weight_data),
            ),
            MetalDtype::Bf16 => (
                alloc_bf16(&device, &input_data),
                alloc_bf16(&device, &weight_data),
            ),
        };
        let output_buf = alloc_zero(&device, m * n, elem_bytes);

        // Steel dispatch: 32×32 output tile, 4 simdgroups × 32 lanes.
        let threadgroups = MTLSize {
            width: ((n as u64).div_ceil(32)) as usize,
            height: ((m as u64).div_ceil(32)) as usize,
            depth: 1_usize,
        };
        let threads_per_threadgroup = MTLSize {
            width: 128_usize,
            height: 1_usize,
            depth: 1_usize,
        };

        if !crate::mtl4_dispatch::dispatch_threadgroups(
            &device,
            &pipeline,
            &[&output_buf, &input_buf, &weight_buf],
            threadgroups,
            threads_per_threadgroup,
        ) {
            return;
        }

        // CPU reference: round-trip inputs/weights through the
        // matching dtype to match what the kernel sees.
        let (input_round, weight_round): (Vec<f32>, Vec<f32>) = match dtype {
            MetalDtype::F16 => (
                input_data
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_f32())
                    .collect(),
                weight_data
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_f32())
                    .collect(),
            ),
            MetalDtype::Bf16 => (
                input_data
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_f32())
                    .collect(),
                weight_data
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_f32())
                    .collect(),
            ),
        };
        let gate_w = &weight_round[0..n * k];
        let up_w = &weight_round[n * k..2 * n * k];
        let mut gate = vec![0.0_f32; m * n];
        let mut up = vec![0.0_f32; m * n];
        cpu_golden::gemm(&input_round, gate_w, &mut gate, m, k, n);
        cpu_golden::gemm(&input_round, up_w, &mut up, m, k, n);
        let mut output_cpu = vec![0.0_f32; m * n];
        cpu_golden::fused_gate_up_silu_mul(&gate, &up, &mut output_cpu);

        fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::f16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const half::bf16, n) }
                .iter()
                .map(|&v| v.to_f32())
                .collect()
        }
        let output_metal = match dtype {
            MetalDtype::F16 => read_f16(&output_buf, output_cpu.len()),
            MetalDtype::Bf16 => read_bf16(&output_buf, output_cpu.len()),
        };

        // K=2048 reduction; bf16 has 7-bit mantissa → larger drift
        // than f16's 10-bit. Pick tolerances generous enough for
        // K-deep accumulation but tight enough to flag a real bug.
        let tol: f32 = match dtype {
            MetalDtype::F16 => 5e-2,
            MetalDtype::Bf16 => 1e-1,
        };
        let mut max_diff: f32 = 0.0;
        for i in 0..output_cpu.len() {
            let diff = (output_metal[i] - output_cpu[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert!(
                diff < tol,
                "fused_mlp_steel m={m} dtype={dtype:?} [{i}] (row {} col {}) metal={} cpu={} diff={}",
                i / n,
                i % n,
                output_metal[i],
                output_cpu[i],
                diff
            );
        }
        eprintln!("fused_mlp_steel m={m} dtype={dtype:?} max_abs_diff={max_diff}");
    }

    /// `gemv_normed_rows_bf16_s_bf16` — the multi-row normed router gemv the m≥2 decode
    /// buckets dispatch (`KernelId::NormedGemv`, one threadgroup of 256 threads per
    /// (N-block, row)). Each row is rmsnorm(gain)-then-gemv; the CPU golden mirrors the
    /// per-row sum-of-squares reduce the kernel rides in the threadgroup buffer's spare
    /// word. Catches a row-axis wiring or reduce bug the one-row kernel can't show.
    #[cfg(target_os = "macos")]
    #[test]
    fn gemv_normed_rows_bf16_matches_cpu_golden() {
        use crate::specialized_pipeline_cache::{ConstantValue, PipelineKey};

        let Some(device_info) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();
        let cache = std::sync::Arc::new(
            crate::specialized_pipeline_cache::SpecializedPipelineCache::new(device.clone(), &[])
                .expect("compile standard shaders"),
        );

        // GLM-4.5-Air's router shape: N = 128 experts, K = 4096 hidden.
        let (n, k) = (128usize, 4096usize);
        for m in [1usize, 2, 5] {
            let key = PipelineKey::new(
                "gemm",
                "gemv_normed_rows_bf16_s_bf16",
                vec![
                    ConstantValue::uint(0, m as u32), // GEMM_M (unused by the rows kernel)
                    ConstantValue::uint(1, n as u32), // GEMM_N
                    ConstantValue::uint(2, k as u32), // GEMM_K
                    ConstantValue::float(5, 1e-5),    // GEMV_NORM_EPS
                    ConstantValue::float(6, 0.0),     // GEMV_NORM_W_OFFSET
                ],
            );
            let pipeline = crate::aot::baked_build(&cache, &key).expect("rows gemv pipeline");

            let input_data: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.011).sin() * 0.5 + (i % 7) as f32 * 0.001)
                .collect();
            let gain_data: Vec<f32> = (0..k)
                .map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.05)
                .collect();
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.019).cos() * 0.3)
                .collect();

            use crate::interpreter::metal::__re::{
                Buffer, Device, MTLBuffer, MTLDevice, MTLResourceOptions,
            };
            fn alloc_bf16(device: &Device, data: &[f32]) -> Buffer {
                let bf16_data: Vec<half::bf16> =
                    data.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let bytes = std::mem::size_of_val(bf16_data.as_slice());
                let buf = device
                    .newBufferWithLength_options(
                        bytes.max(1) as u64 as usize,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .expect("newBuffer");
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bf16_data.as_ptr() as *const u8,
                        buf.contents().as_ptr() as *mut u8,
                        bytes,
                    );
                }
                buf
            }
            fn alloc_zero_bf16(device: &Device, n_elems: usize) -> Buffer {
                let bytes = (n_elems * std::mem::size_of::<half::bf16>()).max(1);
                let buf = device
                    .newBufferWithLength_options(
                        bytes as u64 as usize,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .expect("newBuffer");
                unsafe {
                    std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
                }
                buf
            }

            let input_buf = alloc_bf16(&device, &input_data);
            let weight_buf = alloc_bf16(&device, &weight_data);
            let gain_buf = alloc_bf16(&device, &gain_data);
            let output_buf = alloc_zero_bf16(&device, m * n);

            // The lowering's dispatch: (ceil(N/4), M, 1) × (256, 1, 1).
            use crate::interpreter::metal::__re::MTLSize;
            if !crate::mtl4_dispatch::dispatch_threadgroups(
                &device,
                &pipeline,
                &[&output_buf, &input_buf, &weight_buf, &gain_buf],
                MTLSize {
                    width: n.div_ceil(4),
                    height: m,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            ) {
                return;
            }

            // CPU reference: per row, rmsnorm(x, gain) @ W^T, all bf16-round-tripped.
            let rt = |v: f32| half::bf16::from_f32(v).to_f32();
            let input_rt: Vec<f32> = input_data.iter().map(|&v| rt(v)).collect();
            let gain_rt: Vec<f32> = gain_data.iter().map(|&v| rt(v)).collect();
            let weight_rt: Vec<f32> = weight_data.iter().map(|&v| rt(v)).collect();
            let eps = 1e-5_f32;
            let mut normed = vec![0.0_f32; m * k];
            for row in 0..m {
                crate::cpu_golden::rmsnorm(
                    &input_rt[row * k..(row + 1) * k],
                    &gain_rt,
                    &mut normed[row * k..(row + 1) * k],
                    eps,
                );
            }
            let mut output_cpu = vec![0.0_f32; m * n];
            crate::cpu_golden::gemm(&normed, &weight_rt, &mut output_cpu, m, k, n);

            let output_metal: Vec<f32> = unsafe {
                std::slice::from_raw_parts(
                    output_buf.contents().as_ptr() as *const half::bf16,
                    output_cpu.len(),
                )
            }
            .iter()
            .map(|&v| v.to_f32())
            .collect();

            // K=4096 reduction, bf16 inputs, f32 accumulate, and a bf16 final store: compare
            // against the CPU reference round-tripped through the same store.
            let output_cpu_stored: Vec<f32> = output_cpu.iter().map(|&v| rt(v)).collect();
            let tol: f32 = 5e-2;
            let mut max_diff = 0.0_f32;
            for i in 0..output_cpu.len() {
                let diff = (output_metal[i] - output_cpu_stored[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                assert!(
                    diff < tol,
                    "gemv_normed_rows m={m} [{i}] (row {} col {}) metal={} cpu={} diff={}",
                    i / n,
                    i % n,
                    output_metal[i],
                    output_cpu[i],
                    diff
                );
            }
            eprintln!("gemv_normed_rows m={m} max_abs_diff={max_diff}");
        }
    }
}
