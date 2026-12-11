// Copyright © 2024 Apple Inc.
// SPDX-License-Identifier: Apache-2.0

//! Metal target profiles for Apple Silicon devices.
//!
//! Provides device-specific parameters for M1-M5 chips. Kernel
//! selection is closed-form (see `tape::quantized`); costs, where a
//! solver still wants them, come from the analytical roofline
//! (bandwidth/TFLOPS below) — there is no empirical cost table.

use serde::{Deserialize, Serialize};

/// Apple Silicon architecture generation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppleSiliconGen {
    M1,
    M2,
    M3,
    M4,
    /// Apple9 gen 17+ — first generation with the NAX (Neural Accelerator
    /// eXtension) hardware MMA. See [`is_nax_capable`].
    M5,
}

/// Metal device profile containing hardware specs and cost models
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalTargetProfile {
    /// Architecture generation (M1/M2/M3/M4)
    pub generation: AppleSiliconGen,

    /// Peak TFLOPS for FP16 operations
    pub peak_tflops_fp16: f64,

    /// Memory bandwidth in GB/s
    pub memory_bandwidth_gbps: f64,

    /// Unified memory size in GB
    pub unified_memory_gb: u32,

    /// Maximum threadgroup memory in bytes ([`THREADGROUP_MEMORY_BYTES`])
    pub threadgroup_memory_bytes: u32,

    /// Maximum threads per threadgroup
    pub max_threads_per_threadgroup: u32,
}

/// The threadgroup memory every Apple Silicon GPU holds, in bytes.
pub const THREADGROUP_MEMORY_BYTES: u32 = 32768;

/// The most threads a threadgroup runs on every Apple Silicon GPU: a pipeline's default
/// `maxTotalThreadsPerThreadgroup`.
pub const MAX_THREADS_PER_THREADGROUP: u32 = 1024;

/// A Metal target's hand-set constants: the facts the lowering reads of the chip it bakes for,
/// as `<T as MetalTarget>::…`. [`AppleSilicon`] is the one implementation.
pub trait MetalTarget {
    /// The head dims one warp of the NAX paged attention holds of O: eight 16-dim NAX fragments.
    /// A hand-picked constant (measured on a base M5: head_dim 256 at two warps a Q-row block,
    /// 512 at four).
    const NAX_WARP_HEAD_DIMS: u32;

    /// The head dims one warp of the NAX paged attention's dense mode holds of O, where the
    /// threadgroup holds that many warps ([`crate::steel_paged::NaxTile::dense`]). A hand-picked
    /// constant, from a sweep of synthetic shapes with no model in them (a base M5; 8 heads, 4096
    /// causal rows, 16-token pages; ms a dispatch at 8 Q blocks a threadgroup): head dim 128 at 64
    /// a warp 4.76 against 4.78 at 32; 256 at 64 a warp 9.31 against 11.07 at 128; 512 at 128 a
    /// warp (its four warps, the most a threadgroup holds) 24.04 against 32.19 at 256. Four Q
    /// blocks a threadgroup ran 4.49 / 10.93 / 25.14 at their best.
    const NAX_DENSE_WARP_HEAD_DIMS: u32;

    /// The head dims one warp of the simdgroup wide paged attention holds of O. A hand-picked
    /// constant, measured on an M1 Max at head_dim 512 (m 4096, 8 query heads over 2): eight
    /// slices of 64 ran 1.64 TFLOP/s against four's 1.30 and sixteen's 1.54 — every doubling of
    /// the slices halves a warp's V/Q fragment loads a key (loads, not the MMA, bound the kernel)
    /// and doubles the slice-duplicated softmax.
    const STEEL_WIDE_WARP_HEAD_DIMS: u32;

    /// The floats one lane of the int8 decode holds of its Q and O fragments, at most. A
    /// hand-picked register budget, measured on a base M5. In the kernel alone (an 8192-key
    /// context, 16 query heads over 2, µs a call) 128 floats spill — head_dim 256 at a key group
    /// of one ran 1498 against two's 293, 512 at two 2890 against four's 404 — and 64 run: 128 at
    /// one ran 93 against two's 146. Serving (8192-token prompts, batch 1, TPOT, two interleaved
    /// runs) sets it below that: Gemma 4 26B-A4B (head_dim 512) ran 3-4% slower at four (64
    /// floats) than at eight in both runs, gpt-oss-20b (64) 1.5% faster at one (32 floats) than at
    /// two, and Nemotron-3-Nano (128) and Qwen3.6-35B-A3B (256) the same at one or two and two or
    /// four.
    const DECODE_LANE_FRAGMENT_FLOATS: u32;

    /// The most simdgroups the decode's combine (`attention_via_cache_v2_combine`) sums a query
    /// head's partials over. A hand-picked constant.
    const COMBINE_MAX_SIMDGROUPS: u32;

    /// The keys of the rung's KV cap one threadgroup of the int8 decode takes: a hand-picked
    /// constant.
    const DECODE_SPLIT_KEYS: u32;

    /// At most this many threadgroups a KV head's keys spread over: a hand-picked constant.
    const DECODE_MAX_SPLITS: u32;

    /// The rows of the matrix units' fragments the int8 decode serves its query heads in.
    const DECODE_FRAGMENT_ROWS: u32;

    /// The threadgroups a split-K qmm_t grid aims for (MLX `qmm_splitk`, `quantized.cpp:788-805`):
    /// its `split_k` is this over the grid's output tiles.
    const QMM_SPLIT_K_THREADGROUPS: u32;

    /// The simdgroups a W4A8 GEMM's grid keeps in flight before it stops splitting K: 16 a core
    /// of the fewest the wide class holds. The tiled GEMM runs one simdgroup a 32 x 32 output
    /// tile over all of K, so a narrow N or a long K at one row tile leaves a 40-core M5 Max
    /// short of loads in flight (Qwen3.8-27B's 32-row verify, `w4a8_splitk_probe_test`, µs tiled
    /// / split: MLP down 5120 x 17408, 160 simdgroups, 340 / 123 at 4 ways; o_proj 5120 x 6144
    /// 100 / 50; k and v 1024 x 5120, 32 simdgroups, 80 / 18 at 8 ways; gate/up 17408 x 5120,
    /// 544, 140 / 140 at 2).
    const W4A8_SPLIT_K_MIN_SIMDGROUPS: u32;

    /// The MLX-affine GEMM's vector-vs-matrix limit at `(K, N, arch_gen)` (MLX
    /// `get_qmv_batch_limit`, `quantized.cpp:84`): M below it routes to `qmv*`, M at or above it
    /// to `qmm*` (P4).
    ///
    /// MLX models the `arch_size` ('d' for desktop variants like M3 Ultra vs. anything else) —
    /// scratchy's `MetalTargetProfile` doesn't track it, so this takes the non-'d' branch
    /// (smaller limits, more aggressive matvec routing). This matches MacBook Pro M3/M4 Pro/Max
    /// behavior; M3/M4 Ultra over-route to matvec versus MLX, which is correct (qmv kernels
    /// handle small M fine — just slightly less efficient than qmm at the high-M boundary).
    fn qmv_batch_limit(k: u32, n: u32, arch_gen: AppleSiliconGen) -> u32;
}

/// Every Apple Silicon GPU scratchy bakes for: the one [`MetalTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppleSilicon {}

impl MetalTarget for AppleSilicon {
    const NAX_WARP_HEAD_DIMS: u32 = 128;
    const NAX_DENSE_WARP_HEAD_DIMS: u32 = 64;
    const STEEL_WIDE_WARP_HEAD_DIMS: u32 = 64;
    const DECODE_LANE_FRAGMENT_FLOATS: u32 = 32;
    const COMBINE_MAX_SIMDGROUPS: u32 = 4;
    const DECODE_SPLIT_KEYS: u32 = 256;
    const DECODE_MAX_SPLITS: u32 = 16;
    const DECODE_FRAGMENT_ROWS: u32 = 8;
    const QMM_SPLIT_K_THREADGROUPS: u32 = 512;
    const W4A8_SPLIT_K_MIN_SIMDGROUPS: u32 = 16 * crate::tape::lowered::M5_WIDE_MIN_CORES;

    fn qmv_batch_limit(k: u32, n: u32, arch_gen: AppleSiliconGen) -> u32 {
        use AppleSiliconGen as G;
        match arch_gen {
            G::M1 | G::M2 => {
                if k <= 2048 && n <= 2048 {
                    14
                } else if k <= 4096 && n <= 4096 {
                    10
                } else {
                    6
                }
            }
            G::M3 | G::M4 | G::M5 => {
                if k <= 2048 && n <= 2048 {
                    18
                } else if k <= 4096 && n <= 4096 {
                    12
                } else {
                    10
                }
            }
        }
    }
}

/// M1 device profile (base model, 8 GPU cores)
pub const M1_8CORE: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M1,
    peak_tflops_fp16: 2.6,
    memory_bandwidth_gbps: 68.25,
    unified_memory_gb: 16,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// M1 Max device profile (32 GPU cores)
pub const M1_MAX: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M1,
    peak_tflops_fp16: 10.4,
    memory_bandwidth_gbps: 400.0,
    unified_memory_gb: 64,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// M2 device profile (10 GPU cores)
pub const M2_10CORE: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M2,
    peak_tflops_fp16: 3.6,
    memory_bandwidth_gbps: 100.0,
    unified_memory_gb: 24,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// M3 device profile (base model, 10 GPU cores)
pub const M3_10CORE: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M3,
    peak_tflops_fp16: 4.0,
    memory_bandwidth_gbps: 100.0,
    unified_memory_gb: 24,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// M4 device profile (10 GPU cores)
pub const M4_10CORE: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M4,
    peak_tflops_fp16: 4.5,
    memory_bandwidth_gbps: 120.0,
    unified_memory_gb: 24,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// M5 device profile (base model, 10 GPU cores).
///
/// First generation with NAX hardware MMA (gen 17 ≥ 17 — see
/// [`is_nax_capable`]). Perf figures are estimates pending a cost sweep
/// on this chip; the empty `cost_table` forces the solver onto the
/// analytical roofline, so these only affect cost-model scoring, not
/// correctness.
pub const M5_10CORE: MetalTargetProfile = MetalTargetProfile {
    generation: AppleSiliconGen::M5,
    peak_tflops_fp16: 5.0,
    memory_bandwidth_gbps: 150.0,
    unified_memory_gb: 24,
    threadgroup_memory_bytes: THREADGROUP_MEMORY_BYTES,
    max_threads_per_threadgroup: MAX_THREADS_PER_THREADGROUP,
};

/// Returns `true` if the given generation has the NAX (Neural Accelerator
/// eXtension) hardware MMA that MLX's `BaseNAXFrag` cooperative-tensor
/// layout assumes.
///
/// NAX is **M5+ / A19+ only** — not M4. MLX's own gate is `arch_gen >= 17`
/// (M5 is gen 17, M4 is gen 16; see `mlx/backend/metal/device.cpp:828`
/// `is_nax_available`). `MetalPerformancePrimitives matmul2d` is callable
/// on M4 but emulates via the standard simdgroup matmul with a
/// cooperative-tensor per-thread layout that does NOT match
/// `BaseNAXFrag`'s 2-row × 4-col assumption.
///
/// Returns `false` for M1–M4 (gen ≤ 16, no NAX hardware — M4 emulates
/// `matmul2d` via the standard simdgroup matmul, yielding a
/// cooperative-tensor layout that does NOT match `BaseNAXFrag`). Returns
/// `true` for M5+ (gen ≥ 17), validated against the layout probe on an
/// Apple M5 (MacBook Pro, macOS 26.5): the `ct_c` per-thread coords come
/// back in the contiguous 2×4 `BaseNAXFrag` pattern, distinct from the
/// M4 emulation layout.
pub fn is_nax_capable(g: AppleSiliconGen) -> bool {
    matches!(g, AppleSiliconGen::M5)
}

/// Returns `true` when the small-M `qmv_wide` band beats the plain qmv kernels
/// for MLX-affine weights — MLX's `use_qmv_wide` gate
/// (`quantized.cpp:537`): `mode != "affine" || arch_gen >= 15`. Gen 15 is the
/// M3 (M4 is 16, M5 is 17 — see [`is_nax_capable`]), so M3 and later take the
/// wide band; MLX's own comment: "affine qmv_wide only beats qmv on gen-15+".
///
/// M2 (gen 14) is inside [`GenClass::Mid`](crate::tape::lowered::GenClass),
/// whose tapes bake against an M4 profile — so an M2 device runs the wide
/// kernel where MLX would not, the one place this gate and MLX's disagree.
pub fn affine_qmv_wide_ok(g: AppleSiliconGen) -> bool {
    matches!(
        g,
        AppleSiliconGen::M3 | AppleSiliconGen::M4 | AppleSiliconGen::M5
    )
}

/// Returns `true` when the GPU's bf16 simdgroup MMA path is slow
/// enough that loading bf16 from memory and running the MMA in fp16
/// is a perf win — the M1 generation only.
///
/// On M1 (Apple7), `simdgroup_multiply_accumulate` of
/// `simdgroup_matrix<bfloat>` runs through a software emulation path
/// and clocks ~1.7× slower than `simdgroup_matrix<half>` on the same
/// shapes (validated empirically: 4.58 TF/s bf16 vs 7.74 TF/s f16 on
/// `affine_qmm_t_*_gs_64_b_4_alN_true_batch_0` at M=1024 N=3072 K=3072).
/// M2 added partial hardware bf16 support; M3+ has fully accelerated
/// bf16 plus the NAX matrix unit.
///
/// The qmm_t lowering reads this to pick a `T_compute=half`
/// instantiation when the model's activation dtype is bf16, casting
/// bf16↔half inside the kernel only — the residual stream stays bf16
/// so dynamic-range correctness is preserved (full-f16 streams break
/// Llama-3.x exponent range — see `scratchy-forward-compiler/src/instr.rs:199-202`).
pub fn bf16_simdgroup_is_slow_path(g: AppleSiliconGen) -> bool {
    matches!(g, AppleSiliconGen::M1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::assertions_on_constants)] // deliberate const sanity checks on the profile tables
    fn test_profile_constants() {
        assert_eq!(M1_8CORE.generation, AppleSiliconGen::M1);
        assert!(M3_10CORE.peak_tflops_fp16 > M2_10CORE.peak_tflops_fp16);
    }

    /// The wide band's boundary is MLX's `arch_gen >= 15`: every generation from
    /// the M3 on, not the NAX boundary two generations later.
    #[test]
    fn affine_qmv_wide_ok_follows_arch_gen_15() {
        for (g, wide) in [
            (AppleSiliconGen::M1, false),
            (AppleSiliconGen::M2, false),
            (AppleSiliconGen::M3, true),
            (AppleSiliconGen::M4, true),
            (AppleSiliconGen::M5, true),
        ] {
            assert_eq!(affine_qmv_wide_ok(g), wide, "{g:?}");
        }
    }
}
