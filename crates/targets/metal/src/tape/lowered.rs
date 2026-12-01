// SPDX-License-Identifier: Apache-2.0
//! Buffer-pointer-free Metal tape produced by the lowering pass.
//!
//! `LoweredMetalTape` is computed once per `(model variant, bucket)` and
//! shared across every `MetalWorker` in the pool via `Arc`. It carries
//! pipeline keys, dispatch shapes, scalar constants, and slot ids only —
//! never raw `metal::Buffer` pointers. Each `MetalWorker` instantiates
//! the tape against its own arena at worker init time, resolving
//! `Binding::ArenaSlot` against `arena[slot]` and recording the result
//! into a per-bucket MTL4 dispatch tape.
//!
//! The lowered tape is structurally a sequence of `LoweredCommand`s,
//! with `Loop` instructions already statically unrolled by the lowering
//! pass (CUDA's runtime `Loop` interpreter has no analogue on Metal —
//! the per-bucket dispatch is fully baked).

use crate::tape::constants::ConstantValue;
use crate::tape::ids::{
    BucketM, CommandIx, DecodeRows, LayerId, MaxBlocksPerSeq, PartArray, PartIx, SourceIx,
};

/// Declares [`KernelId`], a row per kernel: its doc, then in its one `#[kernel(..)]` every fact
/// its readers take, each a `const fn` of the id. Every row states every fact, so a kernel is
/// added in its row alone, and a row missing one fails the build.
///
/// - `scope`: the sequences of a step its command computes correctly ([`KernelId::seq_scope`]).
/// - `kind`, `dispatch`: the family the live tape colours it by, and whether it folds several ops
///   into its one dispatch (`Single` | `Fused`), under `forward-telemetry`
///   ([`KernelId::telemetry_kind`], [`KernelId::fused`]).
/// - `tile`: the rows a threadgroup writes along its row axis when its grid tiles the logits
///   ([`KernelId::row_tile`]).
/// - `matmul`: the MLX-affine matmul it is, if it reads one's weight
///   ([`KernelId::affine_matmul`]).
macro_rules! kernels {
    (
        $(#[$enum_meta:meta])*
        pub enum KernelId {
            $(
                $(#[doc = $doc:literal])*
                #[kernel(
                    scope: $scope:ident,
                    kind: $kind:ident,
                    dispatch: $dispatch:ident,
                    tile: $tile:expr,
                    matmul: $matmul:expr $(,)?
                )]
                $name:ident,
            )*
        }
    ) => {
        $(#[$enum_meta])*
        pub enum KernelId {
            $($(#[doc = $doc])* $name,)*
        }

        impl KernelId {
            /// Which sequences of a step its command computes correctly.
            pub const fn seq_scope(self) -> SeqScope {
                match self {
                    $(Self::$name => SeqScope::$scope,)*
                }
            }

            /// Its tile writing the logits over every row of a step, its grid scaled by the
            /// step's rows (`None`: a kernel the table does not tile, whose logits the buffer
            /// holds for the bucket's every row).
            pub const fn row_tile(self) -> Option<RowTile> {
                use RowTile::*;
                match self {
                    $(Self::$name => $tile,)*
                }
            }

            /// The MLX-affine matmul it is, if it reads one's weight.
            pub const fn affine_matmul(self) -> Option<crate::tape::kernel_constants::AffineMatmul> {
                use crate::tape::kernel_constants::{
                    AffineMatmul as Affine, AffineMatmulCodes::*, AffineMatmulUnit::*,
                };
                match self {
                    $(Self::$name => $matmul,)*
                }
            }

            /// The family the live tape colours it by.
            #[cfg(feature = "forward-telemetry")]
            pub const fn telemetry_kind(self) -> scratchy_core_common::forward_telemetry::KernelKind {
                use scratchy_core_common::forward_telemetry::KernelKind;
                match self {
                    $(Self::$name => KernelKind::$kind,)*
                }
            }

            /// Whether the compiler folded several ops into its one dispatch.
            #[cfg(feature = "forward-telemetry")]
            pub const fn fused(self) -> bool {
                match self {
                    $(Self::$name => kernels!(@fused $dispatch),)*
                }
            }
        }
    };
    (@fused Single) => {
        false
    };
    (@fused Fused) => {
        true
    };
}

kernels! {
    /// One-of identifier for the kernel a `LoweredCommand` invokes.
    ///
    /// The `MetalWorker` resolves `(KernelId, bucket)` against a
    /// `SpecializedPipelineCache` (Phase 5.B) to find the right
    /// `MTLComputePipelineState`. Each variant corresponds to one Metal
    /// kernel under `crates/targets/metal/shaders/` and one
    /// recorder under `crates/targets/metal/src/instruction_executor/`.
    ///
    /// The set is closed and small on purpose: the TinyLlama-1.1B critical
    /// path covers ~13 of these, with more added as additional models come
    /// online.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
    pub enum KernelId {
        /// Token embedding gather: rows of `embed_tokens.weight` indexed
        /// by `input_ids`. Output `[num_tokens, hidden_size]`.
        #[kernel(scope: AllRows, kind: Embed, dispatch: Single, tile: None, matmul: None)]
        Embed,
        /// Standalone RMSNorm: `out = weight * x / sqrt(mean(x²) + eps)`.
        #[kernel(scope: AllRows, kind: Norm, dispatch: Single, tile: None, matmul: None)]
        RmsNorm,
        /// Unit-gain RMSNorm (no weight — mlx `RMSNormNoScale`, Gemma4
        /// `v_norm`). Maps to `rmsnorm_unit_<dtype>_specialized` in
        /// `rmsnorm.metallib`.
        #[kernel(scope: AllRows, kind: Norm, dispatch: Single, tile: None, matmul: None)]
        RmsNormUnit,
        /// Multiply by a loaded `[1]`-shaped weight (Gemma4
        /// `layer_scalar`). Maps to `scalar_weight_mul_<dtype>_specialized`
        /// in `elementwise.metallib`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        ScalarWeightMul,
        #[kernel(scope: AllRows, kind: Norm, dispatch: Fused, tile: None, matmul: None)]
        NormAddScalarMul,
        /// A group of row-wise steps over one width (`row_program.metal`).
        #[kernel(scope: AllRows, kind: Norm, dispatch: Single, tile: None, matmul: None)]
        RowProgram,
        #[kernel(scope: AllRows, kind: Rope, dispatch: Fused, tile: None, matmul: None)]
        RopeAppendNormed,
        /// Fused residual-add + RMSNorm: writes `residual += delta` and
        /// publishes `weight * residual / sqrt(mean(residual²) + eps)`.
        #[kernel(scope: AllRows, kind: Norm, dispatch: Fused, tile: None, matmul: None)]
        FusedAddRmsNorm,
        /// A one-row GEMM that RMS-normalizes its input as it loads it (`gemv_normed_*`): a router's
        /// logits with its pre-norm folded in.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        NormedGemv,
        /// Fused gate-up SwiGLU MLP: `silu(gate) * up` after a single GEMM
        /// produces the stacked `[gate; up]` activation. TinyLlama-1.1B's
        /// MLP path.
        #[kernel(scope: AllRows, kind: Mlp, dispatch: Fused, tile: None, matmul: None)]
        FusedGateUpSiluMul,
        /// Apply RoPE to a fresh QKV projection and write K/V to the
        /// paged KV cache at the per-request slot. Output: rotated Q
        /// only (K/V are sunk into cache).
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        RopeAppend,
        /// Write a fresh K/V projection, un-rotated, to the paged KV cache
        /// at the per-request slot (no-RoPE attention). `kv_append_<dtype>`
        /// in `kv_append.metallib`.
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        KvAppend,
        /// Decode-bucket attention reading from the paged KV cache.
        /// Single-query-token-per-sequence path.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        AttentionViaCache,
        /// Prefill-bucket attention reading from the paged KV cache.
        /// Faithful MLX `sdpa_vector` port: 1 Q per threadgroup,
        /// online softmax + per-simdgroup K-axis split (same outer
        /// structure as the decode kernel `AttentionViaCache`), with K/V
        /// access through `block_table` indirection. K-axis covers the
        /// FULL `seqused_k[seq]` (prefix + new), and the per-Q causal
        /// mask shifts by `(seqused_k[seq] - new_q_for_seq)` to account
        /// for prior cached prefix. Required for chunked prefill,
        /// prefix caching, mixed prefill/decode batches, and multi-turn
        /// chat continuation. The only prefill kernel emitted by metal
        /// post-Phase B (the legacy contiguous and non-paged sdpa
        /// kernels were retired once `Instruction::AttentionPrefillPaged`
        /// became the universal metal prefill emitter).
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        AttentionPrefillSdpaPaged,
        /// Spans rope-on-read (NAX prefill): ropes one request+layer's K from
        /// the paged cache ONCE into the shared `Binding::RopedKScratch` buffer,
        /// so the NAX attention that follows reads pre-roped K with no per-tile
        /// rotation. Emitted only when `use_nax && W::ROPE_ON_READ`. Maps to
        /// `rope_once_nax_<dtype>_bd<head_dim>_bs16` in the `attention_steel_nax_paged`
        /// library.
        #[kernel(scope: RowZero, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        RopeOnceNax,
        /// Spans rope-on-read (SIMDGROUP steel prefill): the simdgroup twin of
        /// `RopeOnceNax`. Ropes one request+layer's K from the paged cache ONCE
        /// into the shared `Binding::RopedKScratch` buffer, so the
        /// `attention_steel_paged` attention that follows reads pre-roped K with no
        /// per-tile rotation. Emitted only when `use_steel && !use_nax &&
        /// W::ROPE_ON_READ`. Maps to `rope_once_steel_<dtype>_bd<head_dim>_bs16` in
        /// the `attention_steel_paged` library (covers the simdgroup head dims
        /// 64/96/128/256, incl. SmolLM's hd64).
        #[kernel(scope: RowZero, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        RopeOnceSteel,
        /// Spans rope-on-read (GQA-COOPERATIVE shared prefill): the gqa_shared twin
        /// of `RopeOnceNax`/`RopeOnceSteel`. Ropes one request+layer's K from the
        /// paged cache ONCE into the shared `Binding::RopedKScratch` buffer, so the
        /// `attention_prefill_sdpa_gqa_shared_*` attention that follows reads
        /// pre-roped K (no per-tile smem rotation). Emitted only when
        /// `use_gqa_shared && W::ROPE_ON_READ`. Covers the head dims with no steel
        /// instantiation that fall to gqa_shared (gemma4 global: hd 512, bs 32) —
        /// the symbol reads head_dim/block_size from function constants, so one
        /// pair (`rope_once_gqa_shared_<dtype>_specialized`, in the `attention`
        /// library) covers any shape the gqa_shared kernel takes.
        #[kernel(scope: RowZero, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        RopeOnceGqaShared,
        /// Pure scalar broadcast multiply: `out = x * scale`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        ScalarMul,
        /// Final logit softcapping: `out = cap * tanh(x / cap)` with the
        /// cap baked from `W::FINAL_LOGIT_SOFTCAPPING` as function
        /// constant 0 (Gemma2/Gemma4). Maps to
        /// `tanh_soft_cap_{f16,bf16}_specialized` in `elementwise.metallib`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        TanhSoftCap,
        /// Elementwise residual add: `lhs += rhs`. Output is the lhs slot
        /// rebound (in-place semantics).
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        Add,
        /// Per-row bias broadcast add: `out[m, n] = in[m, n] + bias[n]`.
        /// Singleton claim used by `MetalBiasAddImpl` for Qwen2/Qwen2.5
        /// (and any other) QKV biases that the synth megakernel doesn't
        /// absorb at the current bucket M (e.g. M ≥ 2 prefill where the
        /// solver's cost CSV picks unfused). Maps to
        /// `bias_add_{f16,bf16}_specialized` in `elementwise.metallib`;
        /// `num_cols` rides on `function_constant(0)`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        BiasAdd,
        /// Static reshape: rebinds a slot to a fresh logical shape; does
        /// not touch device memory. Lowering treats this as a metadata
        /// op — no `LoweredCommand` is emitted, only the slot's logical
        /// shape registers in the dispatcher.
        /// (Present in this enum for symmetry / future zero-copy ops.)
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        Reshape,
        /// MLX-affine int4 decode matvec, K∈{64,128} ∧ pow2 bits.
        /// Maps to `affine_qmv_quad_<dtype>_gs_<gs>_b_4_d_<K>_batch_<batched>`
        /// in `quantized_qmv.metallib`. Faithful port of MLX's
        /// `affine_qmv_quad` (`quantized.h:1444`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmvQuad,
        /// MLX-affine int4 decode matvec, `N % 8 == 0 ∧ K % 512 == 0`.
        /// Maps to `affine_qmv_fast_<dtype>_gs_<gs>_b_4_batch_<batched>`; the m≥2 fold
        /// buckets without the wide band (pre-M5) name its 8-row-threadgroup twin
        /// `affine_qmv_fast_<dtype>_gs_<gs>_b_4_t8_batch_0`.
        /// Faithful port of MLX's `affine_qmv_fast` (`quantized.h:1496`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmvFast,
        /// MLX-affine int4 decode matvec, generic shape fallback.
        /// Maps to `affine_qmv_<dtype>_gs_<gs>_b_4_batch_<batched>`.
        /// Faithful port of MLX's `affine_qmv` (`quantized.h:1548`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmv,
        /// A dense gated MLP of one row: the gate and up matvecs (`AffineQmvFast` / `AffineQmv`'s)
        /// and `act(gate) * up`, in one command. Maps to
        /// `affine_qmv_gated[_fast]_<dtype>_s_<sdtype>_gs_<gs>_b_<bits>`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Fused, tile: None, matmul: None)]
        AffineQmvGated,
        /// MLX-affine int4 small-M band matvec (`2 ≤ M < vector_limit`):
        /// each weight group dequantized once, reused across the
        /// threadgroup's `nv` input vectors. Maps to
        /// `affine_qmv_wide_<dtype>_gs_<gs>_b_4_nv_<nv>_kl_8_batch_0`.
        /// Faithful port of MLX's `affine_qmv_wide` (`quantized.h:1723`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmvWide,
        /// Sub-tile-N (`N < 8`) one-row matvec, power-of-two bits: both
        /// simdgroups of one threadgroup split K, partials combined through
        /// threadgroup memory — where the generic kernel parks a whole
        /// simdgroup and serializes K. Maps to
        /// `affine_qmv_tiny_<dtype>_s_<sdtype>_gs_<gs>_b_<bits>_batch_0`.
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmvTiny,
        /// MLX-affine int4 prefill matmul, transpose=true. Maps to
        /// `affine_qmm_t_<dtype>_gs_<gs>_b_4_alN_<bool>_batch_0` in
        /// `quantized_qmm.metallib`. Faithful port of MLX's
        /// `affine_qmm_t` (`quantized.h:1707`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: Some(Rows32),
            matmul: Some(Affine { codes: Any, unit: Simd }),
        )]
        AffineQmmT,
        /// MoE grouped expert GEMM (mlx `affine_gather_qmm_rhs`). Same as
        /// `AffineQmmT` but selects the per-expert weight slab via an
        /// `indices` buffer (the padded, expert-sorted per-row expert id);
        /// trailing sentinel tiles (`expert == QMM_NUM_EXPERTS`) skip. Maps
        /// to `affine_gather_qmm_t_<dtype>_s_<scale>_gs_<gs>_b_4_alN_<bool>
        /// _batch_0` in `quantized_qmm.metallib`. Bindings add `indices @ 5`;
        /// constants reuse `QMM_K/N/M` (0/1/2) + `QMM_NUM_EXPERTS` (4).
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherQmmT,
        /// MoE grouped expert GEMM on the M5 matrix accelerator (NAX) — the
        /// fast path for the MoE prefill (the steel `AffineGatherQmmT` runs
        /// ~5-10x slower per call). BM=64 tile. Maps to
        /// `affine_gather_qmm_t_nax_<dtype>_s_<scale>_gs_<gs>_b_4_alN_<bool>
        /// _batch_0` in `quantized_qmm_nax.metallib`. Same bindings/constants
        /// as `AffineGatherQmmT`. Dispatched when `is_nax_capable` + N%64==0
        /// + gs in {64,128}.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherQmmTNax,
        /// MLX-affine int4 prefill matmul, transpose=true, split-K
        /// variant for small-M / B=1 shapes. Maps to
        /// `affine_qmm_t_splitk_<dtype>_gs_<gs>_b_4_alN_<bool>`. Faithful
        /// port of MLX's `affine_qmm_t_splitk` (`quantized.h:1780`).
        /// Downstream sum-reduce across the split_k partition axis is
        /// emitted by the lowering pass (mirroring
        /// `quantized.cpp:861 strided_reduce_general_dispatch`).
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: None,
            matmul: Some(Affine { codes: Int4, unit: Simd }),
        )]
        AffineQmmTSplitK,
        /// NAX (Apple9 / M4+) prefill matmul — 64×64×64 MPP matmul2d tile.
        /// Maps to `affine_qmm_t_nax_<dtype>_gs_<gs>_b_4_alN_<bool>_batch_0`
        /// in `quantized_qmm_nax.metallib`. Only dispatched when
        /// `is_nax_capable(profile.generation)` and `K % 64 == 0`.
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: Some(Rows64),
            matmul: Some(Affine { codes: Any, unit: Nax }),
        )]
        AffineQmmTNax,
        /// NAX decode-batch matmul: the 4-bit codes as the MPP `matmul2d`
        /// operand, one threadgroup's rows covering the batch, so each weight is
        /// read once per 8 or 16 rows. Maps to `affine_qmm_small_m_*` in
        /// `quantized_qmm_nax.metallib`; runs on `SMALL_M_TOKENS` steps only.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineQmmSmallM,
        /// W4A8 pre-pass: quantizes a GEMM's activations to int8 per (row,
        /// 64-chunk) into the shared scratch. `affine_w4a8_quant_<dtype>`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineW4a8Quant,
        /// W4A8 GEMM on the matrix unit's int8 lane: the pre-pass's int8
        /// activations x the offset-8 4-bit codes.
        /// `affine_qmm_w4a8_<dtype>_s_<scale>_gs_<gs>_tn_<tn>_nsg_<nsg>`.
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: Some(Rows32),
            matmul: Some(Affine { codes: Int4, unit: Nax }),
        )]
        AffineQmmW4a8,
        /// The 8-bit W8A8 GEMM split over K on the matrix unit: the pre-pass's int8 activations x
        /// the 8-bit codes, recentred to int8 as staged.
        /// `affine_qmm_w8a8_splitk_<dtype>_s_<scale>_gs_<gs>_tn_32_ks_<ways>`; bindings as
        /// [`KernelId::AffineQmmW4a8`]'s.
        #[kernel(
            scope: AllRows, kind: Gemm, dispatch: Single, tile: Some(Rows32),
            matmul: Some(Affine { codes: Any, unit: Nax }),
        )]
        AffineQmmW8a8,
        /// The MoE grouped W4A8 pre-pass over the padded rows (sentinel rows
        /// skipped): the token rows quantized to the int8 scratch.
        /// `affine_gather_w4a8_quant_<dtype>`; bindings `x @ 0, scratch @ 1,
        /// indices @ 2`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherW4a8Quant,
        /// The grouped act fused into [`KernelId::AffineGatherW4a8Quant`]:
        /// `act(gate) * up` (an ungated expert's `act(up)`, the up rows bound
        /// at the gate slot) quantized straight to the int8 scratch — the bf16
        /// intermediate the separated pair wrote and re-read never exists.
        /// `affine_gather_w4a8_quant_<act>_<dtype>`; bindings `gate @ 0,
        /// up @ 1, scratch @ 2, indices @ 3`, the gpt-oss gate/up LINEAR biases
        /// at `4` behind `W4A8GQ_LINEAR_BIAS` (constant slot 7).
        #[kernel(scope: AllRows, kind: Mlp, dispatch: Single, tile: None, matmul: None)]
        AffineGatherW4a8ActQuant,
        /// The MoE grouped expert GEMM on the int8 lane: each 32-row tile's
        /// expert slab x its int8 rows.
        /// `affine_gather_qmm_w4a8_<dtype>_s_<scale>_gs_<gs>_tn_<tn>_nsg_<nsg>`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherQmmW4a8,
        /// NVFP4 int4 decode matvec (generic). Maps to
        /// `nvfp4_qmv_<dtype>_s_<scale>_gs_16_b_4_batch_0` in the
        /// `quantized_qmv.metallib` (nvfp4 kernels share that library with
        /// the affine `qmv` ones). Same structure as `AffineQmv`; the only
        /// difference is the E2M1-LUT weight decode (no per-group bias).
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        Nvfp4Qmv,
        /// NVFP4 int4 prefill matmul (transpose=true, standard tile). Maps
        /// to `nvfp4_qmm_t_<dtype>_s_<scale>_gs_16_b_4_alN_<bool>_batch_0`
        /// in `quantized_qmm.metallib`. Mirrors `AffineQmmT`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        Nvfp4QmmT,
        /// NVFP4 int4 prefill matmul on NAX (Apple9 / M4+) — 64×64 MPP
        /// matmul2d tile. Maps to
        /// `nvfp4_qmm_t_nax_<dtype>_s_<scale>_gs_16_b_4_alN_<bool>_batch_0`
        /// in `quantized_qmm_nax.metallib`. Dispatched (in place of
        /// `Nvfp4QmmT`) when `is_nax_capable(profile.generation)` and
        /// `K % 64 == 0`. Mirrors `AffineQmmTNax`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        Nvfp4QmmTNax,
        /// Fused `silu(gate) * up` for the decomposed q-MLP path. The
        /// macro emits this after a pair of `AffineQmm` GEMMs when the
        /// gate/up Linears are MLX-affine quantized (plan P12 branch
        /// (i)). Maps to `silu_mul_<dtype>` in `silu_mul.metallib`.
        #[kernel(scope: AllRows, kind: Mlp, dispatch: Single, tile: None, matmul: None)]
        SiluMul,
        /// GELU (tanh approx) sibling of [`KernelId::SiluMul`] for the
        /// decomposed GeGLU q-MLP path (Gemma2/3/4). Maps to
        /// `gelu_mul_<dtype>` in `silu_mul.metallib`.
        #[kernel(scope: AllRows, kind: Mlp, dispatch: Single, tile: None, matmul: None)]
        GeluMul,
        /// gpt-oss SwiGLU-OAI sibling of [`KernelId::SiluMul`] for the
        /// decomposed gpt-oss MoE expert tail (the fused path is
        /// `MoeGateUpAct`'s `GATED_ACT == 2` epilogue). Maps to
        /// `swiglu_oai_mul_<dtype>` in `silu_mul.metallib`.
        #[kernel(scope: AllRows, kind: Mlp, dispatch: Single, tile: None, matmul: None)]
        SwigluOaiMul,
        /// Qwen3.5 attention output gate `out = attn * sigmoid(gate)`. Maps
        /// to `gate_apply_<dtype>` in `gate_apply.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        GateApply,
        /// Qwen3.5-MoE shared-expert combine `out = routed + shared_y *
        /// sigmoid(g)` with `g` `[T, 1]` row-broadcast. Maps to
        /// `gate_scale_<dtype>` in `gate_scale.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        GateScale,
        /// Qwen3.5 attention output-gate split: per-head deinterleave of the
        /// doubled `q_proj` output into `query` + `gate`. Maps to
        /// `gate_split_<dtype>` in `gate_split.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        GateSplit,
        /// Qwen3.5 / Qwen3-Next Gated-DeltaNet linear-attention core. Maps to
        /// the `gated_delta_*` kernels in `gated_delta.metallib`.
        #[kernel(scope: AllRows, kind: GatedDeltaNet, dispatch: Single, tile: None, matmul: None)]
        GatedDeltaNet,
        // Each row of these is a token of its own sequence: the attention reads its sequence's
        // rows through `cu_seqlens_q`.
        /// Each row's column window (`slice_cols_<dtype>`, `slice_cols.metal`).
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        SliceCols,
        /// A matmul per head (`head_qmv_<dtype>_s_<scale>` / `head_mv_<dtype>`,
        /// `head_matmul.metal`).
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        HeadMatmul,
        /// Multi-head latent attention's query rotation (`mla_rope_q_<dtype>`, `mla.metal`).
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        MlaRopeQ,
        /// Multi-head latent attention's cache write (`mla_append_<dtype>`, `mla.metal`).
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        MlaAppend,
        /// Multi-head latent attention's absorbed attention over the cache
        /// (`mla_attend_<dtype>`, `mla.metal`).
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        MlaAttend,
        /// The merge of a partitioned MLA attention's partials (`mla_attend_merge_<dtype>`,
        /// `mla.metal`).
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        MlaAttendMerge,
        /// Sum-along-axis-0 reduce for the `[split_k, M, N]` intermediate
        /// `AffineQmmTSplitK` produces. Maps to
        /// `splitk_reduce_sum_<dtype>` in `quantized_splitk_reduce.metallib`.
        /// Lowered alongside `AffineQmmTSplitK` so the worker sees
        /// (qmm_t_splitk → scratch, reduce → out) as adjacent commands.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        SplitKReduceSum,
        /// MLX-affine int4 quantized embedding lookup: gather + dequant
        /// in one pass. Maps to
        /// `affine_embed_<dtype>_gs_<gs>_b_4` in
        /// `quantized_dequantize.metallib`. Faithful port of MLX's
        /// `nn.QuantizedEmbedding.__call__`
        /// (`python/mlx/nn/layers/quantized.py:144`).
        #[kernel(scope: AllRows, kind: Embed, dispatch: Single, tile: None, matmul: None)]
        AffineEmbed,
        /// Swap the step's sampled rows of a buffer to its front, in order,
        /// in place: the lm_head input before the lm_head slice's matvec
        /// runs at the sampled rows alone, or every row's logits compacted
        /// to the sampled rows' where the lm_head ran over every row. Maps to
        /// `gather_sampled_rows_{f16,bf16}_specialized` in
        /// `sample_rows.metallib`. Reads the rows from the runtime
        /// buffers the worker re-writes each forward() —
        /// `RuntimeBindingKind::{SampleIndices, NumSampleRowsU32}`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        GatherSampledRows,
        /// Paired with [`KernelId::GatherSampledRows`]: the gather undone, in
        /// place — the lm_head input's sampled rows put back after the
        /// slice's matvec read them, so the final hidden states read as the
        /// backbone wrote them. Maps to
        /// `put_sampled_rows_back_{f16,bf16}_specialized` in
        /// `sample_rows.metallib`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        PutSampledRowsBack,
        /// Row-wise precise softmax (MoE router prerequisite). Faithful
        /// port of MLX `softmax_single_row` from
        /// `mlx/backend/metal/kernels/softmax.h:10-98`. Bindings:
        /// `(in @ 0, out @ 1)`, the row width baked (`SoftmaxConstants`). Dispatch
        /// shape: `(rows, 1, 1)` threadgroups × `(256, 1, 1)` threads. Maps to
        /// `block_softmax_precise_{float16,bfloat16}` in `softmax.metal`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        Softmax,
        /// Row-wise full ascending argsort. Used as the "argpartition+
        /// trailing-k slice" equivalent in the MoE router lowering for
        /// the small router widths (E ≤ 256) we target. Bindings:
        /// `(in @ 0, out_u32 @ 1)`, the axis and strides baked
        /// (`ArgsortConstants`). Dispatch: `(1, rows, 1)` threadgroups ×
        /// `(bn, 1, 1)` threads where `bn ∈ {32,64}` covers the experts. Symbol:
        /// `c_arg_block_sort_<dtype>_uint32_bn<bn>_tn4` in
        /// `argpartition.metal`. Lowering pairs this with
        /// `SliceTrailingColsU32` to recover top-k indices.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        ArgPartitionTopK,
        /// 2-D contiguous take-along-axis gather: pulls the `[top_k]`
        /// scores per row from the `[num_experts]` softmax output via
        /// the `[num_tokens, top_k]` top-k index buffer. Faithful port
        /// of MLX `take_along_axis_2d_contig` (gather_axis.h). Bindings:
        /// `(src @ 0, idx_u32 @ 1, out @ 2)`, both axes baked
        /// (`MoeTopKConstants`). Dispatch (converted to threadgroup form):
        /// `(ceil(idx_axis/tg_x), rows, 1)` × `(min(32, idx_axis), 1, 1)`.
        /// Symbol: `take_along_axis_2d_contig_{float16,bfloat16}` in
        /// `take_along_axis.metal`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        TakeAlongAxis,
        /// Per-row "drop everything but the trailing `top_k` columns"
        /// u32 slicer. Sits between [`KernelId::ArgPartitionTopK`] and
        /// [`KernelId::TakeAlongAxis`] to convert the full sorted-ascending
        /// `[rows, num_experts]` index tensor into `[rows, top_k]`.
        /// Bindings: `(src_u32 @ 0, dst_u32 @ 1)`, both axes baked
        /// (`MoeTopKConstants`). Dispatch (threads-form converted to tg):
        /// `(ceil(top_k/tg_x), rows, 1)` × `(min(32, top_k), 1, 1)`.
        /// Symbol: `slice_trailing_cols_u32` in `slice_trailing_cols.metal`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        SliceTrailingColsU32,
        /// MoE per-expert gather-matvec, fast variant
        /// (`N % 8 == 0 && K % 512 == 0`). Faithful port of MLX
        /// `affine_gather_qmv_fast` (`quantized.h:1899`). Used for the
        /// 3× SwitchGLU gate/up/down projections inside one MoE block.
        /// Bindings: `(packed_w @ 0, scales @ 1, biases @ 2, x @ 3,
        /// rhs_indices @ 4, y @ 5)`. Baked constants 0/1/2 carry K/N and the
        /// output rows one x row feeds (`AffineGatherQmvConstants`). Dispatch:
        /// `(1, N/8, num_tokens*top_k)` threadgroups × `(32, 2, 1)` threads.
        /// Symbol: `affine_gather_qmv_fast_<dtype>_s_<sdtype>_gs_<gs>_b_4`
        /// in `quantized_qmv.metallib`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherQmvFast,
        /// MLX-affine int4 gather-matvec generic-shape fallback. Same
        /// bindings + dispatch as [`KernelId::AffineGatherQmvFast`].
        /// Symbol: `affine_gather_qmv_<dtype>_s_<sdtype>_gs_<gs>_b_4`.
        #[kernel(scope: AllRows, kind: Gemm, dispatch: Single, tile: None, matmul: None)]
        AffineGatherQmv,
        /// A gathered MoE bake's gate and up expert matvecs and `act(gate) * up`, in one command.
        /// Bindings: gate `(w @ 0, scales @ 1, biases @ 2)`, `x @ 3`, `rhs_indices @ 4`, gate rows
        /// `@ 5` (left holding the activation), up `(w @ 6, scales @ 7, biases @ 8)`, up rows `@ 9`
        /// (`AffineGatedQmvConstants`). Dispatch `(1, N/8, num_tokens*top_k)` × `(32, 4, 1)`. Symbol:
        /// `affine_gather_qmv_gated[_fast]_<dtype>_s_<sdtype>_gs_<gs>_b_<bits>`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Fused, tile: None, matmul: None)]
        MoeGateUpAct,
        /// A gathered MoE bake's down expert matvecs and the weighted combine, in one command.
        /// Bindings: `(w @ 0, scales @ 1, biases @ 2, x @ 3, rhs_indices @ 4)`, pair rows `@ 5`,
        /// `scores @ 6`, `out @ 7` (`AffineCombineQmvConstants`). Dispatch `(1, N/4, num_tokens)` ×
        /// `(32, top_k, 1)`. Symbol: `affine_gather_qmv_combine[_fast]_<dtype>_s_<sdtype>_gs_<gs>_b_<bits>`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Fused, tile: None, matmul: None)]
        MoeDownCombine,
        /// A MoE block's routing, from the router logits to each token's top-k indices and scores,
        /// in one command (`MoeRouteConstants`). Bindings: `(logits @ 0, indices @ 1, scores @ 2,
        /// per-expert scales @ 3)`. Dispatch `(1, num_tokens, 1)` × `(bn, 1, 1)`. Symbol:
        /// `moe_route_<dtype>_bn<bn>`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Fused, tile: None, matmul: None)]
        MoeRoute,
        /// `out[n, d] = Σ_k expert[n, k, d] * scores[n, k]` — the final
        /// MoE reduction. Function-constant specialization on top_k
        /// (constant 0) and hidden (constant 1); a sorted bake reads pair
        /// rows through the sort's `pos @ 3` (constant 2). Bindings:
        /// `(expert_out @ 0, scores @ 1, out @ 2)`. Dispatch:
        /// `(ceil(hidden/tg_x), num_tokens, 1)` × `(min(64, hidden), 1, 1)`.
        /// Symbol: `moe_weighted_sum_{float16,bfloat16}` in
        /// `moe_weighted_sum.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        MoeWeightedSum,
        /// MoE grouped-GEMM prefill: histogram `topk_inds` + padded
        /// exclusive-scan offsets. Single threadgroup. Function constants
        /// `MG_M` (0) / `MG_NUM_EXPERTS` (1), and the init's `MG_MPAD_MAX` (2) /
        /// `MG_SENTINEL` (7): every threadgroup also sentinel-fills its rows of
        /// `indices_pad` and zeroes its `fill` counters. Bindings `(topk_inds @ 0,
        /// count @ 1, offset @ 2, total @ 3, num_tokens @ 4, indices_pad @ 5,
        /// fill @ 6)`. Symbol `moe_group_offsets` in `moe_group.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        MoeGroupOffsets,
        /// MoE grouped-GEMM prefill: scatter each (token,expert) row to its
        /// padded slot, recording `pos`, `indices_pad`, and the gathered
        /// `x_pad` row. Function constants `MG_M`(0)/`MG_NUM_EXPERTS`(1)/
        /// `MG_TOP_K`(3)/`MG_K`(4). Bindings `(topk_inds @ 0, offset @ 1,
        /// x @ 2, fill @ 3, pos @ 4, indices_pad @ 5, x_pad @ 6)`. Symbol
        /// `moe_group_scatter_{float16,bfloat16}`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        MoeGroupScatter,
        /// `MoeGroupScatter` for the W4A8 grouped GEMM: scatters the tokens'
        /// int8 rows + per-64-chunk scales (quantized once, before the scatter)
        /// into the padded layout. Also `MG_MPAD_MAX` (2). Symbol
        /// `moe_group_scatter_q8`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        MoeGroupScatterQ8,
        /// Gemma-4 per-expert score scale (the `gemma_moe` op): in place,
        /// `topk_scores[m, j] *= per_expert_scale[topk_inds[m, j]]` over the
        /// `[M, top_k]` gathered top-k scores. Bindings: `(topk_scores @ 0
        /// in/out f16/bf16, topk_inds @ 1 u32, per_expert_scale @ 2 f16/bf16)`;
        /// function constant `MPES_N` (0). Dispatch one thread per `(m, j)`. Symbol:
        /// `moe_per_expert_scale_{float16,bfloat16}` in
        /// `moe_per_expert_scale.metallib`.
        #[kernel(scope: AllRows, kind: Moe, dispatch: Single, tile: None, matmul: None)]
        MoePerExpertScale,
        /// Vision-tower LayerNorm-with-bias (Qwen3.5-VL ViT norm1/norm2/
        /// merger.norm). Maps to `vision_layernorm_{f16,bf16}` in
        /// `vision_layernorm.metallib`. Bindings: `(out @ 0, in @ 1,
        /// weight @ 2, bias @ 3)`; function constants LN_M/LN_HIDDEN/LN_EPS.
        #[kernel(scope: AllRows, kind: Vision, dispatch: Single, tile: None, matmul: None)]
        VisionLayerNorm,
        /// Vision-tower 2D NeoX RoPE (rotate_half), applied independently
        /// to q and k. Maps to `vision_rope_2d_{f16,bf16}` in
        /// `vision_rope_2d.metallib`. Bindings: `(out @ 0, x @ 1, freqs @ 2)`;
        /// function constants VR_HEAD_DIM/VR_NUM_HEADS/VR_N_ELEMS.
        #[kernel(scope: AllRows, kind: Vision, dispatch: Single, tile: None, matmul: None)]
        VisionRope,
        /// Vision-tower bidirectional varlen SDPA. Maps to
        /// `vision_varlen_attn_{f16,bf16}` in `vision_varlen_attn.metallib`.
        /// Bindings: `(out @ 0, q @ 1, k @ 2, v @ 3, cu_seqlens @ 4)`;
        /// function constants VA_HEAD_DIM/VA_NUM_HEADS/VA_NUM_SEGS/
        /// VA_N_TOKENS/VA_SCALE.
        #[kernel(scope: AllRows, kind: Vision, dispatch: Single, tile: None, matmul: None)]
        VisionVarlenAttn,
        /// Row gather by a runtime u32 index buffer (`embedding_gather.metal`)
        /// — Qwen2.5-VL window permutation / inverse.
        #[kernel(scope: AllRows, kind: Embed, dispatch: Single, tile: None, matmul: None)]
        EmbeddingGather,
        /// 2-D non-overlapping average pool (`avg_pool_2d.metal`) — the
        /// Gemma3-MM SigLIP→text projector's k×k spatial collapse.
        #[kernel(scope: AllRows, kind: Vision, dispatch: Single, tile: None, matmul: None)]
        AvgPool2d,
        /// Standalone tanh-approx GELU (Qwen3.5-VL ViT MLP / merger MLP).
        /// Maps to `gelu_tanh_{f16,bf16}` (and the erf / quick flavours) in
        /// `activation.metal`. Bindings: `(out @ 0, in @ 1)`, `GeluConstants` baked.
        #[kernel(scope: AllRows, kind: Vision, dispatch: Single, tile: None, matmul: None)]
        VisionGelu,
        /// Copy a host-staged rows runtime extern (vision pixels, position embeddings, a target's
        /// hidden states) into an arena slot (materialized by `rows_lowering::materialize_rows`).
        /// Maps to `copy_rows_{f16,bf16}` in `elementwise.metallib`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        LoadRows,
        /// Row concatenation `out[t] = a[t] ++ b[t]` of two same-width activations (an MTP head's
        /// input fusion). Maps to `concat_rows_{f16,bf16}` in `elementwise.metallib`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        ConcatRows,
        /// Multimodal embed splice — scatter the projected vision embeddings
        /// (`MmEmbeds`) into the text embedding stream at the placeholder
        /// rows (`MmDstRows`). Maps to `mm_embed_splice_{f16,bf16}` in
        /// `elementwise.metal`. Bindings: `(embed @ 0 in/out, mm @ 1,
        /// dst_rows @ 2)`, `MmEmbedSpliceConstants` baked.
        #[kernel(scope: AllRows, kind: Embed, dispatch: Single, tile: None, matmul: None)]
        MmEmbedSplice,
        /// Int8 prefill: write a layer's cached K (or V) rows for the step's sequences into the
        /// reused fp16 scratch, decoded and rotated back, right before that layer's prefill
        /// attention; the step's writer filled the new rows. Maps to `kv_stage_{f16,bf16}` in
        /// `attention.metallib`. The int8 store is the only persistent KV; the scratch holds one
        /// layer's dense image for the attention read, then is reused.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        KvStage,
        /// The decode attention reading the int8 store, a KV head's query heads together
        /// (`attention_decode_gqa_int8_*`): its threadgroups count the query-head groups and
        /// `ATTN_SPLITS` key runs.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Fused, tile: None, matmul: None)]
        AttentionDecodeInt8,
        /// [`Self::AttentionDecodeInt8`]'s second pass (`attention_via_cache_v2_combine_*`): merges
        /// each query head's partials into its output.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        AttentionDecodeCombine,
        /// A verify step's lanes' query rows packed a KV head's group to a 64-row tile
        /// (`attention_verify_pack_q_*`), for [`Self::AttentionVerifySplit`].
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        AttentionVerifyPack,
        /// The packed NAX paged attention with its keys split (`..._packed_split<S>`): a threadgroup a
        /// (split, KV head, sequence), storing token-keyed partials for `AttentionDecodeCombine`.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        AttentionVerifySplit,
        // ── Splash's DFlash2 drafter (`dflash2.metal`, `dflash2_select.metal`) ──────────────────
        // Each lane is a sequence, read through its own ring slot.
        /// A captured layer's rows into their block of the rows a drafter reads (Splash's
        /// `row_copy`, `QwenTarget::addCapture`): `copy_rows_strided_{f16,bf16}` in
        /// `elementwise.metal`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        CaptureRows,
        /// One stage of a drafter's dynamic convolution: `draft_conv_<dtype>`.
        #[kernel(scope: AllRows, kind: Other, dispatch: Single, tile: None, matmul: None)]
        DraftConv,
        /// A draft attention's q/k norms, RoPE and layouts: `draft_attention_qkv_<dtype>_rope_<r>`.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        DraftAttentionQkv,
        /// A draft attention's splits over the ring and the block: `draft_attention_split_<dtype>`.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        DraftAttentionSplit,
        /// A draft attention's fixed-order combine: `draft_attention_reduce_<dtype>`.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        DraftAttentionReduce,
        /// A draft attention's rows back in row order: `draft_attention_reorder_<dtype>`.
        #[kernel(scope: AllRows, kind: Attention, dispatch: Single, tile: None, matmul: None)]
        DraftAttentionReorder,
        /// A cycle's context commit of its retained rows: `draft_context_kv_commit_<dtype>_rope_<r>`.
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        DraftContextCommit,
        /// A prompt's context commit: `prefill_draft_context_kv_<dtype>_rope_<r>`.
        #[kernel(scope: AllRows, kind: Rope, dispatch: Single, tile: None, matmul: None)]
        DraftContextPrefill,
        /// A cycle's commit of its retained rows into its lanes' context windows:
        /// `draft_window_store_commit_<dtype>`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        DraftWindowStoreCommit,
        /// A prompt's commit into its sequences' context windows: `prefill_draft_window_store_<dtype>`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        DraftWindowStorePrefill,
        /// A ring rebuild's rows out of its sequences' context windows: `draft_window_load_<dtype>`.
        #[kernel(scope: AllRows, kind: Elementwise, dispatch: Single, tile: None, matmul: None)]
        DraftWindowLoad,
        /// A proposal row's sharded top-16: `draft_select_top16_sharded_<dtype>`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        DraftSelectTop16,
        /// The candidates' edge tables: `draft_select_edges_<dtype>`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        DraftSelectEdges,
        /// The walk into the proposals: `draft_select_dflash`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        DraftSelectWalk,
        /// The rows each lane's target verifies: `draft_verify_rows`.
        #[kernel(scope: AllRows, kind: Sample, dispatch: Single, tile: None, matmul: None)]
        DraftVerifyRows,
    }
}

/// Which sequences of a step a command computes correctly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqScope {
    /// Every sequence: the kernel works token by token, or finds each
    /// sequence's rows through `cu_seqlens_q` and its own block-table row.
    AllRows,
    /// Batch row 0 only: the kernel, or a scratch it binds, holds one
    /// sequence's state (`seq_used[0]`, `cu_seqlens_q[1] - cu_seqlens_q[0]`,
    /// or keys staged from row 0). The lowering runs such a command on
    /// single-sequence steps only, beside a per-row twin for the rest.
    RowZero,
}

/// `MetalDtype` relocated to the cfg-free `scratchy-tensors` core so
/// the `scratchy-ir` `CanonicalParams::ACT_DTYPE` const can name
/// it. Re-exported here so `crate::tape::MetalDtype` (the
/// ~54 `W::ACT_DTYPE` reads + the `mod.rs` re-export) keeps resolving.
pub use scratchy_tensors::ActDtype as MetalDtype;

/// Per-axis dispatch grid: threadgroup count + threads per group.
///
/// The lowering pass computes both from `(bucket M, kernel-specific
/// tile dims)`. Kept as `(u32, u32, u32)` rather than Metal's `MTLSize`
/// so this type stays available without the `metal` crate (lowering is
/// pure CPU code).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct DispatchShape {
    /// (x, y, z) threadgroup count — baseline computed against
    /// `bucket_m` at lowering time.
    pub threadgroups: (u32, u32, u32),
    /// (x, y, z) threads per threadgroup.
    pub threads_per_threadgroup: (u32, u32, u32),
    /// If `Some`, the runtime rewrites the m-axis count using
    /// `actual_num_tokens` instead of `bucket_m`. The baked
    /// `threadgroups` field still holds the bucket_m-based count;
    /// runtime computes `axis_count = num_tokens.div_ceil(tile)` and
    /// patches `tg.{axis}` immediately before `dispatchThreadgroups`.
    ///
    /// Without this, GEMM-class kernels over-dispatch by up to 8×
    /// when actual_M sits at the low end of a wide bucket
    /// (e.g. bucket_m=4096 servicing num_tokens=1024) — every spare
    /// threadgroup pays the full per-tile compute cost on garbage
    /// rows in the arena past `num_tokens`.
    pub m_scaling: Option<MScaling>,
}

/// Tells the runtime how to shrink the dispatch grid for the actual
/// `num_tokens` of this forward pass. `axis` is 0/1/2 for x/y/z;
/// `bucket_m` is the bucket-M the baseline `threadgroups` count was
/// computed against.
///
/// Runtime formula:
///
/// ```text
/// new_count = ceil(baseline_count * num_tokens / bucket_m)
/// ```
///
/// Equivalent to "scale this axis proportionally with M". Works for
/// every kernel — tile-based GEMM grids
/// (`(n_tiles, ceil(M/tile), …)`), per-row dispatches
/// (`(M, n_heads, …)`), and 1D-over-`M*K` elementwise kernels alike
/// — because each is linear in M and the baseline is just that
/// linear function evaluated at `bucket_m`.
/// Axis of a threadgroup dispatch grid (`(x, y, z)`). Replaces the
/// historical `u8` field on [`MScaling`]: writing `axis: 3` would have
/// silently fallen through `worker::scale_tg_for_num_tokens`'s match
/// and returned the un-scaled grid; the enum variant set forces one
/// of the three legal options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum MScaleAxis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct MScaling {
    pub axis: MScaleAxis,
    pub bucket_m: BucketM,
    /// An axis the worker SETS to a live count at dispatch (not a proportional scale — an exact
    /// set); `None` (most kernels, incl. SDPA, which is per-query-token and self-attributes via
    /// `cu_seqlens_q`) sets none.
    pub set_axis: Option<SetAxis>,
}

/// A grid axis set to a live count of the step at dispatch ([`MScaling::set_axis`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum SetAxis {
    /// The step's sequences. The steel paged prefill attention's grid is
    /// `(Q-blocks-per-seq, num_q_heads, num_seqs)`: it tiles queries in BQ-sized blocks that
    /// must not straddle a sequence boundary, so it needs one grid-Z layer per sequence
    /// (`tid.z = seq_idx`, indexing `cu_seqlens_q` / `block_table`); `axis` still scales the
    /// Q-block dimension by `num_tokens`, and over-dispatched blocks early-out in the kernel.
    Seqs(MScaleAxis),
    /// The step's sampled rows: a command over the logits, one row of them a threadgroup row
    /// (the sampled lm_head's matvec, the logit tail's caps and scales).
    SampledRows(MScaleAxis),
}

/// Runtime gate evaluated per dispatch — when `Some`, the worker
/// skips the dispatch unless the live `num_seqs` matches the gate.
/// `None` (the common case, used by every kernel except the
/// lm_head slice / fallback pair) means "always dispatch."
///
/// Mirrors the way `barrier_before` is a per-command parallel Vec
/// on [`LoweredMetalTape`]: cheap to encode, cheap to check at
/// dispatch time, no impact on the hot path for the 99% of
/// commands that aren't gated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum RuntimeGate {
    /// Run only on a step that samples fewer rows than it runs (`sampled_rows < num_tokens`: a
    /// prefill chunk, a mixed batch): the lm_head slice — the gather of the sampled rows, the
    /// matvec at them, the activation put back — and the compaction of every row's logits to
    /// the sampled ones.
    UnlessEveryRowSampled,
    /// Run only on a step that samples every row it runs (`sampled_rows == num_tokens`: a
    /// decode step, a speculative verify step of drafting sequences alone): the lm_head over
    /// every row, whose logits are already the sampled rows', in order. The complement of
    /// [`Self::UnlessEveryRowSampled`]: exactly one fires on every step, so no step is left
    /// without an lm_head (issue #361).
    OnlyIfEveryRowSampled,
    /// Run only on a decode step — every sequence contributes exactly one
    /// token (`num_tokens == num_seqs`): an int8 model's `AttentionDecodeInt8`, reading the
    /// store directly.
    OnlyIfDecodeStep,
    /// Run unless this is a decode step: the attention an `AttentionDecodeInt8` twin replaces
    /// there, and the K/V staging ahead of it.
    UnlessDecodeStep,
    /// Run only on a step whose token count is in
    /// `quantized::SMALL_M_TOKENS`: the `AffineQmmSmallM` twin of a GEMM.
    OnlyIfSmallMTokens,
    /// Run unless the step's token count is in `quantized::SMALL_M_TOKENS`:
    /// the GEMM an `AffineQmmSmallM` twin replaces there.
    UnlessSmallMTokens,
    /// Run only on a step with one sequence: the prefill attention that reads
    /// K from the rope-once scratch, which holds one sequence's keys.
    OnlyIfOneSequence,
    /// Run only on a step with several sequences: the attention twins that
    /// read each sequence's K through its own block-table row.
    UnlessOneSequence,
    /// Run only on a step whose block tables hold an unrotated (bit-31, span)
    /// block: the per-row attention twin that re-ropes K as it reads it.
    OnlyIfUnrotatedBlocks,
    /// Run unless the step's block tables hold an unrotated block: the
    /// per-row attention twin that reads the cache's already-roped K as is.
    UnlessUnrotatedBlocks,
    /// Run only on a step whose every sequence's Gated-DeltaNet step is plain
    /// (`GdnStep::is_plain`: it neither replays nor records): the one-command
    /// decode and the pipelined prefill scan, which know only a slot's state
    /// entry.
    OnlyIfPlainGdn,
    /// Run on a step one of whose sequences replays or records its
    /// Gated-DeltaNet rows (a speculative verify step, the step after one):
    /// the conv and the simd scan, which replay and record.
    UnlessPlainGdn,
    /// Run on a step one of whose sequences takes a plain Gated-DeltaNet step
    /// over more than one row — a prefill chunk: the pipelined scan's twin for
    /// a step that also replays or records, which runs those sequences and
    /// leaves the rest to the simd scan.
    OnlyIfPlainGdnRows,
    /// Run only on a step whose every sequence holds at most a verify lane's rows
    /// (`op_abi::METAL_LANE_VERIFY_ROWS`): the Gated-DeltaNet verify command, whose threadgroup
    /// holds one sequence's rows, at a bucket of more (a 2-4-lane verify's).
    OnlyIfLaneRows,
    /// Run on a step one of whose sequences holds more than a verify lane's rows (a short prompt in
    /// one chunk): the three-command Gated-DeltaNet path the verify command replaces.
    UnlessLaneRows,
    /// Run only on a DFlash2 cycle's context commit — a forward whose lanes each hold their
    /// verify's block and retained a count of it (`ForwardInputs::draft_cycle`): Splash's
    /// `draft_context_kv_commit`.
    OnlyIfDraftCycle,
    /// Run unless the forward is a cycle's commit: a prompt's (`prefill_draft_context_kv`).
    UnlessDraftCycle,
    /// Run only when every gate in the list matches.
    All(&'static [RuntimeGate]),
    /// Run when some gate in the list matches.
    Any(&'static [RuntimeGate]),
}

impl RuntimeGate {
    /// `gate` narrowed by `and`: a command that already carries a gate keeps
    /// it, and must now also match every gate in `and`.
    pub fn and(gate: Option<RuntimeGate>, and: &[RuntimeGate]) -> RuntimeGate {
        let mut all: Vec<RuntimeGate> = match gate {
            None => Vec::new(),
            Some(RuntimeGate::All(gs)) => gs.to_vec(),
            Some(g) => vec![g],
        };
        all.extend_from_slice(and);
        match all.as_slice() {
            [only] => *only,
            _ => RuntimeGate::All(baked(all)),
        }
    }

    /// Whether no step runs both a command gated `self` and one gated `other`: one is the other's
    /// complement (a twin and the command it replaces), or a list's gates decide it.
    pub fn excludes(self, other: RuntimeGate) -> bool {
        use RuntimeGate as G;
        match (self, other) {
            (G::All(gates), _) => gates.iter().any(|g| g.excludes(other)),
            (_, G::All(gates)) => gates.iter().any(|g| self.excludes(*g)),
            (G::Any(gates), _) => gates.iter().all(|g| g.excludes(other)),
            (_, G::Any(gates)) => gates.iter().all(|g| self.excludes(*g)),
            (gate, other) => gate.complement() == Some(other),
        }
    }

    /// The gate that runs exactly on the steps this one does not, if one does.
    fn complement(self) -> Option<RuntimeGate> {
        use RuntimeGate as G;
        Some(match self {
            G::UnlessEveryRowSampled => G::OnlyIfEveryRowSampled,
            G::OnlyIfEveryRowSampled => G::UnlessEveryRowSampled,
            G::OnlyIfDecodeStep => G::UnlessDecodeStep,
            G::UnlessDecodeStep => G::OnlyIfDecodeStep,
            G::OnlyIfSmallMTokens => G::UnlessSmallMTokens,
            G::UnlessSmallMTokens => G::OnlyIfSmallMTokens,
            G::OnlyIfOneSequence => G::UnlessOneSequence,
            G::UnlessOneSequence => G::OnlyIfOneSequence,
            G::OnlyIfUnrotatedBlocks => G::UnlessUnrotatedBlocks,
            G::UnlessUnrotatedBlocks => G::OnlyIfUnrotatedBlocks,
            G::OnlyIfPlainGdn => G::UnlessPlainGdn,
            G::UnlessPlainGdn => G::OnlyIfPlainGdn,
            G::OnlyIfLaneRows => G::UnlessLaneRows,
            G::UnlessLaneRows => G::OnlyIfLaneRows,
            G::OnlyIfDraftCycle => G::UnlessDraftCycle,
            G::UnlessDraftCycle => G::OnlyIfDraftCycle,
            G::OnlyIfPlainGdnRows | G::All(_) | G::Any(_) => return None,
        })
    }
}

impl DispatchShape {
    /// 1D dispatch helper: `total_threads` rounded up by
    /// `threads_per_group`.
    pub fn dispatch_1d(total_threads: u32, threads_per_group: u32) -> Self {
        let groups = total_threads.div_ceil(threads_per_group);
        Self {
            threadgroups: (groups, 1, 1),
            threads_per_threadgroup: (threads_per_group, 1, 1),
            m_scaling: None,
        }
    }

    /// Typed elementwise-broadcast dispatch for per-token activation
    /// kernels (`ScalarMul`, `TanhSoftCap`, the lm_head narrow softcap,
    /// vision `Add` / `Gelu*` / `LayerNorm` / `EmbeddingGather`).
    ///
    /// Builds the `eff_m * width` 1D grid plus the standard X-axis
    /// `m_scaling` (full `bucket_m`) the runtime uses to rescale to the
    /// live `num_tokens`.
    ///
    /// `width` is an [`ActivationWidth`] — the step's own output width,
    /// as the tape records it. It is a COMPILE error to pass a
    /// head-geometry constant such as `W::Q_SIZE` here. That confusion is exactly the granite logits-corruption bug:
    /// a partial `eff_m * Q_SIZE` multiply over a `[tokens, vocab]` buffer
    /// leaves each row's tail unscaled and is NOT argmax-invariant. The
    /// type makes that unrepresentable rather than caught at runtime.
    pub fn activation_broadcast(eff_m: u32, width: ActivationWidth, bucket_m: BucketM) -> Self {
        // Threadgroup width matches lowering.rs's THREADS_PER_GROUP (256);
        // lowered.rs is the lower-level module and must not depend upward
        // on lowering.rs, so the value is spelled here.
        let mut d = Self::dispatch_1d(eff_m * width.get(), 256);
        d.m_scaling = Some(MScaling {
            set_axis: None,
            axis: MScaleAxis::X,
            bucket_m,
        });
        d
    }
}

/// Width (in elements) of the activation rows a step writes — the per-token
/// row stride an elementwise/broadcast kernel must cover, read off the
/// columns of the step's output tensor.
///
/// The inner field is PRIVATE and the only constructor takes a tensor's
/// columns: there is deliberately NO constructor from `W::Q_SIZE` / head
/// geometry, so [`DispatchShape::activation_broadcast`] can never be handed
/// the head-projection width by mistake. That confusion was the granite
/// `ScalarMul` corruption bug — now a compile error instead of corrupted
/// argmax at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ActivationWidth(u32);

impl ActivationWidth {
    /// The width of a `[rows, cols]` output tensor.
    pub fn of_cols(cols: u32) -> Self {
        Self(cols)
    }

    /// The width in elements.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Where the worker should source the buffer for a binding at worker
/// init time.
///
/// A model tensor is a [`Binding::Source`]: a family of the model's source
/// manifest, resolved ONCE at load through the macro-generated
/// [`ModelSources`] impl. No fn pointers live here, so `Binding` is fully
/// backend-neutral.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Binding {
    /// `MetalWorker.arena[slot]` — the worker's private tile-arena
    /// buffer for this slot. The arena is sized for the colored
    /// `NUM_TILES` post-FUF coloring (linear-scan reg allocation
    /// performed by `colored_slot_map()` in
    /// `scratchy-forward-compiler-macro/src/interpreter_codegen.rs`).
    ArenaSlot { slot: u32, binding_index: u8 },
    /// A model tensor: `which` tensor of source family `ix` at `layer`. The family is the
    /// model's source manifest entry (a weight bundle, every layer); the pool resolves each
    /// distinct `(ix, which, layer)` ONCE at load through the macro-generated [`ModelSources`]
    /// impl — no locator, no accessor table, no per-dispatch lookup. A rolled loop's later
    /// iterations advance only `layer` ([`Binding::bump_layer`]).
    Source {
        ix: SourceIx,
        which: WeightTensor,
        layer: LayerId,
        binding_index: u8,
    },
    /// A buffer drawn from `ForwardCtx`-equivalent runtime state at
    /// `forward()` time (input_ids, positions, KV cache pages,
    /// cu_seqlens, etc.). The worker's bucket-selection layer
    /// rebinds these on every forward — the MTL4 compute encoder
    /// does not re-record, so runtime bindings reach the GPU via a
    /// pre-the MTL4 compute encoder `setBuffer` on the encoder.
    Runtime {
        kind: RuntimeBindingKind,
        binding_index: u8,
    },
    /// The worker's shared SplitK scratch buffer — sized to
    /// `LoweredMetalTape::splitk_scratch_bytes` at worker init, used
    /// by the two-command lowering for `Instruction::AffineQmm` when
    /// the bucket picks `QmmTKernel::SplitK`. The first command
    /// (`affine_qmm_t_splitk_*`) writes the `[split_k, M, N]`
    /// partial here; the second (`splitk_reduce_sum_*`) reads it and
    /// reduces to `[M, N]` in the AffineQmm's arena slot.
    ///
    /// Only one scratch buffer is needed even when multiple AffineQmm
    /// tiles pick SplitK: dispatch commands inside a single encoder are
    /// serialized, so the writer/reader pair fully completes before
    /// the next AffineQmm overwrites the scratch.
    Scratch { binding_index: u8 },
    /// The worker's shared roped-K scratch buffer (spans rope-on-read on
    /// NAX) — sized to `LoweredMetalTape::roped_k_scratch_bytes` at worker
    /// init. The `KernelId::RopeOnceNax` command ropes one request+layer's
    /// K from the paged cache into this dense buffer (indexed by logical
    /// block); the following NAX attention reads PRE-ROPED K from here at
    /// buffer slot 7 (no per-tile rotation). One buffer suffices: rope-once
    /// and its attention run serially per layer, and the scratch is
    /// overwritten each layer (the cache stays the persistent artifact).
    RopedKScratch { binding_index: u8 },
    /// A bound sub-region of the worker's shared MoE scratch buffer
    /// (sized to
    /// `LoweredMetalTape::moe_scratch_bytes`). Each lowered MoE
    /// command picks the named region it operates on by passing
    /// `byte_offset` into `setBuffer_offset_atIndex`. Sub-regions are
    /// 256-byte aligned by the lowering pass per Apple Silicon's
    /// `MTLBuffer.offset` alignment rule.
    ///
    /// Inside one bucket the regions are: router_logits, sorted_full
    /// (`[M, num_experts]` u32), topk_inds (`[M, top_k]` u32),
    /// topk_scores (`[M, top_k]` act), gate_up_out (`[M, top_k,
    /// intermediate]` act), down_out (`[M, top_k, hidden]` act),
    /// plus optional shared_expert scratch (gate_up / act / out /
    /// gate_logit) when the variant is SharedFusedMoe with
    /// `shared_expert_intermediate_size > 0`. Layout is computed at
    /// lowering time and stamped into the byte_offset field; the
    /// worker only sees opaque offsets.
    MoeScratch { binding_index: u8, byte_offset: u32 },
}

/// A model's weight bundle, as its source manifest names it — what [`ModelSources::source`]
/// hands back and [`SourceRef::tensor`] picks a [`WeightTensor`] out of.
#[derive(Clone, Copy)]
pub enum SourceRef<'w> {
    Embedding(&'w scratchy_layers::Embedding),
    /// MLX-affine int4 quantized embedding.
    AffineQuantEmbedding(&'w scratchy_quantizations::AffineQuantEmbedding),
    RmsNorm(&'w scratchy_layers::RmsNorm),
    /// Torch-style LayerNorm with bias (vision towers).
    LayerNorm(&'w scratchy_layers::LayerNorm),
    Linear(&'w scratchy_layers::LinearLayer),
    /// A RoPE table's packed cos/sin cache (layer-independent).
    CosSin(scratchy_tensors::tensor::GpuTensor),
    /// gpt-oss attention sinks: the per-layer `[num_attention_heads]`
    /// plain dense sink-logit tensor (the single tensor of its bundle,
    /// read through [`WeightTensor::Weight`] like [`Self::CosSin`]).
    AttnSinks(scratchy_tensors::tensor::GpuTensor),
    /// A bare tensor read verbatim (a DFlash2 drafter's convolution base kernel, selector
    /// codebook), read through [`WeightTensor::Weight`] like [`Self::CosSin`].
    Tensor(scratchy_tensors::tensor::GpuTensor),
    /// Mixtral-style MoE: dense router + packed per-expert slabs.
    FusedMoe(&'w scratchy_layers::layers_moe::FusedMoELayer),
    /// Qwen-style MoE with an optional shared expert.
    SharedFusedMoe(&'w scratchy_layers::layers_moe::SharedFusedMoELayer),
    /// Gemma-4 router (dense gate, per-expert scale, norm gain).
    GemmaRouter(&'w scratchy_layers::layers_moe::GemmaRouterLayer),
    /// Gemma-4 SwitchGLU experts (router-less).
    GemmaSwitchGlu(&'w scratchy_layers::layers_moe::SwitchGluExpertsLayer),
    /// gpt-oss MoE (biased router + SwiGLU-OAI experts with per-expert
    /// linear biases).
    GptOssMoe(&'w scratchy_layers::layers_moe::GptOssMoELayer),
    /// Qwen3.5 Gated-DeltaNet / Nemotron-H Mamba-2 per-layer weights.
    GatedDeltaNet(&'w scratchy_layers::GatedDeltaNetLayer),
}

/// The `which` tensors of a `kind` family that are MLX-affine packed codes — what a kernel
/// reads as written or offset-8 ([`crate::tape::kernel_constants::AffineCodes`]). The one
/// statement of which tensors of a family carry codes: [`SourceRef::is_affine_codes`] routes
/// every arm through it, adding only the bundle's own affine-ness (a dense `Linear` holds no
/// codes; the tape's coarse `WeightKind` cannot tell, its sites do — dense linears lower to
/// GEMMs, which name no codes).
pub fn codes_tensor(kind: &scratchy_subtile::handoff::WeightKind, which: WeightTensor) -> bool {
    use WeightTensor as T;
    use scratchy_subtile::handoff::WeightKind as K;
    match kind {
        K::Linear | K::AffineQuantEmbedding => which == T::Weight,
        K::FusedMoe | K::SharedFusedMoe | K::GemmaSwitchGlu | K::GptOssMoe => matches!(
            which,
            T::MoeExpertGateW
                | T::MoeExpertUpW
                | T::MoeExpertDownW
                | T::MoeSharedGateUpW
                | T::MoeSharedDownW
        ),
        _ => false,
    }
}

impl SourceRef<'_> {
    /// Whether the `which` tensor of this bundle is MLX-affine packed codes — what a kernel reads
    /// as written or offset-8 ([`crate::tape::kernel_constants::AffineCodes`]). The bundle holds
    /// the layer, so it separates a dense from an affine `Linear`; which tensors are codes is
    /// [`codes_tensor`]'s one statement.
    pub fn is_affine_codes(self, which: WeightTensor) -> bool {
        use scratchy_subtile::handoff::WeightKind as K;
        match self {
            Self::Linear(scratchy_layers::LinearLayer::AffineQuant(_)) => {
                codes_tensor(&K::Linear, which)
            }
            Self::AffineQuantEmbedding(_) => codes_tensor(&K::AffineQuantEmbedding, which),
            Self::FusedMoe(_) => codes_tensor(&K::FusedMoe, which),
            Self::SharedFusedMoe(_) => codes_tensor(&K::SharedFusedMoe, which),
            Self::GemmaSwitchGlu(_) => codes_tensor(&K::GemmaSwitchGlu, which),
            Self::GptOssMoe(_) => codes_tensor(&K::GptOssMoe, which),
            _ => false,
        }
    }

    /// The `which` tensor of this bundle; `None` when the bundle holds no such tensor (a `which`
    /// of another kind, an absent optional bias or shared expert, a Dense MoE on metal).
    pub fn tensor(self, which: WeightTensor) -> Option<scratchy_tensors::tensor::GpuTensor> {
        use WeightTensor as T;
        use scratchy_layers::LinearLayer as L;
        use scratchy_layers::layers_moe::{FusedMoELayer as F, SharedFusedMoELayer as Sh};
        let routed = |r: &scratchy_layers::layers_moe::AffineFusedMoELayer| match which {
            T::MoeRouterGate => Some(r.router_gate),
            T::MoeExpertGateW => r.expert_gate_w,
            T::MoeExpertGateS => r.expert_gate_scales,
            T::MoeExpertGateB => r.expert_gate_biases,
            T::MoeExpertUpW => Some(r.expert_up_w),
            T::MoeExpertUpS => Some(r.expert_up_scales),
            T::MoeExpertUpB => Some(r.expert_up_biases),
            T::MoeExpertDownW => Some(r.expert_down_w),
            T::MoeExpertDownS => Some(r.expert_down_scales),
            T::MoeExpertDownB => Some(r.expert_down_biases),
            _ => None,
        };
        match (self, which) {
            (Self::Embedding(e), T::Weight) => Some(e.weight),
            (Self::AffineQuantEmbedding(e), T::Weight) => Some(e.weight),
            (Self::AffineQuantEmbedding(e), T::AffineScales) => Some(e.scales),
            (Self::AffineQuantEmbedding(e), T::AffineBiases) => Some(e.affine_biases),
            (Self::RmsNorm(n), T::Weight) => Some(n.weight),
            (Self::LayerNorm(n), T::Weight) => Some(n.weight),
            (Self::LayerNorm(n), T::Bias) => n.bias,
            (Self::CosSin(t), T::Weight) => Some(t),
            (Self::AttnSinks(t), T::Weight) => Some(t),
            (Self::Tensor(t), T::Weight) => Some(t),
            (Self::Linear(l @ L::Dense(_)), T::Weight) => Some(l.dense_weight()),
            (Self::Linear(l @ L::Dense(_)), T::Bias) => l.dense_bias(),
            (Self::Linear(l @ L::AffineQuant(_)), T::Weight) => Some(l.affine_weight()),
            (Self::Linear(l @ L::AffineQuant(_)), T::AffineScales) => Some(l.affine_scales()),
            (Self::Linear(l @ L::AffineQuant(_)), T::AffineBiases) => Some(l.affine_biases()),
            (Self::Linear(l @ L::AffineQuant(_)), T::AffineLinearBias) => l.affine_linear_bias(),
            (Self::Linear(l @ L::Nvfp4(_)), T::Weight) => Some(l.nvfp4_weight()),
            (Self::Linear(l @ L::Nvfp4(_)), T::Nvfp4Scales) => Some(l.nvfp4_scales()),
            (Self::GatedDeltaNet(g), T::GdnConv1d) => Some(g.conv1d),
            (Self::GatedDeltaNet(g), T::GdnALog) => Some(g.a_log),
            (Self::GatedDeltaNet(g), T::GdnDtBias) => Some(g.dt_bias),
            (Self::GatedDeltaNet(g), T::GdnNorm) => Some(g.norm),
            (Self::GatedDeltaNet(g), T::GdnConvBias) => g.conv_bias,
            (Self::GatedDeltaNet(g), T::GdnSkip) => g.d,
            (Self::GemmaRouter(r), T::GemmaRouterGate) => Some(r.gate),
            (Self::GemmaRouter(r), T::GemmaPerExpertScale) => Some(r.per_expert_scale),
            (Self::GemmaRouter(r), T::GemmaRouterScale) => Some(r.scale),
            (Self::GemmaSwitchGlu(e), T::MoeExpertGateW) => Some(e.expert_gate_w),
            (Self::GemmaSwitchGlu(e), T::MoeExpertGateS) => Some(e.expert_gate_scales),
            (Self::GemmaSwitchGlu(e), T::MoeExpertGateB) => Some(e.expert_gate_biases),
            (Self::GemmaSwitchGlu(e), T::MoeExpertUpW) => Some(e.expert_up_w),
            (Self::GemmaSwitchGlu(e), T::MoeExpertUpS) => Some(e.expert_up_scales),
            (Self::GemmaSwitchGlu(e), T::MoeExpertUpB) => Some(e.expert_up_biases),
            (Self::GemmaSwitchGlu(e), T::MoeExpertDownW) => Some(e.expert_down_w),
            (Self::GemmaSwitchGlu(e), T::MoeExpertDownS) => Some(e.expert_down_scales),
            (Self::GemmaSwitchGlu(e), T::MoeExpertDownB) => Some(e.expert_down_biases),
            (Self::FusedMoe(F::Affine(a)), _) => routed(a),
            (Self::GptOssMoe(g), _) => match which {
                T::MoeRouterGate => Some(g.router_gate),
                T::MoeRouterBias => Some(g.router_bias),
                T::MoeExpertGateW => Some(g.expert_gate_w),
                T::MoeExpertGateS => Some(g.expert_gate_scales),
                T::MoeExpertGateB => g.expert_gate_biases,
                T::MoeExpertUpW => Some(g.expert_up_w),
                T::MoeExpertUpS => Some(g.expert_up_scales),
                T::MoeExpertUpB => g.expert_up_biases,
                T::MoeExpertDownW => Some(g.expert_down_w),
                T::MoeExpertDownS => Some(g.expert_down_scales),
                T::MoeExpertDownB => g.expert_down_biases,
                T::MoeExpertGateUpLinearBias => Some(g.gate_up_linear_bias),
                T::MoeExpertDownLinearBias => Some(g.down_linear_bias),
                _ => None,
            },
            (Self::SharedFusedMoe(Sh::Affine(s)), _) => match which {
                T::MoeSharedGateUpW => s.shared_gate_up_w,
                T::MoeSharedGateUpS => s.shared_gate_up_scales,
                T::MoeSharedGateUpB => s.shared_gate_up_biases,
                T::MoeSharedDownW => s.shared_down_w,
                T::MoeSharedDownS => s.shared_down_scales,
                T::MoeSharedDownB => s.shared_down_biases,
                T::MoeSharedExpertGate => s.shared_expert_gate,
                T::MoeRouterBias => s.e_score_correction_bias,
                _ => routed(&s.routed),
            },
            _ => None,
        }
    }
}

/// A model's tensors by source index — implemented per model by the `#[forward]` macro from
/// the tapes' source manifest (one arm per family), and read ONCE at load by the pool.
pub trait ModelSources {
    /// Each source family's accessor, by index — for error messages only, never a key.
    const SOURCES: &'static [&'static str];
    /// Source family `ix` at `layer`; `None` when the manifest has no such family.
    fn source(&self, ix: SourceIx, layer: LayerId) -> Option<SourceRef<'_>>;
}

/// Which tensor inside a multi-tensor weight bundle this binding
/// references. Most bundles have a single weight tensor (`Weight`);
/// MLX-affine `LinearLayer::AffineQuant` carries four (packed weight,
/// per-group scales, per-group affine offsets, optional fp linear bias).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum WeightTensor {
    /// The bundle's primary weight (`RmsNorm.weight`,
    /// `LinearLayer::Dense(Linear { weight, .. })`,
    /// `LinearLayer::AffineQuant(AffineQuantLinear { weight, .. })`
    /// — the U32 packed weights, in the affine case —
    /// `Embedding.weight`).
    Weight,
    /// The bundle's bias, if present (`Linear.bias`,
    /// `LayerNorm.bias`). The worker treats absent bias as
    /// `LoweringError::MissingBias` if a binding asks for it.
    Bias,
    /// Per-group scales on an MLX-affine LinearLayer
    /// (`AffineQuantLinear.scales`, `[N, K / group_size]` F16).
    /// Only valid against `LinearLayer::AffineQuant`.
    AffineScales,
    /// Per-group affine offsets on an MLX-affine LinearLayer
    /// (`AffineQuantLinear.affine_biases`, `[N, K / group_size]` F16).
    /// MLX terminology calls these "biases" — they are NOT the
    /// linear-layer bias. Only valid against `LinearLayer::AffineQuant`.
    AffineBiases,
    /// Optional fp linear-layer bias on an MLX-affine LinearLayer
    /// (`AffineQuantLinear.linear_bias`, `[N]` in activation dtype).
    /// Worker reports `MissingBias` if the layer's `linear_bias` is
    /// `None`. Only valid against `LinearLayer::AffineQuant`.
    AffineLinearBias,
    /// Per-group folded scales on an NVFP4 LinearLayer
    /// (`Nvfp4Linear.scales`, `[N, K/group_size]` F16 —
    /// `e4m3_to_f32(weight_scale) / weight_global_scale`). Only valid
    /// against `LinearLayer::Nvfp4`. NVFP4 has no per-group bias, so
    /// there is no `Nvfp4Biases` counterpart; the packed weight is
    /// fetched via the shared `WeightTensor::Weight`.
    Nvfp4Scales,
    // ── MoE bundle tensors ──────────────────────────────────────────
    //
    // Valid only against the `SourceRef::{FusedMoe, SharedFusedMoe}` bundles (the expert slabs
    // also against `GemmaSwitchGlu`). Each names a concrete tensor; the worker reads its
    // arena-backed pointer and stamps it onto the encoder.
    /// `[num_experts, hidden_size]` dense router gate weight (BF16 /
    /// F16 — not quantized). Output of `Gemm(x, router_gate)` produces
    /// `[num_tokens, num_experts]` router logits.
    MoeRouterGate,
    /// Gemma-4 router bundle: dequant'd dense `[num_experts, hidden]`
    /// router projection (`router.proj` 8-bit → dense). Same role as
    /// `MoeRouterGate` but resolved through the `GemmaRouter` bundle.
    GemmaRouterGate,
    /// Gemma-4 router bundle: `[num_experts]` bf16 per-expert score scale
    /// (`router.per_expert_scale`). Read by the `moe_per_expert_scale`
    /// gather-multiply after the softmax.
    GemmaPerExpertScale,
    /// Gemma-4 router bundle: `[hidden]` bf16 RMSNorm gain (`router.scale`),
    /// applied to the router input before the router GEMM.
    GemmaRouterScale,
    /// `[num_experts, intermediate_size, hidden_size / 8]` packed
    /// per-expert gate_proj (gate half of SwitchGLU). U32 storage of
    /// int4 elements.
    MoeExpertGateW,
    /// `[num_experts, intermediate_size, hidden_size / group_size]`
    /// per-expert gate_proj scales (act-dtype).
    MoeExpertGateS,
    /// `[num_experts, intermediate_size, hidden_size / group_size]`
    /// per-expert gate_proj affine biases (act-dtype).
    MoeExpertGateB,
    /// Packed per-expert up_proj (`up` half of SwitchGLU).
    MoeExpertUpW,
    MoeExpertUpS,
    MoeExpertUpB,
    /// Packed per-expert down_proj. Reads `[num_tokens, top_k,
    /// intermediate_size]` × `[num_experts, hidden_size,
    /// intermediate_size]` → `[num_tokens, top_k, hidden_size]`.
    MoeExpertDownW,
    MoeExpertDownS,
    MoeExpertDownB,
    /// Shared-expert `gate_up` packed weight (`[2*shared_intermediate,
    /// hidden / 8]` U32) — present only when
    /// `shared_expert_intermediate_size > 0`. Lowering arm reads this
    /// through `LinearLayer::AffineQuant` semantics: one AffineQmm
    /// emits both halves stacked, then `SiluMul` splits.
    MoeSharedGateUpW,
    MoeSharedGateUpS,
    MoeSharedGateUpB,
    /// Shared-expert `down_proj` packed weight (`[hidden,
    /// shared_intermediate / 8]` U32).
    MoeSharedDownW,
    MoeSharedDownS,
    MoeSharedDownB,
    /// Dense `[1, hidden_size]` sigmoid gate that scales the shared-
    /// expert output. Stored as a `Linear` (not quantized) in MLX
    /// safetensors.
    MoeSharedExpertGate,
    /// `[num_experts]` F32 `e_score_correction_bias` on a sigmoid-routed
    /// MoE (GLM-4 / DeepSeek-V3 `noaux_tc`). Valid against the
    /// `SourceRef::SharedFusedMoe` bundle; the route command reads it as
    /// its 4th buffer (the gathered expert kernels' 13th). Also the
    /// gpt-oss router's linear bias (BF16→F32 at load, read as the
    /// route command's 4th buffer and the gathered kernels' 13th).
    MoeRouterBias,
    /// gpt-oss experts: dense `[E, 2*intermediate]` per-expert gate/up
    /// LINEAR biases (gate rows then up rows), added by the gate/up
    /// gather kernel (`affine_gather_qmv_gated`'s buffer 14). Valid only
    /// against the `SourceRef::GptOssMoe` bundle.
    MoeExpertGateUpLinearBias,
    /// gpt-oss experts: dense `[E, hidden]` per-expert down-proj LINEAR
    /// biases, added by the down/combine gather kernel
    /// (`affine_gather_qmv_combine`'s buffer 10). Valid only against the
    /// `SourceRef::GptOssMoe` bundle.
    MoeExpertDownLinearBias,
    // ── Gated-DeltaNet bundle tensors ───────────────────────────────
    //
    // Valid only against the `SourceRef::GatedDeltaNet` bundle.
    /// Causal depthwise conv1d weight `[conv_dim, 1, kernel]` (on-disk dtype).
    GdnConv1d,
    /// Per-value-head log-decay base `A_log` `[num_v_heads]`.
    GdnALog,
    /// Per-value-head softplus bias `dt_bias` `[num_v_heads]`.
    GdnDtBias,
    /// Gated-RMSNorm weight `[head_v_dim]` (Mamba-2: `[d_inner]`).
    GdnNorm,
    /// Mamba-2 causal conv1d bias `[conv_dim]` (on-disk dtype).
    GdnConvBias,
    /// Mamba-2 per-head skip `D` `[num_heads]` (f32).
    GdnSkip,
}

/// Categories of buffers the worker rebinds per forward call.
///
/// These map 1:1 to fields on the runtime context the engine threads
/// into the Metal forward (the Metal analogue of `ForwardCtx`). The
/// worker's `forward()` consults `RuntimeBindingKind` to know which
/// runtime buffer to bind at which encoder slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum RuntimeBindingKind {
    /// `[num_tokens]` u32 — tokens to embed.
    InputIds,
    /// `[num_tokens]` u32 — RoPE position per token (1D path) or
    /// `[3, num_tokens]` for MRoPE arches.
    Positions,
    /// `[num_tokens]` u32 — paged-cache slot per token for `layer`'s
    /// KV-cache GROUP. vLLM's group-shared hybrid layout has one slot_mapping
    /// per group (full + N sliding); the worker resolves
    /// `slot_mappings[layer_to_group[layer]]`. Uniform models have one group,
    /// so every layer resolves to `slot_mappings[0]` (byte-identical).
    SlotMapping {
        layer: LayerId,
    },
    /// `[batch+1]` u32 — prefill-only sequence boundaries.
    CuSeqlensQ,
    /// `[batch]` u32 — current K-axis used length per sequence.
    SeqUsedK,
    /// `[num_logical_blocks]` u32 — per-block SPAN LABEL for block-diagonal
    /// span attention (`0` = shared/query, `k+1` = k-th Relocatable span).
    /// Bound to the prefill attention only on rope-on-read arches; all-zero ⇒
    /// the span mask is inert ⇒ byte-identical to the non-spans path.
    SpanIds,
    /// `[batch, max_blocks]` u32 — per-sequence block table for `layer`'s
    /// KV-cache GROUP. Resolved as `block_tables[layer_to_group[layer]]`; one
    /// group on uniform models (every layer → `block_tables[0]`).
    BlockTable {
        layer: LayerId,
    },
    /// Paged KV cache pool (the worker resolves to the K and V
    /// halves at the right layer offset based on `layer`).
    KvCacheK {
        layer: LayerId,
    },
    KvCacheV {
        layer: LayerId,
    },
    /// `[num_physical_blocks]` u8 — spans / rope-on-read: `1` = this
    /// physical block's K is stored UNROTATED (a `BlockKind::Relocatable`
    /// span block) so the attention / rope_append kernels re-rope it on
    /// read. Per-LAYER (indexed directly by `layer.get()`, NOT through
    /// `layer_to_group`), parallel to `KvCacheK/V`, so hybrid arches get
    /// one flag mirror per layer. Bound only when `W::ROPE_ON_READ`; an
    /// all-zero buffer (every non-span request) makes the kernel's
    /// per-block rotation branch a no-op (parity).
    BlockUnrotatedFlags {
        layer: LayerId,
    },
    /// `[1]` u32 — the in-flight forward's `num_tokens`, written by the pool at every forward's
    /// start: the MoE sort counts the step's live pairs, `num_tokens · top_k`, not the bucket's.
    NumTokensU32,
    /// `[1]` u32 — the in-flight forward's sampled rows' count (`SampleIndices`' length): the
    /// rows the lm_head slice gathers and puts back, and the logits rows a compaction keeps.
    NumSampleRowsU32,
    /// `[num_sample_rows]` u32 — the in-flight forward's sampled rows, ascending: each
    /// sequence's last row, every row of a sequence verifying drafts. Python vLLM's
    /// `logits_indices`. Read by [`KernelId::GatherSampledRows`] and
    /// [`KernelId::PutSampledRowsBack`].
    SampleIndices,
    /// Gated-DeltaNet conv-state ring for a linear-attention layer
    /// (persistent f32 pool, mutated in place across forwards — the
    /// non-paged sibling of `KvCacheK/V`). Resolved to the per-layer
    /// `GdnStatePool` conv buffer.
    GdnConvState {
        layer: LayerId,
    },
    /// Gated-DeltaNet recurrent (ssm) state for a linear-attention layer
    /// (persistent f32 pool, mutated in place across forwards).
    GdnSsmState {
        layer: LayerId,
    },
    /// The draft lanes' conv checkpoints for a linear-attention layer of a model that drafts
    /// (`scratchy_state_decoder_gdn::pool::DraftLanes`): a verify step's window after each of its
    /// rows.
    GdnConvLanes {
        layer: LayerId,
    },
    /// The draft lanes' ssm records for a linear-attention layer of a model that drafts: a verify
    /// step's rows, which the step after it replays.
    GdnSsmLanes {
        layer: LayerId,
    },
    /// `[num_seqs]` `GdnSeqSlots` (`scratchy_state_decoder_gdn::pool`, the shaders' `gdn_state.h`)
    /// — per batched sequence (cu_seqlens order) its state-pool slot, the snapshot a restore reads
    /// its start state from and the snapshots a save stores into, 6 i32s. Written per forward by
    /// the worker.
    GdnStateIndices,
    /// `[num_seqs]` u32 — 1 when the sequence is on its first (fresh)
    /// forward; the GDN conv1d/scan kernels then treat the slot's state
    /// as zero instead of reading stale recurrent state (the
    /// "degeneration after N requests" guard). Written per forward.
    GdnIsFresh,
    /// `[total_L, vision_head_dim/2]` f32 — the vision 2D-RoPE per-token
    /// rotary angle table (`freqs`). The `vision_rope_2d` kernel reads
    /// it at `buffer(2)` and computes cos/sin internally. Built host-side
    /// from `grid_thw` and uploaded by the vision wrapper, written per
    /// forward by the worker. Carried on `ForwardCtx::vision_rope_freqs`.
    VisionRopeFreqs,
    /// `[num_tokens, vision_in_features]` model-dtype — the vision patch
    /// pixel rows. `LoadRows(Pixels)` copies it into an arena slot.
    /// Carried on `ForwardCtx::pixels`, written per forward by the worker.
    Pixels,
    /// `[num_tokens, vision_embed_dim]` model-dtype — the Qwen3.5-VL
    /// host-interpolated learned positional embedding.
    /// `LoadRows(PosEmbeds)` copies it into an arena slot.
    /// Carried on `ForwardCtx::pos_embeds`, written per forward by the
    /// worker.
    VisionPosEmbeds,
    /// `[num_tokens, hidden]` model-dtype — a target model's final hidden states, what an MTP
    /// head reads. `LoadRows(TargetHidden)` copies it into an arena slot. Carried on
    /// `ForwardCtx::target_hidden`, written per forward by the worker.
    TargetHidden,
    // ── A DFlash2 cycle (`crate::dflash2`) ──────────────────────────────────────────────────
    /// `[num_tokens, slots · hidden]` model-dtype — the rows a target captures for the drafter
    /// compiled beside it: each captured layer's output rows in its block (`CaptureRows`), which
    /// the drafter's context commit reads as its `TargetHidden`. Kept past the forward.
    DraftCapture,
    /// A drafter's ring keys at `layer`: `[slot][kv head][window][head dim]` model-dtype, the
    /// pool of every ring slot (`dflash2.metal`).
    DraftRingKeys {
        layer: LayerId,
    },
    /// A drafter's ring values at `layer`: `[slot][kv head][head dim][window]` model-dtype.
    DraftRingValues {
        layer: LayerId,
    },
    /// `[num_seqs]` u32 — each lane's ring slot, written per forward by the worker.
    DraftRingSlots,
    /// A drafter's context windows: one a ring slot, each its slot's 4-bit context rows
    /// (`dflash2.metal` `DRAFT_WINDOW_BYTES`), kept across forwards.
    DraftWindow,
    /// `[num_seqs]` u32 — the rows of its verify each lane retained (a cycle's acceptance), what
    /// its context commit writes.
    DraftRetained,
    /// `[num_seqs]` [`crate::dflash2::DraftLaneParams`] — each lane's policy for the cycle.
    DraftLaneParams,
    /// A region of a drafter's outputs: what its selection writes, its target's acceptance and
    /// the host read.
    DraftOutputs(crate::dflash2::DraftOutput),
    /// `[num_tokens, hidden]` model-dtype — the projected vision-encoder
    /// embeddings (`ForwardCtx::mm_embeds`), copied row-blockwise into
    /// the text embedding stream at the image-placeholder rows by
    /// `Instruction::SpliceMmEmbeds`. Only the first `total_mm` rows are
    /// live; padding rows are never read (guarded by `MmDstRows`).
    MmEmbeds,
    /// `[num_tokens]` u32 — for each source `mm_embeds` row, the
    /// destination row in the text embedding stream, or `u32::MAX` for
    /// padding / text-only rows (the splice kernel skips those). Built
    /// host-side from `ForwardCtx::embed_patches`.
    MmDstRows,
    /// `[num_tokens, ROT_DIM]` model-dtype — per-token RoPE cos/sin
    /// override for MRoPE text decoders (Qwen3.5-VL). Each row `t` is the
    /// band-split (`mrope_section` T/H/W) cos/sin for token `t`; combined
    /// with identity positions (`positions[t] = t`) it lets the unmodified
    /// 1D `rope_append_*`/fused-qkv-rope kernels read the correct row
    /// without an in-kernel band-split (option (b)). The lowering binds it in
    /// place of the static cos/sin source when the attention has an MRoPE section (`Attention::mrope`); the macro
    /// forward builds + writes it per forward via `ForwardInputs`. 16-byte
    /// placeholder on 1D-rope arches (never bound).
    MropeCosSin,
    /// i32 cu_seqlens bound by `VarlenAttention(cu_seqlens_kind = 1)`
    /// — Qwen2.5-VL full-attention layers. Per-image boundaries.
    VisionCuSeqlensFull,
    /// i32 cu_seqlens bound by `VarlenAttention(cu_seqlens_kind = 2)`
    /// — Qwen2.5-VL window-attention layers. Per-window boundaries.
    VisionCuSeqlensWindow,
    /// u32 merged-row permutation read by `EmbeddingGather(kind = 0)`
    /// (natural → window-grouped order).
    VisionWindowIndex,
    /// u32 inverse permutation read by `EmbeddingGather(kind = 1)`
    /// (window-grouped → natural order at the merger output).
    VisionReverseIndices,
    /// u32 SigLIP positional-embedding indices read by `PosEmbed`
    /// (`[0..vision_num_positions]` per image). Gemma3-MM.
    VisionPositionIds,
    /// The int8 store's per-layer key/value codes (the canonical KV). Source for `KvStage` and
    /// `AttentionDecodeInt8`, dest for an encoding KV writer.
    KvCodesK {
        layer: LayerId,
    },
    KvCodesV {
        layer: LayerId,
    },
    /// The int8 store's per-layer f32 row scales (one per coded row).
    KvScalesK {
        layer: LayerId,
    },
    KvScalesV {
        layer: LayerId,
    },
}

pub fn baked<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

/// The fence one dispatch needs before it runs, from the compile-time
/// hazard class of what it touches against what is pending since the last
/// fence. All three order dispatches; they differ in MEMORY visibility:
///
/// ⛔ `None` (ordering alone) does NOT make a prior dispatch's store
/// observable to a reader on every GPU — the store may still live in a
/// cache the reading dispatch's loads don't snoop. Verified on M5 Max
/// (GLM-4.5-Air m≥2, issue #295): the router's NormedGemv read the
/// hidden state a same-encoder dispatch had just written and saw stale
/// bytes ~50% of runs; forcing every barrier with `None` visibility did
/// NOT fix it (bisect H), `Device` did (bisect J/K, 10/10 clean). The
/// failing read was RAW — read-after-write on an arena slot.
///
/// So: RAW fences get `Device` (cache-coherent); WAR/WAW fences get
/// `Ordered` — ordering is all they need, and the flush `Device` forces
/// costs real decode time where it isn't needed (measured −30 ms TTFT
/// @ 2048-tok on M4 Llama-3.2-3B-4bit, gemma-4-26b conc decode ~5-10%).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum Fence {
    /// No fence.
    #[default]
    None,
    /// Ordering only (WAR/WAW): no later dispatch may start before the
    /// prior one's dispatch stage completes. Emitted as a
    /// `Dispatch→Dispatch` barrier with `MTL4VisibilityOptions::None`.
    Ordered,
    /// RAW: a reader must OBSERVE a prior dispatch's write. Emitted as a
    /// `Dispatch→Dispatch` barrier with `MTL4VisibilityOptions::Device`
    /// (memory-coherent).
    Coherent,
}

/// One distinct command of a [`CommandTable`], its bulky fields as positions in the table's part
/// arrays: a model's thousands of distinct commands are combinations of a few hundred constant
/// sets, dispatch shapes and binding lists and a few dozen kernel symbols, each held once.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
pub struct PackedCommand {
    pub kind: PackedKind,
    pub gate: PartIx<Option<RuntimeGate>>,
}

/// A [`TapeCommand`] as a command table holds it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
pub enum PackedKind {
    /// Its GEMM in [`CommandTable::gemms`].
    Gemm(PartIx<GemmAt>),
    Dispatch {
        kernel: KernelId,
        /// `(library, function)` in [`CommandTable::symbols`].
        symbol: PartIx<(&'static str, &'static str)>,
        constants: PartIx<&'static [ConstantValue]>,
        dispatch: PartIx<DispatchShape>,
        bindings: PartIx<&'static [Binding]>,
    },
}

// A distinct command costs its table twelve bytes: a GEMM's tag is a value its kernel never takes.
const _: [(); 12] = [(); std::mem::size_of::<PackedCommand>()];

/// A GEMM as a command table holds it: its entry in [`CommandTable::gemm_entries`] (its dims and
/// the weight family it reads, which a GEMM of every layer shares), its weight's layer and its
/// activations in [`CommandTable::gemm_operands`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
pub struct GemmAt {
    pub entry: PartIx<GemmEntry>,
    pub layer: PackedLayer,
    pub operands: PartIx<GemmOperands>,
}

/// A GEMM's activations, as [`CommandTable::gemm_operands`] holds them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
pub struct GemmOperands {
    pub out: Activation,
    pub input: Activation,
}

/// A GEMM weight's layer, as a command table holds it: two bytes, which every model's layer
/// count fits (a model of more refuses its table).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
pub struct PackedLayer(pub u16);

impl PackedLayer {
    pub fn of(layer: LayerId) -> Option<Self> {
        u16::try_from(layer.0).ok().map(Self)
    }

    pub fn layer(self) -> LayerId {
        LayerId(u32::from(self.0))
    }
}

/// Each distinct command of a model's baked tapes once ([`PackedCommand`]), beside each distinct
/// value of its bulky fields once. A tape lists [`CommandIx`]es into it ([`TapeCommands`]).
#[derive(Clone, Copy, serde::Serialize)]
pub struct CommandTable {
    pub commands: &'static [PackedCommand],
    pub symbols: PartArray<(&'static str, &'static str)>,
    pub constants: PartArray<&'static [ConstantValue]>,
    pub dispatches: PartArray<DispatchShape>,
    pub bindings: PartArray<&'static [Binding]>,
    pub gemms: PartArray<GemmAt>,
    pub gemm_entries: PartArray<GemmEntry>,
    pub gemm_operands: PartArray<GemmOperands>,
    pub gates: PartArray<Option<RuntimeGate>>,
}

impl CommandTable {
    /// No commands.
    pub const EMPTY: Self = Self {
        commands: &[],
        symbols: PartArray::of(&[]),
        constants: PartArray::of(&[]),
        dispatches: PartArray::of(&[]),
        bindings: PartArray::of(&[]),
        gemms: PartArray::of(&[]),
        gemm_entries: PartArray::of(&[]),
        gemm_operands: PartArray::of(&[]),
        gates: PartArray::of(&[]),
    };

    /// The command at `ix`, its fields read out of the part arrays.
    pub fn get(&self, ix: CommandIx) -> GatedCommand {
        let p = self.commands[ix.get()];
        let command = match p.kind {
            PackedKind::Gemm(g) => {
                let g = *self.gemms.get(g);
                let operands = *self.gemm_operands.get(g.operands);
                TapeCommand::Gemm(self.gemm_entries.get(g.entry).at(g.layer.layer(), operands))
            }
            PackedKind::Dispatch {
                kernel,
                symbol,
                constants,
                dispatch,
                bindings,
            } => {
                let (library, function) = *self.symbols.get(symbol);
                TapeCommand::Dispatch(LoweredCommand {
                    kernel,
                    library,
                    function,
                    constants: self.constants.get(constants),
                    dispatch: *self.dispatches.get(dispatch),
                    bindings: self.bindings.get(bindings),
                })
            }
        };
        GatedCommand {
            command,
            gate: *self.gates.get(p.gate),
        }
    }
}

/// Each distinct value of one command field, in first-seen order.
struct Parts<T> {
    at: std::collections::HashMap<T, PartIx<T>>,
    values: Vec<T>,
}

impl<T> Default for Parts<T> {
    fn default() -> Self {
        Self {
            at: Default::default(),
            values: Vec::new(),
        }
    }
}

impl<T: std::hash::Hash + Eq + Copy> Parts<T> {
    fn intern(&mut self, value: T) -> Option<PartIx<T>> {
        if let Some(&ix) = self.at.get(&value) {
            return Some(ix);
        }
        let ix = PartIx::of(self.values.len())?;
        self.values.push(value);
        self.at.insert(value, ix);
        Some(ix)
    }
}

/// A [`CommandTable`] being filled: each distinct command interned once, its fields into the part
/// arrays. The one place a table is built, for a tape lowered at run time ([`baked_commands`]) and
/// for a model's baked tapes alike.
#[derive(Default)]
pub struct CommandTableBuilder {
    at: std::collections::HashMap<GatedCommand, CommandIx>,
    commands: Vec<PackedCommand>,
    symbols: Parts<(&'static str, &'static str)>,
    constants: Parts<&'static [ConstantValue]>,
    dispatches: Parts<DispatchShape>,
    bindings: Parts<&'static [Binding]>,
    gemms: Parts<GemmAt>,
    gemm_entries: Parts<GemmEntry>,
    gemm_operands: Parts<GemmOperands>,
    gates: Parts<Option<RuntimeGate>>,
}

/// A [`CommandTableBuilder`]'s table, its arrays owned.
pub struct CommandTableParts {
    pub commands: Vec<PackedCommand>,
    pub symbols: Vec<(&'static str, &'static str)>,
    pub constants: Vec<&'static [ConstantValue]>,
    pub dispatches: Vec<DispatchShape>,
    pub bindings: Vec<&'static [Binding]>,
    pub gemms: Vec<GemmAt>,
    pub gemm_entries: Vec<GemmEntry>,
    pub gemm_operands: Vec<GemmOperands>,
    pub gates: Vec<Option<RuntimeGate>>,
}

impl CommandTableBuilder {
    /// The position of `cmd` in the table, interned on first sight.
    pub fn intern(&mut self, cmd: GatedCommand) -> Result<CommandIx, TooManyCommands> {
        if let Some(&ix) = self.at.get(&cmd) {
            return Ok(ix);
        }
        let too_many = TooManyCommands {
            distinct: self.commands.len() + 1,
        };
        let ix = CommandIx::of(self.commands.len()).ok_or(too_many)?;
        let GatedCommand { command, gate } = cmd;
        let kind = match command {
            TapeCommand::Gemm(g) => {
                let at = GemmAt {
                    entry: self.gemm_entries.intern(g.entry()).ok_or(too_many)?,
                    layer: PackedLayer::of(g.weight.layer).ok_or(too_many)?,
                    operands: self.gemm_operands.intern(g.operands()).ok_or(too_many)?,
                };
                PackedKind::Gemm(self.gemms.intern(at).ok_or(too_many)?)
            }
            TapeCommand::Dispatch(c) => PackedKind::Dispatch {
                kernel: c.kernel,
                symbol: self
                    .symbols
                    .intern((c.library, c.function))
                    .ok_or(too_many)?,
                constants: self.constants.intern(c.constants).ok_or(too_many)?,
                dispatch: self.dispatches.intern(c.dispatch).ok_or(too_many)?,
                bindings: self.bindings.intern(c.bindings).ok_or(too_many)?,
            },
        };
        let packed = PackedCommand {
            kind,
            gate: self.gates.intern(gate).ok_or(too_many)?,
        };
        self.commands.push(packed);
        self.at.insert(cmd, ix);
        Ok(ix)
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    pub fn finish(self) -> CommandTableParts {
        CommandTableParts {
            commands: self.commands,
            symbols: self.symbols.values,
            constants: self.constants.values,
            dispatches: self.dispatches.values,
            bindings: self.bindings.values,
            gemms: self.gemms.values,
            gemm_entries: self.gemm_entries.values,
            gemm_operands: self.gemm_operands.values,
            gates: self.gates.values,
        }
    }
}

impl CommandTableParts {
    /// The table, leaked for the life of the process (a tape lowered at run time).
    pub fn leak(self) -> &'static CommandTable {
        Box::leak(Box::new(CommandTable {
            commands: baked(self.commands),
            symbols: PartArray::of(baked(self.symbols)),
            constants: PartArray::of(baked(self.constants)),
            dispatches: PartArray::of(baked(self.dispatches)),
            bindings: PartArray::of(baked(self.bindings)),
            gemms: PartArray::of(baked(self.gemms)),
            gemm_entries: PartArray::of(baked(self.gemm_entries)),
            gemm_operands: PartArray::of(baked(self.gemm_operands)),
            gates: PartArray::of(baked(self.gates)),
        }))
    }
}

/// A tape's commands: positions in a command table. The tapes a model bakes share one table
/// (each distinct command once), so a command every rung runs is stored once and each rung pays
/// two bytes for it. Compared and hashed by the commands it lists, whatever table holds them.
#[derive(Clone, Copy, serde::Serialize)]
pub struct TapeCommands {
    pub table: &'static CommandTable,
    pub ixs: &'static [CommandIx],
}

impl TapeCommands {
    /// No commands.
    pub const EMPTY: Self = Self {
        table: &CommandTable::EMPTY,
        ixs: &[],
    };

    pub fn len(&self) -> usize {
        self.ixs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ixs.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = GatedCommand> + Clone + use<> {
        let table = self.table;
        self.ixs.iter().map(move |&ix| table.get(ix))
    }

    /// The command at `position` of the tape.
    pub fn get(&self, position: usize) -> GatedCommand {
        self.table.get(self.ixs[position])
    }

    pub fn first(&self) -> Option<GatedCommand> {
        self.iter().next()
    }

    pub fn last(&self) -> Option<GatedCommand> {
        self.iter().last()
    }
}

impl PartialEq for TapeCommands {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for TapeCommands {}

impl std::hash::Hash for TapeCommands {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        self.iter().for_each(|c| c.hash(state));
    }
}

/// A tape's command list, more than a [`CommandIx`] can index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooManyCommands {
    pub distinct: usize,
}

/// `v` as a tape holds it: each distinct command once in the table, the list as positions in it.
pub fn baked_commands(v: Vec<GatedCommand>) -> Result<TapeCommands, TooManyCommands> {
    let mut table = CommandTableBuilder::default();
    let ixs = (v.into_iter()).map(|c| table.intern(c));
    let ixs = baked(ixs.collect::<Result<_, _>>()?);
    Ok(TapeCommands {
        table: table.finish().leak(),
        ixs,
    })
}

/// `X.into_baked()` = `baked(Vec::<ConstantValue>::from(X))` — the
/// constants-struct construction sites read the same as before with one
/// suffix swap.
pub trait IntoBaked<E> {
    fn into_baked(self) -> &'static [E];
}
impl<E, T: Into<Vec<E>>> IntoBaked<E> for T {
    fn into_baked(self) -> &'static [E] {
        baked(self.into())
    }
}

/// What a tape runs at one of its positions: a dense GEMM, whose kernel the worker picks from
/// its dims, or a dispatch of the kernel the lowering named.
#[derive(Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum TapeCommand {
    Gemm(Gemm),
    Dispatch(LoweredCommand),
}

/// What a baked step's dispatches run: a dense GEMM's kernel (the worker's pick from its dims) or
/// the kernel a [`LoweredCommand`] names. Printed as the kernel's own name.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepKernel {
    Gemm,
    Kernel(KernelId),
}

impl std::fmt::Debug for StepKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gemm => f.write_str("Gemm"),
            Self::Kernel(k) => k.fmt(f),
        }
    }
}

impl From<LoweredCommand> for TapeCommand {
    fn from(command: LoweredCommand) -> Self {
        Self::Dispatch(command)
    }
}

impl From<Gemm> for TapeCommand {
    fn from(gemm: Gemm) -> Self {
        Self::Gemm(gemm)
    }
}

impl TapeCommand {
    /// The dispatch it is, if it is one.
    pub fn dispatch(&self) -> Option<&LoweredCommand> {
        match self {
            Self::Dispatch(c) => Some(c),
            Self::Gemm(_) => None,
        }
    }

    /// The kernel it dispatches; `None` for a GEMM, whose kernel the worker picks.
    pub fn kernel(&self) -> Option<KernelId> {
        self.dispatch().map(|c| c.kernel)
    }

    /// What its dispatch runs, as a baked step names it.
    pub fn step_kernel(&self) -> StepKernel {
        match self {
            Self::Gemm(_) => StepKernel::Gemm,
            Self::Dispatch(c) => StepKernel::Kernel(c.kernel),
        }
    }

    /// Every buffer it binds, at the index it binds it: a dispatch's list, a GEMM's
    /// [`Gemm::bindings`].
    pub fn bindings(&self) -> impl Iterator<Item = Binding> + Clone + use<> {
        let (listed, gemm): (&'static [Binding], _) = match *self {
            Self::Dispatch(c) => (c.bindings, None),
            Self::Gemm(g) => (&[], Some(g.bindings())),
        };
        listed.iter().copied().chain(gemm.into_iter().flatten())
    }

    /// A dispatch's [`LoweredCommand::seq_scope`]. A GEMM reads and writes every sequence's
    /// rows: an [`Activation`] is an arena slot or the MoE scratch, never a one-sequence buffer.
    pub fn seq_scope(&self) -> SeqScope {
        match self {
            Self::Dispatch(c) => c.seq_scope(),
            Self::Gemm(_) => SeqScope::AllRows,
        }
    }

    /// This command in loop iteration `by`: every layer it names, advanced.
    pub fn bump_layer(self, by: u32) -> Self {
        match self {
            Self::Dispatch(mut c) => {
                c.bindings = baked(c.bindings.iter().map(|b| b.bump_layer(by)).collect());
                Self::Dispatch(c)
            }
            Self::Gemm(g) => Self::Gemm(g.bump_layer(by)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct LoweredCommand {
    pub kernel: KernelId,
    /// The shader library the kernel symbol lives in (`shaders/<library>.metal`; a baked one,
    /// [`crate::aot::baked_library`], compiles per command).
    pub library: &'static str,
    /// MSL `kernel void` symbol the pipeline binds.
    pub function: &'static str,
    /// `[[function_constant(N)]]` bag the pipeline specializes on.
    /// Pre-baked at lowering time from `W::*` + bucket_m so the worker
    /// never reaches back into `CanonicalParams`. Empty is valid
    /// (e.g. `Add`, `ScalarMul`).
    pub constants: &'static [ConstantValue],
    pub dispatch: DispatchShape,
    pub bindings: &'static [Binding],
}

impl LoweredCommand {
    /// Construct from a [`MetalKernel`] ZST. The trait carries
    /// `LIBRARY`, `FUNCTION`, and `KERNEL_ID` so the trio can't drift
    /// out of sync. The typed Constants / BindingSet structs from
    /// Phases 2 and 3 lower to the existing `Vec` wire formats via
    /// `Into`.
    ///
    /// Use this for kernels whose symbol name is a single `&'static
    /// str` — attention, etc. Kernels whose symbol is composed at
    /// lowering time (qmv / qmm_t / synth_*) keep the struct-literal
    /// `LoweredCommand { kernel, library, function, ... }` form.
    pub fn for_kernel<K: crate::tape::kernel_identity::MetalKernel>(
        constants: K::Constants,
        bindings: K::BindingSet,
        dispatch: DispatchShape,
    ) -> Self {
        Self {
            kernel: K::KERNEL_ID,
            library: K::LIBRARY,
            function: K::FUNCTION,
            constants: baked(constants.into()),
            dispatch,
            bindings: baked(bindings.into()),
        }
    }

    /// Row zero if its kernel or any buffer it binds is.
    pub fn seq_scope(&self) -> SeqScope {
        match self
            .bindings
            .iter()
            .map(|b| b.seq_scope())
            .find(|s| *s == SeqScope::RowZero)
        {
            Some(row_zero) => row_zero,
            None => self.kernel.seq_scope(),
        }
    }
}

/// A lowered command fused with its runtime gate.
///
/// The gate rides ON the command rather than in a `Vec<Option<RuntimeGate>>`
/// running parallel to `commands`. That makes a length/contents mismatch
/// *unrepresentable*: there is no separate gate array to drop, re-initialize,
/// or let drift out of sync with the commands. `gate == None` (the common
/// case) means "always dispatch." A GEMM's gate is played like a dispatch's.
#[derive(Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GatedCommand {
    pub command: TapeCommand,
    pub gate: Option<RuntimeGate>,
}

impl GatedCommand {
    /// The dispatch it runs, if it is one.
    pub fn dispatch(&self) -> Option<&LoweredCommand> {
        self.command.dispatch()
    }

    /// This command as it appears in loop iteration `by`: every layer it names, advanced.
    pub fn with_layer_bumped(&self, by: u32) -> GatedCommand {
        if by == 0 {
            return *self;
        }
        Self {
            command: self.command.bump_layer(by),
            gate: self.gate,
        }
    }

    /// An ungated command — always dispatches (the common case).
    pub fn ungated(command: impl Into<TapeCommand>) -> Self {
        Self::gated_by(command, None)
    }

    /// Apply a gate to a command.
    pub fn gated(command: impl Into<TapeCommand>, gate: RuntimeGate) -> Self {
        Self::gated_by(command, Some(gate))
    }

    /// A command under `gate`, or always dispatched.
    pub fn gated_by(command: impl Into<TapeCommand>, gate: Option<RuntimeGate>) -> Self {
        Self {
            command: command.into(),
            gate,
        }
    }
}

impl From<LoweredCommand> for GatedCommand {
    fn from(command: LoweredCommand) -> Self {
        Self::ungated(command)
    }
}

impl From<TapeCommand> for GatedCommand {
    fn from(command: TapeCommand) -> Self {
        Self::ungated(command)
    }
}

/// A dense GEMM: `out = input @ weight^T`, its dims, the weight it reads and the activations it
/// reads and writes. The worker picks and bakes its kernel from `dims` and binds its buffers where
/// [`Gemm::bindings`] says, which is the one statement of the GEMM kernels' ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Gemm {
    pub dims: GemmDims,
    pub weight: GemmWeight,
    pub out: Activation,
    pub input: Activation,
}

/// A GEMM's weight: `which` tensor of source family `ix` at `layer`, as a
/// [`Binding::Source`] would name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GemmWeight {
    pub ix: SourceIx,
    pub which: WeightTensor,
    pub layer: LayerId,
}

/// A GEMM's input or output rows: an arena slot, or a region of the MoE scratch (a router's
/// logits, the rows it reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Activation {
    Arena { slot: u32 },
    MoeScratch { byte_offset: u32 },
}

impl Activation {
    /// This buffer as a binding at `binding_index`.
    pub const fn at(self, binding_index: u8) -> Binding {
        match self {
            Self::Arena { slot } => Binding::ArenaSlot {
                slot,
                binding_index,
            },
            Self::MoeScratch { byte_offset } => Binding::MoeScratch {
                binding_index,
                byte_offset,
            },
        }
    }
}

/// Where every GEMM kernel takes its output.
pub const GEMM_OUT_BINDING: u8 = 0;
/// Where every GEMM kernel takes its input.
pub const GEMM_IN_BINDING: u8 = 1;
/// Where every GEMM kernel takes its weight.
pub const GEMM_WEIGHT_BINDING: u8 = 2;

/// A [`Gemm`] as a command table holds it: its dims and the weight family it reads, at no layer
/// (each GEMM's [`GemmAt`] holds the layer, and its activations).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GemmEntry {
    pub dims: GemmDims,
    pub ix: SourceIx,
    pub which: WeightTensor,
}

impl GemmEntry {
    /// The GEMM of this entry's weight at `layer`, over `operands`.
    pub fn at(self, layer: LayerId, operands: GemmOperands) -> Gemm {
        let Self { dims, ix, which } = self;
        let GemmOperands { out, input } = operands;
        Gemm {
            dims,
            weight: GemmWeight { ix, which, layer },
            out,
            input,
        }
    }
}

impl Gemm {
    /// The buffers it binds: its output at [`GEMM_OUT_BINDING`], its input at
    /// [`GEMM_IN_BINDING`] and its weight at [`GEMM_WEIGHT_BINDING`].
    pub const fn bindings(self) -> [Binding; 3] {
        let GemmWeight { ix, which, layer } = self.weight;
        [
            self.out.at(GEMM_OUT_BINDING),
            self.input.at(GEMM_IN_BINDING),
            Binding::Source {
                ix,
                which,
                layer,
                binding_index: GEMM_WEIGHT_BINDING,
            },
        ]
    }

    /// This GEMM in loop iteration `by`: its weight's layer advanced.
    pub fn bump_layer(self, by: u32) -> Self {
        let GemmWeight { ix, which, layer } = self.weight;
        Self {
            weight: GemmWeight {
                ix,
                which,
                layer: layer.advance(by),
            },
            ..self
        }
    }

    /// Its table entry: its dims and weight family.
    pub fn entry(self) -> GemmEntry {
        let GemmWeight { ix, which, .. } = self.weight;
        GemmEntry {
            dims: self.dims,
            ix,
            which,
        }
    }

    /// Its activations, as its table holds them.
    pub fn operands(self) -> GemmOperands {
        GemmOperands {
            out: self.out,
            input: self.input,
        }
    }
}

/// A [`Gemm`]'s dimensions.
///
/// `out = in @ weight^T` for the canonical row-major Linear layer:
/// `in: [m, k]`, `weight: [n, k]`, `out: [m, n]`. Future quantized
/// or transposed variants get sibling structs once they land.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GemmDims {
    /// Rows of the activation / output (= bucket_m).
    pub m: u32,
    /// Output columns (= weight rows; from `Instruction::Gemm`'s `n`).
    pub n: u32,
    /// Inner dimension (= weight columns = activation columns).
    pub k: u32,
}

impl LayerId {
    /// This layer, `by` iterations further into a re-rolled layer loop.
    pub const fn advance(self, by: u32) -> Self {
        Self(self.0 + by)
    }
}

impl RuntimeBindingKind {
    /// Advance every layer this binding names by `by` loop iterations.
    ///
    /// ⛔ EXHAUSTIVE, NEVER `_`. A new layer-bearing variant that fell into a wildcard would
    /// keep iteration 0's layer on every iteration — the whole model would run on layer 0's KV
    /// cache and norms and still produce plausible-looking tokens. E0004 here instead.
    pub fn bump_layer(self, by: u32) -> Self {
        match self {
            Self::SlotMapping { layer } => Self::SlotMapping {
                layer: layer.advance(by),
            },
            Self::BlockTable { layer } => Self::BlockTable {
                layer: layer.advance(by),
            },
            Self::KvCacheK { layer } => Self::KvCacheK {
                layer: layer.advance(by),
            },
            Self::KvCacheV { layer } => Self::KvCacheV {
                layer: layer.advance(by),
            },
            Self::BlockUnrotatedFlags { layer } => Self::BlockUnrotatedFlags {
                layer: layer.advance(by),
            },
            Self::GdnConvState { layer } => Self::GdnConvState {
                layer: layer.advance(by),
            },
            Self::GdnSsmState { layer } => Self::GdnSsmState {
                layer: layer.advance(by),
            },
            Self::GdnConvLanes { layer } => Self::GdnConvLanes {
                layer: layer.advance(by),
            },
            Self::GdnSsmLanes { layer } => Self::GdnSsmLanes {
                layer: layer.advance(by),
            },
            Self::KvCodesK { layer } => Self::KvCodesK {
                layer: layer.advance(by),
            },
            Self::KvCodesV { layer } => Self::KvCodesV {
                layer: layer.advance(by),
            },
            Self::KvScalesK { layer } => Self::KvScalesK {
                layer: layer.advance(by),
            },
            Self::KvScalesV { layer } => Self::KvScalesV {
                layer: layer.advance(by),
            },
            Self::DraftRingKeys { layer } => Self::DraftRingKeys {
                layer: layer.advance(by),
            },
            Self::DraftRingValues { layer } => Self::DraftRingValues {
                layer: layer.advance(by),
            },
            Self::DraftCapture
            | Self::DraftRingSlots
            | Self::DraftWindow
            | Self::DraftRetained
            | Self::DraftLaneParams
            | Self::DraftOutputs(_)
            | Self::InputIds
            | Self::Positions
            | Self::CuSeqlensQ
            | Self::SeqUsedK
            | Self::SpanIds
            | Self::NumTokensU32
            | Self::NumSampleRowsU32
            | Self::SampleIndices
            | Self::GdnStateIndices
            | Self::GdnIsFresh
            | Self::VisionRopeFreqs
            | Self::Pixels
            | Self::VisionPosEmbeds
            | Self::TargetHidden
            | Self::MmEmbeds
            | Self::MmDstRows
            | Self::MropeCosSin
            | Self::VisionCuSeqlensFull
            | Self::VisionCuSeqlensWindow
            | Self::VisionWindowIndex
            | Self::VisionReverseIndices
            | Self::VisionPositionIds => self,
        }
    }
}

impl Binding {
    /// The buffer index it binds at.
    pub const fn index(self) -> u8 {
        match self {
            Self::ArenaSlot { binding_index, .. }
            | Self::Source { binding_index, .. }
            | Self::Runtime { binding_index, .. }
            | Self::Scratch { binding_index }
            | Self::RopedKScratch { binding_index }
            | Self::MoeScratch { binding_index, .. } => binding_index,
        }
    }

    /// The same buffer, bound at `index`.
    pub const fn at(self, index: u8) -> Self {
        let binding_index = index;
        match self {
            Self::ArenaSlot { slot, .. } => Self::ArenaSlot {
                slot,
                binding_index,
            },
            Self::Source {
                ix, which, layer, ..
            } => Self::Source {
                ix,
                which,
                layer,
                binding_index,
            },
            Self::Runtime { kind, .. } => Self::Runtime {
                kind,
                binding_index,
            },
            Self::Scratch { .. } => Self::Scratch { binding_index },
            Self::RopedKScratch { .. } => Self::RopedKScratch { binding_index },
            Self::MoeScratch { byte_offset, .. } => Self::MoeScratch {
                binding_index,
                byte_offset,
            },
        }
    }

    /// Advance every layer this binding names by `by` loop iterations.
    pub fn bump_layer(self, by: u32) -> Self {
        match self {
            Self::Source {
                ix,
                which,
                layer,
                binding_index,
            } => Self::Source {
                ix,
                which,
                layer: layer.advance(by),
                binding_index,
            },
            Self::Runtime {
                kind,
                binding_index,
            } => Self::Runtime {
                kind: kind.bump_layer(by),
                binding_index,
            },
            Self::ArenaSlot { .. }
            | Self::Scratch { .. }
            | Self::RopedKScratch { .. }
            | Self::MoeScratch { .. } => self,
        }
    }

    /// The rope-once scratch holds one sequence's keys.
    pub const fn seq_scope(self) -> SeqScope {
        match self {
            Self::RopedKScratch { .. } => SeqScope::RowZero,
            Self::ArenaSlot { .. }
            | Self::Source { .. }
            | Self::Runtime { .. }
            | Self::Scratch { .. }
            | Self::MoeScratch { .. } => SeqScope::AllRows,
        }
    }
}

/// ⭐ THE LAYER LOOP, KEPT IN THE BAKED TAPE INSTEAD OF UNROLLED INTO IT.
///
/// `commands[start .. start + period]` is ONE copy of the body; it runs `iters` times, and the
/// only thing that differs between iterations is the layer — `lower_one`'s `layer_offset` is
/// used in exactly one pattern, `LayerId(literal + layer_offset)`, and a weight's source family
/// is the same every iteration (the roll proof checks it). So iteration `i` is the baked
/// body with every [`LayerId`] advanced by `i`, which is what [`Binding::bump_layer`] does.
///
/// Unrolling at bake time is what made the emitted tape enormous: five llama configs came to
/// 14.3M lines of `const` struct literals, 328k of them `LayerId`s, and rustc's single-threaded
/// front end spent ~46s on the file. The loop was already found — `apply_loop_compression`
/// hands the lowering an `Instruction::Loop` — and the lowering then expanded it right back out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct TapeLoop {
    /// First command of the body, in `commands`.
    pub start: u32,
    /// Body length in commands.
    pub period: u32,
    /// Total iterations, including the baked one.
    pub iters: u32,
    /// How far the LAYER advances per iteration.
    ///
    /// ⛔ NOT ALWAYS 1, AND ASSUMING SO SILENTLY MIS-ROLLS A MODEL. A one-layer body advances
    /// the layer by one, which was every model until gemma-4: its layers run `SSSSSG` — five
    /// sliding-window, one global — so the repeating unit is a SIX-layer cell and iteration `i`
    /// begins at layer `6i`. The commands are periodic; the layer numbering is not.
    pub layer_stride: u32,
}

/// What a scratch buffer a tape binds holds: one buffer a worker of each kind some tape needs.
/// The last two scale with the KV cap rung ([`RungScratch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchKind {
    /// Split-K partial sums, reduced by the next command.
    SplitK,
    /// MoE routing and expert rows, and the int8 decode split's partials.
    Moe,
    /// The rope-once pre-roped K.
    RopedK,
}

impl ScratchKind {
    pub const ALL: [Self; 3] = [Self::SplitK, Self::Moe, Self::RopedK];

    /// What a worker's buffer of this kind is called in an allocation failure.
    pub const fn what(self) -> &'static str {
        match self {
            Self::SplitK => "splitk scratch",
            Self::Moe => "moe scratch",
            Self::RopedK => "roped-K scratch",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::SplitK => 0,
            Self::Moe => 1,
            Self::RopedK => 2,
        }
    }
}

/// One `T` per [`ScratchKind`], indexed by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerScratch<T>([T; 3]);

impl<T> PerScratch<T> {
    pub fn from_fn(mut f: impl FnMut(ScratchKind) -> T) -> Self {
        Self(ScratchKind::ALL.map(&mut f))
    }

    /// [`Self::from_fn`] for a fallible `f`: the first kind's error.
    pub fn try_from_fn<E>(mut f: impl FnMut(ScratchKind) -> Result<T, E>) -> Result<Self, E> {
        let [a, b, c] = ScratchKind::ALL.map(&mut f);
        Ok(Self([a?, b?, c?]))
    }

    pub fn map<U>(self, f: impl FnMut(T) -> U) -> PerScratch<U> {
        PerScratch(self.0.map(f))
    }

    /// Each kind with its value.
    pub fn iter(&self) -> impl Iterator<Item = (ScratchKind, &T)> {
        ScratchKind::ALL.into_iter().zip(&self.0)
    }
}

impl<T> std::ops::Index<ScratchKind> for PerScratch<T> {
    type Output = T;
    fn index(&self, kind: ScratchKind) -> &T {
        &self.0[kind.index()]
    }
}

impl LoweredMetalTape {
    /// The tape's commands with the layer loop played out: prologue, then the body once per
    /// iteration with every `LayerId` advanced, then the tail.
    ///
    /// ⭐ THIS IS WHERE THE UNROLL MOVED TO. It used to happen at BAKE time, so the emitted
    /// `const` carried one materialised copy of the body per layer — 14.3M lines of struct
    /// literals for five llama configs, and rustc's single-threaded front end sitting on the
    /// file for ~46s. Doing it here costs one `Vec` per bucket at load.
    ///
    /// Exact because the only per-iteration input to the lowering is `layer_offset`, consumed
    /// in exactly one pattern (`LayerId(literal + layer_offset)`); a weight's source family
    /// does not vary.
    /// The bytes of each scratch buffer the tape binds ([`ScratchKind`]), the MoE scratch holding
    /// the decode split's partials for the rows its steps bring, of at most `decode_rows` a decode
    /// step brings (`None`: every row) — [`DecodePartials::bytes`].
    pub fn scratch_bytes(&self, decode_rows: Option<DecodeRows>) -> PerScratch<u32> {
        let partials = self.decode_partials.bytes(self.bucket_m, decode_rows);
        PerScratch::from_fn(|kind| match kind {
            ScratchKind::SplitK => self.splitk_scratch_bytes,
            ScratchKind::Moe => self.moe_scratch_bytes.max(partials),
            ScratchKind::RopedK => self.roped_k_scratch_bytes,
        })
    }

    /// The rows the logits buffer holds when no step samples more than `sampled` rows (`None`:
    /// every row of the bucket) — the bucket's rows at most ([`LogitsRows`]). A tiled grid bakes
    /// `⌈bucket_m / tile⌉` threadgroups and runs [`scaled_groups`] of them, each writing a whole
    /// tile; at most the bucket's rows, which its kernel clamps to.
    pub fn logits_slot_rows(&self, sampled: Option<DecodeRows>) -> u32 {
        match (self.logits_rows, sampled) {
            (LogitsRows::Sampled { tile }, Some(rows)) => {
                let (bucket_m, tile) = (u64::from(self.bucket_m), u64::from(tile.get()));
                let groups =
                    scaled_groups(bucket_m.div_ceil(tile), u64::from(rows.get()), bucket_m);
                (groups.saturating_mul(tile)).min(bucket_m) as u32
            }
            (LogitsRows::Bucket, _) | (_, None) => self.bucket_m,
        }
    }

    /// What a step sampling `sampled` rows writes of the logits past the buffer `decode_rows`
    /// sizes (`None`: the buffer holds it). A command over every row of a step that samples each
    /// writes whole tiles of them, so the step writes what a buffer for `sampled` rows holds
    /// ([`Self::logits_slot_rows`] at them) — more than `sampled` where the bucket's rows are no
    /// whole number of tiles, and more than the buffer when `sampled` passes `decode_rows`.
    pub fn logits_overflow(
        &self,
        decode_rows: Option<DecodeRows>,
        sampled: crate::tape::ids::SampledRowCount,
    ) -> Option<LogitsOverflow> {
        let holds = self.logits_slot_rows(decode_rows);
        let writes = self.logits_slot_rows(Some(DecodeRows(sampled.get())));
        (writes > holds).then_some(LogitsOverflow { writes, holds })
    }

    pub fn commands_expanded(&self) -> Vec<GatedCommand> {
        let mut out = Vec::with_capacity(self.commands.len());
        let cmds = self.commands;
        Self::walk(self.loops, 0..cmds.len(), 0, &mut |pos, off| {
            out.push(cmds.get(pos).with_layer_bumped(off))
        });
        out
    }

    /// `barrier_before`, expanded in lockstep with [`Self::commands_expanded`].
    ///
    /// The body is byte-equivalent across iterations apart from the layer, so every iteration
    /// fences exactly as the baked one does — the same walk, reading the fence at each baked
    /// position instead of the command.
    pub fn barriers_expanded(&self) -> Vec<Fence> {
        let mut out = Vec::with_capacity(self.barrier_before.len());
        let flags = self.barrier_before;
        Self::walk(self.loops, 0..self.commands.len(), 0, &mut |pos, _| {
            out.push(flags.get(pos).copied().unwrap_or(Fence::Coherent))
        });
        out
    }

    /// `live`, expanded in lockstep with [`Self::commands_expanded`]: every iteration of a loop's
    /// body runs whole. A command past the mask runs in every play.
    pub fn live_expanded(&self) -> Vec<PlayLive> {
        let mut out = Vec::with_capacity(self.commands.len());
        let live = self.live;
        Self::walk(self.loops, 0..self.commands.len(), 0, &mut |pos, _| {
            out.push(live.get(pos).copied().unwrap_or(PlayLive::EVERY))
        });
        out
    }

    /// THE ONE WALK. Emitted rows, in order, each with the layer offset every enclosing loop
    /// contributes. Loops are outermost-first and nest by containment of `[start, start+period)`.
    fn walk(
        loops: &[TapeLoop],
        range: std::ops::Range<usize>,
        base: u32,
        f: &mut impl FnMut(usize, u32),
    ) {
        let mut pos = range.start;
        while pos < range.end {
            match loops.iter().enumerate().find(|(_, l)| {
                l.start as usize == pos && (l.start + l.period) as usize <= range.end
            }) {
                Some((i, l)) => {
                    let body = pos..pos + l.period as usize;
                    for it in 0..l.iters {
                        Self::walk(&loops[i + 1..], body.clone(), base + it * l.layer_stride, f);
                    }
                    pos = body.end;
                }
                None => {
                    f(pos, base);
                    pos += 1;
                }
            }
        }
    }
}

/// The rows of the logits buffer a tape's commands write. A forward leaves the logits of the rows
/// its step samples at the buffer's front, in order; what else it writes bounds the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum LogitsRows {
    /// The lm_head runs every row of a step and moves the sampled rows' logits to the front: the
    /// buffer holds the bucket's rows.
    Bucket,
    /// Every command over the logits writes the step's sampled rows in whole `tile`s — the sampled
    /// matvec and the logit tail one a row, the matmul over every row of a step that samples each
    /// its own tile: the buffer holds the most rows a step samples, so tiled.
    Sampled { tile: RowTile },
}

/// The int8 decode split's partials a tape's steps write at the MoE scratch's front: a row's
/// bytes, for the rows the steps that run the split bring ([`LoweredMetalTape::scratch_bytes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct DecodePartials {
    /// One row's (`num_q_heads * splits * (2 + head_dim)` f32s); zero without the split.
    pub row_bytes: u32,
    pub steps: SplitSteps,
}

/// The steps a tape's int8 decode split runs on, as its gate admits them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub enum SplitSteps {
    /// Decode steps alone ([`RuntimeGate::OnlyIfDecodeStep`]): a row a sequence, at most the
    /// device's decode rows.
    #[default]
    Decode,
    /// Every step: a verify-sized bucket's packed-store attention, which a prefill of no more
    /// tokens than its rows runs too, a row a token — the bucket's every row.
    Every,
}

impl SplitSteps {
    /// The steps a split command gated by `gate` runs on.
    pub fn of(gate: Option<RuntimeGate>) -> Self {
        fn decode_only(gate: RuntimeGate) -> bool {
            match gate {
                RuntimeGate::OnlyIfDecodeStep => true,
                RuntimeGate::All(gates) => gates.iter().any(|&g| decode_only(g)),
                RuntimeGate::Any(gates) => gates.iter().all(|&g| decode_only(g)),
                _ => false,
            }
        }
        match gate.is_some_and(decode_only) {
            true => Self::Decode,
            false => Self::Every,
        }
    }
}

impl DecodePartials {
    /// One buffer for both: the wider row, on the steps either runs on.
    pub fn max(self, other: Self) -> Self {
        Self {
            row_bytes: self.row_bytes.max(other.row_bytes),
            steps: self.steps.max(other.steps),
        }
    }

    /// The partials' bytes in a bucket of `bucket_m` rows whose decode steps bring at most
    /// `decode_rows` (`None`: every row).
    pub fn bytes(self, bucket_m: u32, decode_rows: Option<DecodeRows>) -> u32 {
        let rows = match (self.steps, decode_rows) {
            (SplitSteps::Decode, Some(rows)) => rows.get().min(bucket_m),
            (SplitSteps::Every, _) | (_, None) => bucket_m,
        };
        self.row_bytes.saturating_mul(rows)
    }
}

/// Logits rows a step writes (`writes`) past the rows its bucket's buffer holds (`holds`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogitsOverflow {
    pub writes: u32,
    pub holds: u32,
}

/// The rows one threadgroup of a command over the logits writes along its row axis: the tile of
/// the kernel ([`KernelId::row_tile`]), never zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub enum RowTile {
    /// A row a threadgroup: the sampled rows' matvec and logit tail, their grid SET to the rows.
    Row,
    /// 32: `qmm_t` (`BM`) and the W4A8 GEMM (`W4A8_TILE_ROWS`).
    Rows32,
    /// 64: the NAX `qmm_t` (`BM`).
    Rows64,
}

impl RowTile {
    pub const fn get(self) -> u32 {
        match self {
            Self::Row => 1,
            Self::Rows32 => 32,
            Self::Rows64 => 64,
        }
    }
}

// The W4A8 GEMM's row of the kernel table tiles the logits by that GEMM's own rows.
const _: () = assert!(matches!(
    KernelId::AffineQmmW4a8.row_tile(),
    Some(t) if t.get() == crate::quantized::W4A8_TILE_ROWS
));

/// The threadgroups a grid axis of `baseline` of them, baked for `bucket_m` rows, runs at `live`
/// rows: `⌈baseline · live / bucket_m⌉`, `live` capped at the bucket — the scaling the worker
/// dispatches with ([`MScaling`]), and so the rows a tiled command writes.
pub fn scaled_groups(baseline: u64, live: u64, bucket_m: u64) -> u64 {
    let bucket_m = bucket_m.max(1);
    baseline
        .saturating_mul(live.min(bucket_m))
        .div_ceil(bucket_m)
}

/// One bucket's lowered tape — the input the `MetalWorker` walks at
/// init time to record its per-bucket dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct LoweredMetalTape {
    /// Bucket M (number of tokens this tape was specialized for).
    /// Used by the worker to pick the right specialized pipeline
    /// (Phase 5.B) and the right runtime-buffer shapes.
    pub bucket_m: u32,
    /// Number of arena slots the tape references (post-coloring tile
    /// count). The worker allocates exactly this many arena buffers
    /// per shape class.
    pub num_arena_slots: u32,
    /// The tape's commands, positions in a command table ([`baked_commands`]; a baked model's tapes
    /// share one).
    pub commands: TapeCommands,
    /// The fence before each command (`None`/`Ordered`/`Coherent` — see
    /// [`Fence`]), mirroring `commands.len()`. Sourced from the macro-emitted
    /// `MetalBucketSpec::{backbone,lm_head}_barriers` slice (one fence per
    /// `Instruction`) and expanded through loop
    /// unrolling — the macro's loop-compression body has the same
    /// hazard pattern across iterations (byte-equivalence is the
    /// compression precondition), so iteration N's body row i
    /// reuses iteration 0's fence at the same position. The bake
    /// pass propagates this into `Mtl4Step.barrier_before`; the
    /// runtime never re-derives the analysis.
    pub barrier_before: &'static [Fence],
    /// The layer loops the bake kept ROLLED, OUTERMOST FIRST: `commands[start..start+period]`
    /// is one body copy that runs `iters` times, iteration `i` being that body with every
    /// `LayerId` advanced by `i * layer_stride` ([`Binding::bump_layer`]). Empty = straight-line.
    ///
    /// ⛔ A LIST BECAUSE LOOPS NEST. gemma-4's repeating unit is a six-layer `SSSSSG` cell, and
    /// the five sliding layers inside it are themselves a loop — so a row's layer is the SUM of
    /// every enclosing loop's contribution. A single `Option` could hold one or the other.
    pub loops: &'static [TapeLoop],
    /// Byte size of the shared SplitK scratch buffer the worker
    /// allocates if any `Instruction::AffineQmm` in this tape was
    /// lowered to the SplitK two-command form. Computed as
    /// `max(split_k * bucket_m * N * elem_size)` across all such
    /// instructions. Zero when no AffineQmm picked SplitK (in which
    /// case `Binding::Scratch` never appears and the worker skips
    /// the buffer allocation).
    pub splitk_scratch_bytes: u32,
    /// Byte size of the shared MoE scratch buffer the worker allocates
    /// if any `Instruction::{FusedMoe, SharedFusedMoe}` in this tape
    /// was lowered. The lowering pass packs router_logits / sorted_inds
    /// / topk_inds / topk_scores / gate_out / up_out / down_out (and
    /// shared-expert intermediates when present) into a single buffer
    /// region, each 256-byte aligned. Computed as the max
    /// per-MoE-block scratch footprint across all `I::FusedMoe` /
    /// `I::SharedFusedMoe` lowerings in this tape (MoE blocks within
    /// one bucket execute serially through the dispatch, so they can share
    /// scratch). Zero when no MoE instruction was lowered.
    pub moe_scratch_bytes: u32,
    /// The int8 decode split's partials at the MoE scratch's front: a decode-gated split's
    /// for the rows a decode step can bring, an every-step one's — a verify-sized bucket's, which
    /// a short prefill runs too — for the bucket's every row ([`Self::scratch_bytes`]).
    pub decode_partials: DecodePartials,
    /// Byte size of the shared roped-K scratch buffer the worker
    /// allocates if any spans rope-on-read NAX prefill (`KernelId::
    /// RopeOnceNax` + `Binding::RopedKScratch`) was lowered. Computed as
    /// `max(num_pages * num_kv_heads * BLOCK_SIZE * head_dim * elem_size)`
    /// across all such attention layers (one buffer, overwritten per
    /// layer — the cache, not the scratch, is the persistent artifact).
    /// Zero when no NAX spans prefill was lowered (the binding never
    /// appears and the worker skips the allocation).
    pub roped_k_scratch_bytes: u32,
    /// The rows of the logits buffer (the terminal slot) the tape's commands write: what the
    /// buffer holds beyond the rows a step samples ([`Self::logits_slot_rows`]).
    pub logits_rows: LogitsRows,
    /// Per command, the plays of its forward short of the whole that play it ([`PlayLive`]).
    pub live: &'static [PlayLive],
}

/// The plays of its forward a command runs in besides the whole forward
/// ([`crate::interpreter::metal::ForwardReads`]), from the metal compiler's liveness walks over
/// the rows: what a play's reads need.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct PlayLive {
    /// What a KV or recurrent-state write needs (`ForwardReads::CacheWrites`). Off for the
    /// lm_head, the attention and MLP past a model's last KV writer, and a projection only they
    /// read (the Q a rope append rotates beside the K and V it writes); on for every cache write.
    pub cache_writes: bool,
    /// What the forward's result needs (`ForwardReads::Result`).
    pub result: bool,
    /// What rebuilding a DFlash2 drafter's rings from its context window needs
    /// (`ForwardReads::Rebuild`): the window's load and the ring writers after it, never the
    /// commit's rows before its window.
    pub rebuild: bool,
    /// The lm_head half alone (`ForwardReads::LmHead`): the result matmul and the sampled rows
    /// around it, over the final hidden states the bucket's backbone slot holds — a prompt's rows
    /// scored for `prompt_logprobs`, a tile at a time, after its prefill. Off for every backbone
    /// command.
    pub lm_head: bool,
}

impl PlayLive {
    /// A command every play runs.
    pub const EVERY: Self = Self {
        cache_writes: true,
        result: true,
        rebuild: true,
        lm_head: true,
    };

    /// Whether a forward its caller reads `reads` of plays the command.
    pub fn plays(self, reads: crate::interpreter::metal::ForwardReads) -> bool {
        use crate::interpreter::metal::ForwardReads as R;
        match reads {
            // Every command but a rebuild's own: the window's load, which a whole forward's
            // commit has the exact rows of.
            R::Outputs => self.cache_writes || self.result || !self.rebuild,
            R::CacheWrites => self.cache_writes,
            R::Result => self.result,
            R::Rebuild => self.rebuild,
            R::LmHead => self.lm_head,
        }
    }

    /// Whichever plays either runs in.
    pub fn or(self, other: Self) -> Self {
        Self {
            cache_writes: self.cache_writes || other.cache_writes,
            result: self.result || other.result,
            rebuild: self.rebuild || other.rebuild,
            lm_head: self.lm_head || other.lm_head,
        }
    }
}

/// The group of a model's facts ([`scratchy_ir::model_facts::ModelFacts`]) a step reads and the
/// model lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lacked {
    /// A decoder's attention.
    Attention,
    /// The sliding layers' window.
    SlidingWindow,
    /// A vision tower.
    Vision,
    /// Gated-DeltaNet layers.
    Gdn,
    /// A DFlash2 drafter's geometry.
    Drafter,
    /// A feed-forward's inner width.
    Intermediate,
    /// An lm_head's vocabulary.
    Vocab,
    /// The final logits' soft cap.
    FinalSoftcap,
    /// The target a head reads.
    Target,
    /// A multi-head latent attention's cached rows.
    Latent,
    /// A roped attention's rotary facts, in a lane pairing its kernels take.
    Rope,
}

/// Errors produced by the lowering pass. Every step kind lowers (the
/// match over `MetalStep` is exhaustive), so these are malformed tapes.
#[derive(Debug)]
pub enum LoweringError {
    /// A step reads a group of facts its model lacks: the tape and the model's facts disagree
    /// about what the model is.
    ModelLacks(Lacked),
    /// A `StepRow::Loop` whose body overran the step tape: the body
    /// extended past the end of the slice.
    /// Indicates malformed codegen — every tape the macro produces
    /// has been validated by the time it reaches lowering.
    MalformedLoop {
        index: usize,
        count: u32,
        body_len: u32,
        remaining: usize,
    },
    /// A step at tape index `index` binds the `slot`-th `kind` weight of its site, and its
    /// site holds no such source — the step records and the opcode lowering disagree.
    NoSource {
        index: usize,
        kind: scratchy_subtile::handoff::WeightKind,
        slot: u32,
    },
    /// A rope-on-read attention binds its layer class's rotary table, and the model has none.
    NoRotaryTable { index: usize },
    /// A gated row whose realization already gates its commands: one command, two gates.
    DoubleGate { index: usize },
    /// A command at tape index `index` writes a cache — KV, a recurrent state — and the row it
    /// lowers from is not one a cache-only forward runs: the liveness walk and the lowering
    /// disagree on what writes a cache.
    CacheWriterSkipped { index: usize },
    /// A command computes batch row 0 only ([`SeqScope::RowZero`]) and its
    /// step has no per-row twin re-roping span blocks, so some step with
    /// several sequences would run no attention, or row 0's for every sequence.
    RowZeroWithoutPerRowTwin { index: usize, kernel: KernelId },
    /// The model's KV codec is int8, but its backbone binds the KV cache without compressing any
    /// of it: the factory would provision stores nothing writes, and the worker would stop
    /// growing a pool the tape reads.
    Int8CompressesNothing,
    /// A one-row fold — a gated matvec, a matmul's ends in the matmul band, a decode attention
    /// running its KV writer — in a bucket of `bucket_m` rows: its kernel computes one row, and
    /// the fold applies to that bucket only.
    OneRowFold { bucket_m: u32 },
    /// A decode attention running its KV writer whose writer or attention lowered to other than
    /// one command, or whose writer binds a buffer the fused command has no place for.
    RopedAttentionShape { index: usize },
    /// A row program's instruction names a weight it holds no layer for.
    RowProgramWeight,
    /// An expert combine with ends in a bake that does not gather: only the gathered command
    /// computes them.
    CombineEndsUngathered,
    /// Rows a MoE step normalizes as it loads them (`MoeRows::Normed`) where its command cannot:
    /// only the gathered expert matvecs and the router's logits normalize their rows.
    NormedRowsUnread,
    /// A scratch buffer the KV cap rung `block_cap` sizes exceeds the 32-bit byte sizes and
    /// offsets its kernels bind: the rung cannot exist for this tape.
    ScratchTooLarge {
        scratch: RungScratch,
        block_cap: MaxBlocksPerSeq,
    },
    /// The tape lists more distinct commands than a [`CommandIx`] can index.
    TooManyCommands(TooManyCommands),
    /// A normed rope append of a head wider than `RopeAppendNormed`'s threadgroup staging holds
    /// ([`crate::tape::ids::StagedHeadDim`]).
    UnstagedHeadDim { head_dim: u32 },
    /// A GDN conv whose `kernel` taps or `drafts` drafted tokens a step its kernel's token block
    /// ([`crate::tape::ids::GdnConvBlock`]) does not cover.
    GdnConvBlockShort { kernel: u32, drafts: u32 },
    /// An MLA attention whose `latent` lanes of f32 partials, for even one simdgroup, overflow
    /// the merge's threadgroup `budget` bytes.
    MlaMergeOverflow { latent: u32, budget: u32 },
}

/// A scratch buffer whose size scales with the KV cap rung: of the [`ScratchKind`]s, the ones a
/// rung can outgrow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RungScratch {
    /// The rope-once pre-roped K.
    RopedK,
}

impl std::fmt::Display for LoweringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MlaMergeOverflow { latent, budget } => write!(
                f,
                "an MLA attention's merge holds a simdgroup's {latent} latent lanes as f32 \
                 ({} bytes), past its {budget}-byte threadgroup budget",
                4 * latent
            ),
            Self::UnstagedHeadDim { head_dim } => write!(
                f,
                "RopeAppendNormed's threadgroup staging holds a head of at most {} (got {head_dim})",
                crate::tape::ids::StagedHeadDim::MAX
            ),
            Self::GdnConvBlockShort { kernel, drafts } => write!(
                f,
                "the GDN conv's {}-token block must cover the seed window (kernel - 1 = {}) and a \
                 verify step's rows (drafts + 1 = {})",
                crate::tape::ids::GdnConvBlock::TOKENS,
                kernel.saturating_sub(1),
                drafts + 1
            ),
            Self::ModelLacks(lacked) => write!(
                f,
                "a step reads the model's {lacked:?}, and the model's facts state none"
            ),
            Self::MalformedLoop {
                index,
                count,
                body_len,
                remaining,
            } => write!(
                f,
                "lowering: malformed Loop({count}, {body_len}) at tape index {index} \
                 — body extends past tape end (only {remaining} rows remain)"
            ),
            Self::NoSource { index, kind, slot } => write!(
                f,
                "lowering: the step at tape index {index} binds {kind:?} weight #{slot} of its \
                 site, which has no such source"
            ),
            Self::NoRotaryTable { index } => write!(
                f,
                "lowering: the attention at tape index {index} re-ropes on read, and the model \
                 has no rotary table"
            ),
            Self::DoubleGate { index } => write!(
                f,
                "lowering: the row at tape index {index} is gated, and its realization gates a \
                 command of its own"
            ),
            Self::CacheWriterSkipped { index } => write!(
                f,
                "lowering: a command of the row at tape index {index} writes a cache, and a \
                 cache-only forward would skip it"
            ),
            Self::RowZeroWithoutPerRowTwin { index, kernel } => write!(
                f,
                "lowering: `{kernel:?}` at tape index {index} computes sequence 0 only, and \
                 its step has no per-row twin re-roping span blocks for steps with \
                 several sequences"
            ),
            Self::Int8CompressesNothing => f.write_str(
                "lowering: the model's KV codec is int8, but no KV writer in its \
                 backbone is one the codec compresses",
            ),
            Self::OneRowFold { bucket_m } => {
                write!(f, "lowering: a one-row fold in the {bucket_m}-row bucket")
            }
            Self::RopedAttentionShape { index } => write!(
                f,
                "lowering: step {index}'s decode attention cannot run its KV writer's command"
            ),
            Self::CombineEndsUngathered => {
                f.write_str("lowering: an expert combine's ends in a bake that does not gather")
            }
            Self::NormedRowsUnread => f.write_str(
                "lowering: a MoE step's normalized rows where its command cannot normalize them",
            ),
            Self::RowProgramWeight => f.write_str(
                "lowering: a row program instruction reads a weight it has no layer for",
            ),
            Self::TooManyCommands(TooManyCommands { distinct }) => write!(
                f,
                "lowering: the tape lists {distinct} distinct commands, more than a command \
                 index addresses"
            ),
            Self::ScratchTooLarge { scratch, block_cap } => write!(
                f,
                "lowering: the {scratch:?} scratch at KV cap rung {} exceeds the 32-bit sizes \
                 its kernels bind",
                block_cap.get()
            ),
        }
    }
}

impl std::error::Error for LoweringError {}

// ── Static-tape classing (macro-baked, load-selected) ───────────────

/// Device-generation class a baked tape variant targets. The lowering's
/// only device-profile dependence is `AppleSiliconGen` (NAX capability
/// and the M1 bf16-simdgroup slow path), so the generation classes cover
/// every chip; variants that lower identically are deduped at expansion.
/// [`M5Wide`](GenClass::M5Wide) splits the M5 generation by GPU-core
/// width, the one fact the routed fold's band rides on — it lowers under
/// every M5 fact and differs only in which step tape it bakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum GenClass {
    /// M1 family (no NAX, bf16 simdgroup emulated).
    M1,
    /// M2/M3/M4 (no NAX, native bf16 simdgroup).
    Mid,
    /// M5+ (NAX hardware MMA).
    M5,
    /// Max-scale M5 (≥ [`M5_WIDE_MIN_CORES`] GPU cores): the M5 lowering
    /// under the routed fold's wide band, whose per-threadgroup routing
    /// has the cores to hide behind.
    M5Wide,
}

impl GenClass {
    pub fn of(generation: crate::tape::targets::AppleSiliconGen) -> Self {
        use crate::tape::targets::AppleSiliconGen as G;
        match generation {
            G::M1 => GenClass::M1,
            G::M2 | G::M3 | G::M4 => GenClass::Mid,
            G::M5 => GenClass::M5,
        }
    }

    /// The class a device with `generation` and `gpu_cores` runs: the generation class, widened
    /// to [`M5Wide`](GenClass::M5Wide) when an M5 has the cores the routed fold's wide band
    /// needs. `gpu_cores` comes from the IO registry (`device::gpu_cores`) — the chip's name does
    /// not determine it.
    pub fn for_device(
        generation: crate::tape::targets::AppleSiliconGen,
        gpu_cores: crate::tape::ids::GpuCores,
    ) -> Self {
        match Self::of(generation) {
            GenClass::M5 if gpu_cores.get() >= M5_WIDE_MIN_CORES => GenClass::M5Wide,
            class => class,
        }
    }

    /// Whether this class stores MLX-affine 4-bit weight codes XOR 0x88
    /// (signed q - 8): the matrix unit's int8 x int4 lane reads them as
    /// stored (the W4A8 GEMM). The weight loader flips them on load and the
    /// lowering tells every other reader to flip them back
    /// ([`AffineCodes`](super::kernel_constants::AffineCodes)) — one fact,
    /// read by both.
    pub fn stores_affine_b4_offset8(self) -> bool {
        matches!(self, GenClass::M5 | GenClass::M5Wide)
    }
}

/// The fewest GPU cores an M5 needs before the wide class serves it: the routed fold's wide
/// band folds the routing into the expert command through the verify-sized rows, which pays
/// only where the fold's per-threadgroup routing has cores to hide behind — measured on a
/// 40-core M5 Max (PR #847: −4.1% TPOT) and lost on a 10-core base M5 (its review: +4.7%
/// verify ITL). An unmeasured chip — the 20-core M5 Pro — stays narrow until benched.
pub const M5_WIDE_MIN_CORES: u32 = 32;

/// How a tape's KV readers address the paged cache: a workload fact the caller names when it
/// picks a rung.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum KvAddressing {
    /// The readers treat each layer's chunk table entry 0 as the layer base (one buffer per
    /// layer).
    #[default]
    Direct,
    /// The readers resolve every block through the chunk table: spec-decode runs these (the
    /// direct path has an unresolved interaction with the draft's K-step chain).
    Chunked,
}

/// One baked tape rung: the full [`LoweredMetalTape`] lowered at expansion for a
/// `(generation class, KV addressing, KV cap)` point, every fact of
/// it a constant. The pool picks the rung for its device, workload and KV capacity at load —
/// selection only, no analysis, no substitution.
#[derive(Clone, Copy, PartialEq, serde::Serialize)]
pub struct ClassedTape {
    pub gen_class: GenClass,
    pub addressing: KvAddressing,
    /// The KV cap rung: the blocks per sequence the tape's block-table stride, scratch sizes and
    /// dispatches are baked for. It serves every capacity up to it.
    pub cap: MaxBlocksPerSeq,
    pub tape: LoweredMetalTape,
}

impl ClassedTape {
    /// The rung `(gen_class, addressing, cap)` of `body`, the tape its rungs share, with
    /// the roped-K scratch bytes its cap sizes.
    pub const fn rung(
        body: LoweredMetalTape,
        gen_class: GenClass,
        addressing: KvAddressing,
        cap: MaxBlocksPerSeq,
        roped_k_scratch_bytes: u32,
    ) -> Self {
        let tape = LoweredMetalTape {
            roped_k_scratch_bytes,
            ..body
        };
        Self {
            gen_class,
            addressing,
            cap,
            tape,
        }
    }
}

/// A kernel compiled at expansion with a command's constants as `constexpr`s
/// ([`crate::aot::bake`]): the library the pipeline for `(library, function, constants)` is
/// built from, with no function constants.
#[derive(Clone, Copy, PartialEq, serde::Serialize)]
pub struct BakedKernel {
    pub library: &'static str,
    pub function: &'static str,
    pub constants: &'static [ConstantValue],
    /// The metallib of the bake compile that holds the kernel, with the rest of its batch.
    pub metallib: &'static BakedMetallib,
    /// The kernel's function in `metallib`.
    pub entry: &'static str,
}

/// A bake compile's metallib as the binary holds it: one zstd frame, compressed against the
/// dictionary its build trained on every metallib it baked ([`crate::aot::pack`]). Kernels
/// specialized on different constants are near-copies of one another, so the build's metallibs
/// share most of their bytes, which the dictionary holds once.
#[derive(Clone, Copy, PartialEq, serde::Serialize)]
pub struct BakedMetallib {
    pub frame: &'static [u8],
    pub dictionary: &'static BakedDictionary,
    /// The metallib's size, decompressed.
    pub len: usize,
}

/// The dictionary a build's [`BakedMetallib`]s are compressed against, digested for decompression
/// once, on the first load of any of them.
pub struct BakedDictionary {
    pub bytes: &'static [u8],
    prepared: std::sync::OnceLock<zstd::dict::DecoderDictionary<'static>>,
}

impl BakedDictionary {
    pub const fn new(bytes: &'static [u8]) -> Self {
        Self {
            bytes,
            prepared: std::sync::OnceLock::new(),
        }
    }

    fn prepared(&self) -> &zstd::dict::DecoderDictionary<'static> {
        (self.prepared).get_or_init(|| zstd::dict::DecoderDictionary::copy(self.bytes))
    }
}

impl PartialEq for BakedDictionary {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl serde::Serialize for BakedDictionary {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.bytes.serialize(serializer)
    }
}

impl BakedMetallib {
    /// The metallib's bytes.
    pub fn decompress(&self) -> Result<Box<[u8]>, String> {
        let dictionary = self.dictionary.prepared();
        let mut decompressor = zstd::bulk::Decompressor::with_prepared_dictionary(dictionary)
            .map_err(|e| format!("baked metallib dictionary: {e}"))?;
        let bytes = decompressor
            .decompress(self.frame, self.len)
            .map_err(|e| format!("baked metallib frame: {e}"))?;
        if bytes.len() != self.len {
            return Err(format!(
                "baked metallib: {} bytes decompressed, {} baked",
                bytes.len(),
                self.len
            ));
        }
        Ok(bytes.into_boxed_slice())
    }
}
