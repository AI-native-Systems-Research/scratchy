// Copyright © 2024 Apple Inc.
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "baked.h"
#include "row_sum.h"
#include "norm_w4a8_quant.h"
using namespace metal;

/// `RmsNormConstants`, compiled in: 0 = M (uint), 1 = N/HIDDEN_SIZE (uint), 2 = EPS (float).
SCRATCHY_CONSTANT(uint,  RMSNORM_M,             0);
SCRATCHY_CONSTANT(uint,  RMSNORM_HIDDEN_SIZE,   1);
SCRATCHY_CONSTANT(float, RMSNORM_EPS,           2);
// Zero-centered (Gemma / Qwen3.5) RMSNorm: effective gain = weight + offset.
// `offset` = 1.0 for `(1 + weight)` arches, 0.0 for plain RMSNorm.
SCRATCHY_CONSTANT(float, RMSNORM_WEIGHT_OFFSET, 3);
// The threads of a row's threadgroup (`NORM_THREADS`): a constant, so a thread's elements — every
// RMSNORM_THREADS-th from its index — are a count the compiler knows, and load together.
SCRATCHY_CONSTANT(uint,  RMSNORM_THREADS,       4);
constant constexpr uint RMSNORM_PER_THREAD = (RMSNORM_HIDDEN_SIZE + RMSNORM_THREADS - 1) / RMSNORM_THREADS;
// The quantizing kernels (`rmsnorm_w4a8q_*`) only: the rows of the W4A8 scratch the norm's GEMMs
// read (`QMM_M` of the pre-pass it replaces), its chunk scales past them.
SCRATCHY_CONSTANT_OPTIONAL(uint, RMSNORM_W4A8_ROWS, 6);
// `rmsnorm_specialized_impl` only: the windows of wider rows it reads and writes (`RowWindow`) —
// each input row RMSNORM_IN_ROW lanes, its HIDDEN_SIZE lanes from lane RMSNORM_IN_AT (slots 7 / 8),
// and each output row alike (slots 9 / 10). Unset: whole HIDDEN_SIZE-lane rows.
SCRATCHY_CONSTANT_OPTIONAL(uint, RMSNORM_IN_ROW_FC, 7);
SCRATCHY_CONSTANT_OPTIONAL(uint, RMSNORM_IN_AT_FC, 8);
SCRATCHY_CONSTANT_OPTIONAL(uint, RMSNORM_OUT_ROW_FC, 9);
SCRATCHY_CONSTANT_OPTIONAL(uint, RMSNORM_OUT_AT_FC, 10);
constant constexpr uint RMSNORM_IN_ROW = RMSNORM_IN_ROW_FC_SET ? RMSNORM_IN_ROW_FC : RMSNORM_HIDDEN_SIZE;
constant constexpr uint RMSNORM_IN_AT = RMSNORM_IN_AT_FC_SET ? RMSNORM_IN_AT_FC : 0u;
constant constexpr uint RMSNORM_OUT_ROW = RMSNORM_OUT_ROW_FC_SET ? RMSNORM_OUT_ROW_FC : RMSNORM_HIDDEN_SIZE;
constant constexpr uint RMSNORM_OUT_AT = RMSNORM_OUT_AT_FC_SET ? RMSNORM_OUT_AT_FC : 0u;

// Template form (`<T_act, T_scale>`): same in-register cast pattern as
// the affine quant kernels (`shaders/quantized_*.metal`). The kernel
// reads activations through a `T_act` device pointer, the gain through
// a separate `T_scale` device pointer, and promotes both to `float`
// for the reduction. Lets the loader keep RMSNorm gains in their
// on-disk dtype (F16 for every sampled mlx-community / Llama-3.x
// checkpoint) instead of F16→BF16 truncating at load on the bf16
// stack — the same regression repair P10b applied to quant scales.
//
// Bindings (must match `interpreter::metal::lowering::lower_one` for
// `Instruction::RmsNorm`):
//   buffer(0) = output (out_slot — written)
//   buffer(1) = input  (in_slot  — read)
//   buffer(2) = weight (read; on-disk dtype)
template <typename T_act, typename T_scale>
[[kernel]] void rmsnorm_specialized_impl(
    device       T_act*   output [[buffer(0)]],
    device const T_act*   input  [[buffer(1)]],
    device const T_scale* weight [[buffer(2)]],
    uint gid     [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]]
) {
    if (gid >= RMSNORM_M) return;

    threadgroup float shared_sum[RMSNORM_THREADS];

    float vals[RMSNORM_PER_THREAD];
    float local_sum = 0.0f;
    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            vals[k] = float(input[gid * RMSNORM_IN_ROW + RMSNORM_IN_AT + i]);
            local_sum += vals[k] * vals[k];
        }
    }
    const float sum_sq = row_sum(local_sum, tid, RMSNORM_THREADS, shared_sum);

    float rms = sqrt(sum_sq / float(RMSNORM_HIDDEN_SIZE) + RMSNORM_EPS);

    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            float w = float(weight[i]) + RMSNORM_WEIGHT_OFFSET;
            output[gid * RMSNORM_OUT_ROW + RMSNORM_OUT_AT + i] = T_act((vals[k] / rms) * w);
        }
    }
}

#define INST_RMSNORM(act_tag, act_type, scale_tag, scale_type)                  \
  SCRATCHY_KERNEL(rmsnorm_##act_tag##_s_##scale_tag##_specialized,               \
                  rmsnorm_specialized_impl<act_type, scale_type>)

// Coverage: T_scale tracks on-disk gain dtype. Llama-3.x / Qwen2.5 /
// SmolLM mlx-community 4bit ship F16 RMSNorm gains; Qwen3 family ships
// BF16. Both are loaded with `take_keep_dtype` (no loader-side cast),
// so the kernel template must cover both. `W::SCALE_DTYPE` picks the
// arm at lowering time.
INST_RMSNORM(f16,  half,   f16, half)
INST_RMSNORM(bf16, bfloat, f16, half)
INST_RMSNORM(bf16, bfloat, bf16, bfloat)
INST_RMSNORM(f16,  half,   bf16, bfloat)

// Unit-gain RMSNorm — no learnable scale (gain ≡ 1, no weight buffer).
// Faithful port of mlx `RMSNormNoScale` (Gemma4 `v_norm`: V is
// rms-normalized per head before the cache write, with NO weights on
// disk). Same constants as the weighted variant minus the offset.
template <typename T_act>
[[kernel]] void rmsnorm_unit_impl(
    device       T_act* output [[buffer(0)]],
    device const T_act* input  [[buffer(1)]],
    uint gid     [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]])
{
    if (gid >= RMSNORM_M) return;

    // The same row sum as `rmsnorm_specialized_impl` — identical
    // accumulation order keeps the two norms bit-consistent.
    threadgroup float shared_sum[RMSNORM_THREADS];

    float vals[RMSNORM_PER_THREAD];
    float local_sum = 0.0f;
    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            vals[k] = float(input[gid * RMSNORM_HIDDEN_SIZE + i]);
            local_sum += vals[k] * vals[k];
        }
    }
    const float sum_sq = row_sum(local_sum, tid, RMSNORM_THREADS, shared_sum);

    float rms = sqrt(sum_sq / float(RMSNORM_HIDDEN_SIZE) + RMSNORM_EPS);
    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            output[gid * RMSNORM_HIDDEN_SIZE + i] = T_act(vals[k] / rms);
        }
    }
}

#define INST_RMSNORM_UNIT(act_tag, act_type)                                  \
  SCRATCHY_KERNEL(rmsnorm_unit_##act_tag##_specialized, rmsnorm_unit_impl<act_type>)

INST_RMSNORM_UNIT(f16,  half)
INST_RMSNORM_UNIT(bf16, bfloat)

/// `rmsnorm_specialized_impl`, and the W4A8 pre-pass over its output (`affine_w4a8_quant`) in the
/// same threadgroup: the row it stores, rounded through `T_act`, is kept in threadgroup memory and
/// quantized from there into the scratch (`norm_w4a8_quant.h`) — the same bytes the pre-pass
/// writes from the stored row. The bf16 output is still written: other consumers read it.
///
/// Bindings: `rmsnorm_specialized_impl`'s, and buffer(3) = the W4A8 scratch (written).
template <typename T_act, typename T_scale>
[[kernel]] void rmsnorm_w4a8q_impl(
    device       T_act*   output  [[buffer(0)]],
    device const T_act*   input   [[buffer(1)]],
    device const T_scale* weight  [[buffer(2)]],
    device       uchar*   scratch [[buffer(3)]],
    uint gid     [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]]
) {
    if (gid >= RMSNORM_M) return;

    threadgroup float shared_sum[RMSNORM_THREADS];
    threadgroup T_act normed[RMSNORM_HIDDEN_SIZE];

    float vals[RMSNORM_PER_THREAD];
    float local_sum = 0.0f;
    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            vals[k] = float(input[gid * RMSNORM_HIDDEN_SIZE + i]);
            local_sum += vals[k] * vals[k];
        }
    }
    const float sum_sq = row_sum(local_sum, tid, RMSNORM_THREADS, shared_sum);

    float rms = sqrt(sum_sq / float(RMSNORM_HIDDEN_SIZE) + RMSNORM_EPS);

    for (uint k = 0; k < RMSNORM_PER_THREAD; ++k) {
        const uint i = tid + k * RMSNORM_THREADS;
        if (i < RMSNORM_HIDDEN_SIZE) {
            float w = float(weight[i]) + RMSNORM_WEIGHT_OFFSET;
            const T_act y = T_act((vals[k] / rms) * w);
            output[gid * RMSNORM_HIDDEN_SIZE + i] = y;
            normed[i] = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    norm_w4a8_quant_row(normed, scratch, gid, RMSNORM_HIDDEN_SIZE, RMSNORM_W4A8_ROWS, tid,
                        RMSNORM_THREADS);
}

#define INST_RMSNORM_W4A8Q(act_tag, act_type, scale_tag, scale_type)            \
  SCRATCHY_KERNEL(rmsnorm_w4a8q_##act_tag##_s_##scale_tag##_specialized,         \
                  rmsnorm_w4a8q_impl<act_type, scale_type>)

INST_RMSNORM_W4A8Q(f16,  half,   f16, half)
INST_RMSNORM_W4A8Q(bf16, bfloat, f16, half)
INST_RMSNORM_W4A8Q(bf16, bfloat, bf16, bfloat)
INST_RMSNORM_W4A8Q(f16,  half,   bf16, bfloat)
