// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

#include <metal_stdlib>
#include "baked.h"
using namespace metal;

// ---------------------------------------------------------------------------
// argmax — greedy sampler.
//
// Input:  logits[batch, ARGMAX_VOCAB]   (half / bfloat)
// Output: token  [batch]                (uint)
//
// Dispatch: threadgroups (batch, 1, 1), threads_per_threadgroup
// (TG_SIZE, 1, 1) where TG_SIZE is a multiple of 32, at most 1024. One
// threadgroup per batch row; threads in a group cooperate over the
// vocab axis. Each thread keeps a (max_val, max_idx) running pair
// over its 4-wide strided chunks; simdgroup shuffles and one
// threadgroup round reduce the pairs to the per-row argmax.
//
// Tie-break: on equal-max values the smaller index wins, matching
// the numpy / torch `argmax` convention. Keeps results
// deterministic across thread schedule changes (e.g. different
// threadgroup sizes for the same input).
//
// Vocab can exceed `TG_SIZE` (50K-150K is typical for LLMs); each
// thread may walk many elements. The reduction takes one barrier.
//
// Bindings:
//   buffer(0) = logits  [batch, ARGMAX_VOCAB]
//   buffer(1) = output  [batch]   uint
//   buffer(2) = batch   constant uint
//   buffer(3) = next_in [batch]   uint  (dual write only)
// ---------------------------------------------------------------------------

SCRATCHY_CONSTANT(uint, ARGMAX_VOCAB, 0);

// A thread's running argmax: `v` at `i` replaces `best` at `best_i` when larger, or equal at a
// smaller index; NaN never replaces.
inline void argmax_take(thread float& best, thread uint& best_i, float v, uint i) {
    if (v > best || (v == best && i < best_i)) {
        best = v;
        best_i = i;
    }
}

// Thread `tid`'s scan of `n` elements of `row`, element `e` at id `first + e`: 4 adjacent
// elements a step.
template <typename T>
inline void argmax_scan(
    thread float& best,
    thread uint& best_i,
    device const T* row,
    uint n,
    uint first,
    uint tid,
    uint tg)
{
    for (uint base = tid * 4u; base < n; base += tg * 4u) {
        for (uint j = 0; j < 4u && base + j < n; j++) {
            argmax_take(best, best_i, float(row[base + j]), first + base + j);
        }
    }
}

// The threadgroup's argmax of its threads' scans, in thread 0: the largest value, the smallest
// index among equal ones, NaN never chosen. Simdgroups reduce with shuffles and their leaders
// through `shared_*` — one barrier, any associative order, since the comparison picks the same
// element whatever the order.
inline uint argmax_reduce(
    float best,
    uint best_i,
    uint tid,
    uint tg,
    threadgroup float* shared_max,
    threadgroup uint* shared_idx)
{
    for (ushort off = 16; off > 0; off >>= 1) {
        argmax_take(best, best_i, simd_shuffle_down(best, off), simd_shuffle_down(best_i, off));
    }
    const uint lane = tid % 32u, simd = tid / 32u, simds = (tg + 31u) / 32u;
    if (lane == 0) {
        shared_max[simd] = best;
        shared_idx[simd] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        best = -INFINITY;
        best_i = 0;
        if (lane < simds) {
            best = shared_max[lane];
            best_i = shared_idx[lane];
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            argmax_take(best, best_i, simd_shuffle_down(best, off), simd_shuffle_down(best_i, off));
        }
    }
    return best_i;
}

// The argmax of row `gid` of `logits` [batch, ARGMAX_VOCAB], in thread 0.
template <typename T>
inline uint argmax_row(
    device const T* logits,
    uint gid,
    uint tid,
    uint tg,
    threadgroup float* shared_max,
    threadgroup uint* shared_idx)
{
    float best = -INFINITY;
    uint  best_i = 0;
    argmax_scan(best, best_i, logits + uint(gid) * ARGMAX_VOCAB, ARGMAX_VOCAB, 0u, tid, tg);
    return argmax_reduce(best, best_i, tid, tg, shared_max, shared_idx);
}

// The argmax of row `gid` over two segments of one vocabulary: `prefix` [batch, ARGMAX_VOCAB]
// holds ids `0..ARGMAX_VOCAB`, `suffix` [batch, ARGMAX_SUFFIX] the ids after them — a draft head's
// vocabulary prefix and the rest of its target's.
SCRATCHY_CONSTANT_OPTIONAL(uint, ARGMAX_SUFFIX, 1);

template <typename T>
[[kernel]] void argmax_split(
    device const T*  prefix [[buffer(0)]],
    device       uint* output [[buffer(1)]],
    constant     uint& batch  [[buffer(2)]],
    device const T*  suffix [[buffer(3)]],
    uint  gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_position_in_threadgroup]],
    uint  tg  [[threads_per_threadgroup]])
{
    if (gid >= batch) return;
    threadgroup float shared_max[1024];
    threadgroup uint  shared_idx[1024];
    float best = -INFINITY;
    uint  best_i = 0;
    argmax_scan(best, best_i, prefix + gid * ARGMAX_VOCAB, ARGMAX_VOCAB, 0u, tid, tg);
    argmax_scan(best, best_i, suffix + gid * ARGMAX_SUFFIX, ARGMAX_SUFFIX, ARGMAX_VOCAB, tid, tg);
    uint v = argmax_reduce(best, best_i, tid, tg, shared_max, shared_idx);
    if (tid == 0) {
        output[gid] = v;
    }
}

template <typename T>
[[kernel]] void argmax(
    device const T*  logits [[buffer(0)]],
    device       uint* output [[buffer(1)]],
    constant     uint& batch  [[buffer(2)]],
    uint  gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_position_in_threadgroup]],
    uint  tg  [[threads_per_threadgroup]])
{
    if (gid >= batch) return;
    threadgroup float shared_max[1024];
    threadgroup uint  shared_idx[1024];
    uint v = argmax_row(logits, gid, tid, tg, shared_max, shared_idx);
    if (tid == 0) {
        output[gid] = v;
    }
}

// ---------------------------------------------------------------------------
// argmax dual write — Phase 6 primitive
//
// Same reduction as `argmax`, but writes the per-row argmax to TWO
// destination buffers. Phase 6 uses this to feed the next K-step
// iter's `input_ids` on the GPU side without a host roundtrip:
//   * `output`    — the host-visible per-iter draft buffer
//                    (read by the caller after the CB finishes)
//   * `next_in`   — the worker's `runtime.input_ids` (read by the
//                    NEXT forward dispatch in the same CB)
//
// The next forward's embed/gather kernel reads input_ids[0..num_reqs]
// from `runtime.input_ids`; since we encode argmax → next forward in
// the same compute encoder, Metal's intra-encoder data dependency on
// `next_in` serializes them correctly. No barrier needed when the
// next forward's first dispatch declares `next_in` as a read; the
// driver hazards-tracks the write→read on the same buffer.
// ---------------------------------------------------------------------------
template <typename T>
[[kernel]] void argmax_dual_write(
    device const T*  logits  [[buffer(0)]],
    device       uint* output  [[buffer(1)]],
    constant     uint& batch   [[buffer(2)]],
    device       uint* next_in [[buffer(3)]],
    uint  gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_position_in_threadgroup]],
    uint  tg  [[threads_per_threadgroup]])
{
    if (gid >= batch) return;
    threadgroup float shared_max[1024];
    threadgroup uint  shared_idx[1024];
    uint v = argmax_row(logits, gid, tid, tg, shared_max, shared_idx);
    if (tid == 0) {
        output[gid]  = v;
        next_in[gid] = v;
    }
}

SCRATCHY_KERNEL(argmax_f16, argmax<half>)
SCRATCHY_KERNEL(argmax_bf16, argmax<bfloat>)
SCRATCHY_KERNEL(argmax_f16_dual_write, argmax_dual_write<half>)
SCRATCHY_KERNEL(argmax_bf16_dual_write, argmax_dual_write<bfloat>)
SCRATCHY_KERNEL(argmax_split_f16, argmax_split<half>)
SCRATCHY_KERNEL(argmax_split_bf16, argmax_split<bfloat>)

// ── What each family of this library's kernels is (`build_declare.rs`) ──

// Greedy argmax over a row of logits.
SCRATCHY_DECLARE(argmax, symbol(argmax_{act}), act: MetalDtype)

// Writing the token to both its outputs.
SCRATCHY_DECLARE(argmax_dual_write, symbol(argmax_{act}_dual_write), act: MetalDtype)

// Split over the vocabulary.
SCRATCHY_DECLARE(argmax_split, symbol(argmax_split_{act}), act: MetalDtype)
