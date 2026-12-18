// SPDX-License-Identifier: Apache-2.0
//! Rotary Position Embedding (RoPE) Metal shaders
//!
//! Implements both NeoX-style and GPT-J-style rotary embeddings:
//! - NeoX: pairs element i with i + half_dim
//! - GPT-J (interleaved): pairs element 2i with 2i+1
//!
//! Algorithm:
//! For each pair (x, y):
//!   x' = x * cos(θ) - y * sin(θ)
//!   y' = y * cos(θ) + x * sin(θ)
//!
//! Where θ is position-dependent and pre-computed in cos_sin_cache.

#include <metal_stdlib>
#include "baked.h"
#include "kv_writer.h"
#include "row_sum.h"
using namespace metal;

// ---------------------------------------------------------------------------
// Phase 5.G.3: rope_append_f16_specialized — paged-cache RoPE writer
//
// In-place RoPE on Q and K (pairs as PAIR_OFF / PAIR_STEP say), plus paged write of (rotated K,
// un-rotated V) into the per-layer KV cache. Mirrors
// `Instruction::RopeAppend` (CUDA) / `KernelId::RopeAppend` (Metal).
//
// Constants (compiled in; `RopeAppendConstants`):
//   0 = HEAD_DIM
//   1 = NUM_Q_HEADS
//   2 = NUM_KV_HEADS
//   3 = ROT_DIM     (typically == HEAD_DIM; partial-rope models pass < HEAD_DIM)
//   4 = BLOCK_SIZE  (paged KV cache page size)
//  13 = KEY_VALUES  (optional) the values are each key row's leading lanes: no V read or store
//
// Bindings (must match `interpreter::metal::lowering::lower_one` for
// `Instruction::RopeAppend`):
//   buffer(0) = q_inout       [bucket_m, NUM_Q_HEADS  * HEAD_DIM]   in/out
//   buffer(1) = k_inout       [bucket_m, NUM_KV_HEADS * HEAD_DIM]   in/out
//   buffer(2) = v_inout       [bucket_m, NUM_KV_HEADS * HEAD_DIM]   in/out (un-rotated; cache copy only;
//                             unbound under KEY_VALUES, slot 13)
//   buffer(3) = cos_sin       [max_pos, ROT_DIM] — row = [cos[half] | sin[half]]
//   buffer(4) = positions     [bucket_m]
//   buffer(5) = slot_mapping  [bucket_m] — global cache slot per token
//   buffer(6) = kv_cache_k    [num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_DIM]
//   buffer(7) = kv_cache_v    same shape as kv_cache_k (unbound under KEY_VALUES)
//   buffer(8) = q_from        the rows the query's rot window is copied in from (Q_FROM_*, slots
//                             16 / 17; unbound where it rotates in place)
//   buffer(9) = k_from        the key's alike (K_FROM_*, slots 18 / 19)
//
// Dispatch (set by `interpreter::metal::lowering::lower_one`):
//   threadgroups: (bucket_m, NUM_Q_HEADS, 1)
//   threads_per_threadgroup: (HEAD_DIM, 1, 1)
//
// Per (token, q_head) threadgroup:
//   - Threads with `d < ROT_DIM/2` rotate pair `d` of
//     `q_inout[token, q_head, :]`.
//   - Threadgroups whose q_head owns a kv_head (i.e. `q_head %
//     group_ratio == 0` where `group_ratio = NUM_Q_HEADS / NUM_KV_HEADS`)
//     additionally:
//       a. Rotate `k_inout[token, kv_head, :]` (same pair shape).
//       b. Copy the rotated K and un-rotated V into the cache slot.
//   - Other q_heads do Q only.
//
// No threadgroup_barrier needed: each thread reads-then-writes its own
// pair before any other thread touches the same indices,
// and the K/V paged write happens after the K rotation in the same
// thread (sequential dependency).
// ---------------------------------------------------------------------------

SCRATCHY_CONSTANT(uint, ROPE_HEAD_DIM, 0);
SCRATCHY_CONSTANT(uint, ROPE_NUM_Q_HEADS, 1);
SCRATCHY_CONSTANT(uint, ROPE_NUM_KV_HEADS, 2);
SCRATCHY_CONSTANT(uint, ROPE_ROT_DIM, 3);
SCRATCHY_CONSTANT(uint, ROPE_BLOCK_SIZE, 4);
// Reactive (chunked) KV pool: buffers 6/7 are per-layer chunk-address
// TABLES (device uint64 gpuAddresses), not the cache buffers. A
// physical block id derefs `table[block_id / BLOCKS_PER_CHUNK]` then
// addresses with `block_id % BLOCKS_PER_CHUNK`. See
// scratchy-target-metal's `BLOCKS_PER_CHUNK`.
SCRATCHY_CONSTANT(uint, ROPE_BLOCKS_PER_CHUNK, 5);
// Rotation pairing offset: lane d < ROT_DIM/2 rotates the pair
// (d, d + PAIR_OFF). Standard NeoX (full + HF partial rope) passes
// ROT_DIM/2; Gemma4 proportional rope passes HEAD_DIM/2 (mlx
// `ProportionalRoPE` rotates the first ROT_DIM/2 lanes of EACH head
// half — pairs span the full head, not the rot window).
SCRATCHY_CONSTANT(uint, ROPE_PAIR_OFF, 6);
// The pairing's step (`rope_pair_rotate`): pair `i` is lanes `AT + i · STEP` and `AT + i · STEP + PAIR_OFF`.
// Unset: 1, the halves. 2 with PAIR_OFF 1: adjacent lanes `(2i, 2i + 1)` (interleaved).
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_PAIR_STEP_FC, 11);
constant constexpr uint ROPE_PAIR_STEP = ROPE_PAIR_STEP_FC_SET ? ROPE_PAIR_STEP_FC : 1u;
// The lane the rot window starts at (`rope_pairs.h`'s `at`): pair `i` is lanes `AT + i · STEP` and
// `AT + i · STEP + PAIR_OFF`. Unset: 0, the window leads the head.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_ROT_AT_FC, 12);
constant constexpr uint ROPE_ROT_AT = ROPE_ROT_AT_FC_SET ? ROPE_ROT_AT_FC : 0u;

// Norm-prologue fn-consts (rope_append_normed_* only; the plain
// rope_append_* kernels never reference them).
SCRATCHY_CONSTANT_OPTIONAL(float, ROPE_NORM_EPS, 7);
SCRATCHY_CONSTANT_OPTIONAL(float, ROPE_NORM_W_OFFSET, 8);

// Rope-on-read (spans / position-independent KV): when set, K for blocks
// flagged unrotated is stored WITHOUT rotation (Q still rotates; K-norm
// preserved) so attention can re-rope it to any reuse position on read.
// Optional — default-off via the slot's `_SET` flag so non-spans
// rope_append is byte-identical (the gate + the flag buffer fold away).
// The K-rotation skip is the ONLY change; Q-rotation, K rmsnorm, and the
// V path are untouched. The "stored unrotated" flag rides in
// slot_mapping bit 31 (set by the worker) — free, since slot_mapping[t]
// is loaded for the paged write anyway; no separate flag buffer.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_ROPE_ON_READ, 9);
constant bool ROPE_ROR_DEFINED = ROPE_ROPE_ON_READ_SET;
constant uint ROPE_ROR = ROPE_ROR_DEFINED ? ROPE_ROPE_ON_READ : 0u;

// The int8 KV store, folded in (`MetalFusion::KvEncoded`): the threadgroup that writes a K/V row to
// the pool also encodes it into the layer's int8 store (`kv_writer.h`). Unset, the writers are
// unchanged and hold no scratch for it.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_KV_INT8, 10);
// The query alone (a model that appends no K/V of its own — a drafter reading its target's KV):
// rotate Q and stop; buffers 1, 2 and 5..7 are not read.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_Q_ONLY, 15);
constant bool ROPE_QUERY_ONLY = ROPE_Q_ONLY_SET && ROPE_Q_ONLY != 0u;
// The values are each key row's leading KEY_VALUES lanes (`Values::KeyLeading`): the V store holds
// nothing, so buffers 2 and 7 are not read. Unset: V is its own row, written beside K.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_KEY_VALUES, 13);
constant constexpr bool ROPE_VALUES_IN_KEYS = ROPE_KEY_VALUES_SET;
static_assert(!ROPE_VALUES_IN_KEYS || ROPE_KEY_VALUES <= ROPE_HEAD_DIM,
              "a key row's value lanes lie in the row");
static_assert(!(ROPE_VALUES_IN_KEYS && ROPE_KV_INT8_SET),
              "the int8 KV encode reads a V row; values in the key rows take no store");
constant constexpr uint ROPE_KV_FLOATS = ROPE_KV_INT8_SET ? kv_encode_floats(2, ROPE_HEAD_DIM) : 1u;
// The rows a rot window is copied in from, rotated (`RotSource`): the query's from buffer 8, each
// head's from row `t · NUM_Q_HEADS + head`, a row of Q_FROM_ROW lanes, its window from lane
// Q_FROM_AT; the key's from buffer 9 alike (K_FROM_*). Unset: the window rotates in place.
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_Q_FROM_ROW, 16);
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_Q_FROM_AT, 17);
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_K_FROM_ROW, 18);
SCRATCHY_CONSTANT_OPTIONAL(uint, ROPE_K_FROM_AT, 19);
constant constexpr bool ROPE_Q_FROM = ROPE_Q_FROM_ROW_SET;
constant constexpr bool ROPE_K_FROM = ROPE_K_FROM_ROW_SET;
static_assert(ROPE_Q_FROM_ROW_SET == ROPE_Q_FROM_AT_SET, "a query source names its row and window");
static_assert(ROPE_K_FROM_ROW_SET == ROPE_K_FROM_AT_SET, "a key source names its row and window");

#if SCRATCHY_COMPILES(rope_append_f16_specialized)
kernel void rope_append_f16_specialized(
    device       half* q_inout      [[buffer(0)]],
    device       half* k_inout      [[buffer(1)]],
    device       half* v_inout      [[buffer(2)]],
    device const half* cos_sin      [[buffer(3)]],
    device const uint* positions    [[buffer(4)]],
    device const uint* slot_mapping [[buffer(5)]],
    device const uint64_t* kv_cache_k [[buffer(6)]],
    device const uint64_t* kv_cache_v [[buffer(7)]],
    device const half*     q_from     [[buffer(8)]],
    device const half*     k_from     [[buffer(9)]],
    KV_WRITER_INT8_BUFFERS
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid    [[thread_position_in_threadgroup]])
{
    const uint t        = tg_pos.x;
    const uint q_head   = tg_pos.y;
    const uint d        = tid.x;
    const uint head_dim = ROPE_HEAD_DIM;
    const uint rot_dim  = ROPE_ROT_DIM;
    const uint half_dim = rot_dim / 2;
    const uint num_q    = ROPE_NUM_Q_HEADS;
    const uint num_kv   = ROPE_NUM_KV_HEADS;
    const uint block_sz = ROPE_BLOCK_SIZE;
    const uint group_r  = num_q / num_kv;

    if (q_head >= num_q || d >= head_dim) return;
    threadgroup float kv_scratch[ROPE_KV_FLOATS];

    // Spans: store this block's K UNROTATED so attention can re-rope it to
    // any reuse position. Uniform per TG (slot/block shared across d).
    // Folds out (+ skips the flag load) when ROPE_ROR is unset.
    // Spans: slot_mapping bit 31 = this slot's block is stored unrotated
    // (set by the worker). Free — slot_mapping[t] is loaded for the write
    // anyway. (Padding slots are 0xFFFFFFFF → bit 31 set → skip is a
    // harmless no-op, the cache write is skipped on the sentinel below.)
    const bool skip_k_rot = (ROPE_ROR != 0u) && ((slot_mapping[t] & 0x80000000u) != 0u);

    const uint pos = positions[t];
    device const half* cos_row = cos_sin + pos * rot_dim;
    device const half* sin_row = cos_sin + pos * rot_dim + half_dim;

    // ── Q rotation (in-place) ────────────────────────────────────────
    const uint q_dim = num_q * head_dim;
    const uint pair_off = ROPE_PAIR_OFF;
    device half* q_row = q_inout + t * q_dim + q_head * head_dim;
    if (d < half_dim && ROPE_Q_FROM) {
        device const half* from = q_from + (t * num_q + q_head) * ROPE_Q_FROM_ROW + ROPE_Q_FROM_AT;
        rope_pair_rotate_from<half>(q_row, from, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row,
                                   sin_row, true);
    } else if (d < half_dim) {
        rope_pair_rotate<half>(q_row, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row, sin_row);
    }

    // ── K/V rotation + paged write (only owning q_head per kv_head) ─
    if (ROPE_QUERY_ONLY || q_head % group_r != 0) return;
    const uint kv_head = q_head / group_r;
    const uint kv_dim  = num_kv * head_dim;
    device half* k_row = k_inout + t * kv_dim + kv_head * head_dim;
    device half* v_row = v_inout + t * kv_dim + kv_head * head_dim;

    // K rotation (in-place), unless this block is stored unrotated (spans).
    if (d < half_dim && ROPE_K_FROM) {
        device const half* from = k_from + (t * num_kv + kv_head) * ROPE_K_FROM_ROW + ROPE_K_FROM_AT;
        rope_pair_rotate_from<half>(k_row, from, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row,
                                   sin_row, !skip_k_rot);
    } else if (d < half_dim && !skip_k_rot) {
        rope_pair_rotate<half>(k_row, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row, sin_row);
    }
    // Fence the K writes — the paged write below has thread `d` read
    // `k_row[d]`, which the thread rotating its pair may have written.
    // Without the barrier the paged write may see the pre-rotation lane.
    threadgroup_barrier(mem_flags::mem_device);

    // Paged write: kv_cache layout [num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_DIM].
    // Sentinel `0xFFFFFFFF` marks padding lanes (write_slot_mapping in
    // pool.rs fills padding with u32::MAX) — skip the cache write so
    // padding's K_proj(token 0) does not corrupt slot 0.
    const uint slot         = slot_mapping[t];
    if (slot == 0xFFFFFFFFu) return;
    // Spans: strip the bit-31 unrotated flag before addressing (identity
    // when ROPE_ROR is off — the worker only sets bit 31 then).
    const uint phys_slot    = (ROPE_ROR != 0u) ? (slot & 0x7FFFFFFFu) : slot;
    const uint block_id     = phys_slot / block_sz;
    const uint block_offset = phys_slot % block_sz;
    const uint kv_blk_stride  = num_kv * block_sz * head_dim;
    const uint kv_head_stride = block_sz * head_dim;
    const uint kv_tok_stride  = head_dim;
    // Chunked KV: deref the chunk that backs this physical block, then
    // address with the block index WITHIN that chunk.
    const uint chunk        = block_id / ROPE_BLOCKS_PER_CHUNK;
    const uint blk_in_chunk = block_id % ROPE_BLOCKS_PER_CHUNK;
    device half* k_dst = (device half*)kv_cache_k[chunk]
        + blk_in_chunk * kv_blk_stride
        + kv_head      * kv_head_stride
        + block_offset * kv_tok_stride;

    // Each thread copies one element of K (rotated, post-write above)
    // and V (un-rotated). For partial-rope models (rot_dim < head_dim),
    // the lanes outside the rot window of k_row are unrotated and copied
    // through unchanged.
    k_dst[d] = k_row[d];
    if (!ROPE_VALUES_IN_KEYS) {
        device half* v_dst = (device half*)kv_cache_v[chunk]
            + blk_in_chunk * kv_blk_stride
            + kv_head      * kv_head_stride
            + block_offset * kv_tok_stride;
        v_dst[d] = v_row[d];
    }
    if (ROPE_KV_INT8_SET) {
        kv_row_encode(float(k_row[d]), float(v_row[d]), d, ROPE_HEAD_DIM, ROPE_NUM_KV_HEADS, kv_head,
                      slot, kv_codes_k, kv_scales_k, kv_codes_v, kv_scales_v, kv_scratch);
    }
}
#endif

/// BF16 specialized variant — same dispatch shape, baked constants,
/// rotation math, and paged-cache layout as the f16 variant. Bindings
/// switch to `device bfloat*`; the cos_sin cache must be uploaded as
/// bf16 too (`upload_via_gpuweights` honors the dtype passed in).
#if SCRATCHY_COMPILES(rope_append_bf16_specialized)
kernel void rope_append_bf16_specialized(
    device       bfloat* q_inout      [[buffer(0)]],
    device       bfloat* k_inout      [[buffer(1)]],
    device       bfloat* v_inout      [[buffer(2)]],
    device const bfloat* cos_sin      [[buffer(3)]],
    device const uint*   positions    [[buffer(4)]],
    device const uint*   slot_mapping [[buffer(5)]],
    device const uint64_t* kv_cache_k [[buffer(6)]],
    device const uint64_t* kv_cache_v [[buffer(7)]],
    device const bfloat*   q_from     [[buffer(8)]],
    device const bfloat*   k_from     [[buffer(9)]],
    KV_WRITER_INT8_BUFFERS
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid    [[thread_position_in_threadgroup]])
{
    const uint t        = tg_pos.x;
    const uint q_head   = tg_pos.y;
    const uint d        = tid.x;
    const uint head_dim = ROPE_HEAD_DIM;
    const uint rot_dim  = ROPE_ROT_DIM;
    const uint half_dim = rot_dim / 2;
    const uint num_q    = ROPE_NUM_Q_HEADS;
    const uint num_kv   = ROPE_NUM_KV_HEADS;
    const uint block_sz = ROPE_BLOCK_SIZE;
    const uint group_r  = num_q / num_kv;

    if (q_head >= num_q || d >= head_dim) return;
    threadgroup float kv_scratch[ROPE_KV_FLOATS];

    // Spans: store this block's K UNROTATED (see the f16 sibling).
    // Spans: slot_mapping bit 31 = this slot's block is stored unrotated
    // (set by the worker). Free — slot_mapping[t] is loaded for the write
    // anyway. (Padding slots are 0xFFFFFFFF → bit 31 set → skip is a
    // harmless no-op, the cache write is skipped on the sentinel below.)
    const bool skip_k_rot = (ROPE_ROR != 0u) && ((slot_mapping[t] & 0x80000000u) != 0u);

    const uint pos = positions[t];
    device const bfloat* cos_row = cos_sin + pos * rot_dim;
    device const bfloat* sin_row = cos_sin + pos * rot_dim + half_dim;

    const uint q_dim = num_q * head_dim;
    const uint pair_off = ROPE_PAIR_OFF;
    device bfloat* q_row = q_inout + t * q_dim + q_head * head_dim;
    if (d < half_dim && ROPE_Q_FROM) {
        device const bfloat* from = q_from + (t * num_q + q_head) * ROPE_Q_FROM_ROW + ROPE_Q_FROM_AT;
        rope_pair_rotate_from<bfloat>(q_row, from, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row,
                                   sin_row, true);
    } else if (d < half_dim) {
        rope_pair_rotate<bfloat>(q_row, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row, sin_row);
    }

    if (ROPE_QUERY_ONLY || q_head % group_r != 0) return;
    const uint kv_head = q_head / group_r;
    const uint kv_dim  = num_kv * head_dim;
    device bfloat* k_row = k_inout + t * kv_dim + kv_head * head_dim;
    device bfloat* v_row = v_inout + t * kv_dim + kv_head * head_dim;

    // K rotation (in-place), unless this block is stored unrotated (spans).
    if (d < half_dim && ROPE_K_FROM) {
        device const bfloat* from = k_from + (t * num_kv + kv_head) * ROPE_K_FROM_ROW + ROPE_K_FROM_AT;
        rope_pair_rotate_from<bfloat>(k_row, from, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row,
                                   sin_row, !skip_k_rot);
    } else if (d < half_dim && !skip_k_rot) {
        rope_pair_rotate<bfloat>(k_row, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row, sin_row);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Sentinel `0xFFFFFFFF` marks padding lanes (write_slot_mapping in
    // pool.rs fills padding with u32::MAX) — skip the cache write so
    // padding's K_proj(token 0) does not corrupt slot 0.
    const uint slot         = slot_mapping[t];
    if (slot == 0xFFFFFFFFu) return;
    // Spans: strip the bit-31 unrotated flag before addressing (identity
    // when ROPE_ROR is off — the worker only sets bit 31 then).
    const uint phys_slot    = (ROPE_ROR != 0u) ? (slot & 0x7FFFFFFFu) : slot;
    const uint block_id     = phys_slot / block_sz;
    const uint block_offset = phys_slot % block_sz;
    const uint kv_blk_stride  = num_kv * block_sz * head_dim;
    const uint kv_head_stride = block_sz * head_dim;
    const uint kv_tok_stride  = head_dim;
    // Chunked KV: deref the chunk that backs this physical block, then
    // address with the block index WITHIN that chunk.
    const uint chunk        = block_id / ROPE_BLOCKS_PER_CHUNK;
    const uint blk_in_chunk = block_id % ROPE_BLOCKS_PER_CHUNK;
    device bfloat* k_dst = (device bfloat*)kv_cache_k[chunk]
        + blk_in_chunk * kv_blk_stride
        + kv_head      * kv_head_stride
        + block_offset * kv_tok_stride;

    k_dst[d] = k_row[d];
    if (!ROPE_VALUES_IN_KEYS) {
        device bfloat* v_dst = (device bfloat*)kv_cache_v[chunk]
            + blk_in_chunk * kv_blk_stride
            + kv_head      * kv_head_stride
            + block_offset * kv_tok_stride;
        v_dst[d] = v_row[d];
    }
    if (ROPE_KV_INT8_SET) {
        kv_row_encode(float(k_row[d]), float(v_row[d]), d, ROPE_HEAD_DIM, ROPE_NUM_KV_HEADS, kv_head,
                      slot, kv_codes_k, kv_scales_k, kv_codes_v, kv_scales_v, kv_scratch);
    }
}
#endif

// ---------------------------------------------------------------------------
// rope_append_normed_* — Gemma4 per-head norm prologue + RoPE + paged write
//
// Fuses the per-layer chain
//   q = rmsnorm(q_raw, q_gains)        (per head, over HEAD_DIM)
//   k = rmsnorm(k_raw, k_gains)
//   v = rmsnorm_unit(v_raw)
//   (q', k', v') = rope_append(q, k, v, ...)
// into the rope dispatch. Mirrors `Instruction::RopeAppendNormed`.
//
// BIT-EXACTNESS CONTRACT: the standalone `rmsnorm_specialized_impl` /
// `rmsnorm_unit_impl` run with tg_size = 256 (THREADS_PER_GROUP) — a
// strided `i += 256` accumulation and a 256-wide tree. This kernel
// runs HEAD_DIM threads (256 sliding / 512 global), so the prologue
// REPLICATES the 256-thread pattern exactly (threads d >= 256 idle
// through the reduction) — identical f32 summation order, identical
// rms, and normed values are rounded to T_act in threadgroup memory
// exactly where the unfused chain rounded to memory. The rotation
// then matches `rope_append_*_specialized` verbatim.
//
// OUTPUT CONTRACT (differs from the unfused chain ON PURPOSE):
//   - q' is written for ALL lanes (rotated pairs + pass-through of
//     unrotated lanes) to the q buffer (aliased to q_raw storage).
//   - K and V go ONLY to the paged cache. The k'/v' arena tiles are
//     dead on Gemma4 (every attention impl reads K/V from the cache)
//     and on global layers k_raw and v_raw are THE SAME buffer
//     (k_eq_v), so arena writeback would self-conflict.
//
// Baked constants: ROPE_* 0..6 as rope_append + 7 = ROPE_NORM_EPS,
// 8 = ROPE_NORM_W_OFFSET (Gemma4 stores full gains -> 0.0).
//
// Bindings (must match `interpreter::metal::lowering` for
// `Instruction::RopeAppendNormed`):
//   buffer(0) = q_inout  (raw in; normed+rotated out, in place)
//   buffer(1) = k_in     (raw; read-only)
//   buffer(2) = v_in     (raw; read-only — k_in == v_in on k_eq_v)
//   buffer(3) = cos_sin, 4 = positions, 5 = slot_mapping,
//   buffer(6/7) = kv chunk tables, 8 = q_gains, 9 = k_gains.
//
// Dispatch: threadgroups (M, NUM_Q_HEADS, 1) x (HEAD_DIM, 1, 1).
// ---------------------------------------------------------------------------

/// 256-thread-replica per-head RMS: the standalone `rmsnorm_specialized_impl`
/// reduction at tg_size = 256 (`row_sum`), regardless of this kernel's actual
/// threadgroup width; threads past 256 add nothing. ALL threads of the TG must
/// call this (threadgroup barriers inside); `scratch` holds one float a thread.
template <typename T_act>
inline float rope_norm_rms_256(
    device const T_act* row,
    uint n,
    float eps,
    threadgroup float* scratch,
    uint d)
{
    float local_sum = 0.0f;
    if (d < 256u) {
        for (uint i = d; i < n; i += 256u) {
            float val = float(row[i]);
            local_sum += val * val;
        }
        // The standalone 256-thread kernel writes shared_sum[tid] = 0
        // for every tid >= n (its strided loop is empty), so its tree
        // reduction sums exact zeros in the tail lanes. This kernel
        // dispatches only HEAD_DIM threads, so on head_dim < 256 the
        // lanes [n, 256) would otherwise hold uninitialized threadgroup
        // memory through the whole reduction — garbage rms, NaN output.
        // Zero them with the threads that exist (n == the threadgroup
        // width at every call site), keeping the summed values — and
        // therefore the f32 arithmetic — bit-identical to the
        // standalone kernel's.
        for (uint s = n + d; s < 256u; s += n) {
            scratch[s] = 0.0f;
        }
    }
    return sqrt(row_sum(local_sum, d, 256u, scratch) / float(n) + eps);
}

template <typename T_act, typename T_scale>
[[kernel]] void rope_append_normed_impl(
    device       T_act* q_inout      [[buffer(0)]],
    device const T_act* k_in         [[buffer(1)]],
    device const T_act* v_in         [[buffer(2)]],
    device const T_act* cos_sin      [[buffer(3)]],
    device const uint*  positions    [[buffer(4)]],
    device const uint*  slot_mapping [[buffer(5)]],
    device const uint64_t* kv_cache_k [[buffer(6)]],
    device const uint64_t* kv_cache_v [[buffer(7)]],
    device const T_scale* q_gains    [[buffer(8)]],
    device const T_scale* k_gains    [[buffer(9)]],
    KV_WRITER_INT8_BUFFERS
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid    [[thread_position_in_threadgroup]])
{
    const uint t        = tg_pos.x;
    const uint q_head   = tg_pos.y;
    const uint d        = tid.x;
    const uint head_dim = ROPE_HEAD_DIM;
    const uint rot_dim  = ROPE_ROT_DIM;
    const uint half_dim = rot_dim / 2;
    const uint num_q    = ROPE_NUM_Q_HEADS;
    const uint num_kv   = ROPE_NUM_KV_HEADS;
    const uint block_sz = ROPE_BLOCK_SIZE;
    const uint group_r  = num_q / num_kv;
    const uint pair_off = ROPE_PAIR_OFF;

    if (q_head >= num_q || d >= head_dim) return;

    // Spans: store this block's K NORMED-but-UNROTATED (skip ONLY the K
    // rotation; rmsnorm + Q-rotation + V are preserved) so attention can
    // re-rope it on read. Uniform per TG. Folds out when ROPE_ROR unset.
    // Spans: slot_mapping bit 31 = this slot's block is stored unrotated
    // (set by the worker). Free — slot_mapping[t] is loaded for the write
    // anyway. (Padding slots are 0xFFFFFFFF → bit 31 set → skip is a
    // harmless no-op, the cache write is skipped on the sentinel below.)
    const bool skip_k_rot = (ROPE_ROR != 0u) && ((slot_mapping[t] & 0x80000000u) != 0u);

    // 512 = max head_dim this kernel serves (Gemma4 global). The
    // lowering asserts head_dim <= 512.
    threadgroup float scratch[ROPE_HEAD_DIM > 256u ? ROPE_HEAD_DIM : 256u];
    threadgroup T_act q_tg[512];
    threadgroup T_act k_tg[512];
    threadgroup float kv_scratch[ROPE_KV_FLOATS];

    const uint pos = positions[t];
    device const T_act* cos_row = cos_sin + pos * rot_dim;
    device const T_act* sin_row = cos_sin + pos * rot_dim + half_dim;

    // ── Q: per-head rmsnorm into TG memory, then rotate ──────────────
    const uint q_dim = num_q * head_dim;
    device T_act* q_row = q_inout + t * q_dim + q_head * head_dim;
    {
        const float rms = rope_norm_rms_256(q_row, head_dim, ROPE_NORM_EPS, scratch, d);
        const float w   = float(q_gains[d]) + ROPE_NORM_W_OFFSET;
        q_tg[d] = T_act((float(q_row[d]) / rms) * w);
    }
    // All raw-q reads complete before any q_inout write below.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < half_dim) {
        // Pair `d` (`rope_pairs.h`): lanes `AT + d · STEP` and `AT + d · STEP + PAIR_OFF`.
        const uint a   = ROPE_ROT_AT + d * ROPE_PAIR_STEP;
        const float2 r = rope_rotate(float(q_tg[a]), float(q_tg[a + pair_off]), float(cos_row[d]),
                                     float(sin_row[d]));
        q_row[a]            = T_act(r.x);
        q_row[a + pair_off] = T_act(r.y);
    }
    // A lane in no rotation pair passes the normed value through (the lanes before the rot window,
    // a partial rope's tail, a proportional rope's lanes [half, pair_off) and
    // [pair_off + half, head_dim)). No thread's pair writes it. A window leading its head has every
    // such lane at or past `half_dim`, where no thread rotates a pair.
    if ((ROPE_ROT_AT != 0u || d >= half_dim) &&
        !rope_first(d, ROPE_ROT_AT, half_dim, ROPE_PAIR_STEP) &&
        !rope_second(d, ROPE_ROT_AT, half_dim, ROPE_PAIR_STEP, pair_off)) {
        q_row[d] = q_tg[d];
    }

    // ── K/V: owning q_head only (uniform per-TG branch) ─────────────
    if (q_head % group_r != 0) return;
    const uint kv_head = q_head / group_r;
    const uint kv_dim  = num_kv * head_dim;
    device const T_act* k_row = k_in + t * kv_dim + kv_head * head_dim;
    device const T_act* v_row = v_in + t * kv_dim + kv_head * head_dim;

    {
        const float rms = rope_norm_rms_256(k_row, head_dim, ROPE_NORM_EPS, scratch, d);
        const float w   = float(k_gains[d]) + ROPE_NORM_W_OFFSET;
        k_tg[d] = T_act((float(k_row[d]) / rms) * w);
    }
    // REQUIRED: the V reduction below overwrites `scratch` — without
    // this barrier a fast thread clobbers scratch[0] while slower
    // threads are still reading it as rms_k for their k_tg lane
    // (found as a nondeterministic per-token K-cache divergence vs
    // the unfused chain, first manifesting mid-prompt at prefill).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // V unit-norm (no gains, no offset — mirrors rmsnorm_unit_impl).
    // Its internal barriers also order the k_tg fill above before the
    // rotation below.
    T_act v_final;
    {
        const float rms = rope_norm_rms_256(v_row, head_dim, ROPE_NORM_EPS, scratch, d);
        v_final = T_act(float(v_row[d]) / rms);
    }
    // K rotation in TG memory (each pair touched by one thread), unless
    // this block is stored unrotated (spans): k_tg keeps the NORMED K.
    if (d < half_dim && !skip_k_rot) {
        rope_pair_rotate<T_act>(k_tg, d, ROPE_ROT_AT, ROPE_PAIR_STEP, pair_off, cos_row, sin_row);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Paged write — identical addressing to rope_append_*_specialized.
    const uint slot = slot_mapping[t];
    if (slot == 0xFFFFFFFFu) return;
    // Spans: strip the bit-31 unrotated flag before addressing (identity
    // when ROPE_ROR is off — the worker only sets bit 31 then).
    const uint phys_slot    = (ROPE_ROR != 0u) ? (slot & 0x7FFFFFFFu) : slot;
    const uint block_id     = phys_slot / block_sz;
    const uint block_offset = phys_slot % block_sz;
    const uint kv_blk_stride  = num_kv * block_sz * head_dim;
    const uint kv_head_stride = block_sz * head_dim;
    const uint kv_tok_stride  = head_dim;
    const uint chunk        = block_id / ROPE_BLOCKS_PER_CHUNK;
    const uint blk_in_chunk = block_id % ROPE_BLOCKS_PER_CHUNK;
    device T_act* k_dst = (device T_act*)kv_cache_k[chunk]
        + blk_in_chunk * kv_blk_stride
        + kv_head      * kv_head_stride
        + block_offset * kv_tok_stride;
    device T_act* v_dst = (device T_act*)kv_cache_v[chunk]
        + blk_in_chunk * kv_blk_stride
        + kv_head      * kv_head_stride
        + block_offset * kv_tok_stride;

    k_dst[d] = k_tg[d];
    v_dst[d] = v_final;
    if (ROPE_KV_INT8_SET) {
        kv_row_encode(float(k_tg[d]), float(v_final), d, ROPE_HEAD_DIM, ROPE_NUM_KV_HEADS, kv_head,
                      slot, kv_codes_k, kv_scales_k, kv_codes_v, kv_scales_v, kv_scratch);
    }
}

#define INST_ROPE_APPEND_NORMED(act_tag, act_type, scale_tag, scale_type) \
  SCRATCHY_KERNEL(rope_append_normed_##act_tag##_s_##scale_tag##_specialized, rope_append_normed_impl<act_type, scale_type>)

INST_ROPE_APPEND_NORMED(f16,  half,   f16,  half)
INST_ROPE_APPEND_NORMED(bf16, bfloat, f16,  half)
INST_ROPE_APPEND_NORMED(bf16, bfloat, bf16, bfloat)
INST_ROPE_APPEND_NORMED(f16,  half,   bf16, bfloat)
