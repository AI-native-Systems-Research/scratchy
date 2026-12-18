// SPDX-License-Identifier: Apache-2.0
//
// The prologue of a paged attention's own rows through their decompressions
// (`DecompressedOwnRows`), its values each key row's leading VALUES lanes: buffer(0) = q
// [rows, HEADS * ROW] (rotated), buffer(1) = query [rows, HEADS * HEAD] (each head's rot window
// written, its leading UNROTATED lanes left), buffer(2) = key_rows [rows, KV_HEADS * ROW] (each
// row as its writer left it), buffer(3) = the own keys [rows, HEADS * HEAD],
// buffer(4) = positions [rows], buffer(5) = slot_mapping [rows],
// buffer(6) = cos_sin [positions, ROT_DIM].
// HEAD = UNROTATED + ROT_DIM.
//
// Row `t`'s head `h` query: `query`'s un-rotated lanes of the head, then `q`'s rot window of it,
// written over the head's own. Its key's rot window: its kv head's key row's, rotated at the
// row's position where its writer left it unrotated (its slot-mapping entry's bits past
// BLOCK_MASK set), as the writer rotates the rest; the per-head matmuls decompress the row's value lanes into the key's
// un-rotated lanes.
// Dispatch: threadgroups (rows, 1, 1), threads (ROW_THREADS, 1, 1).
//
// Constants (compiled in; `OwnRowsConstants`):
//   0 = HEADS       query heads
//   1 = VALUES      a key row's leading lanes that are its values
//   2 = ROW         a key row's lanes, and a query head's
//   3 = UNROTATED   a decompressed key head's lanes before its rot window
//  13 = ROW_THREADS the kernel's threads
//  14 = ROT_DIM     the rot window's width (with 15, 25 and 26, the pairing `rope_pairs.h` takes)
//  15 = PAIR_OFF
//  23 = BLOCK_MASK  a slot-mapping entry's slot bits
//  25 = ROT_AT      the rot window's first lane (unset: 0)
//  26 = PAIR_STEP   the pairing's step (unset: 1, the halves)
//  27 = KV_HEADS    kv heads, each serving HEADS / KV_HEADS consecutive query heads

#include <metal_stdlib>
#include "baked.h"
#include "rope_pairs.h"

using namespace metal;

SCRATCHY_CONSTANT(uint, OR_HEADS, 0);
SCRATCHY_CONSTANT(uint, OR_VALUES, 1);
SCRATCHY_CONSTANT(uint, OR_ROW, 2);
SCRATCHY_CONSTANT(uint, OR_UNROTATED, 3);
SCRATCHY_CONSTANT(uint, OR_ROW_THREADS, 13);
SCRATCHY_CONSTANT(uint, OR_ROT_DIM, 14);
SCRATCHY_CONSTANT(uint, OR_PAIR_OFF, 15);
SCRATCHY_CONSTANT(uint, OR_BLOCK_MASK, 23);
SCRATCHY_CONSTANT_OPTIONAL(uint, OR_ROT_AT_FC, 25);
SCRATCHY_CONSTANT_OPTIONAL(uint, OR_PAIR_STEP_FC, 26);
SCRATCHY_CONSTANT(uint, OR_KV_HEADS, 27);

constant constexpr uint OR_ROT_AT = OR_ROT_AT_FC_SET ? OR_ROT_AT_FC : 0u;
constant constexpr uint OR_PAIR_STEP = OR_PAIR_STEP_FC_SET ? OR_PAIR_STEP_FC : 1u;
// A kv head's query heads, consecutive: they share its key rows.
constant constexpr uint OR_GROUP = OR_HEADS / OR_KV_HEADS;
static_assert(OR_GROUP * OR_KV_HEADS == OR_HEADS, "every kv head serves a whole group of heads");
// The decompressions read a key row's value lanes; the rope never rotates one.
static_assert(OR_VALUES <= OR_ROT_AT && OR_ROT_AT + OR_ROT_DIM <= OR_ROW,
              "a key row's value lanes end where its rot window starts, which ends in the row");

constant constexpr uint OR_OWN_HEAD = OR_UNROTATED + OR_ROT_DIM;

template <typename T>
[[kernel]] void own_rows(
    device const T*    q            [[buffer(0)]],
    device       T*    query        [[buffer(1)]],
    device const T*    key_rows     [[buffer(2)]],
    device       T*    own_k        [[buffer(3)]],
    device const uint* positions    [[buffer(4)]],
    device const uint* slot_mapping [[buffer(5)]],
    device const T*    cos_sin      [[buffer(6)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint t = tg.x;
    const bool unrotated = (slot_mapping[t] & ~OR_BLOCK_MASK) != 0u;
    device const T* cs = cos_sin + positions[t] * OR_ROT_DIM;
    for (uint e = tid; e < OR_HEADS * OR_ROT_DIM; e += OR_ROW_THREADS) {
        const uint h = e / OR_ROT_DIM;
        const uint d = e % OR_ROT_DIM;
        device const T* row = key_rows + (t * OR_KV_HEADS + h / OR_GROUP) * OR_ROW;
        const uint own = (t * OR_HEADS + h) * OR_OWN_HEAD + OR_UNROTATED + d;
        query[own] = q[(t * OR_HEADS + h) * OR_ROW + OR_ROT_AT + d];
        const uint lane = OR_ROT_AT + d;
        const float k = unrotated
            ? rope_lane<T>(row, lane, OR_ROT_AT, OR_ROT_DIM / 2u, OR_PAIR_STEP, OR_PAIR_OFF, cs)
            : float(row[lane]);
        own_k[own] = T(k);
    }
}

SCRATCHY_KERNEL(own_rows_f16, own_rows<half>)
SCRATCHY_KERNEL(own_rows_bf16, own_rows<bfloat>)
