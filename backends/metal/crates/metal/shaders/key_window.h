// SPDX-License-Identifier: Apache-2.0
//
// A key-window attention's constants (`KeyWindowConstants`), every key-window kernel's the same
// slots — `key_window.metal`'s header lists them — shared by `key_window.metal` and the matrix
// unit's tiled attention (`key_window_nax.metal`).
//
// No include guard: it declares the bake's per-kernel constants, so each kernel of a bake batch
// re-reads it in its own namespace (`baked.h`).

#include <metal_stdlib>
#include "baked.h"

SCRATCHY_CONSTANT(uint, KW_HEADS, 0);
SCRATCHY_CONSTANT(uint, KW_VALUES, 1);
SCRATCHY_CONSTANT(uint, KW_ROW, 2);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_UNROTATED, 3);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_BLOCK_SIZE, 4);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_MAX_BLOCKS, 5);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_BLOCKS_PER_CHUNK, 6);
SCRATCHY_CONSTANT_OPTIONAL(float, KW_SCALE, 7);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_HEADS_PER_TG, 8);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_SIMDGROUPS, 9);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_PARTS, 10);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_PARTIAL_STRIDE, 11);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_MERGE_THREADS, 12);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_ROW_THREADS, 13);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_ROT_DIM, 14);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_PAIR_OFF, 15);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_WARP_LANES, 16);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_KEYS, 17);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_BLOCKS, 18);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_FRAGMENT, 19);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_BLOCK_ROWS, 20);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_SLICE, 21);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_TG_BYTES, 22);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_BLOCK_MASK, 23);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_PREFIX, 24);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_ROT_AT_FC, 25);
SCRATCHY_CONSTANT_OPTIONAL(uint, KW_PAIR_STEP_FC, 26);
SCRATCHY_CONSTANT(uint, KW_KV_HEADS, 27);

// A kv head's query heads, consecutive: they share its key rows.
constant constexpr uint KW_GROUP = KW_HEADS / KW_KV_HEADS;
static_assert(KW_GROUP * KW_KV_HEADS == KW_HEADS, "every kv head serves a whole group of heads");

// The attentions attend to the cached prefix alone, and write each (row, head)'s log-sum-exp.
constant constexpr bool KW_PREFIX_ON = KW_PREFIX_SET;
// The attention re-ropes the rot window of a block stored unrotated (a span block: its
// block-table entry's bits past BLOCK_MASK set) as it reads it.
constant constexpr bool KW_ROPE_ON_READ = KW_ROT_DIM_SET;
constant constexpr uint KW_ROT_AT = KW_ROT_AT_FC_SET ? KW_ROT_AT_FC : 0u;
constant constexpr uint KW_PAIR_STEP = KW_PAIR_STEP_FC_SET ? KW_PAIR_STEP_FC : 1u;
// The score reads the whole row, the values its leading VALUES lanes; the rope never rotates one.
static_assert(KW_VALUES <= KW_ROW, "a key row's value lanes lie in the row");
static_assert(!KW_ROPE_ON_READ || KW_VALUES <= KW_ROT_AT,
              "a key row's value lanes end where its rot window starts");

// The tiled attentions' (`key_window_attend_tiles`, `key_window_attend_tiles_nax`) shape: BLOCKS
// blocks of BLOCK_ROWS queries a threadgroup, each VALUES / WARP_LANES warps. Unset (another
// kernel's compile of its file): one block of one warp, never dispatched.
constant constexpr uint KW_TILE_BLOCKS = KW_BLOCKS_SET ? KW_BLOCKS : 1u;
constant constexpr uint KW_TILE_WN = KW_WARP_LANES_SET ? KW_VALUES / KW_WARP_LANES : 1u;
constant constexpr uint KW_TILE_THREADS = KW_TILE_BLOCKS * 32u * KW_TILE_WN;

// Kv head `kv`'s rows in the block a block-table entry `entry` names, in the K store `store`: the
// block's chunk, the block in it (its KV_HEADS heads' BLOCK_SIZE rows of ROW lanes each), then
// the head's rows.
template <typename T>
inline device T* key_window_block_rows(device const uint64_t* store, uint entry, uint kv) {
    const uint block = entry & KW_BLOCK_MASK;
    const uint chunk = KW_BLOCKS_PER_CHUNK == 0u ? 0u : block / KW_BLOCKS_PER_CHUNK;
    const uint blk = KW_BLOCKS_PER_CHUNK == 0u ? block : block % KW_BLOCKS_PER_CHUNK;
    return (device T*)store[chunk] + (blk * KW_KV_HEADS + kv) * (KW_BLOCK_SIZE * KW_ROW);
}

// Kv head `kv`'s rows of the page group from cached row `key` on, of a sequence whose block-table
// row is `blocks` over `pages` pages. A key past the last page reads the last page (a tiled
// attention never uses what it reads there: its scores mask, its values load as 0).
template <typename T>
inline device T* key_window_rows_at(device const uint64_t* store, device const uint* blocks,
                                    int pages, int key, uint kv) {
    const int page = metal::min(key / int(KW_BLOCK_SIZE), pages - 1);
    return key_window_block_rows<T>(store, blocks[page], kv)
        + uint(key % int(KW_BLOCK_SIZE)) * KW_ROW;
}

// The query (and output, and log-sum-exp) row of item `item` of a tiled attention's queries over
// kv head `kv` of the sequence from row `seq_start`: its group's heads of each row, a row's
// consecutive.
inline uint key_window_item(uint seq_start, uint kv, uint item) {
    return (seq_start + item / KW_GROUP) * KW_HEADS + kv * KW_GROUP + item % KW_GROUP;
}
