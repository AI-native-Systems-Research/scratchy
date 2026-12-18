// SPDX-License-Identifier: Apache-2.0
//
// A group-tiled attention's constants (`GroupTilesConstants`), shared by the simdgroup MMA's
// kernel (`attention_group_tiles.metal`) and the matrix unit's (`attention_group_tiles_nax.metal`).
//
// The attention of a class whose values are narrower than its keys, a kv head's key rows its group
// of query heads share: the score of a head over a cached row is its query · the whole key row
// (ROW lanes), its value the row's VALUES value lanes, from the V store's rows or, under
// VALUES_IN_KEYS, the key row's leading lanes. The paged pool holds a row at its token's slot of
// its kv head: a block is KV_HEADS heads' BLOCK_SIZE rows each, and a store binding is the layer's
// chunk table (a physical block derefs `table[block / BLOCKS_PER_CHUNK]`, then block
// `block % BLOCKS_PER_CHUNK` of it; BLOCKS_PER_CHUNK 0: one base).
//
// Constants (compiled in):
//   0 = HEADS       query heads
//   1 = VALUES      a head's value lanes
//   2 = ROW         a key row's lanes, and a query head's
//   4 = BLOCK_SIZE  rows per paged block (with 5, 6 and 23: the cache's)
//   5 = MAX_BLOCKS  the block table's row stride
//   6 = BLOCKS_PER_CHUNK
//   7 = SCALE       the softmax scale
//  16 = WARP_LANES  the value lanes of a warp's output
//  17 = KEYS        the cached rows a warp scores a step
//  18 = BLOCKS      the query blocks of a threadgroup
//  19 = FRAGMENT    the edge of its unit's fragment
//  20 = BLOCK_ROWS  the queries of a block
//  21 = SLICE       the matrix unit's: the lanes of one P @ V op
//  22 = TG_BYTES    a threadgroup's memory
//  23 = BLOCK_MASK  a block-table entry's block index bits
//  24 = PREFIX      attend to each sequence's cached prefix alone (its rows before the step's
//                   own) and write each (row, head)'s log-sum-exp of its scaled scores (natural
//                   log; -inf over no key, whose output lanes are then unwritten). Unset: every
//                   row up to the query's own, no log-sum-exp.
//  27 = KV_HEADS    kv heads, each serving HEADS / KV_HEADS consecutive query heads
//  28 = VALUES_IN_KEYS  the values are each key row's leading VALUES lanes: the V store is unbound
//
// No include guard: it declares the bake's per-kernel constants, so each kernel of a bake batch
// re-reads it in its own namespace (`baked.h`).

#include <metal_stdlib>
#include "baked.h"

SCRATCHY_CONSTANT(uint, GT_HEADS, 0);
SCRATCHY_CONSTANT(uint, GT_VALUES, 1);
SCRATCHY_CONSTANT(uint, GT_ROW, 2);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_BLOCK_SIZE, 4);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_MAX_BLOCKS, 5);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_BLOCKS_PER_CHUNK, 6);
SCRATCHY_CONSTANT_OPTIONAL(float, GT_SCALE, 7);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_WARP_LANES, 16);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_KEYS, 17);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_BLOCKS, 18);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_FRAGMENT, 19);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_BLOCK_ROWS, 20);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_SLICE, 21);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_TG_BYTES, 22);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_BLOCK_MASK, 23);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_PREFIX, 24);
SCRATCHY_CONSTANT(uint, GT_KV_HEADS, 27);
SCRATCHY_CONSTANT_OPTIONAL(uint, GT_VALUES_IN_KEYS, 28);

// A kv head's query heads, consecutive: they share its key rows.
constant constexpr uint GT_GROUP = GT_HEADS / GT_KV_HEADS;
static_assert(GT_GROUP * GT_KV_HEADS == GT_HEADS, "every kv head serves a whole group of heads");
static_assert(GT_VALUES <= GT_ROW, "a head's value lanes, at most its key row's");

// The attention attends to the cached prefix alone, and writes each (row, head)'s log-sum-exp.
constant constexpr bool GT_PREFIX_ON = GT_PREFIX_SET;
// The values are each key row's leading lanes; else a V store's rows of VALUES lanes.
constant constexpr bool GT_KEY_VALUES = GT_VALUES_IN_KEYS_SET;
// A value row's lanes in its store.
constant constexpr uint GT_VALUE_ROW = GT_KEY_VALUES ? GT_ROW : GT_VALUES;

// The tiled attention's shape: BLOCKS blocks of BLOCK_ROWS queries a threadgroup, each
// VALUES / WARP_LANES warps. Unset (another kernel's compile of its file): one block of one warp,
// never dispatched.
constant constexpr uint GT_TILE_BLOCKS = GT_BLOCKS_SET ? GT_BLOCKS : 1u;
constant constexpr uint GT_TILE_WN = GT_WARP_LANES_SET ? GT_VALUES / GT_WARP_LANES : 1u;
constant constexpr uint GT_TILE_THREADS = GT_TILE_BLOCKS * 32u * GT_TILE_WN;

// Kv head `kv`'s rows in the block a block-table entry `entry` names, in the store `store` of
// `ROW_LANES`-lane rows: the block's chunk, the block in it (its KV_HEADS heads' BLOCK_SIZE rows
// each), then the head's rows.
template <typename T, uint ROW_LANES>
inline device T* group_tiles_block_rows(device const uint64_t* store, uint entry, uint kv) {
    const uint block = entry & GT_BLOCK_MASK;
    const uint chunk = GT_BLOCKS_PER_CHUNK == 0u ? 0u : block / GT_BLOCKS_PER_CHUNK;
    const uint blk = GT_BLOCKS_PER_CHUNK == 0u ? block : block % GT_BLOCKS_PER_CHUNK;
    return (device T*)store[chunk] + (blk * GT_KV_HEADS + kv) * (GT_BLOCK_SIZE * ROW_LANES);
}

// Kv head `kv`'s rows of the page group from cached row `key` on, in the store `store` of
// `ROW_LANES`-lane rows, of a sequence whose block-table row is `blocks` over `pages` pages. A key
// past the last page reads the last page (a tiled attention never uses what it reads there: its
// scores mask, its values load as 0).
template <typename T, uint ROW_LANES>
inline device T* group_tiles_rows_at(device const uint64_t* store, device const uint* blocks,
                                     int pages, int key, uint kv) {
    const int page = metal::min(key / int(GT_BLOCK_SIZE), pages - 1);
    return group_tiles_block_rows<T, ROW_LANES>(store, blocks[page], kv)
        + uint(key % int(GT_BLOCK_SIZE)) * ROW_LANES;
}

// The query (and output, and log-sum-exp) row of item `item` of a tiled attention's queries over
// kv head `kv` of the sequence from row `seq_start`: its group's heads of each row, a row's
// consecutive.
inline uint group_tiles_item(uint seq_start, uint kv, uint item) {
    return (seq_start + item / GT_GROUP) * GT_HEADS + kv * GT_GROUP + item % GT_GROUP;
}
