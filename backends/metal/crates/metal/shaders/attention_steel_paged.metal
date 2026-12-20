// SPDX-License-Identifier: Apache-2.0
//
// Paged-K/V-cache variant of MLX's steel_attention prefill kernel.
// Replaces `attention_prefill_sdpa_v2_paged_*` (which was a port of
// the wrong MLX source — sdpa_vector is decode-only).
//
// Algorithm is byte-for-byte MLX's `steel_attention` (FA-2 tiled);
// only the K/V load path is rewritten to use `PagedKVBlockLoader`
// over the scratchy-target-metal paged cache. See
// `mlx_steel_attn/steel_attention_paged_kernel.h`.

#include "baked.h"
#include "mlx_steel_attn/steel_attention_paged_kernel.h"

// Tile shape: BQ=32, BK=16, WM=4, WN=1. BLOCK_SIZE=16 matches the
// scratchy-target-metal paged-cache block size so one MLX kb iter = one paged
// block. BD (head_dim) is the only axis that varies across supported
// arches.
//
// Single source of truth for the (dtype, BD) instantiation list
// lives in `scratchy-target-metal/build.rs::STEEL_PAGED_HEAD_DIMS`.
// build.rs writes:
//   - `attention_steel_paged_instantiations.h` (this include) — the
//     `INST_STEEL_PAGED(tag, type, bd)` expansion lines.
//   - `steel_paged_kernels_generated.rs` — the Rust dispatcher's
//     head-dim gate, mirroring the same list.
//
// Add a HEAD_DIM in build.rs and both sides pick it up. Adding it
// here would leave `steel_paged_kernel()` returning `None` for the
// new dim and the dispatcher would silently fall through to SDPA;
// adding it in Rust without here would call `library.get_function()`
// for an absent symbol and panic at pipeline-build time.
#define INST_STEEL_PAGED(dt_tag, dt_type, bk, bd) \
  SCRATCHY_KERNEL(attention_steel_paged_##dt_tag##_bq32_bk##bk##_bd##bd##_wm4_wn1_bs16, attention_paged<dt_type, 32, bk, bd, 4, 1, 16, float>) \
  SCRATCHY_KERNEL(rope_once_steel_##dt_tag##_bd##bd##_bs16, rope_once_steel_kernel<dt_type, bd, 16>)

#include "attention_steel_paged_instantiations.h"

// The tile from the bake's constants (`SteelTile`).
#define INST_STEEL_PAGED_TILED(dt_tag, dt_type) \
  SCRATCHY_KERNEL(attention_steel_paged_##dt_tag, attention_paged<dt_type, STEEL_TILE_BQ, STEEL_TILE_BK, ATTN_PAGED_HEAD_DIM, STEEL_TILE_WM, STEEL_TILE_WN, ATTN_PAGED_BLOCK_SIZE, float>) \
  SCRATCHY_KERNEL(rope_once_steel_##dt_tag, rope_once_steel_kernel<dt_type, ATTN_PAGED_HEAD_DIM, ATTN_PAGED_BLOCK_SIZE>)

INST_STEEL_PAGED_TILED(f16, half)
INST_STEEL_PAGED_TILED(bf16, bfloat)

// ── What each family of this library's kernels is (`build_declare.rs`) ──

// Prefill attention, steel tiles.
SCRATCHY_DECLARE(attention_steel_paged, kernel(AttentionPrefillSdpaPaged), work(Computes),
                 seq_scope(AllRows), symbol(attention_steel_paged_{act}), act: MetalDtype)

// Prefill attention, steel tiles at a fixed head dim.
SCRATCHY_DECLARE(attention_steel_paged_tiled, kernel(AttentionPrefillSdpaPaged), work(Computes),
                 seq_scope(AllRows),
                 symbol(attention_steel_paged_{act}_bq32_{head}_wm4_wn1_bs16), act: MetalDtype,
                 head: SteelPagedHead)

// Rope the cached keys once, steel.
SCRATCHY_DECLARE(rope_once_steel, kernel(RopeOnceSteel), work(Computes), seq_scope(RowZero),
                 symbol(rope_once_steel_{act}), act: MetalDtype)

// Rope the cached keys once, steel, at a fixed head dim.
SCRATCHY_DECLARE(rope_once_steel_tiled, kernel(RopeOnceSteel), work(Computes), seq_scope(RowZero),
                 symbol(rope_once_steel_{act}_{head}_bs16), act: MetalDtype, head: SteelRopeHead)
