# SPDX-License-Identifier: Apache-2.0
"""THE BLOCK COPY'S KERNEL — `dst[:, COL_OFF : COL_OFF + C_SRC] = src[:, SRC_OFF : SRC_OFF +
C_SRC]`: a `[R, C_SRC]` column block of an `[R, C_SRC_TOTAL]` source placed as a column block of
an `[R, C_DST]` destination. A collective consume's leg: one rank's block (its own out of its
operand — a window of a wider tensor for a reduce-scatter — or its peer's out of the receive
window) landing at that rank's columns.

BODY PROVENANCE: `elementwise.py`'s row-blocked whole-width form — `N_BLOCKS` full `[BLOCK_M,
C_SRC]` tiles plus, on the tail entry, a `[TAIL_H, C_SRC]` tail, each one load and one store — with the destination
column shifted by `COL_OFF` and the source column by `SRC_OFF`. The door (`lower_ktir_to_superdsc::block_copy`) reads the block off
the program's own first tiles (the source at its corner, the destination at `[0, COL_OFF]`) and
the views' extents, and lowers the whole program to ONE identity over the run of stick columns,
which stick-major layout makes contiguous at both ends.

⛔ WHOLE-WIDTH ROW BLOCKS, NOT ONE COPY PER STICK. The per-stick walk (`R · C_SRC / 64` copies)
unrolled into ~`12 · R · C_SRC / 64` KTIR ops — 196,616 for a `[512, 2048]` copy, 313 MB of
build-script memory for that one program (MEASURED, crate-only, nickm5 2026-11-08) — and a bake
mints one per (rank, gather, rung). The row blocks are the elementwise LX law's (`rows_per_block`),
so the program is `O(R / BLOCK_M)` ops at any width (8 ops, 10 MB for the same copy), and the door
emits the same one descriptor.

THE SPLICE'S OWN CONTRACT (what `scratchy-triton-splice` states about this kernel):

* TWO ENTRIES, ONE PER ROW SHAPE: `blockcopy_fwd` copies `N_BLOCKS` whole blocks and nothing
  else; `blockcopy_tail_fwd` copies them and then one shorter `[TAIL_H, C_SRC]` tail. The splice
  picks the entry from the row blocks it states (a copy with no tail has no `TAIL_H` at all), so
  neither entry carries a "no tail" value.
* PARAMETERS, IN ORDER: `desc_src`, `desc_dst` — the source, then the destination.
* CONSTEXPRS: `C_SRC` (the run both sides copy), `C_SRC_TOTAL` (the source tensor's storage
  width — the source descriptor's stride), `SRC_OFF` and `COL_OFF` (the source and destination
  column corners, elements), `C_DST`, `BLOCK_M`, `N_BLOCKS`, and `TAIL_H` on the tail entry.
  `SRC_OFF` and `C_SRC_TOTAL` are the source's own window law, symmetric with `COL_OFF` and
  `C_DST` on the destination: a whole source is the `SRC_OFF = 0`, `C_SRC_TOTAL = C_SRC` case.
  The row count is not one of them: it is `N_BLOCKS · BLOCK_M (+ TAIL_H)`, stated
  here once. The splice states every value from typed whole-stick extents (`StickExtent` for
  all three widths, `ColWindow` for both columns), so a sub-stick width or column never reaches
  the kernel, and the kernel restates no stick law of its own.
* GRID: `[1]`.

⭐ THE TRIP COUNT IS CONSTEXPR, so `to_ktir` unrolls the walk into straight-line copies — the form
the door's region walk requires, exactly as for `elementwise.py`.
"""

import triton
import triton.language as tl


@triton.jit
def blockcopy_fwd(desc_src, desc_dst,  #
                  C_SRC: tl.constexpr, C_SRC_TOTAL: tl.constexpr, SRC_OFF: tl.constexpr,  #
                  C_DST: tl.constexpr, COL_OFF: tl.constexpr,  #
                  BLOCK_M: tl.constexpr, N_BLOCKS: tl.constexpr,  #
                  ):
    R: tl.constexpr = N_BLOCKS * BLOCK_M
    src_desc = tl.make_tensor_descriptor(desc_src, shape=[R, C_SRC_TOTAL],
                                         strides=[C_SRC_TOTAL, 1],
                                         block_shape=[BLOCK_M, C_SRC])
    dst_desc = tl.make_tensor_descriptor(desc_dst, shape=[R, C_DST],
                                         strides=[C_DST, 1],
                                         block_shape=[BLOCK_M, C_SRC])
    for blk in tl.range(0, N_BLOCKS, 1):
        v = src_desc.load([blk * BLOCK_M, SRC_OFF])
        dst_desc.store([blk * BLOCK_M, COL_OFF], v)


@triton.jit
def blockcopy_tail_fwd(desc_src, desc_dst,  #
                       C_SRC: tl.constexpr, C_SRC_TOTAL: tl.constexpr, SRC_OFF: tl.constexpr,  #
                       C_DST: tl.constexpr, COL_OFF: tl.constexpr,  #
                       BLOCK_M: tl.constexpr, N_BLOCKS: tl.constexpr, TAIL_H: tl.constexpr,  #
                       ):
    R: tl.constexpr = N_BLOCKS * BLOCK_M + TAIL_H
    src_desc = tl.make_tensor_descriptor(desc_src, shape=[R, C_SRC_TOTAL],
                                         strides=[C_SRC_TOTAL, 1],
                                         block_shape=[BLOCK_M, C_SRC])
    dst_desc = tl.make_tensor_descriptor(desc_dst, shape=[R, C_DST],
                                         strides=[C_DST, 1],
                                         block_shape=[BLOCK_M, C_SRC])
    for blk in tl.range(0, N_BLOCKS, 1):
        v = src_desc.load([blk * BLOCK_M, SRC_OFF])
        dst_desc.store([blk * BLOCK_M, COL_OFF], v)
    t_src = tl.make_tensor_descriptor(desc_src, shape=[R, C_SRC_TOTAL],
                                      strides=[C_SRC_TOTAL, 1],
                                      block_shape=[TAIL_H, C_SRC])
    t_dst = tl.make_tensor_descriptor(desc_dst, shape=[R, C_DST],
                                      strides=[C_DST, 1],
                                      block_shape=[TAIL_H, C_SRC])
    v = t_src.load([N_BLOCKS * BLOCK_M, SRC_OFF])
    t_dst.store([N_BLOCKS * BLOCK_M, COL_OFF], v)
