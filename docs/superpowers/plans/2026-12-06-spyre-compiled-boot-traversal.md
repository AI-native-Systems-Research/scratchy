# Spyre: a compiled boot traversal — the checkpoint read once, straight onto the cards

## Problem

The boot after #1579 holds under 500 MiB of process memory, but its reads are not compiled. Each
of the world's ranks cuts its own share of every weight from an mmap of the checkpoint, on its own
card's schedule, so a file page is read once per rank unless the page cache keeps it between them.

Measured, granite-3.1-8b FP8, tp/8, one serve boot in a pod whose cgroup limit charges the page
cache (the weight files evicted before each cold boot):

| limit | boot | init | read from NFS | VmHWM |
|---|---|---|---|---|
| 512Mi | cold | 29.2 s | 23.3 GB (2.8× the checkpoint) | 487 MiB |
| 512Mi | warm | 26.7 s | 21.2 GB | 490 MiB |
| 9Gi | cold | 9.0 s | 8.4 GB | 449 MiB |
| 9Gi | warm | 5.2 s | 0 | 473 MiB |

- The 23.3 GB is the shard laws: the row-parallel weights (`o_proj`, `down_proj`, 2.6 GB) split
  every disk row across the ranks, so every rank's cut reads every page: 5.8 GB once plus 2.6 GB
  about 6.7 times.
- A runtime rendezvous of the ranks at each weight (tried, dropped) cut it to 16.7 GB / 20.5 s and
  raised VmHWM to 750 MiB at 9Gi: who cuts what, and when, is not a runtime question.
- The mount reads the checkpoint in 3.99 s with `O_DIRECT` and 8 reads in flight (2.2 GB/s),
  against 8.7 s for `cat` and 6.7 s for today's cold weight phase at 9Gi. The boot's weight phase
  at 9Gi warm is 2.6 s of its 5.2 s (the rest: 0.4 s setup, 2.2 s preparing 45 prefill sessions).

## The fact this rests on

Every input of the traversal is a bake-time constant: each weight's shard law
(`SourceShard`, its row runs), its pads (`DeviceWidth::for_pointwise`, `RowPad`), its narrowing and
fold, its retile (`DeviceTileLayout::stride_map_disk_order`) and its device placement per rank. The
one load-time fact is where a tensor's bytes sit in the safetensors files, minted once by the
checkpoint-header door (#1094).

For a gemm weight on disk as `[out, in]`, the retile is `device(t, i, s) ← host[(t·STK + s)·in + i]`
over device axes `[out/STK, in, STK]`: device tile `t` reads exactly `STK` consecutive disk rows
(128 for fp8, 64 for f16), and `t` is the outermost device axis, so a tile is one contiguous device
range. Composed with the shard law, the pads, the narrowing and the fold, rank `r`'s device element
`(t, i, s)` is

- zero when `t·STK + s ≥ n_real` or `i ≥ k_real` (the N-pad and K-pad, already zero on the
  device: the region is born zeros);
- otherwise `fold(narrow(source[(row0_r + t·STK + s)·IN + col0_r + i]))`.

So each rank's device bytes are one affine map plus a clip box over the checkpoint itself:

| weight | law on disk | rank `r`'s tile `t` reads | window |
|---|---|---|---|
| `down_proj`, `o_proj` | each disk row split across ranks | the same 128 rows for every rank | 1.6 MiB, walked by all 8 |
| gate, up, q, k, v | rank `r` owns a block of disk rows | 128 rows of its block | 512 KiB, one rank |
| lm_head (bf16) | vocab rows split after the N-pad | 64 rows of its block, the tail clipped | 512 KiB, one rank |
| norms, scales replicated | `Whole` | the same bytes on every rank | one read, one walk, the same pinned bytes sent to every card |

## Design

1. **The composed walk is a type the bake mints** (`BootWalk`, spyre bundle crate): per weight, per
   rank, the source base, the device axes with their SOURCE strides, the clip box and the element
   step (verbatim fp8, bf16→f16 narrow + SEN convert, fold scale). It consumes the shard law's
   affine form (`SourceShard` gains it; `row_run` is derived from it, so the law is stated once)
   and the retile's stride map; it never re-derives either.
2. **The traversal is a bake-emitted constant**: an ordered list of source windows (tile-row groups,
   merged up to a pool window size the bake states as a constant and checks every window against at
   build time), each naming the (rank, device range, walk piece) list that reads it. Windows follow
   the weights' device order, which every rank shares; the bake proves each source byte lies in
   exactly one window.
3. **The runtime plays it**: one reader reads each window once (`O_DIRECT`, 8 in flight, the tensor's
   file offset from the header door, aligned out to 4 KiB) into a pool of pinned windows shared by
   every card; each card's stream walks its pieces of the window into its ring and sends them; a
   `Whole` piece is walked once and sent to every card from the same pinned bytes; a window returns
   to the pool when its last piece is sent. No feed, no share, no cut, no page cache, no meeting.
4. **Deleted**: the per-rank weight feeds (`weight_feeds`, `BootFeed`'s weight use), the host cut
   (`slice_source_host` / `cut_source_host`), the worker's pad / narrow / fold pass over a share
   (`stage_weight` in `spyre_load.rs`), and `release_resident` for weights.

## Proof, before any card run

- A host test over every law the shard analysis emits (`Whole`, `Rows`, `Cols`, `RowBlocks`,
  `ColBlocks`, `HeadRows`, `Partial`), with and without each pad, for fp8 and bf16: the composed
  walk's device bytes are byte-identical to today's cut → pad → narrow → fold → retile.
- The same identity over granite-3.1-8b's real checkpoint, all 642 bound weights × 8 ranks, on the
  pod host (no card).
- The bake's window law: every source byte in exactly one window; every window within the pool.

## Measured on the card (the bar)

- The table above for this branch, same pod, same node, same binary scope: 512Mi and 9Gi, cold and
  warm. Target: the checkpoint read once at every limit; the weight phase ≈ the `O_DIRECT` read
  (≈ 4 s) at every limit; VmHWM under 500 MiB at every limit.
- Main against this branch, init interleaved over several boots at 9Gi.
- The tp/4 greedy chat identical to main's; the tp/8 chat coherent; tp/1 identical to main's.

## Cost

- Pinned memory: the pool (e.g. 4 × 8 MiB, shared by every card) plus each card's ring (2 × 1 MiB).
  The 48 MiB boot budget of staged copies goes away with the shares.
- Bake: one composed walk and a window list per weight per rank — 642 × 8 small records for the 8b.
- What could cost speed: the walk reads the source strided (the disk-order map's innermost stride
  is `in`) — the same gather today's walk runs, now over a pinned window instead of a share.
