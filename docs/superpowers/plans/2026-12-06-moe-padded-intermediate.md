# gemma-4-26b MoE: the routed block bound at a whole-stick-splittable intermediate

## Problem

One token's gate and up projections are gathered contractions of 8 entries, one a core: 24 of 32
cores idle while each streams 8 × `[2816, 704]` expert blocks. Down was split into column blocks
(`split_gathered_blocks`, 63e625f92b) because its `n = 2816` is 44 sticks (4 × 11). Gate/up's
`n = 704` is 11 sticks — prime — so no whole-stick column-block split exists, and:

- the device's gathered read rejects a work-plan split of the gathered value's `out` axis
  (emit refusal: skip_addr is the pin × the per-core extents), and divides along `in` only by
  wedging the card (12-06, nickm4 6b);
- a Slot-paged kernel gather is refused by deeptools ("cannot schedule a gather on an op that has
  a KERNEL");
- merging gate+up into one 16-entry contraction measures no faster (0.82 ms = 2 × 0.43).

## Measured (nickm5, one launch of N copies, warm, by slope)

| form | per op | GB/s |
|---|---|---|
| 8 × `[2816, 704]` (gate/up today) | 0.43 ms | 74 |
| 16 × `[2816, 704]` | 0.82 ms | 77 |
| 32 × `[2816, 192]` (gate/up at 768, s = 4) | 0.23–0.27 ms | ~128 |
| 32 × `[2816, 704]` | 1.0 ms | 127 |

All exact (worst rel ≤ 0.0017).

## Design

Zero weights on a contraction's free axis are exact: a pad column of gate/up is 0, `gelu_tanh(0)
= 0 / (1 + 1) = 0`, `0 · 0 = 0`, and down's pad rows add 0. So the block is **bound** at a padded
intermediate `I_b ≥ I`, its banks staged with zero pad, and every reader — both kernel forms, the
split pass, the bank allocation, the retile, the worker's staged rebuild — reads `I_b` from one
place.

- **The law (ktir-core `ddl_binds`)**: `gathered_column_width(entries, n, word)` — the whole-stick
  width a gathered contraction's `n` is stored at so its entries' column blocks hold the fewest
  sticks a core: of the widths `sticks..=2·sticks`, the one whose `gathered_column_blocks` (the
  split pass's own law) leaves the fewest sticks a block, the narrowest of a tie. 704 at 8 entries
  → 768 (4 blocks of 3 sticks); 2816 → 2816. The width reads the split law; it never restates it.
- **The type (splice)**: `RoutedBlockGeometry` carries the model's `inter` and derives
  `bound_inter()` from the law at `SLOTS` entries; the kernel is bound at `I = bound_inter()` and
  `bank_block` reads it. Nothing else re-derives the pad.
- **Staging**: the bank's host rows are the checkpoint's at `inter`; the wiring carries, per bank
  source, its pad as a baked fact (`[E·I, H] → [E·I_b, H]` grouped zero rows for gate/up;
  `[E·H, I] → [E·H, I_b]` zero K-tail for down), and the worker's staged rebuild applies it as it
  applies the fp8 K-pad.

## Cost

- c1 decode: gate + up 2 × (0.43 → 0.27) − down +9% (k 704 → 768, ~+0.025) ≈ −0.29 ms a layer,
  −8.7 ms a token (76.0 → ~67).
- prefill (persistent form, every expert read once a chunk): +9% expert bytes — up to ~+30 ms of
  a 571 ms TTFT. Measured, never assumed.

- device memory: the banks grow by `I_b / I` (weights 50,823 → 54,783 MB), and the KV pool takes
  what is left: 530 → 214 pages, 67,712 → 27,264 tokens (−60%; 16 → 6 full 4096-token contexts).

## The bank seating law (found on the card)

The larger weights moved a layer class across a 16 GiB weight bank boundary. Greedy class-major
packing seated the second class's later layers at offset 0 of a fresh bank, below the class's
layer 0, and the launch table's `wrapping_sub` forged a shift that addressed past the region
(flex-rs: "allocation … runs past its 17179869184 B region"). The law: a class that does not fit
the rest of its bank begins a fresh bank at 0, so every launch of a class sits at or above its
layer 0's seat; the launch table's shift is a `checked_sub` that refuses at the bake.

## Result (nickm5, one card, 4 ABAB pairs vs 63e625f92b)

- decode ITL 75.9–76.0 → 67.9 ms (−8.05 ms, −10.6%); TTFT flat (572.9 vs 573.9 ms); replies
  byte-identical in all 8 runs.
- serve E2EL (2 boots a side): c1 5.53 → 5.03 s; c4 13.57 → 11.56 s; c8 25.1–25.6 → 21.61 s.
  c1 replies identical; c4/c8 replies diverge between the binaries (each deterministic) at
  near-synonym points.
- engine init 24.1 → 26.4 s (the padded banks' staged rebuild, parallel per expert).

## Steps

1. Law + fixture (ktir-core).
2. Geometry `bound_inter`, binding, `bank_block`; `moe_lowers` fixtures: gate/up split at 768
   (`[32,1,192]`), down `[32,1,704]` over k 768; persistent binds 768.
3. Wiring fact + worker rebuild (both pad shapes); emulator `triton-numeric` moe cases at the
   padded binding within tolerance of the logical f64 reference.
4. Card: index probe (gate/up widened index), model chat ABAB vs 63e625f92b (ITL, TTFT, reply
   text), serve c1/c4/c8.
