# The token draw over one flat ramp, at the vocabulary's own power of two

## Problem

The on-card sampler (`backends/spyre/kernels/sample_fwd.py`) ran every op over its padded row,
`[B, PAD_V]`, and `PAD_V` doubled a power-of-two vocabulary (`sample_pad_vocab` asked for a
pad STRICTLY above V, so the all-NaN sentinel had a pad lane to land on): gemma-4's 262,144
lanes ran as 524,288, half of them pads. The first-max was three-level — a group ramp, a block
ramp, a lane ramp, three increasing index tables and two widen tables, seven reductions — so the
tied embedding weight was widened to the doubled pad too.

At the serving rungs the draw's slices did not fit the cores' LX scratchpad: the bake's LX plan
left 421 MB of rung 8's intermediates in HBM, 1.5 GB at rung 16 and 3.3 GB at rung 32. The c8
decode step's suffix (lm head + softcap + draw) was the step's second-largest cost after the MoE
layers.

## Fix

- `sample_pad_vocab(V)` is V's own power of two, at least one stick (`SAMPLE_BLOCK`): a
  power-of-two vocab is its own pad.
- One flat first-max ramp: `rramp[i] = PAD_V − i` on the real lanes, 0 on the pads;
  `r = max(mask · rramp)` is the first maximal lane's ramp value, and
  `idx = PAD_V − r` reads it back through two `[1, BLOCK]` widen tables (`negones`, `padv`).
  Every value is an exact f32 integer: the mint refuses a padded row past 2^24
  (`SAMPLE_RAMP_EXACT`), naming the numbers.
- The sentinel (all-NaN row, #666) is `PAD_V`: no real lane is in the mask and a pad lane stages
  ramp 0, so `r = 0` with or without pad lanes. The chained head's tables run to
  `ChainStage::table_rows = sample_sentinel + 1` rows, and the chain's staging reads that stated
  extent instead of re-deriving it from the pad.
- The tables are one closed type, `subtile_ir::SampleTable`: its order (`ALL`) is the kernel's
  operand order, and each variant states its form (`Row`/`Stick`/`UniformCol`), shape, element
  type (`SampleElem`) and kernel parameter. The mint, the op registry's arity (`SAMPLE_ARITY`),
  the splice's signature, the bake's load-const tokens, the staging (`wiring::sample_staged_table`)
  and the worker's seat readback all name a table by its variant — the four literal arity `26`s
  and the operand numbers `1..=20` are gone with the tables they counted.
- Fifteen staged tables instead of twenty; the kernel's selection is one reduction and three
  wide ops instead of seven reductions and about thirteen.

## Result (nickm5, card 9f, gemma-4-26b-a4b-it bf16, vs bf87b6f80f)

- bake: the draw's LX plan keeps 40 of 47 intermediates at rung 8 (17.8 MB left in HBM, was
  421 MB), 26 at rung 16 (269 MB, was 1.5 GB), 8 at rung 32 (1.14 GB, was 3.3 GB).
- chat, 4 ABAB pairs, 64 tokens greedy: ITL 67.9 → 67.2 ms (−1.0%, every pair); TTFT flat
  (569–577 vs 568–576 ms); replies byte-identical in all 8 runs, and in the final tree's two
  (ITL 67.2 ms both).
- serve, 6 ABAB boots a side, 1 then 4 then 8 concurrent 64-token greedy requests (wall s):

  | | c1 | c4 | c8 |
  |---|---|---|---|
  | before | 5.03–5.04 | 11.56–11.57 | 21.61–21.62 |
  | after | 5.03 | 11.06–11.08 | 19.60–19.61 (one boot 20.10) |

  c4 −4.4%, c8 −9.3%, c1 flat. Every request's reply is identical across all twelve boots
  except one c8 request on one BEFORE boot (the baseline's own variance; the after side agrees
  on all six).
- memory: mandatory residency 54,783 → 52,765 MB, the rungs' allocations 30,745 → 20,098 MB, so
  the KV pool at `--gpu-memory-utilization 0.90` grows 214 → 1,135 pages (27,392 → 145,280
  positions, 2,942 → 15,606 MB).
- emulator: the minted granite sampler (49155 → 65536) draws every planted maximum exactly under
  the card's widen model (`sampler_on_emulator`, fixture regenerated).
