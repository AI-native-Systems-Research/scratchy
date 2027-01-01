# Measuring and changing performance on a Spyre card

What to know before you trust a card number or chase one. Each item has gone wrong before.

## 0. Build for the card, then check the cards

- **Build with `cargo card --features <scope>`**, from this directory on a card host, e.g.
  `cargo card --features model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/4`.
  `cargo card` is this workspace's alias for the card build's invariants: the real senlib-rs crates, the
  oco route, `spyre-hw`, the chip and release. The scope is required. senlib-rs and senlib-rs-red must
  already sit beside the tree; nothing clones them ([`docs/BUILD.md`](../../docs/BUILD.md#building-spyre-for-a-card)).
  Any other command that compiles the card runtime needs `--config patches/senlib.toml`; without
  it, the build stops in `stubs/flex-rs`, which says so.
- **Check the cards with `spyre card info` before a card run.** It reports every card the host
  exposes: identity, PCIe root and NUMA placement, health and versions. Health is senlib-rs's
  judgment, the same one the boot claim makes: a card no process holds is opened once, booting it
  if needed, and must answer a 4 KiB DMA read within 100 ms; a card a process holds is never
  opened. `--probe` also runs a burst of DMA round trips on each healthy card. `--json` prints
  the report as JSON. It exits non-zero when a card is known bad.
  - A failing card has killed an A/B leg before.
  - The pod has 4 cards, so a tp/8 chat can't run there.
  - `spyre card info` says both before a run is spent on them.

## 1. Decode speed follows where the weights land, not just what runs

- Decode streams every weight on every token, so its speed depends on the device address the
  weight segment (seg1) begins at. Measured on granite-3.1-8b (#1429 7353653314, 7355662907,
  7356066470, 7356396703):
  - **An even 4 KiB page costs decode 1.2–1.7%.** At tp/4 that is 38.48–38.57 vs 38.01–38.16 ms a
    token; at tp/1, 132.2 vs 130.0. One matmul alone shows it too (~1.4%, MB1, #1429 7358488056),
    so it is the card's. #1511 makes every owned weight region begin on an odd page
    (`DeviceGen::WEIGHT_STAGGER_BYTES`, `SegmentHold::weight_window`), and #1518 makes every weight
    tensor begin on one (`bundle::WEIGHT_TENSOR_ALIGN_BYTES`): gemma-4-12b decode −0.6%.
  - **Inside the odd pages, a further ~0.1–0.3% depends on the model's own weight layout**: granite
    and gemma order the residues differently, and no model-free measurement predicts either. It is
    not a lever. Never pin a residue fit to the models you measured; a placement rule must be the
    device's fact or derived from the tape.
- The base is wherever the sessions prepared before the decode owner left the allocator's cursor.
  The batched-prefill anchor is prepared first (`worker/src/spyre_load.rs`, the anchor note), so
  **any change to the anchor's bundle can move decode**, even with byte-identical decode bundles.
  #1497 grew the anchor by 28 KiB and lost 0.5 ms a token to it.
- **If a change moves decode and the decode bundles are byte-identical, suspect placement first.**
  Boot both sides with `SCRATCHY_SDSC_SEGADDR_DIAG=1` and compare seg1's address, its page parity
  and its residue mod 64 KiB. Experiment CAR on #1429 is the bisect: run the change's host code
  over main's tapes.
- Ruled out, so don't re-measure it: the KV pool's size and its banks' placement don't move decode
  (pool 64–96 units, flat to 0.1 ms; #1429 7350113925…7350126472).
- Tried and dropped, so don't retry it:
  - **Allocating the decode owner before the anchor ("decode-first")** steadies decode but moves
    the lottery onto prefill. TTFT spiked in 3 of 8 runs and cold prefill rose 12.6 ms
    (#1429 7360784257).
  - **Pinning a base residue**, a constant fit to the models measured (#1513, closed).
  - **Staggering a weight's stick columns**, which streams no faster (MB2).

## 2. A comparison is only as good as its conditions

- **One tree, one command, both sides.** Bake wall time and peak RSS from two different trees
  decide nothing: a cross-tree RSS read once showed +72% for a change that measured −5.3% in one
  tree.
- **Interleave the sides and repeat.** r1 decode differences of 0.05 ms are real only when they
  hold in every pair, ABAB, across 4–8 pairs. Report the paired mean, not two medians.
- **Run every side under the same load.** A bake beside the card chats shifts prefill ~4%, so
  never compare a side run beside a bake with one run quiet.
- **c4/c8 boots are bimodal** (whether the warm-cached row is the first request the serve loop
  takes). Judge c8 per mode with 12 cold boots a side; 6 can't separate a lever from the draw.
- **Greedy text varies run to run at tp/4, on main too.** Compare replies by divergence point
  across several runs, never by one md5.

## 3. The collective FIFO, as measured (#1429 7349522479, 7351023467)

- A send's CB doesn't hold the FIFO: the CB after it starts a few cycles later. But a send retires
  only when its DMA lands (`sync: true`).
- A consume's CTRL barrier waits for every CB ahead of it, so it waits on any send still in flight,
  not just its own wait. Hoisting a send ahead of another fragment's consume buys nothing.
- Unsynchronized F-sends (`sync: false`) wedge the exchange (CB TimedOut, 3 of 3 runs). Don't build
  an overlap on them.

## 4. Where a prefill chunk's time goes

Start from the per-group RB_TIME table (`SCRATCHY_SDSC_RB_TIME=1`) and the roofline on #1429
(7319560677), not from intuition. Every memory-bound op, weight streaming included, tops out near
100–113 GB/s against a 170–205 GB/s spec. Matmuls are weight-bandwidth bound at 512 rows.
