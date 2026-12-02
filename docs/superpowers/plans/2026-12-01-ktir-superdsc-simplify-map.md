# ktir-superdsc simplify — the map (step one: map before cutting)

Date: 2026-12-01. Base: upstream main `9c2fcd0b29`. Worktree:
`.claude/worktrees/ktir-sdsc-simplify` (branch `worktree-ktir-sdsc-simplify`).

## The handoff's central premise is false on main

The handoff ("radically simplify ktir-superdsc", 12-01) describes **four producers that build
`SdscOp`** and asks to fold them into one. The mapping found **one producer**. The consolidation
the handoff wants already happened on main; what remains is bulk (comments, copy-paste,
self-re-proofs) and dead code, not architecture.

Measured on main: 80,937 src lines (46 files) + 19,584 test lines (65 files) = 100,521 across 111
files; ~26.5k comment-only lines in src.

### What each of the "four producers" actually is

| Handoff's producer | Reality |
|---|---|
| `emit/lower_ktir_to_superdsc.rs` (12.1k) | **Shared assembler/body library** for the walk. Its one-op-per-function walk entry (`lower`) does not exist; `attn_at` does not exist anywhere (all mentions are stale doc links). ~9,240 lines (76.6%) production-reachable via three doors; ~103 lines dead; ~2,712 lines in-file `cfg(test)`. |
| `emit/whole_function.rs` (14.2k) | **The one walk.** `lower_function_folded` (4742–8006, ~3.3k lines) is the single SdscOp producer, reached by the model bake door and by triton-ktir-superdsc. The splice crate's `whole_function` calls are `cfg(test)` only. |
| `ir/bridge/tiled_op_sdsc_op/*` (9,205 lines, not ~4.8k) | **Opspec library** consumed by the walk, `wire.rs` (tests-only), `work_split`, `placement`. ~5,725 lines (62%) production; ~875 dead; ~1,490 tests-only in-tree; ~1,660 in-file tests. |
| `spyre/src/lower_subtile_tape_to_superdsc.rs` (12.1k) | **No SdscOp production at all.** Fact/layout library + bake orchestrator + ~4,100-line `spyre-emu`-gated numeric-gate block. Its one-time vendored emitter was already deleted (the :9161 comment records it). `tp_plan.rs`'s uses of it are tests-only. |

Production path: `SubtileIR → lower_subtile_tape_to_ktir::lower_graph_to_ktir →
ktir_superdsc_door::lower_op → whole_function::{lower_function,lower_walk} → lk::* assemblers →
bridge opspecs → SdscOp`. `ktir_groups_via_superdsc` refuses any op arriving with a
producer-built descriptor — there is exactly one descriptor mint.

### Corrections to the handoff's pointers

- `.claude/scratch/dxp-perf/re-proofs-inventory.md` — **does not exist** in this tree or any
  worktree. The re-derivations map below rebuilds its substance.
- `.claude/scratch/dxp-gate/gate.sh` — **does not exist**. The byte-identity gate is the in-tree
  `backends/spyre/crates/models/tests/bake_artifacts.rs`.
- The bridge is 9,205 lines, not ~4.8k.

## Verified dead code (zero non-comment callers repo-wide, tests included)

Checked symbol-by-symbol with repo-wide greps; **three agent misclassifications were caught and
corrected during verification** (`batched_walk_args`, the `HeadOutermostRequests` regime impl and
its Walk3 constructors, and `matmul_split_map` are all LIVE via `matmul_opspec_off_operands` —
they stay).

| Item | Location | ~Lines |
|---|---|---|
| matmul epilogue family (7 fns: `assemble_from_opspec_with_epilogue`, `_maybe_epilogue`, `assemble_matmul_off_maybe_epilogue`, `off_phys_m_maybe_epilogue`, `off_with_epilogue`, `off_phys_m_with_epilogue`, `off_phys_m_with_epilogue_gathered`) | bridge `matmul/assemble.rs` 587–957 | ~390 |
| `assemble_matmul_batched_seeded`, `assemble_matmul_batched_off` | bridge `matmul/assemble.rs` | ~60 |
| `matmul_opspec_batched`, `matmul_opspec_batched_off` | bridge `matmul/opspec.rs` 888–1022 | ~135 |
| `ReduceDivided` + `assemble_reduce_off_divided` | bridge `reduce.rs` 959–1007 | ~50 |
| `of_score_leg` | bridge `matmul/walk.rs` 68–93 | ~26 |
| `matmul`, `param_first_tile`, `program_score_scale` | `emit/lower_ktir_to_superdsc.rs` | ~103 |
| `note_chunk_prob_pin_bytes` (writer; field+reader stay — the term is in the bundle wire format, always 0) | `placement.rs` 1412–1422 | ~11 |

Total: **~775 lines**. All are in the worktree, uncommitted (see State).

Deliberately NOT deleted (entangled, needs a ruling):
- `prob_pin_bytes` field + `lx_prob_pin_bytes` reader: threads into `bundle/src/lib.rs:445` and
  bake.rs codegen — removing it changes baked artifacts.
- ~1,490 tests-only bridge lines (`matmul_opspec_split` ~340, phys variants ~204,
  `assemble_gather_copy` ~150, `assemble_matmul_placed`/`off_phys_m` ~130, attn-regime ctors
  ~110): their only callers are tests. Deleting them means deleting those tests — a
  docs/TESTING.md judgment, for the auditor.
- The spyre crate's `pub use` facade re-exports (`assemble_matmul_split` etc.): comments claim
  out-of-tree consumers (`scratchy-sdsc` — does not exist anywhere; `scratchy-forward-compiler-
  macro` — exists, uses none of them). Deletable, but it changes a public API surface.

## The re-derivations map (rebuilt; the inventory file was absent)

- `whole_function.rs` holds **~35 self-re-proof refusals** in seven clusters (walk's own `inter`
  map re-walked 8×; store/window agreement after the walk minted the region; sweep/band/tiling
  re-checks; probe-vs-real mint divergence; orientation agreement; geometry re-checks; 9×
  `layout: None` test arms). 175 `err()` sites total.
- **Index-entry run chunking: NOT a foldable double statement (auditor call, 12-01).** Re-examined
  at source: `emit::index_runs` (entries over multiple OPS, cap `stick × BUILD_CORES`),
  `bridge::stick_runs_chunks` (stick RUNS over ops, one a core) and `gather_copy_cores`'s mb split
  (one op over cores) are three different contracts that already share ONE law source —
  `work::index_core_split` + `CopyDims::ENTRIES_PER_OP`. Folding them would change semantics, not
  remove a second statement. The original map note over-read the similarity.
- `tiled_trips_alias` runs twice on the same ops, deliberately (spyre file :8493 and :9302).
- **Follow-up code cleanups found in the comment pass (12-01):** `ops_for_grouping`
  (spyre file ~:7192) is a no-op `ops.iter().collect()` whose `_fold` param is dead — the `Fused`
  behavior lives in `trip_kinds_for`'s reclassification; inline it at its one caller (:8504) and
  delete it. `assemble_attn` still named in two ktir-superdsc comments (sdsc_abstract ~:8595,
  lower_ktir_to_superdsc ~:5915) — flagged to the comment-cut forks.
- `QuantizedActivations` is threaded at two points (bundle pass and inside `door::lower`).
- Core-share arithmetic is NOT re-derived by the walk — it threads `layout` into
  `EwDivision`/`ReduceDivision`/`matmul_split_map_for`. The matmul cost search intentionally
  stays in the emitter.
- Pitch/run geometry flows emit→bridge (emit computes, bridge validates and mints).

## Other cuts (per the handoff, unchanged)

- **Comments:** ~26.5k comment-only src lines. Rewrite present-tense, no tombstones, no
  narrative. Biggest single lever.
- **Copy-paste:** whole_function ~241 non-test / ~612 with tests. Dominant: `def_of`+`splat_value`
  closure pasted 4× (436, 985, 1586, 1908); stick-permute prologue duplicated (5205/5213 vs
  5311/5319). Assemble.rs's repeated 8-line windows largely disappear with the epilogue deletion.
- **In-file tests:** ~7.3k lines of `cfg(test)` inside the three big src files (lk ~2.7k, wf
  ~2.9k, bridge ~1.66k) — relocation/split is possible but is not line deletion.
- **Stale doc links:** `attn_at` (door header, ktir_node, triton crates), `chunk_prob_pins`
  (placement, sdsc_abstract, emit/mod, lib.rs), `lower`, `scratchy-sdsc` re-export rationale.

## Gates

1. Byte-identical `bake_artifacts` on granite-3.1-2b, granite-3.1-8b fp8 tp4, gemma-4-12b fp8
   kv-fp8 — requires a senlib-rs checkout in the worktree (`git -C ~/git/senlib-rs worktree add
   <tree>/senlib-rs`); the main tree has none, and the handoff's `gate.sh` does not exist.
2. Spyre models crate OUT_DIR identical.
3. CI cost ≤ main's.
4. Clippy `-D warnings` for `backends/spyre --workspace` (minus the bake) and the spyre-hw
   emulator surface, against `scripts/ci-senlib-stub.sh`.
5. Line counts (code/comments/tests) per commit, before and after.

## State of the first cut — COMMITTED `d47cb80244`, VERIFIED

Branch `worktree-ktir-sdsc-simplify`, off `9c2fcd0b29`. Net −807 lines (643 code + 167 comment;
three compiler-proven transitive deaths deleted in fallout). Verification:

- `cargo check` clean; clippy `-D warnings` clean at the CI scope
  (`--features scratchy-models/granite-3.1-8b-instruct,scratchy-target-spyre-models/snt1p0
  --exclude scratchy-target-spyre-bake`).
- ktir-superdsc 389 unit tests + spyre crate 22 test binaries green.
- **Bake gate, 2b scope — the deletion is emission-neutral, PROVEN by null hypothesis.** The
  gate's pinned digests do not reproduce on this machine **even on base `9c2fcd0b29`**: both
  base and branch fail with byte-identical *built* digests (granite.rs `019e161b…`,
  images.bin `0c8b48b4…`, images.dict `fdc37292…`), while the pins (written by `01c78cca9e`/#1482,
  same senlib-rs `dc1d405`) expect `3db572c8…`/`9d2db0bc…`/`6d2f16a0…`. Branch ≡ base on every
  built artifact is the gate's own criterion, in its strongest form. The pin mismatch is a
  pre-existing main defect on this machine (prime suspect: rustc/toolchain — local is 1.100.0),
  NOT this change; the digests are not regenerated here because nothing in this change moves
  them.
- 8b fp8 tp4 scope — same proof, same shape: base and branch build byte-identical artifacts
  (granite.rs `5979f9e0…`, images.bin `ec570d93…`, images.dict `f82d47dd…`); the pins fail on
  base identically. `modules.rs` matches its pin on both scopes — only the device-compiler-emitted
  artifacts drift, i.e. the pin mismatch is machine-dependent compiler output, predating this
  change. (No gemma-4-12b pin exists: the bake_artifacts scopes are exactly the two granite ones.)
