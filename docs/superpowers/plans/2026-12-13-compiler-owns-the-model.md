# The compiler owns the model: plan

Spec: [`../specs/2026-12-13-compiler-owns-the-model.md`](../specs/2026-12-13-compiler-owns-the-model.md).
Baseline: main `05d1a4e933`.

Each step is one PR off current main. Nothing is stacked. A step starts only after the steps it
depends on have merged.

**Metal first, Spyre later.** Phases 0–3 are built and verified on Metal. Spyre code that a shared
change forces still changes in the same PR, because CI builds `backends/spyre`. Until phase 4, CI's
Spyre build and emulator tests are the only Spyre checks. Phase 4 tests the result on Spyre.

## How every step runs

1. A worktree off current main. I write every line.
2. Self-audit with `scratchy-purity-audit`; fix every finding before pushing.
3. Push to `origin`. Run the step's gates on this Mac, the Metal machine, when no other `scr`, mlx
   or bench job is running. CI covers the rest.
4. Open the PR with every evidence row filled. A pending row means the PR isn't ready.
5. An independent audit, by a fresh agent given the diff and this plan but not my conclusions. Each
   finding is fixed or disproved; none is relabelled as a follow-up. The audit checks the code
   against this plan and the purity rules, and adds no new scope.
6. The user merges.

While one PR is in audit, I code the next step that doesn't touch its files. A step that turns out
wrong is corrected here, in a dated "Correction" section, and isn't silently changed.

## Gates

### The gate builds

Gate stems, one per kind of weight or state:

| Stem | Covers |
|---|---|
| `smollm2-135m` | dense KV |
| `gemma-3-12b-it-parity-tiny` | sliding window |
| `glm-4.7-flash-parity-tiny` | MLA + MoE |
| `qwen3.5-0.8b-parity-tiny` | GDN hybrid |
| `nemotron-3-nano-30b-a3b-mamba-parity-tiny` | Mamba hybrid |
| `modernbert-base-1-layer-parity-tiny` | no KV read |
| `qwen3.8-27b-dflash2` | draft rings |
| `qwen2.5-vl-3b-instruct-parity-tiny` | vision |

The builds over them:
- **G1:** every gate stem, dense.
- **G2:** `quant/mlx-affine-b4-g64-qembed` over `smollm2-135m`, `qwen3.5-0.8b-parity-tiny` and
  `glm-4.7-flash-parity-tiny`.
- **G3:** `quant/fp8-dynamic-per-tensor` over `smollm2-135m`.
- **Phase 3 only:** each family step adds the builds of its own presets.

### Which gate applies to which kind of step

| Kind | Evidence rows |
|---|---|
| **Moves only** | `git diff --color-moved=dimmed-zebra main...` shows only moved lines; `OUT_DIR` identical (below) for G1–G3 on Metal; CI green |
| **Same behavior** | `OUT_DIR` identical for G1–G3 on Metal, or the exact emitted lines that change, listed and explained (a facts constant changing form), and nothing else; Metal `tape_hashes` passes unchanged; CI green |
| **Runtime change** (2.2, 2.3, 2.4) | the **same behavior** rows, plus **speed vs main** (below) |
| **Generated loading** (phase 3) | Every loaded weight buffer's hash equals main's (step 0.2's test) for the family's gate models; `scr chat --temperature 0` output identical to main's; **speed vs main**; `startup` no slower, ABBA (main, PR, PR, main); rustc instruction counts vs main for the models crate; CI green |
| **Crate split** | Cold build of the models crate, instruction count per rustc vs main, each side in a fresh target dir; no regression without the user's acceptance of the number |

### `OUT_DIR` identity

One `CARGO_TARGET_DIR` per tree.

1. From `backends/metal`, build main and the branch with the same features: `cargo build -p
   scratchy-target-metal-models --features scratchy-models/<stems>,vision[,scratchy-quantizations/<preset>]`
   (`vision` for the vision gate stem, as CI's macOS job builds it).
2. For each crate named `scratchy-target-metal-*` that has a build script, `diff -r` main's
   `build/<crate>-*/out` against the branch's.

These are plain cargo and diff commands, not an out-of-tree script (P12).

### Speed vs main

Equal weight hashes can't see where the weights land, and placement moves decode. So every
**runtime change** and **generated loading** step compares decode tok/s and TTFT with main:

- `scr chat <model> -q "write about the history of france" --max-tokens 64 --bench` on
  `smollm2-135m` and on the step's gate models, ABBA (main, PR, PR, main). Each new binary's first
  launch is discarded, and no other `scr`, mlx or `cargo` job runs alongside.
- **Regressions.** A slower decode or TTFT that holds in every pair is a regression, and it blocks
  the step however small it is.

## Decisions only the user makes

- **D2: step 2.4 changes the shared scheduler.** It starts only on an explicit go-ahead.
- **D3: step 1.3 extracts crates.** It shows its build-time number before merge.
- **D4: phase 3 deletes the hand-written loaders on both backends.** The user OKs the family order
  below before 3.1 starts.

## Phase 0: groundwork

**0.1 This spec and plan.** Merged as a docs PR.

**0.2 The weight-hash test.**
- An in-tree `#[ignore]` test in Metal's models crate (Spyre's is added in phase 4). It loads a cached checkpoint through
  the normal loader and prints one `<weight>  <sha256 of its device bytes>` line per loaded weight,
  sorted.
- It lands on main first, so main can produce the baseline the phase-3 gate compares against.
- It's a measuring instrument, not a golden. Nothing pins its output.
- Kind: new test, no behavior change. Gate: CI green; its output on main for `smollm2-135m` pasted.

## Phase 1: boundaries

**1.1 Split `codegen.rs` into modules.** Kind: moves only.
- Becomes `crates/compiler/macros/src/codegen/` with:
  - `weights/`, from lines 50–7310:
    - `prefix.rs` (50–205)
    - `field_load.rs` (206–1990)
    - `fingerprint.rs` (2061–3078)
    - `weights_struct.rs` (3079–4211)
    - `dims.rs` (4212–4747)
    - `accessors.rs` (4750–7310)
  - `graph.rs` (7311–7520)
  - `facts.rs` (7521–8700, plus `rms_norm_eps` and `norm_weight_runtime_offset` from 1991–2060)
  - `emit.rs` (8703–8907)
  - Tests (8942–11273) move beside the modules they test.
- `pub(crate)` stays as it is. Nothing is renamed.

**1.2 Module dependency direction.** Kind: moves only.
- `weights`, `graph` and `facts` don't depend on `emit`.
- `facts` doesn't depend on `weights`.
- Any cycle found is broken by moving the item to the module that owns it.
- The step lists the module graph in the PR body.

**1.3 Library crate for the passes (D3).** Kind: crate split.
- The target-neutral passes the macro runs (`fuf`, the `codegen` modules, `typed_shapes`,
  `tp_lowering`, `to_wavefront`, `rows_lowering`, …) move to a library crate under
  `crates/compiler/`.
- The macro crate keeps only the `#[forward]` entry points.
- `OUT_DIR` identical, plus the crate-split row.

**1.4 Generated model dispatch, no registry, no `dyn` model.** Kind: runtime change, plus the
crate-split row's instruction counts (the worker becomes generic). Runs right after 1.1, before
0.2.
- **Why.** The set of models a build compiles is fixed at build time, so choosing one at load
  is a `match` the compiler generates, not a registry walked at startup.
- **What's there today:**
  - every compiled variant `inventory::submit!`s a row (`crates/compiler/macros/src/lib.rs:1886`,
    `vision_glue.rs:410`, `backends/metal/crates/compiler/src/dispatch.rs:233,472`,
    `backends/spyre/crates/compiler/src/lib.rs:259`);
  - `scratchy_forward_compiler::try_load` walks the rows, through `TargetRegistration`,
    `ArchRegistration`, `ArchFacts` and `ScratchyMmRegistration` in `crates/compiler/src/arch_registry.rs`;
  - it returns `Box<dyn MetalWeights>` or `Box<dyn ScratchyWeights>` (`dyn MultimodalForward`
    for vision), which the worker drives.
- **What replaces it:**
  - the generator that already writes each target's models crate (`crates/models/build`) emits
    one closed `enum` with one arm per compiled variant, its `load` (the arch name and
    fingerprint `match`), and its forward and info methods, each a `match` over concrete
    `Weights`;
  - the worker is generic over the target's compiled-model type, and the CLI names the
    models crate's enum;
  - the registry types, the model `inventory` rows and the model trait objects are deleted, on
    Metal and, because the walk is shared, on Spyre in the same PR.
- **Gates:**
  - **same behavior** rows, with the emitted lines that change listed: the `submit!` rows go and
    the enum comes in;
  - `tape_hashes` unchanged;
  - **speed vs main**, including `startup`;
  - rustc instruction counts for the models, worker and CLI crates vs main;
  - CI green, with Spyre at CI's build and emulator tests;
  - tk-rs's readers of anything deleted, listed.
- **Outside this step, recorded:** the serving stack's trait objects (`Worker`, `Executor`,
  `EngineCoreClient`, the tool and reasoning parsers, `SpecDecodeBackend`, `Proposer`,
  `WorkerFactory`), `KVCacheManagerOps` (the state axis, 2.3 and 2.4), objc2's protocol objects
  (`ProtocolObject<dyn MTLDevice>` is how objc2 types Apple's API), and the other `inventory`
  registries (baked tokenizers, GGUF specs, Spyre bundles, backbone dumps).

## Phase 2: the StatePlan

**2.1 One state pass.** Kind: same behavior; `OUT_DIR` identical.
- `StatePlan::of(&Fuf, &ModelParams)` in `codegen/facts/state.rs` (or its crate after 1.3)
  produces each layer's state kind and geometry.
- It replaces:
  - `KvCacheLayers::of`, `fuf_kv_rope`, `kv_cache_layers_of`, `mla_of`, `RecurrentDims::of`;
  - the bodies of `emit_recurrent_state_arm_body` and `emit_kv_layer_geometry_arm_body`;
  - all 14 call sites (spec, "The compiler").
- Every consumer reads the plan. It still reads the same config keys.

**2.2 The body names its state.** Kind: runtime change; tapes identical, facts constants change
form, and Spyre's and Metal's readers of those facts change.
- **Classifier:** a new `ExternKind::RecurrentState`, written `recurrent[layer]` in the DSL. The
  shape signatures of `gated_delta_net` and `mamba2` take it.
- **DSL bodies:** `recurrent[layer]` is added to every body that calls those ops. That's every
  `qwen3-5*.py` and `nemotron-h*.py` carrier, plus any other caller a grep finds. The torch
  reference keeps running the same text.
- **Geometry from shapes:**
  - GDN and Mamba geometry is minted from the op's operand shapes, and the `RecurrentDims` config
    lookup is deleted.
  - MLA's latent row form and KV RoPE come from the state type the op fixes. Both whole-graph scans
    are deleted.
- **`ModelFacts`:** its `kv_layers`, `attention.latent` and `gdn` options become one typed
  per-layer `StatePlan`. The step lists every facts-constant line that changes. Spyre's and
  Metal's readers of those facts follow in the same PR.
- **Locks:**
  - A stateful op can't be classified without its state extern.
  - State geometry has one constructor, and it reads operand shapes.

**2.3 State crates.** Kind: runtime change (moves, plus generated pool layouts).
- `crates/state/kv` takes the neutral part of `KvCachePool` and `kv_int8` from `scratchy-layers`.
- `crates/state/decoder/gdn` becomes `crates/state/recurrent`.
- A shared `SequenceState` trait describes how a kind of state pages, snapshots and restores.
- Pool layouts are emitted from the `StatePlan`. The `usize` geometry fields go, leaving the block
  count and per-request bindings.
- The step decides from the code which of Spyre's `KvPool`/`BakedPool` and Metal's `DraftRingPool`
  layout is neutral, and moves only that part.
- tk-rs readers of the moved paths are listed.
- Gate: the runtime-change rows, plus `scr chat --temperature 0` identical to main on
  `smollm2-135m` and `qwen3.5-0.8b` (Metal).

**2.4 The scheduler drives state through the trait (D2).** Kind: runtime change.
- `RecurrentStateOps` and `StateSnapshots` become trait-driven, and the scheduler names no kind of
  state.
- Every existing scheduler test is kept unchanged.
- Gate: the runtime-change rows, plus `scr chat --temperature 0` identical to main on
  `qwen3.5-0.8b` with a prefix-cache hit (the same request twice).

## Phase 3: the LoadPlan (D4)

**3.1 LoadPlan IR, emitter and the checkpoint door, for the dense family.** Kind: generated
loading.
- **The IR:** each weight's source tensor, dtype and shape as types, its transform, and its
  destination field. It's derived from the accessors × the arch's safetensors layout × the preset
  × tp.
- **The door:** `emit_fingerprint_check` grows into the one generated check of the checkpoint
  header against the compiled manifest.
- **What the dense family replaces:**
  - `Embedding::load*`, `RmsNorm::load`, `LayerNorm::load`, `LinearLayer::load_dense*`,
    `load_raw`;
  - `load_layered_{embedding,rms_norm,layer_norm,linear_dense}*`, including the vision and sharded
    variants.

  These become straight-line generated reads into the existing generated `Weights` fields. The
  hand-written entries are deleted on Metal and Spyre in the same PR.
- **What a target supplies:** a const ABI table of primitives (map, copy to slot).

**3.2 to 3.7: one family per step**, each deleting its hand-written loaders on both targets. Gate
models are the family's own gate stems with its presets.

| Step | Family | What it replaces |
|---|---|---|
| 3.2 | MLX affine | `load_affine_quant*`, `*_affine_dequant*`, `AffineQuantEmbedding::load`, the `_mixed` and `rows_concat` forms |
| 3.3 | fp8 and nvfp4 | `Fp8Linear`, `Fp8BlockLinear`, `load_nvfp4`, the fp8 layered loads |
| 3.4 | Integer formats | GPTQ, AWQ, Marlin (`MarlinLinear::load*`, `alloc_marlin_workspace`), bnb nf4 (`upload_bnb_code`, `alloc_bnb_dequant_scratch`), ggml |
| 3.5 | MoE banks | `FusedMoELayer`, `SharedFusedMoELayer`, `GemmaRouterLayer`, `GptOssMoELayer`, `SwitchGluExpertsLayer`, `DeepSeekV2*` |
| 3.6 | Recurrent bundle | `GatedDeltaNetLayer::load` |
| 3.7 | Rotary | the five `RotaryCache::new_*_from_gpuweights` constructors become generated tables, or a device op if the tables are too big to bake (the step measures which) |

At the end of 3.7:
- `GpuWeights`' name map, `take(&str)`, `take_cpu(&str)` and `contains(&str)` are deleted.
- The spec's counts are zero.

**3.8 The generated arena.**
- The weights become one generated typed arena, and each tape step names its weight's slot.
- The hand-written layer structs in `scratchy-layers` are deleted.
- `scratchy-ir` drops its dependencies on `scratchy-layers` and `scratchy-quantizations`.
- Kind: generated loading, plus the crate-split row.

Every phase-3 PR lists the tk-rs readers it breaks (`crates/cuda/src/weights.rs` reads
`GpuWeights`).

## Phase 4: Spyre

This phase starts once phases 0–3 are verified on Metal. Each Spyre check compares against the
plan's baseline commit `05d1a4e933` and against current main.

**4.1 Spyre's gate scope and `OUT_DIR` identity.**
- Build G1–G3 for Spyre: from `backends/spyre`, `cargo build -p scratchy-target-spyre-models
  --features scratchy-models/<stems>,scratchy-target-spyre-models/snt1p0[,scratchy-quantizations/<preset>]`.
- Any gate stem Spyre doesn't compile at the baseline commit is listed with the reason the build
  gives.
- For the steps that were moves only or same behavior on Metal, Spyre's emitted code
  (`scratchy-target-spyre-*` `out/` dirs) is diffed against the baseline commit's.

**4.2 Spyre's weight-hash test**, the Spyre counterpart of 0.2, comparing every loaded weight's
hash with the baseline commit's.

**4.3 The card matrix.**

`OUT_DIR` identity and weight hashes are checked at build time; neither boots a card. Each cell
runs on the baseline commit and on current main:

| Card model | Scope | tp widths |
|---|---|---|
| granite 8B | `model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel` | tp/1, tp/2, tp/4, tp/8 |
| gemma 12B | `model/gemma-4-12b-it,quant/fp8-dynamic-per-channel` | tp/1, tp/2, tp/4, tp/8 |

- **The cells are the baseline commit's.** A cell the baseline commit can't build, boot or chat
  is recorded with the reason and dropped.
- **Hosts.** Each cell is built with `cargo card --features <scope>,tp/<n>` from
  `backends/spyre-hw`. The pod has 4 cards, so the tp/8 cells run on an 8-card host.
- **Order.** granite tp/4 runs first.
- **Checks before each run.** `spyre card info` runs before every run.
- **What each cell must show.** A `spyre chat --temperature 0` on current main that matches the
  baseline commit's.
  - Greedy text varies run to run at tp/4, on main too (`backends/spyre-hw/CLAUDE.md` §2). So a
    cell runs the same prompts several times a side and compares where each reply diverges with
    main's own spread, never one md5.
  - gemma is compared at `--temperature 0` only, because its top-k/top-p has no card leg.

**4.4 Card speed vs the baseline commit.**
- granite tp/4 and gemma tp/4, interleaved ABAB for 4–8 pairs, every side under the same load.
  The report is the paired mean.
- If decode moves while the decode bundles are byte-identical, both sides boot with
  `SCRATCHY_SDSC_SEGADDR_DIAG=1`, and the report gives seg1's address, its page parity and its
  residue mod 64 KiB (`backends/spyre-hw/CLAUDE.md` §1).
- A slower decode or TTFT that holds in every pair is a regression, and it's fixed before
  this plan is done.

## Tracking

Progress is tracked in this plan. Each step's PR links the plan and quotes its row. No issues are
opened for this work unless the user asks.

## Correction, 2026-12-13

- **Stacked branches.** The plan runs end to end in one unattended run, and the user merges
  afterwards. So a step that depends on an unmerged step is coded on a branch stacked on that
  step's branch, and is gated and audited against that base alone. The PRs open and merge in
  order. Steps that depend on nothing unmerged stay off main.
- **1.4 added; 0.2 follows it.** 1.4 (generated model dispatch) was added and runs after 1.1.
  0.2 stacks on it.
- **0.2 is test-only.** It enumerates the loaded weights through the `ModelSources` walk every
  model already emits. It reaches that walk through 1.4's generated model enum, so it needs no
  trait-object hook. A gate stem main's loader refuses is reported as refused. Making it
  load would change behavior, so it isn't part of 0.2. A first attempt grew to 29 files: it
  changed the fingerprint gate, the RoPE-table construction and the KV cache. That attempt was
  reset.

## Correction, 2026-12-14

- **1.3 dropped.** Its premise was wrong. `scratchy-forward-compiler-macro` is not a proc-macro
  crate: it is a plain library (`crates/compiler/macros/Cargo.toml`), every target's compiler
  crate imports it (`scratchy_forward_compiler_macro::target`), and its tests run. No
  `#[forward]` macro is left to be a shell, since each target's models build script calls
  `compile_carrier` itself. So a split would only move the passes into a second crate beside a
  shell holding `compile_carrier` and `parse_python_file`, and would add a crate boundary to the
  build for nothing. The spec's crate direction already holds: the passes are a library. Phase
  2 refers to "its crate after 1.3"; the StatePlan stays in `codegen/facts/state.rs`.
- **The plan's other two 2.1 targets were already gone.** `emit_recurrent_state_arm_body` and
  `emit_kv_layer_geometry_arm_body` left with the registry in 1.4, so 2.1 replaced the rest.

## Correction, 2026-12-15: a quant format is preset data

**What went wrong.** 3.2 and 3.3 turned hand-written loaders into generated per-format Rust
(`DensePlan::Fp8Linear`, an fp8 branch in `field_load`, an affine branch beside it). That kept the
~110 `QuantMethod::`/`StorageFormat::` match sites the spec says the compiler must not have: a
format was still a Rust variant with an arm in the fingerprint, the load plan, the lowering, the
tp split and the dedup signature. The spec's weights axis is accessors × layout × **preset** × tp;
a preset that the compiler can only read through per-format Rust is not an input, it is a switch.

**Already done (3.3, `2675800f40`).** Every format no target runs is deleted rather than ported:
GPTQ, AWQ, compressed-tensors int4, Marlin, bitsandbytes, GGUF/ggml (user, 12-15) and NVFP4.
What is left is fp8 (per-tensor, per-channel, block), MLX affine and MXFP4. The 3.4 row is done
by that deletion.

**The rule.** A format is data in its preset; the compiler reads it through one generic path.
Adding a format is a preset, plus one `scratchy_tensors::codes!` row and its dequant shader only
when no kernel decodes its codes yet. No format name appears in a compiler pass.

### The schema

**Encodings**, `crates/models/quantization/encodings/<name>.json`, one per way a weight's codes
are stored. Each states:
- `decode`: the `codes!` row whose kernels decode the codes (`affine`, `mxfp4`), or `cast`
  (fp8: each code is a value of its stored dtype, times its scale);
- `params`: the names of the knobs a preset sets (`bits`, `group`, `block`); their legal values
  are the `codes!` row's, never restated in the encoding;
- `tensors`: each tensor's suffix, role (`codes`, `scale`, `bias`, `input_scale`), dtype, and
  shape as dim expressions over the weight's `n`, `k` and the params, in the same expression
  language the weight manifests use (`["n", "k * bits / 32"]`, `["n", "k / group"]`,
  `["n", "1"]`, `[]`, `["cdiv(n, block)", "cdiv(k, block)"]`). A `/` must divide exactly:
  that is the law, stated by the shape itself, so there is no separate `laws` list.

Every fact a pass needs follows from these:
- **Kernel facts:** the decode row plus the scale's grain, read off the scale's shape: rows per
  scale (1, `block`, or all) by inputs per scale (`group`, `block`, or all). Affine is
  (1, group); MXFP4 (1, 32); fp8 per-channel (1, all); per-tensor (all, all); block
  (block, block). A static activation scheme is an `input_scale` tensor.
- **The checkpoint door:** the probe weight's tensors at their shapes and dtypes. A compiled
  variant rejects a checkpoint carrying a suffix that another compiled encoding has and its own
  lacks (the `.scales` and `.weight_scale` markers, derived instead of written).
- **The load:** one read per tensor at its stored dtype into a generated slot.
- **The tp split:** a tensor dim whose expression is a function of `n` splits as `n` splits; a
  dim that is not replicates; a law that the per-rank extent breaks fails the build.

**Presets** keep `quantization_config` as the checkpoint's own words only: it is the match key
Hub completion compares a repo's config against (the repo's block must contain the preset's),
and no compiler pass reads its fields. Each preset adds a `storage` block, scratchy's own:
- `encoding` and its `params`;
- `quantizes`: which consumers' weights are stored encoded (`matmul`, and `embedding` for a
  `-qembed` preset); a tied head follows the embedding's storage;
- `ignore`: module suffixes or `re:` patterns kept dense (fp8's `lm_head` moves here from a
  hard-coded rule);
- `overrides`: per-suffix params (today's `bits_overrides`);
- `gain_offset_folded`: the MLX convert layout's RMSNorm gains (today's `is_mlx_affine` test in
  `codegen/facts`).

A model's `overrides.json` states its per-module map (`storage.modules`, path → params; exact
membership is authoritative, as OptiQ's is today), its KV-scale statement and a sidecar head's
storage in the same schema. Today's MLX-dialect copies of those maps are converted, not kept
beside it.

### Steps

Each stacks on the last, deletes what it replaces, and is gated as the plan's gates say.

| Step | What | Deletes | Gate |
|---|---|---|---|
| 3.3a | Encodings, `storage` blocks, one resolver giving each weight a `Storage` (encoding + params); every pass that matched on a format asks the `Storage` instead | `QuantMethod`, `QuantizationConfig::parse`, `StorageFormat`, `Fp8ActivationScheme`, the per-format arms in `quantization.rs`, `lib.rs` (dedup), `codegen/facts`, `config.rs`, `prefix.rs`, `weights_struct.rs` | `OUT_DIR` byte-identical on the gate stems at every preset |
| 3.3b | The fingerprint from the encodings | its per-format suffix and marker code | accept/reject over every cached gate checkpoint, weight hashes |
| 3.3c | One generic load and runtime weight type, routers included | `Fp8Linear`, `AffineQuantLinear`, `AffineQuantEmbedding`, `LinearLayer`, `take_affine_dequant_checked`, `AffineExtent::new`, `AffineParts::new` (the value-door ratchet back to 10) | weight hashes, greedy text, ABBA |
| 3.3d | `GemmWeight`/`ExpertWeight` carry the decode row and grain; each target's support is a const table of decode rows | `Fp8Dynamic`/`Affine` variants, `AffineInt4`, `ExpertQuant`, `lowers_preset`'s name test | `OUT_DIR` tapes identical; tk-rs readers listed |
| 3.3e | The tp split from the shape expressions | the per-format scale splits in `tp_lowering` | tp tape hashes identical |

3.5's MoE banks then load through 3.3c's path.

**3.3a as built.** The kernel facts are read at a probe extent (`n = k = 2^20`): the code width
off the codes' cols, the grain off the scale's dims. The dedup signature reads each storage's
decode, width and how its scale is read (`ScaleRead`: a per-tensor scale is read as every row's,
so fp8 per-tensor and per-channel share a forward as before; a block scale is read by its grain).
One `OUT_DIR` change: the block-fp8 fingerprint sniffs its encoding's scale suffix,
`weight_scale_inv` (the HF-native block format), where it hard-coded `weight_scale`; block fp8
lowers on no target, and 3.3b verifies it on the pod.

**3.3b as built.** The probe is a weight of the program: the q leaf of the first attention layer,
or the packed concat that reads it (DFlash2's `qkv_proj`). It is read at its own storage from
`storage_for_weight`, never the default's: gpt-oss OptiQ stores its attention as 8-bit affine
under an MXFP4 default. Its extent comes from the manifest. A variant requires two things of it:
- each tensor its encoding stores beside its codes, at the dims and dtype the encoding states
  at that extent (`Storage::side_at`; unit dims aside, so compressed-tensors' `[1]` is AutoFP8's
  scalar);
- none of the suffixes another encoding stores and its own doesn't (`Storage::foreign_suffixes`).

These replace the written `.weight_scale`/`.scales` markers, the `input_scale` test, the
block-fp8 2-D heuristic and the cast-only scale sniff. The embedding's columns and an expert
bank's packed width are its reader's codes cols. A table read only as a renamed tied head
(Gemma 4's drafter) takes that head's storage, and a table no weight reads checks its rows only.

Every fp8 preset is now strict about its scale's shape. A per-tensor variant refuses a
per-channel checkpoint, and the reverse; before, either accepted both.

The block-fp8 suffix is verified against `Qwen/Qwen3-0.6B-FP8`'s header (`weight_scale_inv`
`[16, 8]`), not on the pod: no target lowers block fp8.

The affine probe's scales are checked twice: by this identity and by the door's `AffineExtent`.
3.3c moves the door onto the encodings' `side_at` and folds the identity's positive check into it.
