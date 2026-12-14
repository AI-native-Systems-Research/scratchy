# The compiler owns the model

## The point

Scratchy is a compiler for DSLs. A build names one model, one checkpoint layout, one quant preset
and one tensor-parallel width. From those inputs the compiler emits **all** of the code that knows
about the model: the weight loader, the layout the weights land in, the sequence state the forward
keeps, and the tape that plays them. The runtime holds primitives only: map a file, copy bytes to a
device slot, allocate a pool of N blocks, launch a kernel. It never sees a tensor name, a layer
type, a quant layout or a state geometry.

`dsl_math + weights → weight_loader_fn() + forward_fn() + instruction_tape`
(CLAUDE.md) is the rule this spec makes true for the first two outputs. Today only the tape is
fully generated.

## Three axes, kept orthogonal

| Axis | Where it is stated | What derives from it |
|---|---|---|
| **The math** | the `@forward` body (`crates/models/arch/dsl/<arch>.py`) | the tape |
| **Weights** | the body's weight accessors × the arch's safetensors layout × the quant preset × tp | the **LoadPlan**: every weight's source, dtype, shape, transform and arena slot |
| **State** | the body, at each use (`kv_cache[layer]`, `recurrent[layer]`, …) | the **StatePlan**: every layer's state kind and geometry, as types |

Deployment (quant, tp, workload rungs) stays the orthogonal build scope it is today. A fact is
stated once, on one axis. An attribute on `#[forward(...)]` carries only what the body cannot say
(rungs, the image processor).

## Where the code is today (main `05d1a4e933`)

### The compiler

- `crates/compiler/macros/src/codegen.rs` is 11,273 lines in a proc-macro crate:
  - 50–7310 weight loading (prefixes, `FieldLoad` planning, affine and Marlin plans, MoE configs,
    fingerprints, the `Weights` struct, accessors);
  - 7311–7520 graph queries;
  - 7521–8700 state and model facts;
  - 8703–8907 model emission;
  - 8942–11273 tests.

  None of it can be reused or tested outside the macro crate.
- State is worked out in 14 places, from three different sources:
  - **Paged KV.** Derived from the dataflow: `KvCacheLayers::of` collects the layers whose unrolled
    ops name `kv_cache[layer]`.
  - **MLA.** Its latent rows are found by scanning the whole graph for an `MlaAppend`
    (`codegen.rs` `mla_of`). KV RoPE is decided by a second whole-graph scan (`fuf_kv_rope`). The
    dimensions are config keys read by name.
  - **GDN and Mamba-2.** The forward never names this state. The op uses "the ambient
    `ForwardCtx::recurrent_state`" (`crates/compiler/frontend/src/classified.rs:577`). The geometry
    comes from `RecurrentDims::of` (`codegen.rs:8476`), which checks whether the config contains
    `linear_num_key_heads`, … or else Mamba's keys. Whether the forward contains a `gated_delta_net`
    plays no part.

  The 14 call sites: `codegen.rs` 8339, 8536, 8586, 8595, 8799–8801, 10005, 10411; `lib.rs` 1193,
  1235, 1294, 1337; `config.rs` 4165.
- `ModelFacts` (`crates/compiler/ir/src/model_facts.rs`) carries state as separate options:
  `kv_layers`, `attention` (whose `latent: Option<Mla>` sits inside it), `gdn`, `drafter`,
  `capture_slots`.
- `scratchy-ir`, the facts vocabulary, depends on `scratchy-layers` (runtime layer types),
  `scratchy-quantizations` and `scratchy-state-decoder-gdn`.

### The loader

The generated loader calls **93 distinct `crate::__gpu::…` names**: a hand-written runtime loader
library that each target provides. They include:
- `LinearLayer::load_dense_sharded`, `load_layered_linear_affine_quant_mixed`,
  `GatedDeltaNetLayer::load`, `FusedMoELayer::load_affine`;
- five `RotaryCache::new_*_from_gpuweights` constructors.

Those loaders look tensors up by name at runtime:

| Count | Where |
|---:|---|
| 120 | `format!("{prefix}.…")` tensor names. Metal: `layers_moe.rs` 35, `layers_quant.rs` 28, `aot.rs` 3, `layers.rs` 2. Spyre: `layers.rs` 12, `layers_moe.rs` 6, `layers_quant.rs` 4, `loaders.rs` 4. Shared: `crates/layers/src/layers.rs` 16, `weights.rs` 10. |
| 17 | `contains(&format!…)` presence checks, e.g. whether a layer has a `.bias` (Metal `layers_quant.rs:396`; Metal 10, Spyre `superdsc_bake.rs` 5, shared 2) |
| 19 | `HashMap<String, …>` (`crates/layers/src/weights.rs` 13; Metal `weights.rs` 3, `layers_quant.rs` 1, `tape/lowering.rs` 1; Spyre `superdsc_bake.rs` 1) |
| 142 | hand-written `fn load*(` (Metal 50, Spyre 90, shared 2), plus the 5 generic `load_layered_*` in `crates/layers/src/loaders.rs` |
| 23 | hand-written layer structs in `scratchy-layers` (`Linear`, `MarlinLinear`, `Fp8BlockLinear`, `GatedDeltaNetLayer`, `DeepSeekV2Fp8BlockMoELayer`, …) |

### State pools

Each pool is a runtime struct with `usize` geometry, and they live in unrelated places:
- `KvCachePool`: `scratchy-layers`, a crate for layer type definitions.
- `GdnStatePool`, `GdnSeqSlots`, `GdnStateLayout`: `crates/state/decoder/gdn`, which Mamba shares
  as well.
- Spyre's `KvPool` and `BakedPool`.
- Metal's `DraftRingPool`.

The shared scheduler carries operations specific to recurrent state (`RecurrentStateOps`,
`StateSnapshots`; 205 references in `scheduler/core.rs`) beside its KV logic.

### Consumers outside this tree

tk-rs (CUDA) builds the shared crates at a pinned commit and reads
`scratchy_layers::weights::GpuWeights` (`crates/cuda/src/weights.rs:21`) and
`scratchy_subtile::handoff`. A change to either breaks its daily canary, which names the commit;
tk-rs then moves its pin.

## The end state

1. **The LoadPlan.** It's typed IR, derived once, in a library crate. The emitter turns it into
   straight-line code: constant tensor names, constant dtypes and shapes as types, constant arena
   slots.
   - The checkpoint is read through **one generated door**. The door compares the header with the
     compiled manifest, extending today's generated `emit_fingerprint_check`; this is the approved
     data→type door (#1094). After the door, the only possible failures are I/O.
   - The weights are one generated typed arena. A tape step names its weight's slot.
   - The `crate::__gpu` loader library is gone. A target supplies byte-moving primitives as a
     const ABI table.
2. **The StatePlan.** It's typed IR derived from the state the body names:
   - Every stateful op takes its state extern. The op fixes the state's kind (`Kv<PerHead>`,
     `Kv<Latent>`, `Kv<Window<W>>`, `Recurrent<Gdn<…>>`).
   - The geometry is minted only from the op's operand shapes.
   - `ModelFacts`' state options become one typed per-layer list.
   - Pool layouts are generated. The only runtime inputs are the block count (from the memory
     budget) and per-request bindings.
3. **State crates.** One shared trait says how each kind of state pages, snapshots and restores,
   and each kind has one home under `crates/state/`:
   - `crates/state/kv`;
   - `crates/state/recurrent`, which GDN and Mamba already share and the VAE conv cache will.

   The scheduler drives state through that trait.
4. **Model dispatch is generated.** The models a build compiles are a closed set, so each target's
   models crate gets one generated enum with one arm per compiled variant. Its `load` is a `match`
   on the arch name, tp width and fingerprint, and every model method is a `match` over concrete
   `Weights`. The workers are generic over it. The `inventory` model registry, the shared
   `try_load` walk and the model trait objects (`dyn MetalWeights`, `dyn ScratchyWeights`,
   `dyn MultimodalForward`) are gone.
5. **Crate direction:**
   1. `tensors`
   2. `ir` (facts only, with no runtime types)
   3. `state/*`
   4. the compiler passes (a library)
   5. the `#[forward]` macro (a shell)
   6. targets and serving

   A crate can't reach anything it doesn't depend on, so the graph itself enforces the
   boundaries.

### The locks

Each count above reaches zero by structure, not by a test or a ratchet:
- `WeightMap::take(&str)` / `contains(&str)` and `GpuWeights`' name map are deleted, so no runtime
  code *can* name a tensor.
- A stateful `OpKind` can't be classified without its state extern.
- State geometry has one constructor, which reads operand shapes.
- `scratchy-ir` has no dependency through which a runtime type can reach it.
- No model registry type exists, so a loaded model can only be the generated enum.

## Out of scope, listed as known debt

- Model names in the shared compiler (P7): `DeepSeekMoeCfg`, `gemma_router_affine_ts` and
  `DFLASH2_BLOCK_LANES` in `codegen.rs`.
- CUDA names in the shared compiler (P8): `CUstream` and `driver::device_get_num_sm`, 2 each in
  `codegen.rs` and `vision_glue.rs`. tk-rs's readers must be checked before they're removed.
- Metal's device profile as a runtime struct (P9).
- The trait objects and registries outside model dispatch: the serving stack's (`Worker`,
  `Executor`, `EngineCoreClient`, the tool and reasoning parsers, `SpecDecodeBackend`,
  `Proposer`, `WorkerFactory`); `KVCacheManagerOps`, which the state crates replace; and the
  `inventory` registries of baked tokenizers, GGUF specs, Spyre bundles and backbone dumps.
  objc2's `ProtocolObject<dyn MTLDevice>` and its kin stay: they're how objc2 types Apple's API.
- The diffusion **process** axis (solvers, schedules, noise) and world-model state kinds. They get
  a spec of their own once the StatePlan has landed. They land as more kinds on the state axis and
  as a carrier of their own.
