# Quant: every weight is loaded and bound by generated, monomorphic code

Parent spec: `docs/superpowers/specs/2026-12-15-quant-spec-codegen.md`. Its law: per model and
preset, `#[forward]` generates a quantized weight's struct, its loader, its tape facts and its
target bindings. Steps 2–4 (#1709–#1727) generate the structs. Their loading and binding still
run through generic library code that decides at runtime what the expansion already knew.

## Where it is still an interpreter (at #1727, `ba4e7f0233`)

**Bind (Metal).**
- `ResolvedSources::resolve` (`backends/metal/crates/metal/src/interpreter/metal/worker.rs:1761`)
  walks every baked tape at pool construction and fills a `HashMap<(SourceIx, WeightTensor,
  LayerId), (Buffer, u64)>`. For each binding it:
  - asks `ModelSources::source(ix, layer)` for a `SourceRef`, a `match` the compiler generates
    (`backends/metal/crates/compiler/src/canonical.rs:244`);
  - picks the tensor with `SourceRef::tensor(which)` (`tape/lowered.rs:1035`). For a linear or
    a table that goes through `&dyn Stored` and `Stored::tensor(Role) -> Option<_>`; for a bundle
    through `&dyn Bundle`, `Bundle::role(BundleRole) -> Option<&dyn Stored>` and the 20-row
    `BUNDLE_ROLES` table;
  - asks `is_packed_codes(which)` at runtime, and re-derives the codes layout from each reading
    command's constants (`CodesLayout::of_constants`).
- What can go wrong is refused at load: `SourceMiss::{NoFamily, NoTensor, NotResident,
  NotResolved}`. At play, `get` looks each binding up in the map.

Every one of these facts is fixed when the tapes are baked: which `(ix, which)` pairs the tapes
read, at which layers, through which field of which generated struct, and with which codes
layout.

**Load (shared).**
- `scratchy_layers::stored::take*` (`crates/layers/src/stored.rs:140-270`) take an `Elem`. That
  is a runtime enum (`Stated(DType) | Checkpoint | Act | AsStored | F32`), matched on every
  call, although each call site's element is a literal.
- `take_experts` builds each expert's tensor name with `format!` at load.
- `take_bank` matches the stored shape against two layouts, `[E, N, W]` and `[E·N, W]`.
- Numel, shape and dtype are checked in each `take*` separately. That makes several doors, not
  the one header → typed-tensor door.

## Slices

Each slice is gated like step 4: the greedy chats of #1709's body are byte-identical (md5 of the
text), and the carrier-parity cases pass (nano, llama, qwen2 qembed; Mixtral stacked and per
expert). A slice that changes generated code says exactly what changed in the static tapes. The
gate is a diff of the tape tables, normalized for the binding encoding only.

**M1. Metal binds sources by generated code.**
- **Expansion.** While it bakes each rung, the Metal compiler notes every tensor the rung's
  commands bind, every loop played out, by device class: per `(ix, which)`, the layers bound and,
  per layer, the codes layout each reading command reads it as (`static_tape::SourcesBound`).
  Two readers that disagree at one layer are a build error, as the load refusal was. Layers of
  one family may disagree with each other: an OptiQ bank holds its layers at different widths,
  which kernels read differently.
- **What a field holds.** `ModelDims` carries each stored family's structs (`Held`, from the very
  plans its load is emitted from), and `Held::tensor(bundle role, stored role)` names the field
  holding a tensor at expansion: the struct's role field, or the bundle role's field and then its
  bank's. `BUNDLE_ROLES` (which bundle role and stored role each Metal binding reads) moves into
  the Metal compiler as its const table.
- **Generated binder.** The compiler emits `impl BindSources for Weights`: per class, straight
  binds, a loop per run of layers bound alike. Each tensor is read as `<slot>::at(self, l).<field>`
  (or `self.<accessor>(l).<field>`), a per-layer enum family through a `match` whose arms read
  the same role. Packed codes go to `bind_codes` at their const layout, the rest to `bind`.
- **Player.** The pool binds once, for the class it picked (`PickedRung::gen_class`), and keeps
  the table (`SourceTable`). `MetalWorkerPool::new` takes the table, not the weights.
- **Deleted:** `SourceRef`, `ModelSources`, `ResolvedSources` and its tape walk at load; the
  `Stored` and `Bundle` traits and every generated impl of them; `is_packed_codes` and
  `CodesLayout::of_constants` at load; `SourceMiss::NoFamily`.
- **Kept, and named.** The table is still keyed `(ix, which, layer)` and the bake still looks
  bindings up in it (`NotResolved`); the binder binds every tensor of the class's tapes, so a
  lookup cannot miss, but no type says so. `NoTensor` stays for the `Option` fields of the
  hand-written layers (a LayerNorm's bias, a Gated-DeltaNet layer's convolution bias and skip),
  `RopeUnbuilt` for the RoPE table built after load, and `NotResident` for M3.

**M2. The load is generated per storage.**
- `#[forward]` emits each role's take as the dtype rule its storage states: a call per rule,
  not an `Elem` value.
- Each tensor name is a literal, including every expert's name of a per-expert bank (`[&str;
  E]`).
- A bank's layout is decided at expansion, from the scheme's `experts` and the manifest's
  extents, so `take_bank` loses its shape match.
- One function, `GpuWeights`' typed take, checks a tensor's header against its declared extents
  and dtype rule and mints the tensor. Every generated take calls it, and nothing re-checks
  afterwards.
- `Elem` and the per-take checks go.

*Built.*
- **Rules as types.** `scratchy_layers::stored` types each rule: `Stated<D>` (with a marker
  `dtype::D` per `DType`), `Checkpoint`, `Act`, `AsStored`, `F32`, and `Numbered<D>`, a stated
  word with the number a dequant decodes it as. Each implements `Elem` (`const HOLD`: as stored,
  cast to the activation dtype, or widened to `f32`; `fn stated`: the dtype the header must
  carry). The takes are generic over the rule, so each call is compiled to its own. A dequant's
  scale and offset decode through `Decoded`, implemented by `Numbered<D>` (the stated number)
  and `Checkpoint` (the header's float).
- **The one door.** `GpuWeights::door` checks a header against a `Declared` (`Shape` exact,
  `Numel`, or `RowsOf` for a packed part) and against the rule's dtype, before any byte is read.
  `take_whole`, `remove_part` and `row_part` call it. The checks after upload are gone.
- **Literal names.** The expansion computes every stored load's tensor name (`layer_names`),
  emitting it as a literal, or as a `static` table indexed by layer, with a `[[&str; E]; L]`
  table for a per-expert bank.
- **Banks.** A bank is `[E, N, W]` exactly: `take_bank` and its `[E·N, W]` reading are gone. A
  lone fused bank is `take_shaped`, and `take_parts` const-asserts two banks or more.

*Kept, and named.*
- The loads that aren't stored-storage loads (RMS and layer norms, Gated DeltaNet, a raw
  tensor) still template their names at runtime (`layer_templated_prefix_expr`).
- A linear is still declared by `Numel`, because an MLX `MultiLinear` stores its rows as
  `[H, R, C]` and a dense one as `[H·R, C]`.

**M3. A loaded weight is resident by construction.** The allocator mints the buffer when it
loads the tensor. The struct holds it, so the binder reads a `(Buffer, u64)` field, and
`NotResident` and `buffer_for` leave the load path.

*Design.*
- **A tensor's home is a type of its allocator.** `scratchy_tensors::Home` is where an
  allocator placed a tensor, as its kernels bind it. `DeviceAllocator::Home` names it per
  target:
  - Metal: `MetalHome`, the buffer (unretained, valid while the allocator lives, as the pointer
    is) and the offset;
  - Spyre and CUDA: `Unplaced`, a unit, since their bindings are the pointer.
- **`GpuTensor<H: Home = Unplaced>`.** Every tensor that isn't a placed weight is unchanged.
  - A view keeps its home: `narrow_dim0` advances it as it advances the pointer, and `reshape`
    keeps it.
  - `GpuTensor::new` mints only `Unplaced`. A placed tensor is minted only from an allocator's
    placement.
- **The allocator mints the home.** `alloc_and_copy_host`, `alloc_and_copy_host_aligned` and
  `alloc_host_writable` return a `Placement<Self::Home>`. That is the pointer and its home, read
  from the region or arena the allocation lands in, at the moment it lands.
- **A weight holds it.**
  - `GpuWeights<A>`' takes return `GpuTensor<A::Home>`.
  - The generated structs' fields, and the bound fields of the hand-written layers (`RmsNorm`,
    `LayerNorm`, `GatedDeltaNetLayer`, the RoPE table), are `GpuTensor<H>`.
  - The generated code names `H` through the target's `GpuWeights`.
- **Metal binds it.**
  - `SourceTable::bind` reads the home: no lookup, no `NotResident`.
  - `bind_codes` takes the home, so `CodesBindError::NotAllocated` goes.
  - The worker's lm_head reads its parts' homes, so its `buffer_for` goes.
- **Spyre and tk-rs** take `Unplaced`: one associated type per allocator and no other change.

*Built.*
- As designed. `Placement` is minted by one `unsafe` constructor (the home is where the pointer
  lies), or by `Placement::unplaced` for a target that binds the pointer.
- **`buffer_for` is deleted.** Its three callers were the bind, `bind_codes` and the lm_head; the
  allocator's tests read the homes.
- **One record of stored codes.** `bind_codes` stores a range in its home on its first bind,
  which the allocator's reads table records. The per-region record of stored ranges, and the
  scan of the regions by pointer that consulted it, are deleted: it recorded the same first bind.
- The facade's `weights::Home` names the target's home for the generated code
  (`crate::__gpu::weights::Home`): Metal `MetalHome`, Spyre and tk-rs `Unplaced`. CUDA's tapes
  are byte-identical (tk-rs's tape hashes held).
- The RoPE table keeps one tensor, `cos_sin_cache`; its unread `cos_cache`/`sin_cache` halves
  are deleted.

*Kept, and named.*
- `MetalHome` holds its buffer as `&'static`, a lifetime the allocator's arenas and regions
  outlive in practice, as every `GpuTensor` pointer already does by contract. `GpuTensor` is
  `Copy`, so a retained buffer cannot ride in it.
- `CodesBindError::{ReadersDisagree, Overlap}`, `NotResolved`, `NoTensor` and `RopeUnbuilt`
  stay, as M1 named them.

**M4. The hand-written layers are loaded by generated code.** The norms, the recurrent mixers
(Gated DeltaNet, Mamba-2) and the bare tensors are the last weights still loaded by name at
runtime.

*Where it is still an interpreter (at #1733, `bafe49aea1`).*
- **Names.** The macro templates their names per layer at load (`layer_templated_prefix_expr`,
  `crates/compiler/macros/src/codegen.rs:2970`, through `layer_weight_path*` and
  `vision_block_weight_path`), inside the `load_layered_*` helpers
  (`crates/layers/src/loaders.rs`, `backends/metal/crates/metal/src/loaders.rs`).
- **Presence.** A LayerNorm's bias and a mixer's conv bias and `D` are found by asking the
  checkpoint (`weights.contains`, `crates/layers/src/layers.rs:232,265,272`), so they are
  `Option`s that the binder unwraps at load (`NoTensor`).
- **Two names tried.** The RMSNorm gain is taken at `<prefix>.weight`, else at `<prefix>`
  (`backends/metal/crates/metal/src/layers.rs:41-45`), a fallback with no stated reason, there
  since the first commit.
- **Rules held at runtime.**
  - `GpuWeights` carries the model's scale dtype (`rmsnorm_scale_dtype`). Metal's load sets it
    from a constant (`FACTS.scale_dtype()`).
  - M2's `Checkpoint` rule reads it (`Elem::stated(pinned)`).
  - The gains are taken through name-keyed calls that pick their dtype handling at runtime:
    `take`, `take_keep_dtype`, `take_as_dtype` and `take_as_f32`.

*Design.*
- **The scale dtype is a type.** The expansion emits the model's scale dtype as a marker type.
  A rule that needs it names it (`Stated<D>`, or a rule that converts to `D` on a mismatch). The
  runtime pin and `Elem::stated`'s parameter go.
- **Each part is a generated take.** Each part of a norm or a mixer is taken by
  `scratchy_layers::stored::take_shaped`:
  - at its literal name, from the `layer_names` tables M2 built;
  - at its exact extents (hidden, head dim, conv dim, value heads), from the model's dims;
  - by its rule: the gain as the scale dtype, the mixer's `A_log`, `D` and norm widened to
    `f32`, the conv weight and `dt_bias` as stored.
- **Presence is decided at expansion.**
  - A LayerNorm's bias, and a mixer's conv bias and `D`, are present or absent by what the
    model reads.
  - The struct's type says which, as a stored struct's `Biased` does, so the binder binds
    exactly the parts that exist and `NoTensor` goes.
- **The RMSNorm gain has one name,** `<prefix>.weight`. First check that every cached
  checkpoint's header names its gains that way.
- **Deleted:**
  - `load_layered_*`;
  - the `RmsNormOps`/`LayerNormOps`/`GatedDeltaNetOps` load traits, `layer_norm_load`,
    `gated_delta_net_load`;
  - `layer_templated_prefix_expr`, `layer_weight_path*`, `vision_block_weight_path`;
  - the runtime scale-dtype pin;
  - every name-keyed take of `GpuWeights` left without a caller.
- **Steps.**
  - **M4a**: the model's scale and activation dtypes are types (`stored::Rules`), and the runtime
    pins leave the stored takes.
  - **M4b**: the norms are generated takes (`NormLoad`, `Rules::Gain`). A weight's tensor name
    is its binding op's fact: `WeightAccessor::leaf` says a module's `.weight` or an
    `nn.Parameter`'s bare prefix (gemma-4's `layer_scalar`). A LayerNorm's bias is required.
  - **M4c**: the recurrent mixers and the bare tensors.
    - A mixer is the bundle its role table already names (`BundleKind::GatedDeltaNet` /
      `Mamba2`), so it loads, and is held and bound, as every bundle is:
      - a struct generated in `__stored`, of exactly its kind's roles;
      - its tensors at literal names;
      - its extents the bundle derivation's;
      - Metal's binder reads it through its bundle role table.
    - The conv is a bundle role of its own (`RoleLoad::Conv`), taken at `[channels, taps]` with
      its unit axis on either side (`take_squeezed`).
    - The role table states `A_log`, `D` and the norm as `TensorRead::F32`, which is what their
      kernels bind.
    - A bare tensor is a generated take at its literal name and manifest extents, by the
      activation rule.
    - Deleted: `layer_templated_prefix_expr`, `layer_weight_path*`, `vision_block_weight_path`,
      `GatedDeltaNetLayer`, `gated_delta_net_load`, `GatedDeltaNetOps`, `NoTensor`, and the
      name-keyed takes left without a caller (`take`, `take_as_f32`, `take_with_shape`,
      `take_cpu`).
- **The lm_head the Metal worker lends a drafter** (`backends/metal/crates/worker/src/gpu_worker.rs:4765`) reads the target's
  generated field instead of taking it by name, if the drafter's struct can name it. It cannot:
  a drafter is paired with its target at runtime (`&dyn MetalWeights`), so no generated struct
  names the other model's field type.
- **Gate.** As M1–M3:
  - 10 greedy chats md5-identical to main, with unchanged load routing and Mixtral parity;
  - clippy at every scope;
  - tk-rs's tape hashes held.

  Every arch whose norms or mixers change also needs its parity-tiny config clippy-clean
  (`model/<arch>-*-parity-tiny`), since no chat covers it.

**M5. Metal binds into slots fixed at expansion.**
- **Where it is still an interpreter.** `SourceTable` is a
  `HashMap<(SourceIx, WeightTensor, LayerId), (Buffer, u64)>`
  (`backends/metal/crates/metal/src/interpreter/metal/worker.rs:1755`). The bake looks every
  binding up in it, and `NotResolved` is the miss.
  `bind_codes` keeps a runtime record of each code range's reader and refuses
  `ReadersDisagree`/`Overlap`. The build already proves two readers agree
  (`backends/metal/crates/compiler/src/static_tape.rs:159`), and each field is its own
  allocation, so neither can happen. The RoPE tables are built after load, so their bind can
  miss (`RopeUnbuilt`).
- **Design.**
  - The compiler numbers every binding the class's tapes read, as a slot.
  - The generated binder writes each slot, and the bake reads slots by index: a binding cannot
    be missing.
  - Each packed field's codes layout is the binder's constant: it is stored once, at its one
    bind, so the reads record and both refusals go.
  - The binder takes the built RoPE tables as an argument, so it cannot bind before they exist.
- **Steps.**
  - **M5a: the binder takes the RoPE tables.** Metal's `Weights::rope_tables` builds and returns
    a generated `RopeTables` (one field per table the model reads). `BindSources::RopeTables` is
    its type, `bind_sources` takes it, and `MetalWorkerPool::for_buckets` passes it, so a table is
    bound only once built. Deleted:
    - `SourceMiss::RopeUnbuilt`;
    - the `Weights.rotary` / `rotary_local` `OnceLock`s, with their initializers on every target;
    - the dead `rotary_cos_sin` accessors and standalone `metal_pool`;
    - Spyre's unread load-time RoPE table, whose values its wiring computes, and its
      `CudaRotaryExt` stubs.
  - **Premises that did not hold.** Read at M5a; each needs its own design before code.
    - *Slots.* A tape keeps its layer loop rolled, and `Binding::bump_layer` advances a source's
      layer per iteration (loops nest). A slot fixed at expansion therefore has to be affine in
      the layer. But a sparse family (`LayeredSparse`: Qwen3.5's GDN layers, hybrid attention,
      gemma-4's global-only tensors) is read at some layers only, so a layer-indexed table has
      holes. Slots per expanded command fill no holes, but each tape carries one slot per source
      it binds.
    - *The codes record.* One field is not always one bind: a drafter is lent its target's
      embedding and lm_head, the memory the target's binder already stored. The record is what
      keeps that range from being stored Offset8 (XOR 0x88) twice. Removing it needs a lent
      tensor to carry its stored codes as a type.
  - **M5b: a load stores the codes it placed, once; a lent weight comes stored.** The record
    did three jobs, and each goes to the place that already knows the answer:
    - *Repeat binds of one model.* The codes are stored by the model's `load`, not at a bind:
      the generated `BindSources::store_codes` holds one statement per codes tensor, keyed at
      expansion by the field whose tensors it is (`ModelDims::tensors_of`, read off the load plan:
      a tied head's are its embedding's), the tensor and its layer. A tensor two families or two
      fields read (a tied embedding: the gather and the head) is stored once, and two readers
      reading it two ways fail the build. `bind_sources` binds codes like any tensor; it can no longer
      fail, so it returns its `SourceTable`.
    - *A drafter's lent embedding and lm_head.* `GpuWeights::lend` takes the lender's placed
      codes with its refs (`BindSources::lent_codes`, the target's codes as its load stored
      them), and a take of a lent name hands back that placement. The drafter's expansion knows
      which fields it borrows (a head's `lent_weight_id`s) and stores none of them. This also
      drops a second copy of a lent tensor the allocator could not map zero-copy.
    - *The draft-vocab suffix* reads the target's stored lm_head through the same lend.
    Deleted: `BoundCodes`, `CodesBindError::{ReadersDisagree, Overlap}`,
    `WorkerError::CodesLayout`, `MetalAllocator::bind_codes`, `SourceTable::bind_codes` and the
    binder's allocator argument. `store_affine_codes` is an `unsafe fn`: its contract (a range
    stored once, as written) is discharged by the expansion's one statement per tensor.
  - **M5c: a played tape names slots.** A rolled tape's weight binding names a layer, and the
    player advances it per iteration (`bump_layer`). A slot fixed at expansion advances with the
    iteration, not the layer:
    - **A run** is the tensor one weight binding reads, at each layer it reads it across the
      iterations of the loops around it, in played order. `walk`, the one walk every expansion
      of a rolled tape takes, hands each position its `Iteration`: the layers advanced and its
      ordinal among the iterations (outer-major). The expansion plays every tape a model bakes
      (`tape::slots::SourceSlots::play`), and each binding names its run (`RunId`).
    - **A block** is one `(family, tensor)`'s slots. Once every tape is played, each family's
      runs are laid out as one layer sequence, the longest first, each run a stretch already laid
      out where one holds it (`SourceSlots::number`). A tape that rolls its layers and one that
      unrolls them read one block, and a sparse family's block holds only the layers read. A run
      is its stretch's first slot, and iteration `i` reads the slot `i` past it.
    - **The played tape** (`PlayedTape = LoweredMetalTape<SourceSlot>`) names slots. The tape
      types are generic over what a binding names (`SourceLayer`: a layer while lowering, a run
      while baking, a slot once played). Only a layer or a slot advances with an iteration
      (`Advances`).
    - **The generated binder** pushes each block's tensor at each of its layers, in slot order,
      into `SourceTable(Vec<(Buffer, u64)>)`: one loop per `(family, tensor)`. One table serves
      every class. The bake reads a slot by index.
    - Deleted: `SourceAt`, `SourceMiss`, `WorkerError::SourceUnresolved`, the table's `HashMap`,
      `bind_sources`' class argument and its per-class arms, `PackedLayer`.
    - Kept: the codes stores stay per class (`store_codes(class)`), keyed by the tensors each
      class's tapes bind, since each class stores its own layout.
    - Numbering runs as first seen gave every unrolled layer a run of its own: GLM-4.7-Flash's
      binder held 1,970 one-layer runs, and the models crate's build went from 47 s to 82 s.
      Numbering by block emits a quarter of M5b's bind statements.
