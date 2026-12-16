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
