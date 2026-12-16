# Step 2 of the quant spec: generated weights

Spec: [`docs/superpowers/specs/2026-12-15-quant-spec-codegen.md`](../specs/2026-12-15-quant-spec-codegen.md).
Step 1 (#1708) made the scheme the data the compiler reads (`quantization::Storage`).

Step 2 is cut into sub-steps. Each one deletes its hand-written per-format types and loaders,
and lands only when it passes the step gate: Metal clippy over every arch with an MLX preset,
the five chats byte-identical to main, and root and Spyre CI.

## 2a. A quantized linear's storage is generated

Today a quantized linear is one of four hand-written types:
- `AffineQuantLinear` (`crates/models/quantization/src/layers_quant.rs`);
- `Fp8Linear`, `Fp8BlockLinear` and `Fp8AnyLinear` (`crates/layers/src/layers.rs`).

Each target has its own loaders for them:
- Metal: `MetalAffineQuantOps` and `load_layered_linear_affine_quant*`;
- Spyre: `Fp8LoadOps`, `Fp8BlockLoadOps` and `load_layered_fp8_linear`.

The macro chooses among five `FieldLoad` arms by format: `LinearAffine`, `LinearAffineRowConcat`,
`AffineTiedToEmbedding`, `Fp8Linear` and `Fp8BlockLinear`.

After 2a:
- **The struct.** `#[forward]` emits one struct per storage a model's linears use, in the model's
  `__stored` module. It has one `GpuTensor` field per role the storage states (`codes`, `scale`,
  `offset`, `act_scale`), plus `bias` when the arch's weights manifest declares the linear's
  bias. A role the scheme lacks has no field, so there is no `Option` and no placeholder. The
  name and fields come from the `Storage` value; no Rust names a format.
- **The loader.** One `FieldLoad::Stored { storage, prefixes, .. }` emits, per role, one call
  to the one neutral take (`scratchy_layers::stored::take`). The role's checkpoint suffix comes
  from `schemes.json`; its element decides the dtype rule:
  - a stated element (`u4` in `u32` words, `e4m3`) is taken as stored, and its dtype and its
    row width (`K · elem / word`) are checked against the scheme;
  - a `checkpoint` element is taken as stored, and must equal the model's pinned scale dtype
    where one is pinned;
  - the linear's own bias is taken at the activation dtype.

  A linear the manifest packs from several projections' rows (`__packed_concats__`) takes each
  role's rows in order. There is no `gw.contains`: the bias's presence is the manifest's.
- **The bindings.** Each target binds by role:
  - Spyre's generated bindings read `#field.codes` and `#field.scale`.
  - Metal's `SourceRef` has one `Stored(&dyn Stored)` arm, whose `tensor(role)` is generated
    for each struct.
  - The typed handle (`Q2`/`Q3`/`W2`) holds the generated struct. Its `Extents` and codes
    facts are generated from the storage, so the handle's mint law is unchanged.
- **Deleted:** the four types, both targets' format loaders, the five `FieldLoad` arms,
  `wiring::fp8_weight` and `wiring::fp8_scale`.

## 2b. The embedding

`AffineQuantEmbedding` and `Embedding::load_affine_dequant` become the embedding's generated
storage. The tied head reads the embedding's fields.

## 2c. The dense linear

`Linear` becomes the storage with no scheme: `codes` only, at the checkpoint's element. Its TP
shards and packed concats move onto the same take. `WeightTensor::{AffineScales, AffineBiases,
AffineLinearBias}` become roles.

Done. Packed concats are the stored take's multi-part form (`take_rows`, bias included). The
macro's TP shard arms are deleted rather than moved: the macro compiles one rank only
(`tp_set = &[1]`), so no shard arm ever ran; Spyre shards in its bake.

## 2d. Expert banks and routers

The MoE layer structs (`FusedMoELayer`, `SharedFusedMoELayer`, `SwitchGluExpertsLayer`,
`GptOssMoELayer`) become generated bundles: one stored bank per projection at its storage,
stacked by the manifest's expert layout. That deletes their `Option` fields and `gw.contains`
sniffing. The DeepSeek pair (`DeepSeekV2MoELayer`, `DeepSeekV2Fp8BlockMoELayer`) is deleted
outright: no frontend path classifies a weight as either kind, so no model reached them.

2d comes before 2c: the proof point's experts (gemma-4's `SwitchGluExpertsLayer`, affine-only
fields) are what keeps fp8 from flowing, and the dense linear has no scheme.

**The bank.**
- `__stored` gains one bank struct per storage (`<Storage>Bank`): the storage's roles over
  `[E, N, K']`. It implements `Stored`, plus `RoleExtents` through its bundle.
- A dense bank is held at the `dense` storage of `schemes.json`: codes only, at the `act`
  element (the checkpoint's floats cast to the activation dtype, as a dense linear's are). That
  is data, not a Rust case.

**The layout is data.** It is never sniffed with `gw.contains`.
- A preset's scheme states its exporter's expert layout (`"experts"`): `stacked` (mlx_lm) or
  `per_expert` (llm-compressor).
- A dense checkpoint's layout is its bundle's naming (`ExpertNaming::fused`, beside the bundle's
  other leaves): gemma-4's HF checkpoint fuses `gate_up_proj` (`[E, 2I, H]`, each expert's gate
  rows then up rows) and holds `down_proj` raw. A naming that fuses nothing holds each expert's
  own projections.
- The bank takes in `scratchy_layers::stored` are one function per layout:
  - stacked (`take_bank`): zero-copy;
  - per-expert (`take_experts`, the expert count a const generic): one allocation, each
    expert's copied into its slab in parallel;
  - fused (`take_parts`, the part count a const generic): one allocation per part, filled per
    expert in parallel.

  A copied tensor's dtype and shape are checked once, where it leaves the store.

**The bundle.**
- `#[forward]` emits one bundle struct per (bundle kind, each role's holding) and its
  `RoleExtents`. Each role is held as its layout (`BundleRole::layout`) puts it:
  - an expert projection: its storage's bank (`[E, K, N]` read off the bank's codes);
  - a linear of its own (a router's `proj`): at its storage (`role_storage`: the scheme's, or
    `dense` where an `ignore` entry or the MLX map leaves it), read dense;
  - a tensor: read as its op uses it (`TensorRead`): a gain or a per-expert scale as stored, an
    expert's linear bias at the activation dtype, a bias routing adds to its f32 scores as f32.
    gpt-oss's gate and up biases stay the two tensors the checkpoint holds; its kernels read
    each, so no load interleaves them.
- A role quantized in the checkpoint but read dense is dequantized by one generic take,
  `take_dequant`: `w = decode(code) * scale[block] (+ offset[block])` in f32, rounded once. The
  storage states the codes' number, the word they pack into and each block tensor's element, so
  no format is a Rust case. It is byte-identical to MLX's affine dequant at 2, 3, 4 and 8 bits.
- `scratchy_tensors::stored::Bundle::role(BundleRole) -> Option<&dyn Stored>` is how a target
  reaches a role (`GpuTensor` is `Stored` as its own codes):
  - Metal's `SourceRef::Bundle` maps `WeightTensor` to `(BundleRole, Role)` through one const
    table;
  - Spyre's bindings read `field.gate.codes` as rows (`[E·N, K']`, the staged shape it states
    today), and a dense role's field as is.
- A family whose layers sit at different storages (OptiQ's per-layer expert widths) is a
  generated enum over its layers' structs (`__stored::<Family>`, a type alias where they agree),
  each layer loaded at its own and converted `From` it; the enum delegates `Bundle` and
  `RoleExtents`. Only a stored *weight* family whose layers differ is a `compile_error!`.
- Under an MLX map each projection of a bank is at its own width
  (`moe_expert_codes`); a bare-parameter router (`BundleRole::CorrectedRouter`,
  `Layout::Param`) is quantized only where its checkpoint names it.

**Slices.** Each one is gated:
1. gemma-4's `SwitchGluExpertsLayer` (MLX stacked on Metal; fp8 per-expert and bf16 fused on
   Spyre);
2. gemma-4's router (`GemmaRouterLayer`): the general bundle and the generic dequant, which
   `FusedMoE`'s router role needs;
3. `FusedMoE` / `SharedFusedMoE` (with the per-layer enum), and the dead DeepSeek pair deleted;
4. gpt-oss (MXFP4, linear biases).

## 2e. The weight kinds

`WeightKind::{AffineLinear, Fp8, AffineQuantEmbedding}` fold into the kind of op that reads the
weight (`Linear`, `Embedding`), with the storage as its parameter.

Done. The storage is the weight's scheme storage (`schemes.json`'s `dense` without one), and the
gemm carries the scheme (`GemmWeight`). With the per-format kinds go the macro's accessor/storage
cross-check and `loads_by_accessor`, `EmbedStorage`, Metal's `UnboundKind`, and `BiasStorage` (a
bias is its linear's `Bias` role, whatever the storage). Spyre's refusal of an MLX-affine gemm
moves from its binding's `AffineLinear` arm onto the op.
