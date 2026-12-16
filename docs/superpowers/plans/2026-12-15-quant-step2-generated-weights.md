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

## 2d. Expert banks and routers

The MoE layer structs (`FusedMoELayer`, `SharedFusedMoELayer`, `SwitchGluExpertsLayer`,
`GptOssMoELayer`, the DeepSeek pair) become generated bundles: one stored bank per projection
at its storage, stacked by the manifest's expert layout. That deletes their `Option` fields and
`gw.contains` sniffing.

## 2e. The weight kinds

`WeightKind::{AffineLinear, Fp8, AffineQuantEmbedding, DeepSeekMoeFp8}` fold into the kind of
op that reads the weight (`Linear`, `Embedding`, `DeepSeekMoe`), with the storage as its
parameter.
