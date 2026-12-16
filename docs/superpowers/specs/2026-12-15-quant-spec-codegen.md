# Quant specs are the source; `#[forward]` generates every quantized weight from them

## The law

A quant format is **data in its preset**. The compiler reads it through **one generic path**
and generates, per model and preset, everything a quantized weight needs:
- its struct and typed handle;
- its loader;
- its tape facts;
- its target bindings.

No Rust anywhere names a quant format. Adding a format is a preset JSON. A target is touched
only when no kernel it has accepts the format's facts, and then by one kernel row.

**Test for every change:** does it add a format name to Rust? If yes, it is wrong.

## Today (main `eddb6c2386`)

About 700 sites in 50 files branch on a format by name:
- `QuantMethod` / `StorageFormat` (114 match sites);
- the `GemmWeight` / `ExpertWeight` / `ExpertQuant` variants (170);
- `WeightKind::{Fp8, AffineLinear, AffineQuantEmbedding, DeepSeekMoeFp8}`;
- hand-written layer types per format (`Linear`, `AffineQuantLinear`, `Fp8Linear`,
  `Fp8BlockLinear`, `Fp8AnyLinear`, `AffineQuantEmbedding`, the MoE layer structs);
- the `codes!` table (`Affine`, `Mxfp4` as Rust variants);
- runtime checkpoint sniffing in target loaders (`gw.contains(..)` choosing a layout);
- `[1]` placeholder tensors for roles a format lacks.

The biggest files: `macros/codegen.rs` 101, `macros/quantization.rs` 57,
`metal/tape/lowering.rs` 40, `macros/to_wavefront.rs` 29, `spyre/layers_quant.rs` 20,
`subtile/subtile_ir.rs` 17.

The consequence: gemma-4-26b-a4b at `fp8-dynamic-per-channel` serves on no in-tree target.
The tape states its experts as fp8, and nothing downstream derives its storage from that.

## The spec (preset schema)

Every storage is defined once, in `crates/models/quantization/schemes.json`, as the tensors a
weight stores — not as a method:

```json
"fp8-per-channel-dynamic": {
  "codes": { "suffix": "weight",       "elem": "e4m3" },
  "scale": { "suffix": "weight_scale", "elem": "checkpoint", "block": [1, "K"] },
  "act":   { "elem": "e4m3", "block": [1, "K"] }
},
"mlx-affine": {
  "params": { "bits": [2, 3, 4, 8], "group_size": [32, 64, 128] },
  "codes":  { "suffix": "weight", "elem": "u{bits}", "word": "u32" },
  "scale":  { "suffix": "scales", "elem": "checkpoint", "block": [1, "{group_size}"] },
  "offset": { "suffix": "biases", "elem": "checkpoint", "block": [1, "{group_size}"] }
}
```

A preset keeps its `quantization_config` (the block a checkpoint of the recipe states: the Hub
registry's fingerprint, never read by the compiler) and gains a `scheme` naming storages at their
parameters:

```json
"scheme": {
  "default":   { "storage": "mlx-affine", "bits": 4, "group_size": 64 },
  "embedding": true,
  "overrides": { "mlp.gate_proj": { "bits": 8 } },
  "modules":   { "model.layers.0.self_attn.q_proj": { "bits": 8, "group_size": 64 } },
  "ignore":    ["lm_head"],
  "sidecar":   { "storage": "mlx-affine", "bits": 4, "group_size": 64 }
}
```

- **One value formula covers every format we keep:** `w[n,k] = decode(codes[n,k]) ·
  scale[n/bn, k/bk] (+ offset[n/bn, k/bk])`.
  - fp8 per-channel: e4m3 codes, block `(1, K)`.
  - fp8 per-tensor: block `(N, K)`.
  - fp8 block: block `(128, 128)`, scale suffix `weight_scale_inv`.
  - MLX affine: packed unsigned codes with an offset.
  - MXFP4: `e2m1` codes, unsigned `ue8m0` scale, block `(1, 32)`.
- **`elem` is a number format** (bits, and float exponent/mantissa or integer signedness),
  decoded generically. It is a dtype, not a quant method. A new method made of known elements is
  JSON only.
- **Which modules a scheme covers is data, and so are per-module overrides:** `embedding`
  (the `-qembed` presets), `overrides`, `ignore`, and OptiQ's per-layer maps as `modules` in
  `*.overrides.json`.
- **The checkpoint's expert layout is naming data in the weights manifest:** per-expert files
  (`{e}.{proj}.weight`), a stacked bank, or a fused `gate_up_proj`.

## What `#[forward]` generates

For each weight family, from the DSL's op (linear, embedding, expert bank) and its scheme:
1. **The struct:** one field per tensor the scheme states, and only those. No `Option` for a
   role the scheme lacks, and no placeholder.
2. **The typed handle:** dims and scheme facts as types (`[K, N]` plus `E` for a bank). Its law
   is the scheme's: a block must divide the axis it tiles.
3. **The loader:** per tensor, the take by suffix and the one header check against the scheme
   (the data→type door), then expert stacking by the manifest's layout. No `gw.contains`
   sniffing.
4. **The tape's weight facts:** the scheme as a `'static` const. `GemmWeight` and
   `ExpertWeight` carry it in place of their format variants. Shared passes (fold, TP, colour,
   sample-rows) read facts: "has a scale with block `(1, K)`", never "is fp8".
5. **The bindings:** each role's binding slot comes from a target table keyed by role (codes,
   scale, offset, bias). There are no per-format arms.

## Kernels

Each kernel row declares the facts it accepts:
- the code element and word;
- the scale element and block;
- whether it reads an offset;
- the activation quant.

The lowering picks the row whose facts match the scheme's. Today's rows:
- metal affine qmv/qmm: unsigned 2/3/4/8-bit codes in u32 words, float scale and offset,
  block `(1, 32|64|128)`;
- metal MXFP4 gather: `e2m1`, `e8m0` scale, block `(1, 32)`;
- spyre `matmul_fp8`: e4m3 codes, block `(1, K)`;
- spyre's 16-bit matmuls: no scale.

A scheme no row accepts is an expansion-time error that names the facts.

## Proof point

gemma-4-26b-a4b-it at `fp8-dynamic-per-channel` (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`)
serves on Spyre. The generated bank and loader come from the existing preset. The only Spyre
addition is the expert kernel row that accepts e4m3 codes with a `(1, K)` scale.

The first realization widens the codes to f16 at staging and runs the existing 16-bit expert
kernel; that widening is the e4m3 element's decode, stated once. W8A8 comes afterwards as a
separate lever, gated against that realization.

Done means:
- zero `QuantMethod`, `StorageFormat`, `Fp8*`, `Affine*` and `Mxfp4` identifiers in compiler,
  layers and target Rust;
- the format words appear only in preset JSON and the kernel rows' fact declarations.

## Steps (each gated)

Every step is gated on all of these:
- Metal clippy `-D warnings` over every arch with an MLX preset (`quant/mlx`, `mtp`);
- greedy `scr chat` byte-identical to main on SmolLM2-135M, Llama-3.2-1B-4bit,
  Qwen3.6-35B-A3B-4bit, gpt-oss-20b-OptiQ-4bit and granite-3.3-2b-4bit;
- root and Spyre CI.

Spyre card rows come at step 5.

1. **The scheme as data.** The `scheme` block lands in every preset, read by one parser into a
   neutral `Scheme` value (elements, word, roles, blocks, params, module overrides). The scheme
   becomes the source: `StorageFormat` is derived from it in one function, and every consumer
   still compiles.
2. **Generated weights.** `#[forward]` emits each family's struct, handle and loader from the
   scheme. That deletes the hand-written per-format layer types, the per-format `FieldLoad`
   arms, the per-format `WeightKind`s and the target loader traits' per-format methods. Metal
   and Spyre bind by role.
3. **Tape facts.** `GemmWeight`, `ExpertWeight` and `ExpertQuant` carry the scheme, and the
   shared passes read its facts. `StorageFormat`, `QuantMethod` and `codes!` are deleted.
4. **Kernel rows by facts.** Metal and Spyre select by matching facts.
5. **The proof point.** Spyre's fp8 expert row, then gemma-4-26b fp8 on the card: correct
   greedy replies at tp/4 against bf16, plus granite-3.1-8b fp8, gemma-4-12b fp8 and
   gemma-4-26b bf16 identical to main.

tk-rs reads the shared handoff. Before step 3 changes `GemmWeightKind` / `ExpertWeight`, its
readers are listed and its pin bump is written for it.
