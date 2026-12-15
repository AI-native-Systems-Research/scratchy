# Quantization presets

Each `<preset>.json` here carries the `quantization_config` block
for one well-known quant method + knob preset (e.g.
`fp8-block-128x128` = FP8 weights in 128×128 blocks with dynamic
activation scales).

Per-arch `<arch>/quantizations.json` lists the presets the arch's configs
compile under:

```json
{
  "quantizations": [
    "mlx-affine-b4-g64-qembed",
    { "mlx-optiq-4bit": { "configs": ["gpt-oss-20b"] } }
  ]
}
```

The config loader deep-merges each listed preset onto every dense base of
the arch — or, in the object form with `configs`, onto just those — to
synthesize a compiled variant named `<size>-<preset>` (e.g.
`gpt-oss-20b` + `mlx-optiq-4bit` → `gpt-oss-20b-mlx-optiq-4bit`). A
selected base that a selected preset applies to compiles that variant
instead of its dense one; a base no selected preset applies to compiles
dense.

Model and quant are orthogonal: a model config carries no quantization of
its own, and a build names both (`model/gpt-oss-20b,quant/mlx-optiq-4bit`).
When a specific HF repo for a `<size>, <preset>` combo diverges from the
dense base, or completes the preset with a map of its own (an OptiQ
checkpoint's per-module widths), drop a
`<arch>/<size>-<preset>.overrides.json` alongside the dense base. Its
top-level fields deep-merge last, after the preset. A preset whose recipe
only such a map completes lists its `configs`.

Adding a new quant method: drop a new `<preset>.json` here + one
entry in each applicable arch's `quantizations.json`. No per-variant
full-config copies needed.

Today's presets:
- `fp8-dynamic-per-tensor`, `fp8-static-per-tensor` — FP8 weights with one
  scale a tensor, activation scales dynamic or static.
- `fp8-dynamic-per-channel` — compressed-tensors FP8, one weight scale a
  channel.
- `fp8-block-128x128` — FP8 weights in 128×128 blocks, dynamic activations.
- `mlx-affine-b<bits>-g<group>[-qembed]` — MLX affine codes at a uniform
  width (`-qembed`: the embedding quantized too).
- `mlx-affine-b<2|3>-g64-attn4-router8-qembed` — gpt-oss's "proper"
  low-bit recipes: experts at the 2/3-bit default, attention/embed/
  lm_head widened to 4 and the router to 8 via `bits_overrides` (the
  first presets whose overrides sit BELOW and ABOVE the default at
  once; override width may be any of 2/3/4/8).
- `mlx-optiq-4bit` — OptiQ's 4-bit recipe for gpt-oss-20b: MXFP4 experts
  (group 32, E8M0 scales: the section default), the checkpoint's per-layer
  4/8-bit affine attention, router, embedding and lm_head in
  `gpt-oss/gpt-oss-20b-mlx-optiq-4bit.overrides.json`.
