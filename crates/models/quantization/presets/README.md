# Quantization presets

Each `<preset>.json` here carries the `quantization_config` block
for one well-known quant method + knob preset (e.g.
`gptq-sym-desc_act` = AutoGPTQ symmetric 4-bit with activation
ordering at group_size=128).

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
dense base (e.g. TinyLlama-1.1B-Chat-v0.3-GPTQ ships `vocab_size: 32003`
vs the dense base's 32000), or completes the preset with a map of its own
(an OptiQ checkpoint's per-module widths), drop a
`<arch>/<size>-<preset>.overrides.json` alongside the dense base. Its
top-level fields deep-merge last, after the preset. A preset whose recipe
only such a map completes lists its `configs`.

When the checkpoint states its own `quantization_config` (e.g. an FP8
checkpoint's own list of the modules it left unquantized), copy that
object verbatim, at a pinned revision, into
`<arch>/<size>-<preset>.checkpoint-quantization.json` instead of
restating it by hand: it replaces the preset's `quantization_config`
whole.

Adding a new quant method: drop a new `<preset>.json` here + one
entry in each applicable arch's `quantizations.json`. No per-variant
full-config copies needed.

Today's presets:
- `awq-gemm` — AutoAWQ 4-bit, group_size=128, zero_point=true.
- `gptq-sym` — AutoGPTQ 4-bit symmetric, group_size=128, desc_act=false.
- `gptq-sym-desc_act` — as above but desc_act=true (activation ordering).
- `ct-int4-sym` — compressed-tensors INT4 symmetric, group_size=128.
- `bnb-nf4-dq` — bitsandbytes NF4, double quantization.
- `mlx-affine-b<2|3>-g64-attn4-router8-qembed` — gpt-oss's "proper"
  low-bit recipes: experts at the 2/3-bit default, attention/embed/
  lm_head widened to 4 and the router to 8 via `bits_overrides` (the
  first presets whose overrides sit BELOW and ABOVE the default at
  once; override width may be any of 2/3/4/8).
- `mlx-optiq-4bit` — OptiQ's 4-bit recipe for gpt-oss-20b: MXFP4 experts
  (group 32, E8M0 scales: the section default), the checkpoint's per-layer
  4/8-bit affine attention, router, embedding and lm_head in
  `gpt-oss/gpt-oss-20b-mlx-optiq-4bit.overrides.json`.
