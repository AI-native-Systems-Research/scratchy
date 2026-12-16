# Quantization presets

Each `<preset>.json` here carries two blocks for one well-known quant
recipe (e.g. `fp8-block-128x128` = FP8 weights in 128×128 blocks with
dynamic activation scales):

- `scheme` — what the compiler reads: the storage every quantized weight
  takes (`default`), named from [`../schemes.json`](../schemes.json) at the
  parameters it declares; how its exporter lays out a MoE's experts
  (`experts`: `stacked`, each projection's experts one `[E, N, K]` tensor as
  mlx_lm writes them, or `per_expert`, each expert's own tensor as
  llm-compressor writes them); and optionally its exporter's conventions,
  each absent as an HF checkpoint's:
  - `tables: "quantized"` — the tables the forward gathers are stored at the
    scheme's storages, as mlx_lm stores them: every one but an untied
    embedding table (a tied table is the head's) at the default, unless an
    entry below names it; absent, every table is dense;
  - `embedding: true` (beneath `tables`) — an untied embedding table is
    quantized too (`mlx_lm.convert`'s newer convention);
  - `norm_gain: "full"` — a zero-centered norm's gain is stored whole
    (`1 + weight`, as `mlx_lm.convert` sanitizes it), not as its offset;

  and:
  - `overrides` — a storage per dotted-path suffix
    (`{"mlp.gate_proj": {"bits": 8}}`);
  - `modules` — a storage per checkpoint module path, authoritative: a
    module it does not list is dense (an MLX checkpoint's per-module map);
  - `ignore` — modules kept dense, by suffix or `re:<regex>`;
  - `sidecar` — the storage of a multi-token-prediction head's sidecar file.

  An entry states `{"storage": <name>, <param>: <value>, …}`; a field it
  omits is the default's (a parameter only within the default's storage).
- `quantization_config` — the block a checkpoint of the recipe states in its
  own `config.json`, which the build-time Hub registry matches candidates
  against. The compiler does not read it.

`schemes.json` defines each storage as the tensors a weight stores: its
`codes` (checkpoint `suffix`, element `elem`, packed into `word`), its
`scale` and optional `offset` (one element per `block` of the weight
`[N, K]`), and the `act` quant of the activation it multiplies (its scale
computed, or stored at a `suffix`). An element is a number format
(`e<E>m<M>` / `ue<E>m<M>` floats, `u<N>` / `i<N>` integers) or `checkpoint`,
the dtype the checkpoint stores (or, for codes, `act`: the activation's, a
dense weight's — the `dense` storage, which a weight no scheme quantizes is
held at); a block side is a count or an axis name
(`M`, `N`, `K`). `{param}` substitutes a parameter.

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
checkpoint's per-module widths, as `scheme.modules`), drop a
`<arch>/<size>-<preset>.overrides.json` alongside the dense base. Its
top-level fields deep-merge last, after the preset. A preset whose recipe
only such a map completes lists its `configs`.

Adding a new quant method: drop a new `<preset>.json` here (and its storage
in `schemes.json` when no storage there states its tensors) + one entry in
each applicable arch's `quantizations.json`. No per-variant full-config
copies needed.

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
  lm_head widened to 4 and the router to 8 via `overrides` (the
  first presets whose overrides sit BELOW and ABOVE the default at
  once; override width may be any of 2/3/4/8).
- `mlx-optiq-4bit` — OptiQ's 4-bit recipe for gpt-oss-20b: MXFP4 experts
  (group 32, E8M0 scales: the section default), the checkpoint's per-layer
  4/8-bit affine attention, router, embedding and lm_head in
  `gpt-oss/gpt-oss-20b-mlx-optiq-4bit.overrides.json`.
