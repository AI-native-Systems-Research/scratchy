# `qwen3-5` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen3.5 checkpoints ship BF16 RMSNorm gains (Qwen3-family convention) — a target's gain-reader symbols must match. Qwen3.5 `*RMSNorm` stores zero-centered gains (`x * (1 + w)`); scratchy keeps the on-disk form and offsets in-kernel. All Qwen3.5 checkpoints are `Qwen3_5*ForConditionalGeneration` wrappers nesting the text decoder under `language_model.*`.

## `qwen3.8-27b-fp8-dynamic-per-channel.overrides.json`

Per-(stem, preset) drift: `axteam/Qwen3.8-27B-FP8-dynamic` @ 6349d56f quantizes every Linear fp8-per-channel except what its own `quantization_config.ignore` lists, and that list is these 11 entries, verbatim. Ten are compressed-tensors regexes (`re:` prefix, `re.match` against the full checkpoint module path), which `storage_format_for_weight` matches as such. Unlike Qwen3.6 it QUANTIZES the GDN projections (`linear_attn.in_proj_{qkv,z,a,b}`, `out_proj`); it leaves the embeddings, lm_head, routers/gates, norms, the vision tower, the MTP head and the GDN conv1d/A_log/dt_bias in bf16.
