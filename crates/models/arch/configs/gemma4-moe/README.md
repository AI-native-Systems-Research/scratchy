# `gemma4-moe` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Checkpoints ship BF16 RMSNorm gains / affine scales+biases. Text weights live under `language_model.model.*`. The global attention class shares its on-disk projection/norm leaves with the sliding class (same disk tensor, wider head). The MoE sandwich norms ship on disk with trailing `_1`/`_2` (`post_feedforward_layernorm_1`, etc) — a trailing `_<digit>` in a DSL leaf is read as a LAYER INDEX (`translate_digit_suffix`), so the DSL names them `_dense`/`_moe` and renames to the digit leaves here (same workaround as LocateAnything's `linear_1`/`linear_2`). mlx sets `scale = 1.0` for BOTH attention classes. Rope scalars are nested per attention class under `rope_parameters`; `top_k_experts` is gemma's name for the canonical `num_experts_per_tok`.

## `gemma-4-26b-a4b-it-fp8-dynamic-per-channel.overrides.json`

Per-(stem, preset) drift: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` quantizes every Linear fp8-per-channel EXCEPT its routers — the checkpoint's own quantization_config.ignore says so, listing all 30 `model.language_model.layers.<l>.router.proj` (full paths; suffix-matched here as `router.proj`), which stay bf16. Without this the arch-wide preset claims fp8 for the router too, and the generated try_load fingerprint refuses the only cached 26b FP8 checkpoint ('no compiled model variant matches this checkpoint'). The checkpoint's ignore also lists the vision tower + `model.embed_vision.embedding_projection` + `lm_head`; the vision modules never enter the text build and the tied lm_head is already in the preset's own ignore, so only the router drift is declared here (deep_merge replaces the array, hence lm_head restated). A bf16 router bakes RouterLogits dense instead of fp8 — the per-op MoE doors' on-card baseline.

## `gemma-4-26b-a4b-it-mlx-affine-b4-g64.overrides.json`

Per-(stem, preset) drift: `mlx-community/gemma-4-26b-a4b-it-4bit` is 4-bit/g64 everywhere EXCEPT its router, which it ships 8-bit — the checkpoint says so itself, as 30 per-module `quantization` entries that are all `language_model.model.layers.<l>.router.proj -> {bits: 8, group_size: 64}`. The dense base this variant is synthesized from carries no quantization block, so without this the arch-wide preset would claim 4-bit for the router too. The width is declared here and resolved through `affine_role_bits`, so the loader and the fingerprint read one value (#202). NOTE this is NOT `mlx-affine-b4-g64-mlp8-router8`: that preset also claims `mlp.{gate,up,down}_proj: 8`, which this checkpoint's mlp is not.
