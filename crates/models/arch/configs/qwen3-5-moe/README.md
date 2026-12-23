# `qwen3-5-moe` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen3.5 checkpoints ship BF16 RMSNorm gains (Qwen3-family convention) — a target's gain-reader symbols must match. Qwen3.5 `*RMSNorm` stores zero-centered gains (`x * (1 + w)`); scratchy keeps the on-disk form and offsets in-kernel. The sparse-MoE router renormalizes top-k weights — newer configs omit `norm_topk_prob` and the modeling code defaults it TRUE. `Qwen3_5MoeForConditionalGeneration` nests the text decoder under `language_model.*` on disk.

## `qwen3.5-122b-a10b-mlx-affine-b4-g64-qembed.overrides.json`

Per-(stem, preset) drift: `mlx-community/Qwen3.5-122B-A10B-OptiQ-2bit` is an OptiQ mixed-bit checkpoint. Its section default is this preset's own 4-bit / g64 affine, and its `quantization_config` lists every quantized module on its own — 614 per-module entries, copied here verbatim and in the checkpoint's order (501 at 4-bit, 113 at 2-bit; every entry `{bits, group_size}` with gs 64). 2-bit is the routed experts only: `switch_mlp.{gate,up,down}_proj` on layers 5-41 (all three) and layer 42 (gate/up — its `down_proj` is 4-bit); layers 0-4 and 43-47 are fully 4-bit, and so is everything else (router `mlp.gate`, shared expert and its gate, full-attn q/k/v/o, the linear_attn projections, `embed_tokens`, `lm_head`). A per-module map is authoritative (an unlisted module is dense), so this map alone decides every width the build reads; it cannot live in an arch-wide preset (#202: an arch-wide map makes every other checkpoint of the arch unloadable). The OptiQ vision sidecar (`optiq_vision`, BF16, `optiq/optiq_vision.safetensors` — outside the shard index, never fetched) is a top-level config key that never enters the compiled config. CAUTION: unlike nemotron-h-latent, this arch's gated routed-expert stacks carry no fingerprint rows (`affine_tensors_of` skips `switch_mlp` leaves), so the 2-bit expert axis has no load-time coverage — this variant is kept apart from its 35B siblings by shape alone, and a future uniform-4-bit 122B variant would collide with it in the loader's packed-width assert; that variant needs a gated-experts arm in `affine_tensors_of` first.

## `qwen3.6-35b-a3b-fp8-dynamic-per-channel.overrides.json`

Per-(stem, preset) drift: `RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic` @ 6496d54f quantizes every Linear fp8-per-channel except what its own `quantization_config.ignore` lists. That list has 342 entries: 110 are the vision tower's (`model.visual.*`), which never enter the text build; the other 232 are full per-layer paths, folded here into the suffixes they repeat, which name the same modules (`linear_attn.*` exists only on the GDN layers it lists, and `mlp.gate` / `mlp.shared_expert_gate` on every layer). `lm_head` and the MTP head (`re:^mtp.*`, a compressed-tensors regex) are its own entries, verbatim. So the GDN projections, the router and the shared-expert gate stay bf16, and the attention projections, the routed and shared experts are fp8. `mlp.gate` suffix-matches neither `mlp.shared_expert.gate_proj` nor `mlp.shared_expert_gate`.

## `qwen3.6-35b-a3b-mlx-affine-b4-g64-qembed.overrides.json`

Per-(stem, preset) drift: `mlx-community/Qwen3.6-35B-A3B-4bit` is 4-bit/g64 like its 3.5 sibling EXCEPT for the two router gates, which it ships 8-bit (U32 `[256, 512]` and `[1, 512]`, against 3.5's `[256, 256]`/`[1, 256]`). The checkpoint states this itself, as 80 per-module `quantization` entries — 40 layers x 2 roles — which the in-tree dense base does not carry, so the width has to be declared here. This cannot live in the arch-wide preset: it is exactly what made the 3.5 checkpoint unloadable (#202). The two variants are kept apart at load time by the per-role affine bit map in `fingerprint_matches`.
