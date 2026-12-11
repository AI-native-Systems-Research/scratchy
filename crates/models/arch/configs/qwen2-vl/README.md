# `qwen2-vl` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen2-VL vision tower. Tower geometry uses the Qwen2-VL key spellings (`embed_dim` / `depth` / `num_heads` / `in_chans`); MLP width is a ratio (an integer in every shipped Qwen2-VL config), so `vision_mlp_hidden = embed * ratio`. Qwen2-VL vision blocks hardcode 1e-6 in the modeling code (transformers / mlx-vlm) and the macro default is 1e-6 too — `vision_norm_eps` is stated here for the record, and the per-checkpoint flat override still wins.

## `qwen2-vl-2b-mlx.overrides.json`

mlx_vlm.convert layout drift: vision under vision_tower.* (HF original: visual.*), conv weight stored channels-last 5D.
