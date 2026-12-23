# `qwen2-5-vl` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen2.5-VL vision tower. Embed dim is spelled `hidden_size` (not Qwen2-VL's `embed_dim`); the SwiGLU MLP width is `intermediate_size`, zero-padded to the next multiple of 8 for the cuBLAS bf16 GEMM K (`__pad_to_mult8__` in weights.json). The block MLP weights key off `vision_intermediate_size_padded`, so no `vision_mlp_hidden` bound is declared. Qwen2.5-VL vision blocks hardcode 1e-6 (transformers / mlx-vlm) and the macro default is 1e-6 too — stated here for the record; the per-checkpoint flat override still wins.

## `qwen2.5-vl-3b-mlx.overrides.json`

mlx_vlm.convert layout drift: tower under vision_tower.* (HF original: visual.*), conv weight channels-last.
