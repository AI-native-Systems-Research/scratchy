# `qwen2` configs

What each declaration file and drift file in this directory states, and why.

## `locateanything-3b.overrides.json`

nvidia/LocateAnything-3B text decoder (stock Qwen2.5-3B): the VL wrapper nests it under language_model.* on disk, and the checkpoint ships BF16 RMSNorm gains (unlike the f16-gain mlx-community qwen2 repacks this crate's other variants use).

## `qwen2-vl-2b-mlx.overrides.json`

mlx_vlm.convert repack of Qwen/Qwen2-VL-2B-Instruct: text decoder nested under language_model.*, BF16 norm gains/scales (vs the f16-gain legacy mlx repacks).

## `qwen2.5-vl-3b-mlx.overrides.json`

mlx_vlm.convert repack of Qwen/Qwen2.5-VL-3B-Instruct: text under language_model.*, BF16 gains/scales.
