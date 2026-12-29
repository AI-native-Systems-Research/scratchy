# `mixtral` configs

What each declaration file and drift file in this directory states, and why.

## `mixtral-1-layer-parity-tiny-mlx-affine-b4-g64-qembed.overrides.json`

The parity-tiny checkpoint of `mixtral-8x7b-instruct-v0.1-mlx-affine-b4-g64-qembed`'s layout: each expert's own projections, `block_sparse_moe.experts.<e>.w{1,2,3}`, so the carrier-parity oracle covers the per-expert load the published checkpoint takes.

## `mixtral-8x7b-instruct-v0.1-mlx-affine-b4-g64-qembed.overrides.json`

Per-(stem, preset) drift: `mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit` predates mlx_lm's SwitchGLU stacking — it holds each expert's own projections, `block_sparse_moe.experts.<e>.w{1,2,3}`, where the preset declares mlx_lm's pre-stacked `switch_mlp` banks. The loader stacks them at load.
