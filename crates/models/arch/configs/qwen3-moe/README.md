# `qwen3-moe` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen3 checkpoints ship BF16 RMSNorm gains (Qwen3-family convention) — a target's gain-reader symbols must match. Qwen3 sparse-MoE routers renormalize the top-k weights; configs that omit `norm_topk_prob` default it TRUE (modeling code).
