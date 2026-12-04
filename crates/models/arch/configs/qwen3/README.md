# `qwen3` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen3 checkpoints ship BF16 RMSNorm gains (Qwen3-family convention) — a target's gain-reader symbols must match. Per-checkpoint repacks override via the same key in <stem>.overrides.json.
