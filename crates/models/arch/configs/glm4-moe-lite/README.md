# `glm4-moe-lite` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

GLM's `moe` DSL weight name maps to `mlp` on disk (HF safetensors store the MoE block under `model.layers.{l}.mlp`), and the shared expert lives under `mlp.shared_experts` — PLURAL, unlike Qwen's `mlp.shared_expert` — so the DSL's singular name renames per-leaf. GLM checkpoints ship BF16 RMSNorm gains.
