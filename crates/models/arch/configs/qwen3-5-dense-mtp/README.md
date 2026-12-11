# `qwen3-5-dense-mtp` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

The Qwen3.5/3.6/3.8 DENSE targets' multi-token-prediction head (Qwen3.8-27B: mlx-community/Qwen3.8-27B-MTP-4bit). It is `qwen3-5-mtp` (whose README holds the head's design: the fused embedding/hidden input, its own full-attention layer and KV, the target's embedding and lm_head lent, drafting over a 65536-token vocabulary prefix, `drafter_repo_infix`) with its target's MLP: a dense target's plain SwiGLU (`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`, `intermediate_size` wide) in place of the MoE target's routed experts and gated shared expert. Its checkpoint's `model_type` is `qwen3_5_mtp` too; the two heads are told apart by the target they draft for (`checkpoint_of`: `qwen3-5`, whose checkpoints are `Qwen3_5ForConditionalGeneration`, against `qwen3-5-moe`'s `Qwen3_5MoeForConditionalGeneration`), so a build compiling both picks each target's own.
