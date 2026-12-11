# `gemma3` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Gemma ties embed_tokens <-> lm_head (HF modeling default TRUE; checkpoints ship no lm_head.* on disk). An explicit config.json value wins. The CondGen (multimodal) checkpoints nest the decoder under `language_model.*` on disk — that prefix is per-config (the ForCausalLM repos don't), so it stays declared per <stem>.overrides.json.

## `gemma-3-4b-it.overrides.json`

gemma-3-4b-it CondGen (MM): text decoder nested under language_model.* with BF16 RMSNorm gains (mlx bf16 repack). scale_dtype bf16 is the TEXT decoder gain dtype (the SigLIP vision tower uses layer_norm_bias, which must NOT set it).
