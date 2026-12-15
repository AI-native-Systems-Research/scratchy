# `qwen3-5-vl` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Qwen3.5-VL vision tower. Its `params` read the verbatim `Qwen3_5ForConditionalGeneration` config. Rotary tower: `rope_half_dim = head_dim / 2`. Tower keys are `hidden_size` / `depth` / `num_heads` / `in_channels`; temporal / merge default to 1 only when absent (both present here). Qwen3.5 vision blocks hardcode 1e-6 in the modeling code (transformers / mlx-vlm); the parse default supplies 1e-6, so no `vision_norm_eps` is declared. The learned pos-embed table is interpolated host-side per forward (`fast_pos_embed_interpolate`, bilinear default — so no `vision_pos_emb_interp`). MLX-converted checkpoints ship the 5D conv weight channels-LAST; `try_load_mm` sniffs the actual layout at load, so `channels_last` only marks "may need the permute".
