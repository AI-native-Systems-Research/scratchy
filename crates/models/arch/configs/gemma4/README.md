# `gemma4` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Checkpoints ship BF16 RMSNorm gains — a target's gain-reader symbols must match. Text weights live under `language_model.model.*`. The two attention classes share their on-disk projection/norm leaves — the `*_global` DSL names (the global class's wider head) map back to the same disk tensors as the sliding class. mlx sets `scale = 1.0` unconditionally for BOTH attention classes (no config field carries it — the Granite path reads `attention_multiplier`), and checkpoints omit it. Rope scalars are nested per attention class under `rope_parameters` in the verbatim config (newer transformers serialization), so they are ALIASED to the flat names the rope codegen reads; `sliding_window_pattern` is derived from `layer_types`.
