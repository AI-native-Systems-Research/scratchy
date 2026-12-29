# `granite` configs

What each declaration file and drift file in this directory states, and why.

## `granite-4.2-30b.overrides.json`, `granite-4.2-3b.overrides.json`, `granite-4.2-8b.overrides.json`

The ibm-granite/granite-4.2 checkpoints (and their -q4-mlx repacks) ship BF16 RMSNorm gains and BF16 affine scales/biases, like every granite-4.1 config (which carries scale_dtype inline).
