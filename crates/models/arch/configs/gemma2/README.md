# `gemma2` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

Gemma2 alternates sliding/global attention every other layer; the checkpoint configs omit the cadence field, so default the compressed `layer % pattern == remainder` form the DSL needs. Gemma also ties embed_tokens <-> lm_head (HF modeling default TRUE; checkpoints ship no lm_head.* on disk) — an explicit config.json value wins.
