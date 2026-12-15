# `modernbert` configs

What each declaration file and drift file in this directory states, and why.

## `arch.json`

ModernBERT spells its dual rotary bases `global_rope_theta` / `local_rope_theta`; the per-field readers (and the emitted `rotary` / `rotary_local` cache ctors) consume the gemma-convention `rope_theta` / `rope_local_base_freq` names. Alias, don't rename — the config stays verbatim and an explicit standard-name field still wins.
