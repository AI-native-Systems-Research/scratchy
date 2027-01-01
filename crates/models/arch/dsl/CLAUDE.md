# Adding a model architecture (or a model to one)

How to add one is [`docs/MODELS.md`](../../../../docs/MODELS.md)'s "Recipe for a new model
architecture" (feature, verbatim config, `weights.json`, DSL, golden). This is what to check after,
each item something that has gone wrong.

## 1. The config is how everything finds the checkpoint

- `configs/<arch>/<stem>.json` is the checkpoint's `config.json`, verbatim. Nothing else names a
  repo: the build matches cached checkpoints to compiled configs by `architectures[0]`,
  `hidden_size`, `num_hidden_layers` and `vocab_size` (`text_config`'s when nested). That match is
  how a checkpoint's tokenizer gets compiled in.
- Before measuring anything, find the real checkpoints a stem serves and confirm their `config.json`
  matches it on those four fields. Fetch just that file; there's no need to pull the model.

## 2. A quantized checkpoint loads only with a matching preset

- "no compiled model variant matches this checkpoint" means no (stem, quant preset) pair in the build
  describes its on-disk layout. Find the preset in `configs/<arch>/quantizations.json`, or add one
  there, with per-checkpoint drift in `<stem>-<preset>.overrides.json`. Build with
  `quant/<preset>`; `quant/mlx` covers every MLX affine preset.
- Check that it loads on main too: a checkpoint that fails on both is a model-support gap, not your
  regression.

## 3. The tokenizer: nothing to declare, two things to check

- There's no per-model step. The build turns the `tokenizer.json` of every Hub-cache checkpoint that
  matches a compiled config into Rust, and of every repo the `hf-completions` query lists
  (`scratchy-tokenizer-compiler`, called by `scratchy-models-build`'s `tokenizers`). Never add per-model lists, sidecar files or special
  cases: a mechanism that covers only the model being measured is a benchmark hack.
- **Check that it compiles.** A stage `crates/tokenizer` doesn't have is a build warning that names
  the checkpoint and the stage, and its repo isn't offered. Add the stage there, and hold it to Hugging Face's `tokenizers` in
  `crates/tokenizer/parity`, with a feature for the checkpoint if no fixture has the stage.
- **Check that it's the checkpoint's.** Nothing parses a `tokenizer.json` at startup: a run logs
  `Tokenizer compiled in`, with the digest of what it means, or refuses a checkpoint whose tokenizer
  means something no tokenizer in the binary does. For a repo the query doesn't list, pull its
  `tokenizer.json` and `config.json` first, then build.

## 4. Measure startup the way it's judged

- The number is the `startup` field of
  `scr chat <model> -q "write about the history of france" --max-tokens 64 --bench`, which is engine
  ready. Its `TTFT` is timed after an untimed warmup, so neither field sees first-request work. Don't
  report a first-request win as a startup win.
- Compare against main built in its own `CARGO_TARGET_DIR`, in ABBA order (main, PR, PR, main). A fixed
  order biases whichever binary runs second.
- Discard each new binary's first launch, because it compiles shaders. Measure only while no other
  `scr`, mlx or `cargo` job is running.
- Check greedy parity (`--temperature 0`) against main.
- Read the timeline to see what gates startup: `try_load in`, then `Resolved model architecture` →
  `Model:`, then `init engine … took`.

## Pitfall

- `ls` here prints columns, so `ls | grep -v x` drops whole rows of names. Use `find`.
