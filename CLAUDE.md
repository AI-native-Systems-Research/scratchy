# Building & verifying scratchy

## Architecture invariants

`dsl_math + weights → weight_loader_fn() + forward_fn() + instruction_tape`

- `forward_fn()` **plays the tape**, injecting the loaded weights. Nothing else.
- **Everything is a compile-time constant.** `#[forward]` runs the whole
  pipeline at expansion — op tape, reroll, layer classes, slot coloring,
  lifetimes, barriers, arena sizes, kernel selection — and emits per-bucket
  `static` tapes of each runtime's own types. No runtime lowering, no runtime
  analysis, no mirror types.
- **Everything common is shared.** One implementation of every target-neutral
  pass, consumed by both spyre and metal. Target-ABI facts (in-place kernels,
  write bindings, symbol pickers, barrier classes) are const tables the shared
  passes take as *input* — never logic, never scattered match arms.
- **Per-target surface = opcode lowering only.** A new arch touches
  metal/spyre only if it introduces a new opcode, and then only one emitter
  arm per target plus one registry row.
- **No instruction selection** — the tape comes straight from the fused
  forward.
- No new env-var behavior toggles; no `#[allow]`; no weakening tests
  ([`docs/TESTING.md`](docs/TESTING.md) says which tests stay tests, and what weakening one means).

## The model crate
Every model architecture — its DSL carrier and configs — and the model scope
a build selects live in ONE crate, **`scratchy-models`** (`crates/models/arch/`);
each target compiles that selection in its own models crate
(`backends/<target>/crates/models`). Quant presets live on a separate crate,
**`scratchy-quantizations`** (`crates/models/quantization/`) — two crates
because Cargo won't alias one crate under two names, and each target's CLI
needs both `model` and `quant` as short CLI aliases. Speculative-decoding
drafters are a third alias on a third crate, **`scratchy-spec`**
(`crates/models/spec/`): `scr` already compiles the MTP head of every
selected model whose checkpoint carries one, and its default drafter published
as a model of its own (Gemma 4 26B-A4B's assistant at MLX 4-bit g32, under
`quant/mlx`) (`mtp-heads`), and `spec/mtp` adds the other published drafters
(the bf16 and QAT assistants). None has
a default scope: naming zero models is
a **build-time panic**, not a silent empty binary. Every checked-in `configs/<arch>/<stem>.json` gets its own `<stem>`
feature (`model/<stem>` from the CLI, `model/<arch>`/`model/all` to widen);
every quant preset gets its own `<preset>` feature (`quant/<preset>`,
`quant/mlx` for every MLX affine preset at once) — a selected preset
**replaces** a model's dense/bf16 emission, it doesn't add to it. See
[`docs/BUILD.md`](docs/BUILD.md) for the full mechanics.

## Build
```bash
# The CLI you run: each target is its own binary, built in its own workspace — `scr` on metal
# (macOS) in `backends/metal`, `spyre` on IBM Spyre (below) — over the common CLI core
# (`scratchy-cli`). Add serve for HTTP.
# Name at least one model — this fails loudly (build-time panic) otherwise.
cd backends/metal && cargo build --release -p scratchy-target-metal-cli --features model/llama-3.2-3b
```
- No default model/quant scope, so every build names its own — no
  `--no-default-features` dance needed to narrow to one specific model, just
  name that one model and nothing else. Widen with e.g.
  `--features model/qwen2.5-7b` or `--features model/all`
  (CI's scope).
- **When iterating/verifying a change, scope to exactly the one model you
  need to keep the build fast**: `-Fmodel/<stem>` (e.g. `-Fmodel/llama-3.2-1b`
  or `-Fmodel/smollm2-135m` for the smallest/quickest option), plus
  `-Fquant/<preset>` only if the change is quant-specific. Never build
  `model/<arch>` or `model/all` just to test one thing — that forward-expands
  every config in scope (minutes-to-hours, OOM risk on a laptop).
- Spyre is two workspaces of its own, each with its own `Cargo.lock` and
  `target/` and its crates under `crates/`, reaching the shared crates by path
  into the root's `crates/`:
  - `backends/spyre` — everything CI builds and tests: the lowering, the compiled
    models, the KTIR emulator, the Triton front end. Its one exception is the bake
    (`scratchy-target-spyre-bake`), which links the device compiler (below) and is
    compiled by `spyre-hw` builds alone.
  - `backends/spyre-hw` — what runs on a card (its runtime, senlib-rs's flex-rs),
    the worker and the `spyre` CLI. It depends on `backends/spyre`, never the
    reverse, and may depend on what CI cannot reach. Build `spyre` from there:
    `cd backends/spyre-hw && cargo build --release
    --features spyre-emu,model/granite-3.1-2b-instruct,snt1p0` (`spyre-hw` on a card
    host). Every spyre build names its chip (`snt1p0`, Spyre generation 1): ktir-core's
    `compile_error!` refuses a build that names none — the ktir/triton crates that
    only depend on ktir-core name it as `ktir-core/snt1p0`.
    **The seam**: the manifests name senlib-rs (IBM-internal git) by an address that
    never resolves, and a `[patch]` names stand-ins in this tree (`stubs/` in each Spyre
    workspace): enough to resolve, and a `compile_error!` to compile. CI, Dependabot and
    the emulator need nothing else. A build that compiles the real crates adds
    `--config patches/senlib.toml` (`cargo card` does), which names the checkout BESIDE
    the tree, at `../../../senlib-rs` from either workspace — the same place the card
    host's senlib-rs-red sits. It is ASSUMED to already be on the machine: nothing clones
    or wires it (the repository it lives in allows no clone without credentials, which
    these hosts do not hold), and an absent checkout fails that build loudly. Every path
    is relative and none names the tree's own directory. Never commit a Spyre
    `Cargo.lock` a real-crate build wrote (it gains senlib rows), and never delete one:
    cargo can't write it from nothing. The checks that must compile flex-rs
    live in `backends/spyre-hw/scripts/spyre-hw-card-gate.sh`, run on a card host. A card host's link-bearing build applies red's
    export-controlled values per-invocation, on top: `--config patches/oco.toml`
    from `backends/spyre-hw`, a relative `paths` override onto senlib-rs-red, which
    sits BESIDE the tree (export-controlled, so never inside a tree the pods are
    synced from). **A card build, end to end** ([`docs/BUILD.md`](docs/BUILD.md#building-spyre-for-a-card)):
    ```bash
    cd backends/spyre-hw && cargo card --features model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/8
    ```
    `cargo card` — the alias `backends/spyre-hw/.cargo/config.toml` defines — carries
    the invariants (the real senlib-rs crates, the oco route, `spyre-hw`, the chip,
    release — never the manifest, which would make every resolution demand red) and the model/quant/tp scope is
    appended, always named, never defaulted.
    A pod gets the tree by `oc rsync --delete` of a worktree, with no senlib-rs
    inside it; the pod's own `senlib-rs` and `senlib-rs-red` sit beside it. Compare
    a gemma-4 decode number only at
    matched sampling (`--temperature 0`): its own top-k/top-p has no card leg.
    Before trusting or chasing any card number, read
    [`backends/spyre-hw/CLAUDE.md`](backends/spyre-hw/CLAUDE.md): decode moves with
    where the weights land, and most A/B mistakes there have already been made.
- CUDA (the `cuda` CLI on an NVIDIA H100, ThunderKittens kernels) lives in its own
  repository, [AI-native-Systems-Research/tk-rs](https://github.com/AI-native-Systems-Research/tk-rs). It builds this tree's shared
  crates as git dependencies at one pinned commit; nothing here depends on it. A change
  to a shared crate can break it: tk-rs's daily canary builds against this `main` and
  names the commit that does, and tk-rs then moves its pin.
- The Spyre device compiler, **deeptools-rs** (dxp's scheduling half and codegen in Rust, run
  in-process by the bake), is IBM-derived, so it lives in the senlib-rs repository (IBM-internal
  git) as a workspace of its own, `deeptools-rs/`, inside the senlib-rs checkout BESIDE the
  tree: `backends/spyre` reaches the compiler at `../../../senlib-rs/deeptools-rs`, and the
  compiler reaches back into the scratchy tree beside it — `dxp-frontend`'s
  `ktir-core`/`ktir-superdsc` at `../../../../scratchy/backends/spyre/crates/ktir` — so, for
  now, that tree is named `scratchy` (on the pods, `/work/scratchy`). Real directories both
  ways (cargo does not resolve symlinks: a crate
  reached through one is a second package and the build refuses). Which builds need it:
  `spyre-hw` (the bake), the `spyre` crate's `superdsc-dump` (and the tests that write dxp's
  input), `triton-ktir-superdsc`'s `dxp`, and the card crate's examples. Each takes
  `--config patches/senlib.toml`, as does the bake's byte-identity check (`bake_artifacts`); CI
  compiles none of them.
  It obeys the same law as the rest of scratchy: **scratchy specializes the compiler for one
  model**, so every input of the device compiler (template facts, shapes, stage sizes, trip
  counts, strides, addresses) is a compile-time constant. Those facts enter where IR is built (the
  DDL generator, DSC→DataflowIR, translate) as consts / const generics and leave as literal
  constants, never as arithmetic on known values; a generic pass or fold run that only
  rediscovers them is deleted once its input type proves it has nothing to fold.
- Multimodal (vision arches + the `scratchy-vision` decode stack) is
  opt-in via the `multimodal` feature — a plain `chat`-only build never
  compiles zune-jpeg/zune-png/image-webp, and a scope naming a vision arch needs it.
- Every runtime network client is opt-in via the `fetch` feature: Hub downloads
  (`scr model pull`, an uncached model id at startup) and `chat --url`/`complete`.
  A default build compiles no HTTP/TLS stack into the binary and runs local
  paths and models already in the HF cache. Tab completion's build-time HF
  query (`model/hf-completions`) is on by default for `scr`/`spyre` builds: it
  is a build-dependency (never linked into the binary), cache-first out of the
  target dir, and bounded — short timeouts plus a one-strike breaker, so a
  no-network build pays one connect timeout (~3 s) and falls back to the last
  cached registry or empty. The CI steps that build those CLIs with default
  features run the query (bounded, ~1 s networked); every step that names
  scratchy-models features directly stays network-free. So `fetch` is purely
  additive.
- Tokenizers are compiled in (`crates/tokenizer`): the build turns into Rust the `tokenizer.json` of
  each Hub-cache checkpoint of the models it names and of each repo the `hf-completions` query lists.
  A run matches a checkpoint's by its bytes, or by what it means if it was re-saved, and never
  encodes from the file. A checkpoint with a tokenizer of its own, neither listed nor cached at the
  build, is refused before its weights download: build again with it in the cache.
- List cached models with `scr model ls`; run a model in-process with
  `scr chat -m <model> -q "..."` (no image arg — images need the
  HTTP server, i.e. the `serve` feature + `scr serve ... --kv-cache-dtype ...`).

## Verify like CI before opening a build / deps / codegen PR
`.github/workflows/rust.yml`: the **linux-workspace** job runs
`cargo clippy --workspace --features scratchy-models/granite-3.1-8b-instruct
-- -D warnings` at the root (the shared crates: every backend is a workspace of its own), then the same `--workspace` clippy in `backends/spyre`
(excluding only the bake, `scratchy-target-spyre-bake`, which links the device compiler), and in `backends/spyre-hw` the resolvable surface (the `spyre`
binary's targets, the worker's emu clippy and unit tests); the card workspace's flex-rs-compiling checks
(`backends/spyre-hw/scripts/spyre-hw-card-gate.sh`) gate on a card host. The **macOS** job, in `backends/metal` (the Metal workspace, whose
crates depend on Apple-only `objc2`),
runs `cargo clippy -p scratchy-target-metal-models --features scratchy-models/all,scratchy-models/mtp,vision -- -D warnings`
+ kernel tests (`mtp` adds the multi-token-prediction head of every model whose
checkpoint carries one: heads have no configs of their own, so `all` alone
compiles none). The macOS `all` run is the full-scope case —
expect it to be slow (every config, every arch) and RAM-heavy; that's expected
CI-scale cost, not a regression.

Reproduce the **x86_64** linux-workspace gate in a container (Apple Silicon
runs it amd64-emulated — slow but faithful; a native aarch64 run is faster but
not the CI arch):
```bash
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
  -e SCRATCHY_SKIP_SENDNN_CXX=1 rust:1-bookworm bash -c '
    rustup component add clippy >/dev/null 2>&1
    cargo clippy --workspace --features scratchy-models/granite-3.1-8b-instruct -- -D warnings &&
    cd backends/spyre &&
    cargo clippy --workspace --features scratchy-models/granite-3.1-8b-instruct,scratchy-target-spyre-models/snt1p0 \
      --exclude scratchy-target-spyre-bake -- -D warnings &&
    cargo clippy -p scratchy-target-spyre-models \
      --features scratchy-target-spyre/spyre-lower,scratchy-models/granite-3.1-2b-instruct,scratchy-target-spyre-models/snt1p0 \
      -- -D warnings &&
    cd ../spyre-hw &&
    cargo clippy -p scratchy-target-spyre-worker -p scratchy-target-spyre-cli --all-targets \
      --features spyre-emu,model/granite-3.1-8b-instruct,snt1p0 -- -D warnings'
```
The macOS metal CI job runs locally via `scripts/act-local.sh` when present.

See [`README.md`](README.md) (Building), [`docs/BUILD.md`](docs/BUILD.md), and
[`docs/MODELS.md`](docs/MODELS.md) for detail.

## Purity metric (`crates/testing/purity`)
Every pull request is judged by it: CI fails on any leaf that regresses against where the PR forks
from main (re-measured with the PR's meters), and on a description that misstates the PR's effect.
```bash
cargo test -p scratchy-purity                         # the pins hold (Rust CI)
cargo run -p scratchy-purity -- check                 # which sites differ from their pins
cargo run -p scratchy-purity -- bless                 # re-pin every leaf
cargo run -p scratchy-purity -- score                 # the tree's score, each component and leaf
cargo run -p scratchy-purity -- report upstream/main  # regressions against main (purity.yml)
cargo run -p scratchy-purity -- effect upstream/main  # the block for the PR description
```
- The score (`score`) is the share of files that obey every metered
  rule, out of 100, with each component and leaf beside it; the clauses nothing meters yet are
  reported as coverage, not scored. It is computed, never committed.
- **A change that moves the score** (adds, removes or moves a source file, fixes a site, or changes
  a meter): run `bless`, commit `crates/testing/purity/debt`, and paste `effect`'s output,
  verbatim, into the PR description. A change that moves nothing (a lockfile bump, docs) may leave
  it out; a stated block must be the measured one. The block is measured at the fork point, so
  main merging others never makes it stale; after a rebase, `bless`, re-run `effect` and re-paste.
- **Copies** are counted in the baked Metal tapes. Each kernel says whether it only moves values
  (`KernelId::work`, an exhaustive match: a new kernel must answer). `tape_moves` (macOS CI) pins
  each model's commands and moves in `backends/metal/crates/models/tape_moves.txt`, and the metric
  reads that golden. A change that moves a tape renames the `.new` file the test writes over the
  golden, then runs `bless`. Moves that fall while the tape's commands don't fall as far fail the
  report: that's a reclassified kernel, not a fused-away copy.
- `bless` never excuses a rise: `report` compares against the base, not against the pins.
- A meter that stops counting sites the base counted fails unless the PR adds a not-site,
  `crates/testing/purity/not-sites/<leaf>/<name>.txt` (first line: the path to plant it at; the
  rest: its text), that the base's own meter counts and the new one does not.
- `<base>` is the revision the PR merges into: `upstream/main` in a clone whose `upstream` fetches
  `AI-native-Systems-Research/scratchy`, `origin/main` in one where `origin` does.

## Commits & PR titles
Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) for
both, scoped to the crate or area touched (`fix(metal): ...`).

## Agent skills

### Issue tracker

GitHub Issues on `AI-native-Systems-Research/scratchy`; always pass `gh -R`. Specs and plans are files under `docs/superpowers/`, not issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

`CONTRIBUTING.md`, `docs/*.md`, and specs/plans under `docs/superpowers/`; root `GLOSSARY.md` + `docs/adr/` once `/domain-modeling` creates them. See `docs/agents/domain.md`.
