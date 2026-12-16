#!/usr/bin/env bash
# Metal benchmark matrix — one Mac in, one JSON out.
#
#     backends/metal/scripts/bench_metal_matrix.sh                 # a quick run: this Mac's models, scratchy alone
#     backends/metal/scripts/bench_metal_matrix.sh --full          # the full run: every engine, frozen (sudo), 3 reps
#     backends/metal/scripts/bench_metal_matrix.sh --models small  # the 36 GB set
#     backends/metal/scripts/bench_metal_matrix.sh --models large  # the 64 GB set
#     backends/metal/scripts/bench_metal_matrix.sh --models full   # both, where each fits
#     backends/metal/scripts/bench_metal_matrix.sh --models glm-4.5-air,gemma-4-26b-a4b-it   # any from MODELS_ALL
#     backends/metal/scripts/bench_metal_matrix.sh --models all
#     backends/metal/scripts/bench_metal_matrix.sh --full --accuracy-tasks all   # MuSiQue's whole dev set, any Mac
#
# A RUNNER, not a measurement tool: every number comes from a `scr bench`
# subcommand, except BUILD TIME and BINARY SIZE per model. scratchy compiles one
# model into the binary, so size is a per-model fact and the build is the cost
# of doing that work ahead of time; every startup number excludes it.
#
#   build seconds, binary MiB          cargo build, stat
#   startup (launch -> ready): frozen / cold, then the first request on its own
#                                      scr bench startup --exec (cache ladder)
#   warm: send -> first token, median over unique prompts to a resident server
#   peak RSS, major faults             scr bench startup --exec (per child, wait4)
#   TTFT/TPOT/ITL p50+p99, tok/s       scr bench serve (warm, conc 1)
#   energy: J per rail, Wh + avg/peak W scratchy-power-sampler (CLPC counters,
#                                        10 Hz, whole run, all engines); and each
#                                        cell's J, J/request, J/output token and,
#                                        scored, J per right answer; each request's
#                                        J, and where requests ran one at a time
#                                        its prefill and decode J (cell_energy.py)
#   prompt x answer x users grid       scr bench serve (1, 2, 4 users;
#     (heat maps, every curve)           128 to 8192 in;
#                                        64 out, --full adds 512 and 2048 at 1)
#
# Rung definitions and fairness rules: docs/BENCHMARKING.md.
#
# Needs: passwordless `sudo purge` for the frozen rung (a sudoers rule for
# /usr/sbin/purge; see the Metal bench skill), or pass --scenarios cold,warm.
# Energy: the sampler reads the CLPC counters on macOS 27 and IOReport's Energy
# Model group elsewhere; a rail with no live channel ends the run.
# Weights download on first use unless --offline.
#
# Scaling (--no-scaling skips it; --scale-axes picks from conc,input,output,grid):
# one seed per (model, axis, rung) — unique so the prefix cache cannot serve a
# later cell, shared across engines so all see the same prompts. Concurrency is
# offered (--max-concurrency), not the effective decode batch. The default
# sweep is the grid: prompt x answer x users, at --scale-grid-conc's user
# counts (1, 2 and 4 by default, on every Mac), so neither the separate
# users sweep (conc) nor the prompt sweep (input) is needed: the grid's prompts
# reach 4k below 64 GB (128, 512, 1024, 4096) and 8k from it (128, 1024, 4096,
# 8192), and its 1-user row is the prompt sweep. One user at a time is what most
# Macs see (#349). --scale-axes conc,grid,input adds the other sweeps back. A
# cell sends --scale-num-prompts requests (50) with 64-token answers, quick and
# full alike, at least --scale-rounds rounds of its users count, so its
# distribution is of the users count kept full, not one ramp-up and drain.
# --scale-grid-output adds answer lengths; above 1 user the grid runs only
# --scale-grid-users-output's (64).
# --scale-grid-users-output "" runs the whole cube.
#
# With mlx-lm, a blocking parity gate runs first: `scr chat` vs mlx_lm.generate,
# greedy, CLI mode (the ladder is server mode, so the gate is its own call).
# Where the two answers' text differs, backends/metal/scripts/parity_ties.py has mlx-lm judge
# each token scratchy picked: a near-tie two correct stacks break differently
# passes, and the run records it as "parity_ties". A failure skips every timing
# stage (all engines) for that model and is recorded as "parity_mlx_lm": false.
# The gate reloads the whole checkpoint on the mlx-lm side once per prompt, so
# it runs only where its verdict guards a comparison: a run timing any
# comparison engine (every --full run), or --parity forcing it (the smoke
# run's setup check). A scratchy-only run — the quick form — skips it and
# records "parity_skipped" instead.
# Comparison engines. By default oMLX, the strongest MLX rival (oMLX TurboQuant
# is an ablation of its own, by name), so the time goes into the users dimension of the grid instead
# (#349); --engines all runs every installed one, --engines a,b names some:
#   mlx-lm      python with `import mlx_lm` ($VIRTUAL_ENV, python3, or --mlx-python)
#   ollama      `ollama serve` on --port, its MLX engine (the -mlx tags); pulls
#               on first use, ignores ignore_eos
#   llama.cpp   `llama-server`, plain Q4_K_M GGUF
#   vllm-metal  `vllm serve`, the same MLX checkpoint as scratchy
#   oMLX        `omlx serve` over the downloaded MLX checkpoint: as installed
#               (FP16 KV, no drafting), and as named variants, each one per-model
#               setting away (omlx_settings): omlx_tq (4-bit TurboQuant KV),
#               omlx_kv8 (8-bit affine KV, against scratchy's int8 KV codec) and
#               omlx_spec (its DFlash2 speculative decoding, on the models it has a
#               draft for, as scratchy drafts with its own), and a KV variant with
#               drafting on too: omlx_kv8_spec, omlx_tq_spec. From jundot/omlx 0.7.3 on,
#               its HTTP API takes ignore_eos and answers to length
#               (jundot/omlx#4978); earlier releases drop it and stop at EOS
#               (§ on the page, #479)
#   mistral.rs  `mistralrs serve`, the same Q4_K_M GGUF as llama.cpp; a Rust
#               control: is scratchy fast because of its compiler, or Rust?
#   Splash      `splash serve` (Inco AI), the same MLX checkpoint as scratchy;
#               Qwen only (it serves the Qwen family and nothing else here),
#               with the DFlash draft it ships for each model, as a user gets it
# Every engine but mlx-lm is restarted per axis, sized for that axis (concurrent
# requests x context), since most of them reserve KV for that up front.
#
# Pins: an agreed run names every engine's version and scratchy's commit, and
# the runner refuses to start if anything installed differs:
#   --pin scratchy=f378699ec --pin mlx-lm=0.31.3 --pin ollama=0.35.1 ...
# (llama.cpp pins its build number, b1234; scratchy and a source-built oMLX a
# commit prefix). --unpinned runs anyway and says so.
#
# --serve-args "..." adds extra `scr serve` flags (recorded in the JSON). None
# by default: `scr serve` sizes --max-num-batched-tokens to the largest resident
# prefill bucket, the same as any user gets.
# --cell-timeout-s bounds each scaling cell, plus its answers' decode at a hang's
# --cell-hang-tok-s (10 tok/s per user): a cell of 2048-token answers decodes 14
# of them, past 600 s on a base M5, so a flat limit cut off every engine that
# served them in full and kept the ones that stopped early at EOS. A cell that
# times out or has failed requests is recorded as it ended, and the server is restarted for the next
# cell: a server that ran out of memory on one cell has not measured the
# others, and an engine's out-of-memory stays on the page as failed cells.
# --fail-fast stops at the first scratchy build or parity-gate failure instead
# of going on to the next model. Either way, a model with no scratchy numbers
# fails the run (exit 1).
# --resume, with the same --out-dir and flags as a run that died (a full disk, a
# crash, a kill), keeps every scaling cell that run finished cleanly and measures
# only the rest; the build, parity gate and startup ladder run again (minutes). It
# appends to the earlier run's power log, so a kept cell keeps its energy, and the
# whole-run energy counts both runs. Without it a rerun measures, and overwrites, every cell. The JSON records it. --resume refuses a
# directory whose cells were loaded the other way (stacked against --open-loop): the two name their
# cells alike.
# A --full run times scratchy alone: oMLX runs on its own (--rivals-only, the omlx-bench skill), and
# the page pairs the two. A full run given default rivals would time them for a model only where something that decides their
# numbers changed since the newest run of this Mac on the site branch that timed them for it: the
# rival's version or pin, the model's checkpoint, what the rival serves, or the cells and tasks the
# page compares. Otherwise it prints that it reuses that run's numbers, records it per model
# (rivals_reused), and the page shows them beside this run's, dated. Offline, open loop, or with
# no site data to read, it times them; --retime-rivals always does, as does naming them in --engines.
# --rivals-only times only the engines --engines names, for a run of their own (the omlx-bench
# skill): no scratchy build per model, parity gate or scratchy cells. It builds the `scr` client
# they are timed with once, for the first model. The JSON records it (config.rivals_only).
# --open-loop times the cells open loop, on a Poisson schedule at fixed rates, instead of stacked
# users (docs/BENCHMARKING.md): each dataset workload at fractions of scratchy's own 1-user rate,
# and the grid above 1 user at scratchy's 1-user rate at each shape. Off by default: every cell
# runs stacked, each user sending its next request when its last answer returns. The JSON records
# which (config.scaling.open_loop).
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT="$(cd -- "${HERE}/../../.." &>/dev/null && pwd)"
METAL="${ROOT}/backends/metal"   # the Metal workspace: scr and the power sampler build there

# Every id verified against the HuggingFace API with its download size. A scratchery/ id that
# names an mlx-community/ checkpoint is that checkpoint re-laid-out so every tensor's data starts
# 16-byte aligned in its shard (header padding), except gemma-4's 2-byte layer scalars, which sit
# packed at their shard's end: every tensor's name, dtype, shape and bytes are unchanged, and its
# README names the source revision. Every engine reads the same files, so the comparison stays
# like for like.
MODELS_ALL=(
  # One model per class, small for a 36 GB Mac and large for a 64 GB one:
  # sliding-window attention, Mamba-2 hybrid, Gated DeltaNet hybrid, multi-head latent attention.
  "gpt-oss-20b=scratchery/gpt-oss-20b-OptiQ-4bit:mlx-optiq-4bit"                    # 11.7 GB, MoE, alternating sliding window, MXFP4 experts
  "gpt-oss-120b-3bit=scratchery/gpt-oss-120b-3bit:mlx-affine-b3-g64-attn4-router8-qembed" # 51.4 GB, MoE, alternating sliding window, 3-bit
  "nemotron-3-nano-30b-a3b=scratchery/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit:mlx-affine-b4-g64-qembed"             # 17.8 GB, MoE, Mamba-2 hybrid
  "nemotron-3-super-120b-a12b=mlx-community/NVIDIA-Nemotron-3-Super-120B-A12B-OptiQ-2bit:mlx-affine-b4-g64-qembed" # 47.5 GB, latent MoE, Mamba-2 hybrid, OptiQ 2-bit
  "qwen3.6-35b-a3b=scratchery/Qwen3.6-35B-A3B-4bit:mlx-affine-b4-g64-qembed"        # 20.4 GB, MoE, GDN hybrid
  "qwen3.5-122b-a10b=scratchery/Qwen3.5-122B-A10B-OptiQ-2bit-mtp:mlx-affine-b4-g64-qembed" # 48.3 GB, MoE, GDN hybrid, OptiQ 2-bit, MTP head
  "glm-4.7-flash=scratchery/GLM-4.7-Flash-OptiQ-3bit:mlx-optiq-3bit"                  # 13.9 GB, MoE, multi-head latent attention, OptiQ 3-bit, MTP head
  # By name only (--models <stem>): the earlier rounds' models. Dense models left the round:
  # they are no use case on Metal.
  "qwen2.5-3b=mlx-community/Qwen2.5-3B-Instruct-4bit:mlx-affine-b4-g64-qembed"           # 1.7 GB, dense
  "granite-4.2-8b=ibm-granite/granite-4.2-8b-q4-mlx:mlx-affine-b4-g64-qembed"             # 4.9 GB, dense
  "granite-4.2-30b=ibm-granite/granite-4.2-30b-q4-mlx:mlx-affine-b4-g64-qembed"           # 16.5 GB, dense
  "granite-4.2-3b=ibm-granite/granite-4.2-3b-q4-mlx:mlx-affine-b4-g64-qembed"             # 2.1 GB, dense
  "gemma-4-26b-a4b-it=scratchery/gemma-4-26b-a4b-it-4bit:mlx-affine-b4-g64"         # 15.4 GB, MoE, sliding window
  "qwen3.6-27b=mlx-community/Qwen3.6-27B-4bit:mlx-affine-b4-g64-qembed"                # 16.1 GB, dense, GDN hybrid
  "gemma-4-31b-it=mlx-community/gemma-4-31b-it-4bit:mlx-affine-b4-g64"                 # 18.4 GB, dense, sliding window
  "glm-4.5-air=mlx-community/GLM-4.5-Air-3bit:mlx-affine-b3-g64-qembed"                # 46.8 GB, MoE (12B active), 3-bit
  "granite-4.1-8b=mlx-community/granite-4.1-8b-4bit:mlx-affine-b4-g32"                 # 5.2 GB, dense
  "granite-4.1-30b=mlx-community/granite-4.1-30b-4bit:mlx-affine-b4-g32"               # 18.0 GB, dense
)
# The default round is one model per class, the small set, on every Mac: a 64 GB Mac runs the same
# models as a 36 GB one, so each column of the page is one model across every chip, and the full
# run is the small set's length everywhere. --models large names the large set (64 GB only),
# --models full runs both, where each fits. Each run file records this table (config.classes) and
# the cut-off (config.large_from_gb), which now sizes only the grid's prompts (SCALE_GRID_INPUT_*).
LARGE_GB=64
CLASSES=(
  # class | small | large
  "Sliding window|gpt-oss-20b|gpt-oss-120b-3bit"
  "Mamba-2|nemotron-3-nano-30b-a3b|nemotron-3-super-120b-a12b"
  "Gated DeltaNet|qwen3.6-35b-a3b|qwen3.5-122b-a10b"
  "MLA|glm-4.7-flash|glm-4.7-flash"
)
MODELS_SMALL="$(for c in "${CLASSES[@]}"; do IFS='|' read -r _ s _ <<<"${c}"; echo "${s}"; done | paste -sd, -)"
MODELS_LARGE="$(for c in "${CLASSES[@]}"; do IFS='|' read -r _ _ l <<<"${c}"; echo "${l}"; done | paste -sd, -)"
# A class whose one model fits every Mac names it in both sets; the full set lists it once.
MODELS_FULL="$(printf '%s\n' ${MODELS_SMALL//,/ } ${MODELS_LARGE//,/ } | awk '!seen[$0]++' | paste -sd, -)"
# The MoE models: mistral.rs runs out of memory in its MoE expert path.
MODELS_MOE="gpt-oss-20b,gpt-oss-120b-3bit,nemotron-3-nano-30b-a3b,nemotron-3-super-120b-a12b,qwen3.6-35b-a3b,qwen3.5-122b-a10b,gemma-4-26b-a4b-it,glm-4.5-air,glm-4.7-flash"

# What each engine serves per stem; no entry, no column for that engine.
# ollama runs its MLX engine (the -mlx tags), as scratchy and mlx-lm do.
ollama_tag() {
    case "$1" in
        qwen3.6-27b)        echo "qwen3.6:27b-mlx" ;;
        qwen3.6-35b-a3b)    echo "qwen3.6:35b-mlx" ;;
        gemma-4-26b-a4b-it) echo "gemma4:26b-mlx" ;;
        gemma-4-31b-it)     echo "gemma4:31b-mlx" ;;
    esac
}
# llama.cpp and mistral.rs: plain Q4_K_M from one publisher for every model, as
# repo:file (unsloth ships mixed "UD" quants for two of the three).
gguf_ref() {
    case "$1" in
        qwen3.6-27b)        echo "bartowski/Qwen_Qwen3.6-27B-GGUF:Qwen_Qwen3.6-27B-Q4_K_M.gguf" ;;
        qwen3.6-35b-a3b)    echo "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF:Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf" ;;
        gemma-4-26b-a4b-it) echo "bartowski/google_gemma-4-26B-A4B-it-GGUF:google_gemma-4-26B-A4B-it-Q4_K_M.gguf" ;;
        gemma-4-31b-it)     echo "bartowski/google_gemma-4-31B-it-GGUF:google_gemma-4-31B-it-Q4_K_M.gguf" ;;
    esac
}
# The model each GGUF was converted from. mistral.rs reads its config and
# tokenizer from there: these GGUF repos ship a vision projector too, and for
# a multimodal GGUF it will not start without the original config.json.
orig_ref() {
    case "$1" in
        qwen3.6-27b)        echo "Qwen/Qwen3.6-27B" ;;
        qwen3.6-35b-a3b)    echo "Qwen/Qwen3.6-35B-A3B" ;;
        gemma-4-26b-a4b-it) echo "google/gemma-4-26B-A4B-it" ;;
        gemma-4-31b-it)     echo "google/gemma-4-31B-it" ;;
    esac
}
# glm-4.5-air has neither: ollama has no GLM-4.5-Air, and the nearest GGUF
# (Q3_K_M, about 55 GB in two files) is a different quant and larger than the
# 3-bit MLX checkpoint, so only the MLX engines run it.

# The scratchy preset a stem builds (model/<preset>), when it is not the stem.
# qwen3.6-27b's own preset is the vision-language arch, which `scr chat` and
# `scr serve` cannot load ("Unsupported arch Qwen3_5ForConditionalGeneration");
# the text-only preset reads the same checkpoint and passes the parity gate.
# gpt-oss-120b-3bit names the run of gpt-oss-120b at its proper 3-bit preset.
model_preset() {
    case "$1" in
        qwen3.6-27b)       echo "qwen3.6-27b-text-only" ;;
        gpt-oss-120b-3bit) echo "gpt-oss-120b" ;;
        *)                 echo "$1" ;;
    esac
}

# What a model needs beyond the defaults (0: no limit). The large set's 47 to
# 51 GB of weights, and GLM-4.5-Air's, fit only a 64 GB Mac, and GLM's fp16 KV
# (about 190 KB a token) leaves room there for 4 users at the longest prompts,
# not 8 or 16.
model_min_gb() {
    case "$1" in
        glm-4.5-air|gpt-oss-120b-3bit|nemotron-3-super-120b-a12b|qwen3.5-122b-a10b) echo 64 ;;
        *) echo 0 ;;
    esac
}
model_max_conc() { case "$1" in glm-4.5-air) echo 4 ;;  *) echo 0 ;; esac; }

# Extra --chat-template-config for the parity gate's mlx-lm side, per stem;
# empty = mlx-lm's defaults already render the checkpoint's chat template the
# way `scr chat` does. mlx_lm.generate forces `enable_thinking` on for any
# vocab with think tokens, but gemma-4's own template defaults it OFF (it
# prefills an empty thought channel), so without this pin the gate compares
# two different prompts and its 12/40-token budgets die inside mlx-lm's
# thought before any answer exists to agree on. Qwen3.5's template defaults
# thinking on, matching mlx-lm's injection, so it needs nothing here; so do
# Qwen3.6 (27B and 35B-A3B share one template) and GLM-4.5-Air, whose template
# thinks unless enable_thinking is set false.
# The single quotes ride along into --parity-cmd, whose shell-words split
# would otherwise strip the JSON's double quotes and crash the child on
# json.loads — with stderr nulled, that masquerades as a parity mismatch.
mlx_parity_config() {
    case "$1" in
        gemma-4-*) echo "'{\"enable_thinking\":false}'" ;;
    esac
}

MODELS=()
MODELS_GIVEN=0           # --models was passed: the run did not take the default set
# Two kinds of run. By default a quick one, aimed at about 25 minutes (not yet
# measured as it now runs):
# scratchy alone, cold and warm, one rep, 64-token answers. The page
# keeps every other engine's numbers, and scratchy's frozen launches, from the
# last run that measured them. --full is the complete one, every engine's
# numbers renewed: the default comparison engines, frozen (sudo purge), three
# reps, and the 512- and 2048-token answers at 1 user. Any flag after it still
# wins.
FULL=0
for a in "$@"; do [[ "${a}" == --full ]] && FULL=1; done
SCENARIOS="cold,warm"
REPS=1
# Discarded launches before cold, so it measures a settled cache: since #740
# the aligned-weights cache is written by the first launch's graceful shutdown,
# so one does, and a quick run primes once. The harness does one on its own;
# more come from a throwaway cold call. A full run keeps three: it is the
# baseline every quick run's borrowed numbers come from, so it is measured as
# the earlier full runs were, and the skill's and metal_round.py's scope check
# reads its three priming launches.
PRIME=1
if (( FULL )); then SCENARIOS="frozen,cold,warm"; REPS=3; PRIME=3; fi
PORT=8751
NUM_PROMPTS=20
INPUT_LEN=64
OUTPUT_LEN=32
WARM_REQUESTS=20
OFFLINE=0
SKIP_BUILD=0
FAIL_FAST=0
RESUME=0
OPEN_LOOP=0             # --open-loop: Poisson arrivals at fixed rates, not stacked users
PARITY_GIVEN=0          # --parity: force the mlx-lm parity gate in a scratchy-only run
RIVALS_ONLY=0           # --rivals-only: time the named rivals alone, no scratchy
client_built=0          # --rivals-only builds the scr client once
RETIME_RIVALS=0         # --retime-rivals: a full run times its rivals even where nothing changed
OUT_DIR=""
KV_CACHE_DTYPE=""
EVICT=""                 # --exec picks purge on macOS by itself
EVICT_PATH=()
SETTLE_S=""
# --exec's 600 s default timed out gemma-4-31b-it (18.4 GB) on this class of machine.
READY_TIMEOUT_S=1800
# A cell's limit. On a 36 GB M3 Pro 221 of 222 grid cells finished inside it, the slowest 2048-
# token answers to 8k prompts near 10 minutes; a hung server would otherwise hold a cell forever.
CELL_TIMEOUT_S=600
CELL_HANG_TOK_S=10       # a user's decode slower than this is a hung server's
SERVE_ARGS=""
SEED=""
MLX_PYTHON=""
MLX_AUTO=1
OLLAMA_AUTO=1
ENGINES=""               # --engines: unset for DEFAULT_ENGINES, all for every installed one
ENGINES_GIVEN=0          # --engines was passed (even as "": scratchy alone)
LEGACY_NO=0              # --no-mlx / --no-ollama was passed
DEFAULT_ENGINES=""       # scratchy alone, a --full run too: the rivals run on their own (--rivals-only)
# --engines all runs every installed one, as does naming them (--engines omlx,omlx_tq,omlx_kv8,omlx_spec,omlx_kv8_spec,splash).
PINS=()
UNPINNED=0
SCALING=1
# The default sweep is real dataset tasks (the tasks axis); --random runs the random-token grid.
SCALE_AXES="tasks"
# The dataset workloads: MuSiQue alone (rag), on a quick run and a full run alike, at every
# --scale-grid-conc users count. The others are run only by name: --workloads sharegpt,sharegpt-multi-turn for chat and conversations,
# shared-prefix,shared-prefix-control for prefix reuse, longbench for long documents (its
# shortest prompts run to 32k tokens, past the grid's 8k, so with --scale-grid-input ...,32768),
# and --workloads-scratchy rag-spans for scratchy's own passage reuse.
WORKLOADS="rag"
WORKLOADS_SCRATCHY=""
# Every MuSiQue cell is timed and graded alike, at every users count: its answers end on their
# own, and each is scored. Each cell draws from its own share of MuSiQue's dev set (bench serve
# --task-share i/k, one share a cell, disjoint, each in the dev set's mix of 2-, 3- and 4-hop
# questions), so no server meets a prompt an earlier cell sent and no question is graded twice.
# A share's tasks come in a fixed order whose every head keeps that mix, and a cell asks the head:
# a quick run's cells are the first tasks of a full run's, so a quick run can borrow a full run's
# rival on the same tasks. ACCURACY_TASKS is each cell's count: a quick run's 100, within about
# 10 points either way at 60% right. A full run's, on a Mac of LARGE_GB or more, is each cell's
# whole share: the dev set's 2,417 questions over the users counts, about 805 a cell at 1, 2 and
# 4 users, within about 3.5 points. On the M5 Max the whole set at 4 users took 18 to 63 minutes
# an engine a model (73f62d8c); the 1-user share, one request at a time, takes longer than its
# third of that. On a smaller Mac, 200 a cell, within about 7 points: about the tasks its full
# run sent before. --accuracy-tasks N asks for N a cell instead; all for each cell's whole share.
# A cell sends at least TASK_MIN_PROMPTS. Set once the Mac's memory is read (below).
ACCURACY_TASKS=""
ACCURACY_ALL=2417
ACCURACY_SMALL=200
ACCURACY_QUICK=100
# A task cell's sample: this many rounds of its users count, and at least TASK_MIN_PROMPTS (a
# conversation of sharegpt-multi-turn is four of them).
# 48: the summary map splits a cell's requests into four prompt-length buckets at about
# MuSiQue's quartiles (site buckets.rs), and a square's median is over one bucket's requests. At
# 8, 33% of buckets held 3 or more and 3% 5 or more, so a square swung on one request; at 48,
# 99.9% hold 3 or more and 99% 5 or more (each small model's prompt lengths over MuSiQue's dev
# set). The random grid's cells send SCALE_NUM_PROMPTS (50) for the same reason.
TASK_MIN_PROMPTS=48
# The least a timed task cell may take a request before its limit: the slowest published, the
# M5 Max's nemotron-3-super-120b-a12b on oMLX at 2 users, took about 20 s a request.
TASK_S_PER_REQUEST=30
# With --open-loop, the load a task cell offers: each request at its time on a Poisson schedule
# (bench serve's --request-rate, --burstiness 1), not a closed loop whose users send the moment
# their last answer returns. A closed loop's users fall into lockstep: an engine that batches
# finishes its users together and gets them back as a burst, so its TTFT measured the loop's
# synchronization, not its prefill. The rates are fractions of a base rate (TASK_RATE_STEPS), the
# same on every engine: scratchy's own 1-user closed-loop rate on that model and workload,
# measured first (a "base" cell). --max-concurrency stays a cap, the grid's largest users count.
TASK_RATE_STEPS="0.5,1"                   # quick: 2 rates; --full: 4
# The grid's prompts: fixed-length slices of natural text (bench serve --dataset-name natural, cut
# from the ShareGPT file's human turns), not random token IDs, which route a mixture-of-experts
# model's experts unlike any real prompt; every model of the small set is MoE.
GRID_DATASET="natural"
# With --open-loop, the grid open loop above 1 user: a cell at u users offers GRID_LOAD x the rate of scratchy's
# own 1-user cell at the same prompt and answer length (closed loop: one user has no lockstep), a
# Poisson schedule, the same rate on every engine; u is only its cap in flight. The rate is not
# scaled up by u: on an M3 Pro, granite-4.2-3b at 1024-token prompts and 4 users, u x 0.5 x the
# 1-user rate (0.83/s) saturated the server, so the cap held requests back and sent them in bursts
# again (60% of sends within 50 ms of the last), while 1x (0.42/s) kept Poisson arrivals (7%)
# and its TTFT near one user's.
GRID_LOAD="1"
(( FULL )) && TASK_RATE_STEPS="0.25,0.5,0.75,1"
# The ShareGPT file vLLM's benchmarks use, downloaded once, at a pinned revision.
SHAREGPT_URL="https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_PATH="${HOME}/.cache/scr-bench/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"
# Thinking off for every dataset request, on every engine, so a short answer cap is not spent
# inside a thought. A span query takes no template kwargs; its answers are counted apart.
# gpt-oss reasons whatever enable_thinking says; its template reads reasoning_effort (default
# medium), which no other model's template reads. On 16 MuSiQue tasks (base M5, 1 user) medium
# took 48 s an answer and ran up to 8,192 tokens; low took 5.7 s and at most 1,286, with 6 right
# against medium's 5, so a 200-task cell takes minutes rather than hours.
TASK_TEMPLATE_KWARGS='{"enable_thinking":false,"reasoning_effort":"low"}'
cell_scratchy=""         # set while scratchy's own sweep runs: its workloads too
SCALE_CONC="1,2,4"
SCALE_INPUT="128,512,2048,8192"
SCALE_OUTPUT="16,64,256,1024"
# The grid, the same on every Mac of a memory set: its prompts by the set (below), 64-token
# answers, 1, 2 and 4 users. 32k prompts and 8 or 16 users cost more than they showed: on a 32 GB
# base M5 two 32k prompts at once did not finish 12 requests in the cell timeout, and the full run
# took about a day on the M4 and M5 Macs. Long answers went too: on a base M5 the 512- and
# 2048-token answers were 77% of a full run's 11 hours, for one curve.
SCALE_GRID_INPUT=""            # unset: the memory set's (SCALE_GRID_INPUT_SMALL or _LARGE)
# A small Mac's prompts stop at 4096: its 8k cells were 57% of its 64-token grid's time.
SCALE_GRID_INPUT_SMALL="128,512,1024,4096"
SCALE_GRID_INPUT_LARGE="128,1024,4096,8192"
SCALE_GRID_OUTPUT="64"
SCALE_GRID_CONC="1,2,4"        # the grid's users dimension; empty: 1 and the base count
SCALE_GRID_USERS_OUTPUT="64"   # the answer lengths above 1 user; empty: every --scale-grid-output
SCALE_BASE_INPUT=1024
SCALE_BASE_OUTPUT=64
SCALE_BASE_CONC=8
# A cell's requests, at least this many: 50 dots a cell on the page, a distribution and not
# twelve points of one.
SCALE_NUM_PROMPTS=50
SCALE_ROUNDS=2           # and at least this many rounds of its users count; --full: 4
(( FULL )) && SCALE_ROUNDS=4
SCALE_WARMUPS=2
# A cell's repeats, one after another on the same server, each with prompts of its own (1: its
# SCALE_NUM_PROMPTS requests are all of it).
SCALE_REPEATS=1
SCALE_SEED_BASE=20260927
# The TTFT, TPOT and end-to-end percentiles every `bench serve` reports and the JSON keeps
# (p<N>_<metric>_ms): the spread across a cell's requests, not just its middle and tail.
PERCENTILES="25,50,75,90,99"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models)            IFS=',' read -r -a MODELS <<<"$2"; MODELS_GIVEN=1; shift 2 ;;
        --scenarios)         SCENARIOS="$2"; shift 2 ;;
        --reps)              REPS="$2"; shift 2 ;;
        --prime)             PRIME="$2"; shift 2 ;;
        --port)              PORT="$2"; shift 2 ;;
        --num-prompts)       NUM_PROMPTS="$2"; shift 2 ;;
        --input-len)         INPUT_LEN="$2"; shift 2 ;;
        --output-len)        OUTPUT_LEN="$2"; shift 2 ;;
        --warm-requests)     WARM_REQUESTS="$2"; shift 2 ;;
        --kv-cache-dtype)    KV_CACHE_DTYPE="$2"; shift 2 ;;
        --evict)             EVICT="$2"; shift 2 ;;
        --evict-path)        EVICT_PATH+=("$2"); shift 2 ;;
        --settle-s)          SETTLE_S="$2"; shift 2 ;;
        --ready-timeout-s)   READY_TIMEOUT_S="$2"; shift 2 ;;
        --cell-timeout-s)    CELL_TIMEOUT_S="$2"; shift 2 ;;
        --accuracy-tasks)    ACCURACY_TASKS="$2"; shift 2 ;;
        --cell-hang-tok-s)   CELL_HANG_TOK_S="$2"; shift 2 ;;
        --serve-args)        SERVE_ARGS="$2"; shift 2 ;;
        --seed)              SEED="$2"; shift 2 ;;
        --mlx-python)        MLX_PYTHON="$2"; shift 2 ;;
        --no-mlx)            MLX_AUTO=0; MLX_PYTHON=""; LEGACY_NO=1; shift ;;
        --no-ollama)         OLLAMA_AUTO=0; LEGACY_NO=1; shift ;;
        --scaling)           SCALING=1; shift ;;
        --no-scaling)        SCALING=0; shift ;;
        --scale-axes)        SCALE_AXES="$2"; shift 2 ;;
        --random)            SCALE_AXES="grid"; shift ;;   # the random-token grid, not datasets
        --workloads)         WORKLOADS="$2"; shift 2 ;;
        --workloads-scratchy) WORKLOADS_SCRATCHY="$2"; shift 2 ;;
        --scale-conc)        SCALE_CONC="$2"; shift 2 ;;
        --scale-input)       SCALE_INPUT="$2"; shift 2 ;;
        --scale-output)      SCALE_OUTPUT="$2"; shift 2 ;;
        --scale-grid-input)  SCALE_GRID_INPUT="$2"; shift 2 ;;
        --scale-grid-output) SCALE_GRID_OUTPUT="$2"; shift 2 ;;
        --scale-grid-conc)   SCALE_GRID_CONC="$2"; shift 2 ;;
        --scale-grid-users-output) SCALE_GRID_USERS_OUTPUT="$2"; shift 2 ;;
        --scale-num-prompts) SCALE_NUM_PROMPTS="$2"; shift 2 ;;
        --scale-repeats)     SCALE_REPEATS="$2"; shift 2 ;;
        --scale-rounds)      SCALE_ROUNDS="$2"; shift 2 ;;
        --scale-warmups)     SCALE_WARMUPS="$2"; shift 2 ;;
        --scale-base-input)  SCALE_BASE_INPUT="$2"; shift 2 ;;
        --scale-base-output) SCALE_BASE_OUTPUT="$2"; shift 2 ;;
        --scale-base-conc)   SCALE_BASE_CONC="$2"; shift 2 ;;
        --engines)           ENGINES="$2"; ENGINES_GIVEN=1; shift 2 ;;
        --pin)               PINS+=("$2"); shift 2 ;;
        --unpinned)          UNPINNED=1; shift ;;
        --offline)           OFFLINE=1; shift ;;
        --skip-build)        SKIP_BUILD=1; shift ;;
        --fail-fast)         FAIL_FAST=1; shift ;;
        --resume)            RESUME=1; shift ;;
        --open-loop)         OPEN_LOOP=1; shift ;;
        --parity)            PARITY_GIVEN=1; shift ;;
        --retime-rivals)     RETIME_RIVALS=1; shift ;;
        --rivals-only)       RIVALS_ONLY=1; shift ;;
        --full)              shift ;;   # read before the defaults above
        --out-dir)           OUT_DIR="$2"; shift 2 ;;
        -h|--help)           awk 'NR>1 && !/^#/{exit} NR>1{sub(/^# ?/,""); print}' "$0"; exit 0 ;;
        *)                   echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
# Every Mac runs the small set; its memory picks only the grid's prompts (below).
MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
# A MuSiQue cell's tasks: as asked, else on --full each cell's whole share on a large Mac and 200
# on a smaller one, else a quick run's 100.
if [[ "${ACCURACY_TASKS}" == all ]]; then
    ACCURACY_TASKS="${ACCURACY_ALL}"
elif [[ -z "${ACCURACY_TASKS}" ]]; then
    ACCURACY_TASKS="${ACCURACY_QUICK}"
    if (( FULL )); then
        if (( MEM_GB >= LARGE_GB )); then ACCURACY_TASKS="${ACCURACY_ALL}"; else ACCURACY_TASKS="${ACCURACY_SMALL}"; fi
    fi
fi
[[ "${ACCURACY_TASKS}" =~ ^[0-9]+$ ]] || { echo "--accuracy-tasks takes a count or all, not ${ACCURACY_TASKS}" >&2; exit 2; }
MODELS_DEFAULT="${MODELS_SMALL}"   # the large set runs by name (--models large)
if [[ -z "${SCALE_GRID_INPUT}" ]]; then
    if (( MEM_GB >= LARGE_GB )); then SCALE_GRID_INPUT="${SCALE_GRID_INPUT_LARGE}"; else SCALE_GRID_INPUT="${SCALE_GRID_INPUT_SMALL}"; fi
fi
[[ ${#MODELS[@]} -eq 0 ]] && IFS=',' read -r -a MODELS <<<"${MODELS_DEFAULT}"
case "${MODELS[*]}" in
    all)   MODELS=("${MODELS_ALL[@]}") ;;
    small) IFS=',' read -r -a MODELS <<<"${MODELS_SMALL}" ;;
    large) IFS=',' read -r -a MODELS <<<"${MODELS_LARGE}" ;;
    full)  IFS=',' read -r -a MODELS <<<"${MODELS_FULL}" ;;
esac
# A bare stem resolves against MODELS_ALL; a full stem=id[:quant] is used as is.
for i in "${!MODELS[@]}"; do
    [[ "${MODELS[i]}" == *=* ]] && continue
    hit=""
    for e in "${MODELS_ALL[@]}"; do [[ "${e%%=*}" == "${MODELS[i]}" ]] && hit="${e}"; done
    [[ -n "${hit}" ]] || { echo "unknown model: ${MODELS[i]} (see MODELS_ALL)" >&2; exit 2; }
    MODELS[i]="${hit}"
done
(( OFFLINE )) && export HF_HUB_OFFLINE=1
# The ShareGPT file the sharegpt workloads read, and the grid's natural-text prompts are cut from,
# downloaded once, at its pinned revision.
needs_sharegpt=0
[[ ",${SCALE_AXES}," == *",tasks,"* && ",${WORKLOADS}," == *",sharegpt"* ]] && needs_sharegpt=1
[[ ",${SCALE_AXES}," == *",grid,"* && "${GRID_DATASET}" == natural ]] && needs_sharegpt=1
if (( SCALING && needs_sharegpt )) && [[ ! -s "${SHAREGPT_PATH}" ]]; then
    (( OFFLINE )) && { echo "--offline, and no ShareGPT file at ${SHAREGPT_PATH}" >&2; exit 2; }
    mkdir -p "$(dirname "${SHAREGPT_PATH}")"
    echo "downloading ShareGPT (about 670 MB, once) to ${SHAREGPT_PATH}"
    curl -fsSL -o "${SHAREGPT_PATH}.part" "${SHAREGPT_URL}" && mv "${SHAREGPT_PATH}.part" "${SHAREGPT_PATH}" \
        || { echo "ShareGPT download failed" >&2; exit 2; }
fi

if (( MLX_AUTO )) && [[ -z "${MLX_PYTHON}" ]]; then
    for py in ${VIRTUAL_ENV:+"${VIRTUAL_ENV}/bin/python"} python3; do
        if "${py}" -c 'import mlx_lm' 2>/dev/null; then MLX_PYTHON="$(command -v "${py}")"; break; fi
    done
fi
OLLAMA_BIN=""
(( OLLAMA_AUTO )) && OLLAMA_BIN="$(command -v ollama || true)"
LLAMA_BIN="$(command -v llama-server || true)"
VLLM_BIN="$(command -v vllm || true)"
OMLX_BIN="$(command -v omlx || true)"
[[ -z "${OMLX_BIN}" && -x "${HOME}/.omlx/bin/omlx" ]] && OMLX_BIN="${HOME}/.omlx/bin/omlx"
MISTRALRS_BIN="$(command -v mistralrs || true)"
SPLASH_BIN="$(command -v splash || true)"

# key|label|variable holding its binary: one row per comparison engine, in the
# order the page shows them. key names its JSON fields (cache_ladder_<key>, ...).
ENGINE_ROWS=(
    "mlx_lm|mlx-lm|MLX_PYTHON"
    "ollama|ollama|OLLAMA_BIN"
    "llama_cpp|llama.cpp|LLAMA_BIN"
    "vllm_metal|vllm-metal|VLLM_BIN"
    "omlx|oMLX|OMLX_BIN"
    "omlx_tq|oMLX TurboQuant|OMLX_BIN"
    "omlx_kv8|oMLX 8-bit KV|OMLX_BIN"
    "omlx_spec|oMLX speculative|OMLX_BIN"
    "omlx_kv8_spec|oMLX 8-bit KV + speculative|OMLX_BIN"
    "omlx_tq_spec|oMLX TurboQuant + speculative|OMLX_BIN"
    "mistralrs|mistral.rs|MISTRALRS_BIN"
    "splash|Splash|SPLASH_BIN"
)
# --engines: run exactly these (by label or key), and refuse a name that is
# unknown or not installed; all, every installed engine; scratchy, none or ""
# for scratchy alone. Without --engines: the default pair, those of it
# installed; or, with --no-mlx / --no-ollama, their old meaning, the mlx-lm
# and ollama pair minus those named. Rows are selected, not their binaries
# cleared: the two oMLX rows share OMLX_BIN, so clearing it for one would turn
# off the other.
lower() { echo "$1" | tr '[:upper:]' '[:lower:]'; }
ENGINES_ON=""
if (( ! ENGINES_GIVEN && LEGACY_NO )); then
    for row in "${ENGINE_ROWS[@]}"; do
        IFS='|' read -r key label binvar <<<"${row}"
        [[ (${key} == mlx_lm || ${key} == ollama) && -n "${!binvar}" ]] && ENGINES_ON+=",${key}"
    done
    ENGINES="mlx_lm,ollama"
    echo "note: --no-mlx/--no-ollama select from the old mlx-lm and ollama pair;" \
         "--engines names engines explicitly (--engines scratchy for scratchy alone)" >&2
elif (( ! ENGINES_GIVEN )); then
    for row in "${ENGINE_ROWS[@]}"; do
        IFS='|' read -r key label binvar <<<"${row}"
        [[ ",${DEFAULT_ENGINES}," == *",${key},"* && -n "${!binvar}" ]] && ENGINES_ON+=",${key}"
    done
    ENGINES="${DEFAULT_ENGINES}"
elif [[ -z "${ENGINES}" || "$(lower "${ENGINES}")" == none || "$(lower "${ENGINES}")" == scratchy ]]; then
    ENGINES="scratchy"   # scratchy alone: no comparison engine
elif [[ "$(lower "${ENGINES}")" == all ]]; then
    for row in "${ENGINE_ROWS[@]}"; do
        IFS='|' read -r key label binvar <<<"${row}"
        [[ -n "${!binvar}" ]] && ENGINES_ON+=",${key}"
    done
else
    IFS=',' read -r -a wanted <<<"$(lower "${ENGINES}")"
    for w in "${wanted[@]}"; do
        [[ "${w}" == scratchy ]] && continue   # always runs
        hit=""
        for row in "${ENGINE_ROWS[@]}"; do
            IFS='|' read -r key label binvar <<<"${row}"
            [[ "${w}" == "$(lower "${label}")" || "${w}" == "${key}" ]] || continue
            [[ -n "${!binvar}" ]] || { echo "--engines names ${label}, which is not installed" >&2; exit 2; }
            hit="${key}"; ENGINES_ON+=",${key}"
        done
        [[ -n "${hit}" ]] || { echo "--engines names ${w}, which is not an engine" >&2; exit 2; }
    done
fi
engine_on() { # key binvar: does this row run? Installed, and selected.
    [[ -n "${!2}" ]] || return 1
    [[ "${ENGINES_ON}," == *",$1,"* ]]
}
# The parity gate's mlx-lm side reloads the whole checkpoint once per prompt,
# which on the large models can outlast a scratchy-only run, and its verdict
# only guards numbers that are compared or published. So it runs when a
# comparison engine is timed, on a --full run, or when --parity forces it; the
# quick form, scratchy alone, skips it.
PARITY=${PARITY_GIVEN}
if [[ -n "${ENGINES_ON}" ]] || (( FULL )); then PARITY=1; fi
# Rivals alone: the gate guards scratchy's numbers, and there are none.
if (( RIVALS_ONLY )); then
    [[ -n "${ENGINES_ON}" ]] || { echo "--rivals-only needs --engines naming at least one installed rival" >&2; exit 2; }
    (( ! OPEN_LOOP )) || { echo "--rivals-only can't run --open-loop: its rival rates are scratchy's own" >&2; exit 2; }
    PARITY=0
fi

BIN="${METAL}/target/release/scr"
chip="$(sysctl -n machdep.cpu.brand_string)"
slug="$(echo "${chip}" | tr '[:upper:] ' '[:lower:]-' | sed 's/[^a-z0-9-]//g')"
: "${OUT_DIR:="${ROOT}/bench_results/metal_matrix"}"
RAW="${OUT_DIR}/${slug}"
# Named <machine>-<start time>-<sha8>.json, so two runs of one commit never
# collide. On the site branch it goes, gzipped, in its Mac's folder:
# data/metal/<machine>/<start time>-<sha8>.json.gz. One timestamp feeds both
# the name and generated_utc.
STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
stamp="${STARTED_UTC//:/}"
JSON="${OUT_DIR}/${slug}-${stamp}-$(git -C "${ROOT}" rev-parse HEAD | cut -c1-8).json"
mkdir -p "${RAW}"

die() { echo "error: $*" >&2; exit 1; }
# How this directory's cells were loaded, stacked or open loop: the two modes name their cells
# alike (tasks-<w>@1.json is 1 user stacked, rate step 1 open loop), so --resume keeps another
# mode's cells as this one's. Written by every run, after --resume has checked it; a directory
# from before this file was written has no record, so --resume trusts it as before.
LOAD_MODE_FILE="${RAW}/load-mode"
load_mode="stacked"; (( OPEN_LOOP )) && load_mode="open-loop"
if (( RESUME )) && [[ -s "${LOAD_MODE_FILE}" ]]; then
    was="$(<"${LOAD_MODE_FILE}")"
    [[ "${was}" == "${load_mode}" ]] \
        || die "--resume: ${RAW} holds ${was} cells, and this run is ${load_mode}. Resume it with the same flags (--open-loop on or off as before), or give a new --out-dir."
fi
echo "${load_mode}" >"${LOAD_MODE_FILE}"
command -v cargo >/dev/null || die "cargo not on PATH"
[[ "$(uname -s)" == "Darwin" ]] || die "this runner is for Apple Silicon; use the spyre runner elsewhere"

# ---- versions and pins -------------------------------------------------------
# Each Mac installs the comparison engines on its own schedule, so a run records
# which releases it measured, and an agreed run pins them: a newer engine on one
# Mac must not read as faster hardware.
engine_version() { # key
    case "$1" in
        scratchy)   git -C "${ROOT}" rev-parse HEAD ;;
        mlx_lm)     "${MLX_PYTHON}" -c 'import mlx_lm; print(mlx_lm.__version__)' ;;
        ollama)     "${OLLAMA_BIN}" --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -1 ;;
        llama_cpp)  # source builds print version: 11429 (...), Homebrew version: 0.6.0 (build 11429, ...)
                    "${LLAMA_BIN}" --version 2>&1 | grep -oE 'build [0-9]+|version: [0-9]+( |$)' | head -1 \
                        | grep -oE '[0-9]+' | sed 's/^/b/' ;;
        vllm_metal) # the Homebrew formula's version, else the plugin in vllm's own python
                    local v; v="$(brew list --versions vllm-metal 2>/dev/null | awk '{print $2}')"
                    [[ -n "${v}" ]] && echo "${v}" \
                        || { local -a py; read -r -a py <<<"$(head -1 "${VLLM_BIN}" | sed 's/^#!//')"
                             "${py[@]}" -c 'import importlib.metadata as m; print(m.version("vllm-metal"))'; } ;;
        omlx)       # a source checkout (the Metal bench skill's install) by its commit, which
                    # tells a branch from the release it was cut after, -dirty when it has local
                    # changes (no pin matches that); else the release it prints. Only a launcher
                    # run by a python, and a checkout whose top is the package's own source: git -C
                    # "" is the cwd (scratchy), and git -C walks up to any repo around a site-packages.
                    local -a py; read -r -a py <<<"$(head -1 "${OMLX_BIN}" | sed 's/^#!//')"
                    local src=""
                    [[ "${py[${#py[@]}-1]##*/}" == python* ]] && src="$("${py[@]}" -c \
                        'import omlx, os; print(os.path.dirname(os.path.dirname(os.path.realpath(omlx.__file__))))' 2>/dev/null)"
                    if [[ -n "${src}" && "$(git -C "${src}" rev-parse --show-toplevel 2>/dev/null)" == "${src}" ]]; then
                        echo "$(git -C "${src}" rev-parse HEAD)$(git -C "${src}" diff --quiet HEAD || echo -dirty)"
                    else
                        "${OMLX_BIN}" --version | grep -oE '[0-9]+(\.[0-9]+)+' | head -1
                    fi ;;
        mistralrs)  "${MISTRALRS_BIN}" --version | grep -oE '[0-9]+(\.[0-9]+)+' | head -1 ;;
        splash)     # the Homebrew formula's version, else what the binary prints
                    local v; v="$(brew list --versions splash 2>/dev/null | awk '{print $2}')"
                    [[ -n "${v}" ]] && echo "${v}" \
                        || "${SPLASH_BIN}" --version | grep -oE '[0-9]+(\.[0-9]+)+' | head -1 ;;
    esac 2>/dev/null || true
}
# The MLX runtime under an engine python runs (oMLX, mlx-lm): its mlx, mlx-metal and mlx-lm move
# with a pip upgrade under the same engine version, and decide its kernels' speed.
engine_runtime() { # key
    local -a py
    case "$1" in
        omlx|omlx_*) read -r -a py <<<"$(head -1 "${OMLX_BIN}" | sed 's/^#!//')" ;;
        mlx_lm)       py=("${MLX_PYTHON}") ;;
        *)            return 0 ;;
    esac
    [[ "${py[${#py[@]}-1]##*/}" == python* ]] || return 0
    "${py[@]}" -c 'import importlib.metadata as m
def v(p):
    try:
        return f"{p}={m.version(p)}"
    except m.PackageNotFoundError:
        return None
print(",".join(x for x in map(v, ("mlx", "mlx-metal", "mlx-lm")) if x))' 2>/dev/null || true
}
pin_for() { # label -> its pinned version, or nothing; always succeeds (set -e). Any case.
    local p
    for p in ${PINS[@]+"${PINS[@]}"}; do
        if [[ "$(lower "${p%%=*}")" == "$(lower "$1")" ]]; then echo "${p#*=}"; return 0; fi
    done
    return 0
}
V_scratchy="$(engine_version scratchy)"
pin_problems=()
check_pin() { # label installed
    local want; want="$(pin_for "$1")"
    if [[ -z "${want}" ]]; then
        pin_problems+=("$1 is not pinned (installed: ${2:-unknown})")
    elif [[ "$2" =~ ^[0-9a-f]{40}$ ]]; then # a commit (scratchy, a source-built oMLX): its prefix
        [[ "$2" == "${want}"* ]] || pin_problems+=("$1 is at ${2:0:12}, pinned ${want}")
    elif [[ "${2#b}" != "${want#b}" ]]; then
        pin_problems+=("$1 is ${2:-unknown}, pinned ${want}")
    fi
}
check_pin scratchy "${V_scratchy}"
known="scratchy"
for row in "${ENGINE_ROWS[@]}"; do
    IFS='|' read -r key label binvar <<<"${row}"
    # Every oMLX row runs the one installed oMLX: one version, one pin, named
    # oMLX. A pin for a variant (oMLX TurboQuant, ...) is refused as unknown below, not ignored.
    [[ "${key}" == omlx_* ]] || known+=",${label}"
    engine_on "${key}" "${binvar}" || continue
    if [[ "${key}" == omlx_* ]]; then
        printf -v "V_${key}" '%s' "$(engine_version omlx)"
        v="V_${key}"; engine_on omlx OMLX_BIN || check_pin oMLX "${!v}"
        continue
    fi
    printf -v "V_${key}" '%s' "$(engine_version "${key}")"
    v="V_${key}"; check_pin "${label}" "${!v}"
done
for p in ${PINS[@]+"${PINS[@]}"}; do
    [[ ",$(lower "${known}")," == *",$(lower "${p%%=*}"),"* ]] || pin_problems+=("--pin ${p}: no engine called ${p%%=*} (known: ${known})")
done
if (( ${#pin_problems[@]} )); then
    printf '  %s\n' "${pin_problems[@]}" >&2
    (( UNPINNED )) || die "pins do not match what is installed; fix them, or pass --unpinned to run anyway (recorded as unpinned)"
    echo "running unpinned (recorded in the JSON)" >&2
fi

# ---- rivals already timed (rival_reused) ---------------------------------------------
# Never on doubt: offline, open loop (whose rival cells are rates of this run's own scratchy), or
# with no site data, every rival is timed.
REUSE_RIVALS=0; SITE_REF=""; REUSE_OFF=""
if (( FULL && ! ENGINES_GIVEN && ! LEGACY_NO )) && [[ -n "${ENGINES_ON}" ]]; then
    REUSE_RIVALS=1
    up="$(git -C "${ROOT}" remote -v | awk '/AI-native-Systems-Research\/scratchy(\.git)? \(fetch\)/ {print $1; exit}')"
    if (( RETIME_RIVALS )); then REUSE_OFF="--retime-rivals"
    elif (( OPEN_LOOP )); then REUSE_OFF="--open-loop"
    elif (( OFFLINE )); then REUSE_OFF="--offline"
    elif [[ -n "${up}" ]] && git -C "${ROOT}" fetch -q "${up}" site 2>/dev/null; then SITE_REF="${up}/site"
    else REUSE_OFF="the site branch could not be fetched"; fi
fi

echo "machine : ${chip}"
echo "models  : ${#MODELS[@]}"
echo "rungs   : ${SCENARIOS}"
echo "scratchy: ${V_scratchy:0:12}"
if (( PARITY )) && [[ -n "${MLX_PYTHON}" ]]; then
    echo "parity  : gate on (blocking, vs mlx-lm)"
else
    echo "parity  : gate off (scratchy alone, or no mlx-lm; --parity forces it)"
fi
for row in "${ENGINE_ROWS[@]}"; do
    IFS='|' read -r key label binvar <<<"${row}"
    v="V_${key}"
    if engine_on "${key}" "${binvar}"; then
        printf '%-10s: %s\n' "${label}" "${!binvar} (${!v:-version unknown})"
    else
        printf '%-10s: \n%-10s  skipped (not installed, or not selected; --engines all runs every one)\n' "${label}" ""
    fi
done
if (( REUSE_RIVALS )) && [[ -n "${SITE_REF}" ]]; then
    echo "rivals  : timed where changed since the newest run of ${slug} on ${SITE_REF}; --retime-rivals times all"
elif (( REUSE_RIVALS )); then
    echo "rivals  : all timed (${REUSE_OFF})"
fi
(( SCALING )) && echo "scaling : ${SCALE_AXES}"
echo "output  : ${JSON}"

# ---- machine block ----------------------------------------------------------
# Launches actually discarded before COLD: the harness always primes once, and
# run_ladder's throwaway call adds the rest (so 2 rounds up to 3).
PRIME_LAUNCHES=$(( PRIME > 2 ? PRIME : (PRIME > 1 ? 3 : 1) ))
# One line per engine for the JSON: key|label|installed|version|pin|runtime.
ENGINE_INFO="scratchy|scratchy|1|${V_scratchy}|$(pin_for scratchy)|"
for row in "${ENGINE_ROWS[@]}"; do
    IFS='|' read -r key label binvar <<<"${row}"
    v="V_${key}"
    pl="${label}"; [[ "${key}" == omlx_* ]] && pl=oMLX
    on=0; engine_on "${key}" "${binvar}" && on=1
    rt=; (( on )) && rt="$(engine_runtime "${key}")"
    ENGINE_INFO+=$'\n'"${key}|${label}|${on}|${!v:-}|$(pin_for "${pl}")|${rt}"
done
PIN_PROBLEMS="$(printf '%s\n' ${pin_problems[@]+"${pin_problems[@]}"})"
CLASS_TABLE="$(printf '%s\n' "${CLASSES[@]}")"
export ENGINE_INFO PIN_PROBLEMS UNPINNED CLASS_TABLE LARGE_GB MODELS_GIVEN RIVALS_ONLY
TASK_MAX_PROMPT=$(tr ',' '\n' <<<"${SCALE_GRID_INPUT}" | sort -n | tail -1)
export WORKLOADS WORKLOADS_SCRATCHY TASK_MAX_PROMPT TASK_MIN_PROMPTS OPEN_LOOP TASK_RATE_STEPS GRID_DATASET GRID_LOAD ACCURACY_TASKS SHAREGPT_URL TASK_TEMPLATE_KWARGS
export STARTED_UTC PERCENTILES PRIME_LAUNCHES INPUT_LEN OUTPUT_LEN WARM_REQUESTS SCENARIOS SCALING SCALE_AXES SCALE_CONC SCALE_INPUT SCALE_OUTPUT SCALE_GRID_INPUT \
       SCALE_GRID_OUTPUT SCALE_GRID_CONC SCALE_GRID_USERS_OUTPUT SCALE_BASE_INPUT SCALE_BASE_OUTPUT SCALE_BASE_CONC SCALE_NUM_PROMPTS SCALE_ROUNDS SCALE_REPEATS \
       MLX_PYTHON OLLAMA_BIN KV_CACHE_DTYPE SERVE_ARGS CELL_TIMEOUT_S CELL_HANG_TOK_S RESUME MODELS_FULL
python3 - "${JSON}" "${chip}" <<'PY'
import json, os, subprocess, sys
out, chip = sys.argv[1:3]
e = os.environ
ints = lambda k: [int(x) for x in e[k].split(",") if x]
sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
sysctl = lambda k: sh("sysctl", "-n", k)
batt = sh("pmset", "-g", "batt")
json.dump({
  "schema": 2, "issue": 91, "epic": 3,
  "generated_utc": e["STARTED_UTC"],
  "generator": "backends/metal/scripts/bench_metal_matrix.sh",
  "measured_by": {"footprint": "this runner (cargo build, stat)",
                  "cache_ladder": "scr bench startup --exec",
                  "warm_serving": "scr bench serve", "scaling": "scr bench serve"},
  "machine": {
    "hw_model": sysctl("hw.model"), "chip": chip,
    "cores_total": int(sysctl("hw.ncpu") or 0),
    "cores_performance": int(sysctl("hw.perflevel0.physicalcpu") or 0),
    "cores_efficiency": int(sysctl("hw.perflevel1.physicalcpu") or 0),
    "memory_gb": round(int(sysctl("hw.memsize") or 0) / 1024**3),
    "gpu_wired_limit_mb": int(sysctl("iogpu.wired_limit_mb") or 0),   # 0: the macOS default
    "macos": sh("sw_vers", "-productVersion") + " (" + sh("sw_vers", "-buildVersion") + ")",
    "thermal_at_start": sh("pmset", "-g", "therm").replace("\n", " "),
    "power": batt.splitlines()[0] if batt else "",
  },
  "repo": {"sha": sh("git", "rev-parse", "HEAD"),
           "branch": sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
           "dirty": bool(sh("git", "status", "--porcelain"))},
  "config": {"scenarios": e["SCENARIOS"].split(","),
             # --rivals-only: the named rivals alone, no scratchy numbers.
             "rivals_only": e["RIVALS_ONLY"] == "1",
             # Every model this version of the runner measures (--models full),
             # so the page retires a dropped one while a subset (the MoE-only
             # default round, or any --models list) hides none.
             "current_models": e["MODELS_FULL"].split(","),
             # One model per architecture class, small (below 64 GB) and large: the page's
             # overview columns.
             "classes": [dict(zip(("class", "small", "large"), row.split("|")))
                         for row in e["CLASS_TABLE"].splitlines()],
             # The memory from which a Mac's grid runs to 8192-token prompts (below it, 4096).
             "large_from_gb": int(e["LARGE_GB"]),
             # The set every Mac runs by default, small, whatever its memory, recorded only by a
             # run that took it (no --models): the page reads the overview's column models from the
             # newest run that records a lineup, so a --models large, full or by-name run must not
             # say small. None there, as in runs from before it, which took the large set from
             # large_from_gb.
             "default_set": None if e["MODELS_GIVEN"] == "1" else "small",
             # The run named its models (--models): it took no default set, and the page takes the
             # lineup's rule from the newest run that did.
             "models_given": e["MODELS_GIVEN"] == "1",
             "cold_priming_launches": int(e["PRIME_LAUNCHES"]),
             "startup_request": {"input_len": int(e["INPUT_LEN"]), "output_len": int(e["OUTPUT_LEN"]),
                                 "warm_requests": int(e["WARM_REQUESTS"])},
             "kv_cache_dtype": e["KV_CACHE_DTYPE"] or "default (TurboQuant)",
             "scratchy_serve_args": e["SERVE_ARGS"] or None,
             "cell_timeout_s": int(e["CELL_TIMEOUT_S"]),
             "cell_hang_tok_s": int(e["CELL_HANG_TOK_S"]),
             # --resume: cells an earlier run of this output finished are kept, not remeasured.
             "resumed": e["RESUME"] == "1",
             # bench serve counts a request whose stream ended aborted or errored
             # as failed (#510), so the page takes each cell's `failed` as recorded.
             "failures_counted": True,
             "scaling": None if e["SCALING"] != "1" else {
                 "axes": e["SCALE_AXES"].split(","), "conc": ints("SCALE_CONC"),
                 "input": ints("SCALE_INPUT"), "output": ints("SCALE_OUTPUT"),
                 "grid_input": ints("SCALE_GRID_INPUT"), "grid_output": ints("SCALE_GRID_OUTPUT"),
                 "grid_conc": ints("SCALE_GRID_CONC") or sorted({1, int(e["SCALE_BASE_CONC"])}),
                 "grid_users_output": ints("SCALE_GRID_USERS_OUTPUT") or ints("SCALE_GRID_OUTPUT"),
                 "percentiles": ints("PERCENTILES"),
                 "base": {"input": int(e["SCALE_BASE_INPUT"]), "output": int(e["SCALE_BASE_OUTPUT"]),
                          "conc": int(e["SCALE_BASE_CONC"])},
                 "min_prompts_per_cell": int(e["SCALE_NUM_PROMPTS"]),
                 "min_rounds_per_cell": int(e["SCALE_ROUNDS"]),
                 "repeats_per_cell": int(e["SCALE_REPEATS"]),
                 # The dataset workloads the tasks axis ran, and how: every engine got the same
                 # tasks, sampled by a seed of the model, workload and users count.
                 "workloads": [w for w in e["WORKLOADS"].split(",") if w] if "tasks" in e["SCALE_AXES"] else None,
                 "workloads_scratchy": [w for w in e["WORKLOADS_SCRATCHY"].split(",") if w] if "tasks" in e["SCALE_AXES"] else None,
                 "task_max_prompt": int(e["TASK_MAX_PROMPT"]) if "tasks" in e["SCALE_AXES"] else None,
                 # The chat-template kwargs every engine's task requests carry (thinking off).
                 "task_template_kwargs": e["TASK_TEMPLATE_KWARGS"],
                 "task_min_prompts": int(e["TASK_MIN_PROMPTS"]),
                 # Whether the cells ran open loop (--open-loop) or stacked (the default).
                 "open_loop": e["OPEN_LOOP"] == "1",
                 # With --open-loop, the task cells' offered loads: these fractions of scratchy's
                 # 1-user closed-loop rate (its "base" cell), the same on every engine.
                 "task_rate_steps": [float(x) for x in e["TASK_RATE_STEPS"].split(",") if x]
                                    if "tasks" in e["SCALE_AXES"] and e["OPEN_LOOP"] == "1" else None,
                 # The grid's prompts, and with --open-loop its load above 1 user: open loop at
                 # this x scratchy's 1-user rate at each shape, the users count only its cap.
                 "grid_dataset": e["GRID_DATASET"],
                 "grid_load": float(e["GRID_LOAD"]) if e["OPEN_LOOP"] == "1" else None,
                 "accuracy_tasks": int(e["ACCURACY_TASKS"]) or None,
                 # How a RAG cell's tasks were drawn: the head of its own share of MuSiQue's dev
                 # set (--task-share), the shares disjoint and each in the dev set's mix of hops.
                 # Runs before drew each cell's apart from all of it, by hops
                 # ("musique-dev-by-hops"), and before those from its first 200, all 2-hop: their
                 # tasks are not these.
                 "task_sample": "musique-dev-shares",
                 "sharegpt": e["SHAREGPT_URL"],
                 "concurrency_is": "offered (--max-concurrency), not the effective decode batch"},
             "comparison": {row.split("|")[0]: row.split("|")[2] == "1"
                            for row in e["ENGINE_INFO"].splitlines()[1:]},
             "engines": [dict(zip(("key", "label", "installed", "version", "pin", "runtime"), row.split("|")))
                         | {"installed": row.split("|")[2] == "1"}
                         for row in e["ENGINE_INFO"].splitlines()],
             "engine_versions": {row.split("|")[0]: row.split("|")[3] or None
                                 for row in e["ENGINE_INFO"].splitlines()[1:]},
             "pinned": not [x for x in e["PIN_PROBLEMS"].splitlines() if x],
             "pin_problems": [x for x in e["PIN_PROBLEMS"].splitlines() if x]},
  "methodology": "docs/BENCHMARKING.md — rung definitions, fairness rules and disclosed asymmetries live there, not here",
  "models": [],
}, open(out, "w"), indent=2)
PY

# ---- servers ----------------------------------------------------------------
# One server at a time on ${PORT}; the exit trap stops it, and anything else
# this run started (a `scr bench` and the server it launched), on failure,
# Ctrl-C or kill. A kill takes effect once the current step's command returns.
srv=""
serve_up() { # log ready_path cmd...
    local log="$1" path="$2"; shift 2
    "$@" >>"${log}" 2>&1 &
    srv=$!; srv_log="${log}"
    local deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
    while (( $(date +%s) < deadline )); do
        curl -fsS -m 2 "http://127.0.0.1:${PORT}${path}" >/dev/null 2>&1 && return 0
        kill -0 "${srv}" 2>/dev/null || return 1
        sleep 1
    done
    return 1
}
scratchy_up() { # the scratchy server every scratchy measurement after the ladder uses
    # --enable-metrics: its /metrics, whose speculative-decoding counters each cell reads.
    serve_up "${RAW}/serve-${stem}.log" /v1/models "${model_bin}" serve "${id}" --port "${PORT}" --enable-metrics \
        ${KV_CACHE_DTYPE:+--kv-cache-dtype "${KV_CACHE_DTYPE}"} ${SERVE_ARGS} || return 1
    srv_log=""   # its counters come from /metrics only: a missed read must not fall back to its log
}
serve_down() {
    [[ -n "${srv}" ]] || return 0
    # stderr off for the whole block: bash's "Terminated" job notice is not a failure.
    {
        kill -TERM "${srv}" || true
        for _ in $(seq 1 30); do kill -0 "${srv}" || break; sleep 1; done
        kill -KILL "${srv}" || true
        wait "${srv}" || true
    } 2>/dev/null
    srv=""
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; done; kill -TERM "$1" 2>/dev/null || true; }
# Out to /dev/null first, and write to it: a line the full disk refused stays in bash's output
# buffer and otherwise comes back out of every $(pgrep ...) below, where its words became pids,
# pgrep printed its usage on each and the exit never finished.
cleanup() {
    exec >/dev/null; echo
    serve_down
    # While the processes it measured are still ours to stop: folds the CSV and
    # prints nothing (stdout is already gone); the happy path folds again, loudly,
    # after the final summary — fold_power itself only runs once.
    fold_power
    local c; for c in $(pgrep -P $$); do kill_tree "${c}"; done
    # A killed subshell orphans its children, so also stop whatever is on this run's port.
    pkill -TERM -f "bench (startup|serve) .*(--port ${PORT}|127\.0\.0\.1:${PORT})" 2>/dev/null || true
    lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN -t 2>/dev/null | xargs kill -TERM 2>/dev/null || true
    # A run stopped or crashed mid-model leaves its oMLX homes; nothing reads them after.
    rm -rf "${RAW}/omlx-home" "${RAW}/omlx-home-tq" "${RAW}/omlx-home-probe"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# Whole-run energy, one number, and each cell's (cell_energy.py, over the wall clock bench serve
# stamps its requests with, read as each model is recorded). The workspace's own zero-dependency sampler
# reads Apple's CLPC cpu/gpu/ane energy counters (IOReport, no root) once a
# second into RAW; fold_power sums them into the run JSON at the end. It runs
# from before the first build to after the last server is down, so the number
# covers everything the run cost — the same window for every engine.
POWER_LOG="${RAW}/power.csv"
POWER_FOLDED=0
fold_power() { # stop the sampler and fold its CSV into the run JSON, once
    [[ ${POWER_FOLDED} -eq 0 && -n "${POWER_PID:-}" ]] || return 0
    POWER_FOLDED=1
    { kill -TERM "${POWER_PID}" 2>/dev/null || true; wait "${POWER_PID}" 2>/dev/null || true; } 2>/dev/null
    [[ -s "${POWER_LOG}" ]] || die "power sampler wrote nothing to ${POWER_LOG} (see ${RAW}/power-sampler.log)"
    python3 - "${JSON}" "${POWER_LOG}" <<'PY'
import csv, json, sys
js, power_log = sys.argv[1], sys.argv[2]
# A row: unix_s, interval_s, cpu_j, gpu_j, ane_j, the interval that ended at unix_s.
rows = [[float(x) for x in r] for r in csv.reader(open(power_log)) if len(r) == 5]
cpu = sum(r[2] for r in rows)
gpu = sum(r[3] for r in rows)
ane = sum(r[4] for r in rows)
window = sum(r[1] for r in rows)
# Peak power: the highest single interval's energy over that interval's own length.
peak = max((r[2] + r[3] + r[4]) / r[1] for r in rows if r[1] > 0)
# soc: CPU + GPU + ANE, the rails every reader has; DRAM and display are not in it.
soc = cpu + gpu + ane
reader = next((l.split("energy from ", 1)[1].strip() for l in open(power_log.replace("power.csv", "power-sampler.log"))
               if "energy from " in l), "unknown")
d = json.load(open(js))
d["power"] = {
    "source": f"scratchy-power-sampler ({reader})",
    "csv": power_log,
    "samples": len(rows),
    "window_s": round(window, 1),
    "cpu_j": round(cpu, 1), "gpu_j": round(gpu, 1), "ane_j": round(ane, 1),
    "soc_j": round(soc, 1), "soc_wh": round(soc / 3600, 3),
    "soc_avg_w": round(soc / window, 2) if window else None,
    "soc_peak_w": round(peak, 2),
}
json.dump(d, open(js, "w"), indent=2)
print(f"power   : {soc / 3600:.2f} Wh soc ({cpu / 3600:.2f} cpu, {gpu / 3600:.2f} gpu, {ane / 3600:.2f} ane)"
      f" over {window:.0f}s, peak {peak:.1f} W -> {js}")
PY
}
if (( SKIP_BUILD )); then
    [[ -x "${METAL}/target/release/scratchy-power-sampler" ]] \
        || die "--skip-build, but there is no backends/metal/target/release/scratchy-power-sampler to run"
else
    cargo build --manifest-path "${METAL}/Cargo.toml" --release -p scratchy-power-sampler >"${RAW}/power-build.log" 2>&1 \
        || die "scratchy-power-sampler build failed: see ${RAW}/power-build.log"
fi
# No sleep while the run lives: an idle Mac sleeps with the GPU busy once its display is off, which
# stops the servers and the sampler alike, and a cell the log misses seconds of has no energy.
caffeinate -dims -w $$ &
# --resume appends: the cells it keeps have their energy in the log the earlier run wrote.
(( RESUME )) || : >"${POWER_LOG}"
"${METAL}/target/release/scratchy-power-sampler" --interval-ms 100 \
    >>"${POWER_LOG}" 2>"${RAW}/power-sampler.log" &
POWER_PID=$!
sleep 1
kill -0 "${POWER_PID}" 2>/dev/null \
    || die "power sampler died at startup: $(tail -2 "${RAW}/power-sampler.log" 2>/dev/null)"

max_of() { local m=0 x; IFS=',' read -r -a _xs <<<"$1"; for x in "${_xs[@]}"; do (( x > m )) && m=${x}; done; echo "${m}"; }

# ---- comparison engines -------------------------------------------------------
# Per engine key: <key>_model STEM ID prints what it serves for that model ("" =
# nothing, so no column); <key>_cmd MODEL PAR CTX prints its server command for
# PAR concurrent requests of up to CTX tokens (0 0 = its defaults); <key>_ready
# is the path that answers 200 once it can serve.
mlx_lm_model() { echo "$2"; }
mlx_lm_cmd()   { echo "${MLX_PYTHON} -m mlx_lm.server --model $1 --port ${PORT}"; }
mlx_lm_ready() { echo /v1/models; }

ollama_model() { ollama_tag "$1"; }
ollama_cmd() {
    local env="OLLAMA_HOST=127.0.0.1:${PORT} OLLAMA_KEEP_ALIVE=-1 OLLAMA_MAX_LOADED_MODELS=1"
    (( $2 )) && env+=" OLLAMA_NUM_PARALLEL=$2"
    (( $3 )) && env+=" OLLAMA_CONTEXT_LENGTH=$3"
    echo "env ${env} ${OLLAMA_BIN} serve"
}
ollama_ready() { echo /api/version; }

llama_cpp_model() { gguf_ref "$1"; }
llama_cpp_cmd() { # -c is the total across slots, so it is PAR x CTX
    local c=""; (( $2 && $3 )) && c=" -c $(( $2 * $3 )) -np $2"
    echo "${LLAMA_BIN} --host 127.0.0.1 --port ${PORT} -hf ${1%%:*} -hff ${1#*:}${c}"
}
llama_cpp_ready() { echo /health; }

vllm_metal_model() { echo "$2"; }
vllm_metal_cmd() { # with no CTX (warm-up, ladder) the largest the sweeps need, never
    # the checkpoint's own context, whose KV may not fit and stop vLLM starting
    local x="" c=$3; (( c )) || c=$(largest_ctx)
    (( $2 )) && x+=" --max-num-seqs $2"; (( c )) && x+=" --max-model-len ${c}"
    echo "${VLLM_BIN} serve $1 --host 127.0.0.1 --port ${PORT}${x}"
}
vllm_metal_ready() { echo /v1/models; }

# oMLX serves every model under --model-dir, so it gets a directory holding only
# this one, linked to the snapshot the other MLX engines already downloaded.
# Its caching stays on, as oMLX ships: --no-cache would drop it to plain mlx-lm
# batching (and may take TurboQuant with it). The SSD cache lives in the
# variant's own --base-path, so nothing outlives the run.
# Each variant keeps its data in its own --base-path under the run's output, so
# the reader's ~/.omlx is never read or written, and its per-model settings are
# exactly what the variant set. A variant is one of those per-model settings
# (model_settings.json), not a flag, so each writes its own before it starts
# (omlx_settings); a variant with nothing to set for a model does not serve it.
# oMLX keeps an fp16 KV cache whatever scheme is set for a model with multi-head latent
# attention, and TurboQuant's for one with attention sinks (affine8 takes sinks), so those
# variants do not serve such a model: they would be oMLX as shipped under another name.
omlx_model()    { echo "$2"; }
omlx_tq_model() { local k; k="$(model_kv_kinds "$2" mla sinks)" || return; if [[ -z "${k}" ]]; then echo "$2"; fi; }
omlx_kv8_model() { local k; k="$(model_kv_kinds "$2" mla)" || return; if [[ -z "${k}" ]]; then echo "$2"; fi; }
omlx_spec_model() { if [[ -n "$(omlx_draft "$1")" ]]; then echo "$2"; fi; }
omlx_kv8_spec_model() { local k; k="$(model_kv_kinds "$2" mla)" || return; if [[ -z "${k}" ]]; then omlx_spec_model "$@"; fi; }
omlx_tq_spec_model() { local k; k="$(model_kv_kinds "$2" mla sinks)" || return; if [[ -z "${k}" ]]; then omlx_spec_model "$@"; fi; }
omlx_serve() { # base-dir PAR
    local x=""; (( $2 )) && x=" --max-concurrent-requests $2"
    # Prefill keepalives as SSE comments: since 0.7.3 (jundot/omlx#4797) its default keepalive
    # chunks carry the real model name, and bench serve would time the first one as the first token.
    echo "${OMLX_BIN} serve --base-path $1 --model-dir ${RAW}/omlx-models --host 127.0.0.1 --port ${PORT} --paged-ssd-cache-dir $1/ssd-cache --sse-keepalive-mode comment${x}"
}
omlx_home()   { [[ "$1" == omlx_* ]] && echo "${RAW}/omlx-home-${1#omlx_}" || echo "${RAW}/omlx-home"; }
# A variant's home once its model is done: its SSD cache is that model's prompts alone, and reached
# 87 GB in one full run on a 36 GB M3 Pro, so it goes then, not at the next model's start.
omlx_clear() { [[ "$1" == omlx || "$1" == omlx_* ]] && rm -rf "$(omlx_home "$1")"; return 0; }
omlx_cmd()    { omlx_serve "$(omlx_home omlx)" "$2"; }
omlx_tq_cmd() { omlx_serve "$(omlx_home omlx_tq)" "$2"; }
omlx_kv8_cmd() { omlx_serve "$(omlx_home omlx_kv8)" "$2"; }
omlx_spec_cmd() { omlx_serve "$(omlx_home omlx_spec)" "$2"; }
omlx_kv8_spec_cmd() { omlx_serve "$(omlx_home omlx_kv8_spec)" "$2"; }
omlx_tq_spec_cmd() { omlx_serve "$(omlx_home omlx_tq_spec)" "$2"; }
omlx_ready()    { echo /v1/models; }
omlx_tq_ready() { echo /v1/models; }
omlx_kv8_ready() { echo /v1/models; }
omlx_spec_ready() { echo /v1/models; }
omlx_kv8_spec_ready() { echo /v1/models; }
omlx_tq_spec_ready() { echo /v1/models; }
# The DFlash2 draft oMLX drafts a model with, as <repo>@<revision> in the local Hugging Face cache
# (omlx_write_settings gives oMLX its snapshot path), or nothing where it has none. scratchy
# drafts qwen3.6 with mlx-community's 4-bit conversion, whose config oMLX's DFlash2 loader (mlx-vlm)
# refuses (it lacks num_target_layers), so oMLX gets incoai's bf16 original of those weights and
# quantizes it at load as that conversion is: 4-bit, groups of 64. GLM-4.7-Flash has no oMLX draft:
# its MTP path does not take glm4_moe_lite.
omlx_draft() { # stem
    local repo snap
    case "$1" in qwen3.6-35b-a3b) repo=incoai/Qwen3.6-35B-A3B-DFlash2 ;; *) return 0 ;; esac
    snap="${HF_HOME:-${HOME}/.cache/huggingface}/hub/models--${repo//\//--}"
    if [[ -f "${snap}/refs/main" ]]; then echo "${repo}@$(cat "${snap}/refs/main")"; fi
}
# A variant's per-model settings, as JSON: what it changes from oMLX as installed.
omlx_settings() { # key stem
    case "$1" in
        omlx_tq)  echo '{"turboquant_kv_enabled": true, "turboquant_kv_bits": 4}' ;;
        omlx_kv8) echo '{"turboquant_kv_enabled": true, "turboquant_kv_scheme": "affine8", "turboquant_kv_bits": 8}' ;;
        omlx_spec)
            local d; d="$(omlx_draft "$2")"; [[ -n "${d}" ]] || return 0
            printf '{"dflash_enabled": true, "dflash_draft_model": "%s", "dflash_draft_quant_enabled": true, "dflash_draft_quant_weight_bits": 4, "dflash_draft_quant_group_size": 64}\n' "${d}" ;;
        omlx_kv8_spec | omlx_tq_spec) # the KV variant's settings and omlx_spec's, in one object
            local kv sp; kv="$(omlx_settings "${1%_spec}" "$2")"; sp="$(omlx_settings omlx_spec "$2")"
            [[ -n "${sp}" ]] || return 0
            echo "${kv%\}}, ${sp#\{}" ;;
    esac
}
omlx_write_settings() { # key name-as-oMLX-lists-it
    local home; home="$(omlx_home "$1")"; mkdir -p "${home}"
    python3 - "${home}/model_settings.json" "$2" "$(omlx_settings "$1" "${stem}")" <<'PY'
import json, os, sys
s = json.loads(sys.argv[3])
if "dflash_draft_model" in s:  # <repo>@<revision>, as the snapshot it names
    repo, rev = s["dflash_draft_model"].split("@")
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    s["dflash_draft_model"] = os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", rev)
json.dump({"version": 1, "models": {sys.argv[2]: s}}, open(sys.argv[1], "w"), indent=2)
PY
}

# Not for MoE models: on Metal mistral.rs runs out of memory in its MoE expert
# path (moe experts forward) on every MoE GGUF here, so its rows could only be
# failed requests.
mistralrs_model() { [[ ",${MODELS_MOE}," == *",$1,"* ]] || gguf_ref "$1"; }
mistralrs_cmd() { # --max-model-len is its context; --max-seq-len only sizes device mapping
    local x="" o; (( $2 )) && x+=" --max-seqs $2"; (( $3 )) && x+=" --max-model-len $3 --max-seq-len $3"
    o=$(orig_ref "${stem}"); [[ -n "${o}" ]] && x+=" --tok-model-id ${o}"
    echo "${MISTRALRS_BIN} serve -m ${1%%:*} -f ${1#*:} -p ${PORT}${x}"
}
mistralrs_ready() { echo /v1/models; }

# Splash serves the Qwen family only, so other models get no column. It loads the
# MLX checkpoint scratchy measures, with the DFlash draft it ships for that model
# (there is no switch to turn the draft off), and batches concurrent requests by
# itself: --queue-size is how many it admits at once, not a batch size, and its
# default (32) is above every users count here. It plans memory as if it had the
# whole Mac, which it does here, one server at a time.
splash_model() { case "$1" in qwen*) echo "$2" ;; esac; }
splash_cmd() { # --max-context is its context limit; its own default is the model's
    local x=""; (( $3 )) && x+=" --max-context $3"
    echo "${SPLASH_BIN} serve --model $1 --served-model-name $1 --host 127.0.0.1 --port ${PORT}${x}"
}
splash_ready() { echo /ready; }

# The largest context any of this run's sweeps needs (0 without scaling).
largest_ctx() {
    local m=0 a par ctx; local -a axs
    (( SCALING )) || { echo 0; return 0; }
    IFS=',' read -r -a axs <<<"${SCALE_AXES}"
    for a in "${axs[@]}"; do
        read -r par ctx <<<"$(axis_size "${a}")"
        [[ -n "${ctx}" ]] && (( ctx > m )) && m=${ctx}
    done
    echo "${m}"
}

# Concurrent requests and context one axis needs: "PAR CTX" (+256 tokenizer slack).
axis_size() { # axis
    local par=${BASE_CONC} ctx
    case "$1" in
        conc)   par=$(max_of "${CONC_LIST}"); ctx=$(( SCALE_BASE_INPUT + SCALE_BASE_OUTPUT )) ;;
        input)  ctx=$(( $(max_of "${SCALE_INPUT}") + SCALE_BASE_OUTPUT )) ;;
        output) ctx=$(( SCALE_BASE_INPUT + $(max_of "${SCALE_OUTPUT}") )) ;;
        tasks)  par=$(max_of "${GRID_CONC_LIST}")
                ctx=$(( $(task_max_prompt) + 512 )) ;;
        grid)   par=$(max_of "${GRID_CONC_LIST}")
                ctx=$(( $(max_of "${SCALE_GRID_INPUT}") + $(max_of "${SCALE_GRID_OUTPUT}") )) ;;
        *)      return 1 ;;
    esac
    # Never past the model's own context: some engines refuse to start there.
    local most; most=$(model_max_ctx "${id}")
    (( most && ctx + 256 > most )) && ctx=$(( most - 256 ))
    echo "${par} $(( ctx + 256 ))"
}

# The model's longest context, from its downloaded config.json (0 = unknown), so
# the input axis skips prompts the model cannot take instead of failing them.
model_max_ctx() { # hf id
    python3 - "$1" <<'PY' 2>/dev/null || echo 0
import glob, json, os, sys
hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
for c in glob.glob(os.path.join(hub, "models--" + sys.argv[1].replace("/", "--"), "snapshots", "*", "config.json")):
    d = json.load(open(c)); t = d.get("text_config", d)
    print(t.get("max_position_embeddings") or d.get("max_position_embeddings") or 0); break
else:
    print(0)
PY
}
# Which of the kinds named (mla, sinks) the model has, one a line, as oMLX tells them: mla
# when its config.json sets kv_lora_rank, sinks when a weight is named as oMLX's sink check
# looks for. The config and weight index are fetched if not cached yet, and a model whose
# config or weight names cannot be read fails the call, which stops the run. It runs under the
# python oMLX's launcher names, which has huggingface_hub (an oMLX dependency) whatever venv is
# active.
model_kv_kinds() { # hf id, kind...
    local -a py; read -r -a py <<<"$(head -1 "${OMLX_BIN}" | sed 's/^#!//')"
    "${py[@]}" - "$@" <<'PY'
import json, os, struct, sys
repo, kinds = sys.argv[1], sys.argv[2:]
try:
    from huggingface_hub import get_safetensors_metadata, snapshot_download
    snap = snapshot_download(repo, allow_patterns=["config.json", "*.safetensors.index.json"])
    d = json.load(open(os.path.join(snap, "config.json")))
    if "mla" in kinds and isinstance(d.get("text_config", d).get("kv_lora_rank"), int):
        print("mla")
    if "sinks" in kinds:
        files = os.listdir(snap)
        index = [f for f in files if f.endswith(".safetensors.index.json")]
        single = [f for f in files if f.endswith(".safetensors")]
        if index:
            names = json.load(open(os.path.join(snap, index[0])))["weight_map"]
        elif single:
            with open(os.path.join(snap, single[0]), "rb") as f:
                names = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        else:
            names = [n for m in get_safetensors_metadata(repo).files_metadata.values() for n in m.tensors]
        if any(n.rsplit(".", 1)[-1] in ("sinks", "attention_sink_bias", "attn_sink") for n in names):
            print("sinks")
except Exception as e:
    sys.exit(f"error: cannot read {repo}'s config or weight names: {e}")
PY
}

# The server's memory footprint, summed over its process tree (ollama runs each
# model in a child), sampled once a second into OUT (MiB) while PID lives.
# `footprint` gives the physical footprint in bytes, which counts Metal buffers
# (plain RSS does not); `top` reports the same figure but in whole GB past 10 GB,
# too coarse to tell two engines, or oMLX and oMLX TurboQuant, apart.
# The sampler runs at background QoS (taskpolicy -b), which macOS keeps on the
# efficiency cores: about 20 ms of CPU a process each second, off the
# performance cores the measured server and client run on.
tree_pids() { local c; echo "$1"; for c in $(taskpolicy -b pgrep -P "$1"); do tree_pids "${c}"; done; }
footprint_bytes() { # pid -> bytes, or nothing if it has gone
    taskpolicy -b footprint -f bytes -p "$1" 2>/dev/null \
        | awk '{ for (i = 1; i < NF; i++) if ($i == "Footprint:") { print $(i + 1); exit } }' || true
}
# The Mac's thermal state as pmset reports it, one "Name = N" a line: nothing on a cool Mac (its
# "No ... recorded" notes), a CPU speed limit and warning levels on a throttled one. Taken around
# every repeat, so a cell measured on a throttled Mac can be told from one that was not.
# A pmset that fails prints "unread" instead, so it is not taken for a cool Mac.
# Then the server's speculative-decoding counters, where it serves them (scratchy's /metrics, its
# registry prefixing each with vllm_): draft tokens proposed and accepted so far, a line each. oMLX
# serves none, but logs each finished request's drafting (MTP[i] ... accept=<accepted>/<drafted>),
# so its log, summed so far, gives the same two lines. An engine with neither adds none.
therm_now() {
    pmset -g therm 2>/dev/null || echo unread
    local m
    m="$(curl -fsS -m 2 "http://127.0.0.1:${PORT}/metrics" 2>/dev/null \
        | grep -E '^vllm_spec_decode_num_(draft|accepted)_tokens(_total)? ' || true)"
    [[ -z "${m}" ]] || { echo "${m}"; return 0; }
    [[ -n "${srv_log:-}" && -f "${srv_log}" ]] || return 0
    awk 'match($0, /MTP\[[0-9]+\] .*accept=[0-9]+\/[0-9]+/) {
             split(substr($0, RSTART), f, "accept="); split(f[2], a, "[/ ]"); acc += a[1]; dr += a[2]; n++ }
         END { if (n) { print "vllm_spec_decode_num_draft_tokens_total " dr; print "vllm_spec_decode_num_accepted_tokens_total " acc } }' \
        "${srv_log}"
}
# Write a cell's thermal state into its JSON ($1), before ($2) and after ($3) it, as numbers, each
# "Name = N" line: {} where pmset reports no warning, null where it could not be read. Where the
# server counted its speculative decoding, the cell's own draft tokens proposed and accepted (the
# counters' rise over it) as "spec_decode", and their ratio.
therm_record() { # json before after
    [[ -f "$1" ]] || return 0
    python3 - "$1" "$2" "$3" "${srv_log:-}" <<'PY' || true
import json, re, sys
p, before, after, from_log = sys.argv[1:5]
SPEC = re.compile(r"^vllm_spec_decode_num_(draft|accepted)_tokens(?:_total)? (\d+(?:\.\d+)?)\s*$", re.M)
def therm(text):
    text = SPEC.sub("", text)
    if text.strip() == "unread":
        return None
    return {k.strip(): int(v) for k, v in re.findall(r"^\s*([A-Za-z0-9_ ]+?)\s*=\s*(\d+)\s*$", text, re.M)}
def spec(text):
    return {k: int(float(v)) for k, v in SPEC.findall(text)}
j = json.load(open(p))
j["thermal"] = {"before": therm(before), "after": therm(after)}
a, b = spec(before), spec(after)
# Counters summed from a log that first appear during the cell started it at zero (oMLX logs none
# before its first request). Counters from /metrics that were not read before it give no count.
if from_log and not a:
    a = dict.fromkeys(b, 0)
if a.keys() == b.keys() == {"draft", "accepted"}:
    drafted, accepted = b["draft"] - a["draft"], b["accepted"] - a["accepted"]
    j["spec_decode"] = {"draft_tokens": drafted, "accepted_tokens": accepted,
                        "acceptance": round(accepted / drafted, 4) if drafted > 0 else None}
json.dump(j, open(p, "w"), indent=2)
PY
}
mem_sampler() { # pid out
    local p b s
    exec >/dev/null; echo   # a refused log line in the forked buffer must not reach tree_pids (cleanup)
    while kill -0 "$1" 2>/dev/null; do
        s=0
        for p in $(tree_pids "$1"); do b=$(footprint_bytes "${p}"); s=$(( s + ${b:-0} )); done
        (( s )) && echo $(( s / 1048576 )) >>"$2"
        sleep 1
    done
}

# ---- scaling ----------------------------------------------------------------
# One `scr bench serve` per cell against the running server, written to
# "<prefix>.<axis>-<rung>.json". cell_model / cell_tok override the model name
# sent and the tokenizer that sizes prompts (ollama serves a tag).
numbers() { # bench-serve json -> one human line
    python3 - "$1" <<'PY' 2>/dev/null || echo "no result"
import json, sys
j = json.load(open(sys.argv[1]))
f = lambda v, spec: "-".rjust(int(spec.split(".")[0])) if v is None else format(v, spec)
un, bad = j.get("unstreamed_requests") or 0, j.get("failed") or 0
st = j.get("start_times") or []
gaps = [b - a for a, b in zip(st, st[1:])]
burst = f" · {sum(g < 0.05 for g in gaps) / len(gaps):.0%} burst" if j.get("request_rate") and gaps else ""
print(f"{j['output_throughput']:7.1f} tok/s · TTFT p50 {f(j['median_ttft_ms'], '6.0f')} ms{burst}"
      f" · TPOT p50 {f(j['median_tpot_ms'], '5.1f')} ms · {j['completed']} ok"
      + (f" · {un} unstreamed (untimed)" if un else "")
      + (f" · {bad} FAILED" if bad else ""))
PY
}
run_cell() { # prefix axis rung input output conc
    # Each repeat on the same server; a repeat that hung or failed ends the cell, and the next
    # cell gets a fresh server (run_rep).
    local r
    for (( r = 0; r < SCALE_REPEATS; r++ )); do
        run_rep "$@" "${r}"
        (( cells_hung || cells_dead )) && break
    done
    return 0
}
run_rep() { # prefix axis rung input output conc repeat
    # The cell before this one timed out or had failed requests: a fresh server, so a server
    # that ran out of memory there is not what this cell measures. One that will not come back
    # leaves the rest of the sweep unmeasured.
    if (( cells_hung )); then
        (( cells_dead )) && return 0
        serve_down
        if "${cell_restart}"; then
            cells_hung=0
            echo "    (server restarted)"
        else
            cells_dead=1
            echo "    server would not restart; skipping this sweep's remaining cells"
            return 0
        fi
    fi
    # Repeat 0 keeps the cell's own file and seed, so a run from before repeats reads the same.
    local out_json="$1.$2-$3.json" seed rc=0 tag="" warmups="${SCALE_WARMUPS}"
    (( $7 )) && { out_json="$1.$2-$3.r$7.json"; tag=":r$7"; warmups=0; }
    # Enough requests that the users count is kept full: one round alone is
    # a ramp-up and a drain, and fewer requests than users never fill it.
    local n=$(( $6 * SCALE_ROUNDS > SCALE_NUM_PROMPTS ? $6 * SCALE_ROUNDS : SCALE_NUM_PROMPTS ))
    seed=$(printf '%s' "${SCALE_SEED_BASE}:${stem}:$2:$3${tag}" | cksum | cut -d' ' -f1)
    # The grid's prompts are natural text. With --open-loop its cells above 1 user are open loop,
    # at the rate of scratchy's own 1-user cell at this shape (GRID_LOAD x it); stacked otherwise.
    local -a data=() pace=()
    if [[ "$2" == grid ]]; then
        [[ "${GRID_DATASET}" == natural ]] \
            && data=(--dataset-name natural --dataset-path "${SHAREGPT_PATH}")
        if (( OPEN_LOOP && $6 > 1 )); then
            local base_json="${RAW}/scale-${stem}.grid-$4x$5@1.json" rate
            rate=$(grid_rate "${base_json}")
            if [[ -z "${rate}" ]]; then
                printf '    %-16s no 1-user rate at this shape (%s); skipped\n' "$2=$3${tag#:}" "${base_json##*/}"
                return 0
            fi
            pace=(--request-rate "${rate}")
        fi
    fi
    printf '    %-16s in %-5s out %-5s conc %-3s%s ' "$2=$3${tag#:}" "$4" "$5" "$6" \
        "${pace[1]:+ @ ${pace[1]}/s}"
    resume_kept "${out_json}" numbers && return 0
    local mem="${out_json%.json}.mem" sampler="" therm_before therm_after
    rm -f "${mem}"
    therm_before="$(therm_now)"
    [[ -n "${srv}" ]] && { mem_sampler "${srv}" "${mem}" & sampler=$!; }
    # The cell's limit: the flat one, plus its answers decoded at a hang's rate, its users at once,
    # plus an open-loop cell's arrival schedule.
    local limit=$(( CELL_TIMEOUT_S + ((n + SCALE_WARMUPS + $6 - 1) / $6) * $5 / CELL_HANG_TOK_S
                    + $(schedule_s "${n}" "${pace[1]:-}") ))
    # perl's alarm survives exec: SIGALRM ends the client after the limit.
    # The client's output goes to a log; stderr off hides bash's job notice.
    { perl -e 'alarm shift; exec @ARGV' "${limit}" \
        "${BIN}" bench serve --base-url "http://127.0.0.1:${PORT}" --model "${cell_model:-${id}}" \
        ${cell_tok:+--tokenizer "${cell_tok}"} \
        ${data[@]+"${data[@]}"} --num-prompts "${n}" --input-len "$4" --output-len "$5" \
        --max-concurrency "$6" ${pace[@]+"${pace[@]}"} --temperature 0 --seed "${seed}" --num-warmups "${warmups}" \
        --percentile-metrics ttft,tpot,e2el --metric-percentiles "${PERCENTILES}" --save-detailed \
        --output-json "${out_json}" --disable-tqdm >>"${RAW}/cells-${stem}.log" 2>&1; } 2>/dev/null || rc=$?
    therm_after="$(therm_now)"
    [[ -n "${sampler}" ]] && { kill "${sampler}" 2>/dev/null; wait "${sampler}" 2>/dev/null; } || true
    [[ -s "${mem}" && -f "${out_json}" ]] && python3 - "${out_json}" "${mem}" <<'PY' || true
import json, statistics, sys
j, mib = json.load(open(sys.argv[1])), [float(x) for x in open(sys.argv[2]) if x.strip()]
j["server_mem_peak_mib"], j["server_mem_median_mib"] = max(mib), statistics.median(mib)
json.dump(j, open(sys.argv[1], "w"), indent=2)
PY
    if (( rc == 142 )); then
        cells_hung=1
        echo "timed out after ${limit}s"
        # The client wrote nothing: record the cell as one whose every request failed.
        python3 - "${out_json}" "${n}" <<'PY2'
import json, sys
json.dump({"completed": 0, "failed": int(sys.argv[2]), "timed_out": True}, open(sys.argv[1], "w"), indent=2)
PY2
    elif (( rc )) && tail -n 5 "${RAW}/cells-${stem}.log" | grep -q 'requests failed\. Check server'; then
        # Every request of the cell failed, so bench serve wrote no JSON: the server stopped
        # answering before the cell began. Record it so, and the next cell gets a fresh server.
        cells_hung=1
        echo "every request failed (see ${RAW}/cells-${stem}.log)"
        python3 - "${out_json}" "${n}" <<'PY2'
import json, sys
json.dump({"completed": 0, "failed": int(sys.argv[2])}, open(sys.argv[1], "w"), indent=2)
PY2
    elif (( rc )); then
        cells_hung=1
        echo "failed (see ${RAW}/cells-${stem}.log)"
    else
        numbers "${out_json}"
        # A server that dropped requests has usually run out of memory, and may answer the
        # next cell at once with nothing: the next cell gets a fresh one. So does one that
        # came back short. #775's out-of-memory fails no request: the server answers each
        # with no tokens. Short is under half the answer tokens asked for, #684's rule, judged
        # only for scratchy, the one engine that serves ignore_eos to full length (#821): mlx-lm,
        # oMLX and ollama stop at EOS on a live server, at as little as 89%, 36% and 15%. A short
        # cell is recorded as the dead server's it is: dead_server, every request failed. That
        # is the one judgment of it, which the page reads; its numbers are no measurement.
        local why
        why=$(python3 - "${out_json}" "$(( n * $5 ))" "${cell_full_length}" <<'PY2' 2>/dev/null
import json, sys
p, asked, full = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
j = json.load(open(p))
got = j.get("total_output_tokens") or 0
if j.get("failed"):
    print("requests failed")
elif full and asked and got < asked / 2:
    j["dead_server"] = True
    j["failed"], j["completed"] = (j.get("completed") or 0), 0
    json.dump(j, open(p, "w"), indent=2)
    print(f"came back short ({got} of {asked} answer tokens): recorded as a dead server's")
PY2
)
        if [[ -n "${why}" ]]; then
            cells_hung=1
            echo "    ${why} (see ${RAW}/cells-${stem}.log)"
        fi
    fi
    # Every repeat's file now exists, a failed or timed-out one's too: the Mac's thermal state
    # around it goes in, so a cell measured on a throttled Mac can be told from one that was not.
    therm_record "${out_json}" "${therm_before}" "${therm_after}"
}
# A dataset workload's longest prompt this Mac holds: the grid's longest prompt, so a dataset run
# asks no more of memory than the random grid does.
task_max_prompt() { max_of "${SCALE_GRID_INPUT}"; }
# One dataset cell: workload W at C users, written to "<prefix>.tasks-<W>@<C>.json". Its tasks
# are sampled by a seed of the model, workload and users count, the same on every engine, so a
# cell never meets a prompt an earlier cell on this server cached.
# The rate a task cell at rate step $3 (1-based, of TASK_RATE_STEPS) offers: that fraction of
# scratchy's own 1-user closed-loop rate on this model and workload (its "base" cell, $1 a JSON
# path), completed requests over duration. Empty where none was measured.
task_rate() { # base-json workload step
    python3 -c 'import json, sys
j = json.load(open(sys.argv[1]))
steps = [float(x) for x in sys.argv[2].split(",") if x]
base = j["completed"] / j["duration"] if j.get("completed") and j.get("duration") else 0
print(f"{base * steps[int(sys.argv[3]) - 1]:.4f}" if base > 0 else "")' "$1" "${TASK_RATE_STEPS}" "$3" 2>/dev/null
}
# How long an open-loop cell's arrival schedule alone runs: its requests, the warmups too, over the
# rate ($2), rounded up; 0 for a closed loop (no rate). A cell's limit adds it, so a low rate's
# schedule is not counted as a hang: 16 tasks at 0.03/s take 500 s before any is served.
schedule_s() { # requests rate
    [[ -n "$2" ]] || { echo 0; return; }
    python3 -c 'import math, sys; print(math.ceil(int(sys.argv[1]) / float(sys.argv[2])))' "$1" "$2"
}
# The rate a grid cell offers: GRID_LOAD x the rate of scratchy's own 1-user cell at the same
# shape ($1, its JSON), completed requests over duration. Empty where none.
grid_rate() { # base-json
    python3 -c 'import json, sys
j = json.load(open(sys.argv[1]))
base = j["completed"] / j["duration"] if j.get("completed") and j.get("duration") else 0
print(f"{base * float(sys.argv[2]):.4f}" if base > 0 else "")' "$1" "${GRID_LOAD}" 2>/dev/null
}
# A MuSiQue cell's share of the dev set, "i/k" for bench serve --task-share: the i-th of the
# run's k MuSiQue cells, in the order they run: the users counts, fewest first, or with
# --open-loop the base cell and then each rate step.
task_share() { # load
    local -a loads; local i
    if (( OPEN_LOOP )); then
        local -a steps; IFS=',' read -r -a steps <<<"${TASK_RATE_STEPS}"
        loads=(base); for i in "${!steps[@]}"; do loads+=("rate:$(( i + 1 ))"); done
    else
        IFS=',' read -r -a loads <<<"${GRID_CONC_LIST}"
    fi
    for i in "${!loads[@]}"; do
        [[ "${loads[$i]}" == "$1" ]] && { echo "$(( i + 1 ))/${#loads[@]}"; return; }
    done
    echo "no MuSiQue share for load $1 among ${loads[*]}" >&2
    return 1
}
# --resume: a cell an earlier run of this output finished cleanly is kept, not measured again;
# prints its numbers with the cell's own formatter, as a measured cell would, and says so.
resume_kept() { # out_json formatter
    (( RESUME )) && python3 -c 'import json, sys; j = json.load(open(sys.argv[1]))
sys.exit(not j.get("completed") or any(j.get(k) for k in ("failed", "empty_answers", "timed_out", "dead_server")))' \
        "$1" 2>/dev/null || return 1
    echo "$("$2" "$1") · kept (--resume)"
}
# A task cell's offered load, for "<prefix>.tasks-<workload>@<key>.json": "base", 1 user closed
# loop (the base rate, scratchy's only); "rate:<i>", the i-th of TASK_RATE_STEPS, open loop at
# that fraction of the base rate; or a users count, closed loop (every cell without --open-loop).
run_task_cell() { # prefix workload load
    local load="$3" cell_key conc rate="" timed=1 base_json
    case "${load}" in
        base)   cell_key=base; conc=1 ;;
        rate:*) cell_key="${load#rate:}"; conc=$(max_of "${GRID_CONC_LIST}")
                # The base rate is scratchy's, so every engine is offered the same rates.
                base_json="${RAW}/scale-${stem}.tasks-$2@base.json"
                rate=$(task_rate "${base_json}" "$2" "${cell_key}")
                if [[ -z "${rate}" ]]; then
                    printf '    %-28s no base rate measured (%s); skipped\n' "tasks=$2@${cell_key}" "${base_json##*/}"
                    return 0
                fi ;;
        *)      cell_key="${load}"; conc="${load}" ;;
    esac
    if (( cells_hung )); then
        (( cells_dead )) && return 0
        serve_down
        if "${cell_restart}"; then
            cells_hung=0
            echo "    (server restarted)"
        else
            cells_dead=1
            echo "    server would not restart; skipping this sweep's remaining cells"
            return 0
        fi
    fi
    local out_json="$1.tasks-$2@${cell_key}.json" seed rc=0 w="$2" share=""
    local n=$(( conc * SCALE_ROUNDS > TASK_MIN_PROMPTS ? conc * SCALE_ROUNDS : TASK_MIN_PROMPTS ))
    local -a extra=() chat=() pace=()
    # Seeded by model, workload and load: the same tasks on every engine at each load. MuSiQue's
    # by model alone, every load the same split of the dev set, each load its own share of it.
    seed=$(printf '%s' "${SCALE_SEED_BASE}:${stem}:tasks:$2:${cell_key}" | cksum | cut -d' ' -f1)
    if [[ "${w}" == rag ]]; then
        seed=$(printf '%s' "${SCALE_SEED_BASE}:${stem}:tasks:$2" | cksum | cut -d' ' -f1)
        share=$(task_share "${load}")
    fi
    [[ -n "${rate}" ]] && pace=(--request-rate "${rate}")
    # A timed cell forces each answer to its task's length, the same on every engine. MuSiQue's
    # cells answer on their own, at every users count, and are graded: an engine's answer is its
    # own length, and whether it was right is its accuracy. Forced to 64, a real answer of about
    # 6-12 tokens was mostly text past where the model stopped, which a drafting engine guesses
    # far worse than the answer (23% accepted against 76%), and its TPOT timed that (#1208). And
    # answers all one length end the requests that decoded together on one step, so a closed
    # loop's users came back together and stayed in rounds: at 4 users a request's TTFT was its
    # place in its round, about 400, 800, 800 and 1200 ms on llama-3.2-1b (#994).
    [[ "${w}" == rag* ]] && timed=0
    (( timed )) && pace+=(--timed-answers)
    case "${w}" in
        sharegpt)              extra=(--dataset-name sharegpt --dataset-path "${SHAREGPT_PATH}" --sharegpt-max-output-len 256) ;;
        sharegpt-multi-turn)   extra=(--dataset-name sharegpt-multi-turn --dataset-path "${SHAREGPT_PATH}")
                               n=$(( n / 4 > 2 ? n / 4 : 2 )) ;;   # conversations, of 4 turns each
        rag)                   extra=(--dataset-name rag --rag-source musique ${share:+--task-share "${share}"})
                               n=$(( n > ACCURACY_TASKS ? n : ACCURACY_TASKS )) ;;
        rag-spans)             extra=(--dataset-name rag-spans --rag-source musique) ;;
        longbench)             extra=(--dataset-name longbench --output-len 256) ;;
        shared-prefix)         extra=(--dataset-name shared-prefix) ;;
        shared-prefix-control) extra=(--dataset-name shared-prefix --no-reuse) ;;
        *)                     echo "    unknown workload ${w}, skipped" >&2; return 0 ;;
    esac
    # sharegpt single-turn stays a completions request, timed as every suite times it; the others
    # are chat, with answers ending on their own and thinking off.
    [[ "${w}" != sharegpt ]] && chat=(--chat-template-kwargs "${TASK_TEMPLATE_KWARGS}")
    printf '    %-28s %-12s ' "tasks=${w}@${cell_key}" "${rate:+${rate}/s}${rate:-conc ${conc}}"
    resume_kept "${out_json}" task_numbers && return 0
    local mem="${out_json%.json}.mem" sampler=""
    rm -f "${mem}"
    [[ -n "${srv}" ]] && { mem_sampler "${srv}" "${mem}" & sampler=$!; }
    # The cell's limit: the flat one, plus an open-loop cell's arrival schedule; and at least
    # TASK_S_PER_REQUEST a request, so a cell of TASK_MIN_PROMPTS on a slow model is not cut off.
    # A MuSiQue cell sends no more than its share holds: the dev set over the run's MuSiQue cells.
    local sent="${n}"
    if [[ -n "${share}" ]]; then
        local most=$(( ACCURACY_ALL / ${share#*/} + 1 ))
        (( sent > most )) && sent="${most}"
    fi
    local limit=$(( CELL_TIMEOUT_S + $(schedule_s "${sent}" "${rate}") )) therm_before therm_after
    (( sent * TASK_S_PER_REQUEST > limit )) && limit=$(( sent * TASK_S_PER_REQUEST ))
    therm_before="$(therm_now)"
    { perl -e 'alarm shift; exec @ARGV' "${limit}" \
        "${BIN}" bench serve --base-url "http://127.0.0.1:${PORT}" --model "${cell_model:-${id}}" \
        ${cell_tok:+--tokenizer "${cell_tok}"} "${extra[@]}" ${chat[@]+"${chat[@]}"} \
        --num-prompts "${n}" --max-concurrency "${conc}" ${pace[@]+"${pace[@]}"} --temperature 0 --seed "${seed}" \
        --num-warmups "${SCALE_WARMUPS}" --max-prompt-tokens "$(task_max_prompt)" \
        --percentile-metrics ttft,tpot,e2el --metric-percentiles "${PERCENTILES}" \
        --output-json "${out_json}" --disable-tqdm >>"${RAW}/cells-${stem}.log" 2>&1; } 2>/dev/null || rc=$?
    therm_after="$(therm_now)"
    [[ -n "${sampler}" ]] && { kill "${sampler}" 2>/dev/null; wait "${sampler}" 2>/dev/null; } || true
    [[ -s "${mem}" && -f "${out_json}" ]] && python3 - "${out_json}" "${mem}" <<'PY' || true
import json, statistics, sys
j, mib = json.load(open(sys.argv[1])), [float(x) for x in open(sys.argv[2]) if x.strip()]
j["server_mem_peak_mib"], j["server_mem_median_mib"] = max(mib), statistics.median(mib)
json.dump(j, open(sys.argv[1], "w"), indent=2)
PY
    # The Mac's thermal state around the cell, as the grid's cells have it.
    therm_record "${out_json}" "${therm_before}" "${therm_after}"
    if (( rc == 142 )); then
        cells_hung=1
        echo "timed out after ${limit}s"
        python3 -c 'import json, sys; json.dump({"completed": 0, "failed": int(sys.argv[2]), "timed_out": True}, open(sys.argv[1], "w"), indent=2)' "${out_json}" "${n}"
        therm_record "${out_json}" "${therm_before}" "${therm_after}"
    elif (( rc )); then
        cells_hung=1
        echo "failed (see ${RAW}/cells-${stem}.log)"
    else
        task_numbers "${out_json}"
        # With answers ending on their own, a short answer is no sign of a dead server: a dead
        # one fails its requests, or answers one with no tokens at all.
        if python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); sys.exit(0 if (j.get("failed") or j.get("empty_answers")) else 1)' "${out_json}" 2>/dev/null; then
            cells_hung=1
            echo "    failed or empty answers (see ${RAW}/cells-${stem}.log)"
        fi
    fi
}
task_numbers() { # dataset-cell json -> one human line
    python3 - "$1" <<'PY' 2>/dev/null || echo "no result"
import json, sys
j = json.load(open(sys.argv[1]))
f = lambda k, spec: "-" if j.get(k) is None else format(j[k], spec)
acc = "" if j.get("accuracy") is None else f" · {j['accuracy'] * 100:.0f}% right"
bad = f" · {j['failed']} FAILED" if j.get("failed") else ""
capped = f" · {j['capped_answers']} capped" if j.get("capped_answers") else ""
st = j.get("start_times") or []
gaps = [b - a for a, b in zip(st, st[1:])]
burst = f" · {sum(g < 0.05 for g in gaps) / len(gaps):.0%} burst" if j.get("request_rate") and gaps else ""
print(f"TTFT p50 {f('median_ttft_ms', '.0f')} p90 {f('p90_ttft_ms', '.0f')} ms{burst} · E2E p50 {f('median_e2el_ms', '.0f')} ms"
      f" · {f('mean_output_tokens', '.0f')} answer tok · {f('mean_cached_tokens', '.0f')} cached tok"
      f"{acc} · {j['completed']} ok{capped}{bad}")
PY
}
run_scale_cells() { # prefix restart-function full-length [axes]
    # full-length: 1 where the engine serves ignore_eos to full length (scratchy), so a short
    # cell is a dead server's (run_cell).
    local prefix="$1" axes=",${4:-${SCALE_AXES}}," x o
    cell_restart="$2"; cell_full_length="$3"; cells_hung=0; cells_dead=0
    local -a xs os
    if [[ "${axes}" == *",tasks,"* ]]; then
        local w c; local -a ws cs
        IFS=',' read -r -a ws <<<"${WORKLOADS}${cell_scratchy:+${WORKLOADS_SCRATCHY:+,${WORKLOADS_SCRATCHY}}}"
        IFS=',' read -r -a cs <<<"${GRID_CONC_LIST}"
        if (( OPEN_LOOP )); then
            local -a steps; IFS=',' read -r -a steps <<<"${TASK_RATE_STEPS}"
            # scratchy's 1-user closed-loop cells first: the base rate every engine's rates are
            # fractions of, measured once, on scratchy. The other engines read it.
            if [[ -n "${cell_scratchy}" ]]; then
                for w in "${ws[@]}"; do run_task_cell "${prefix}" "${w}" base; done
            fi
            # Then each rate, lowest first: every workload at the lightest load is in hand before
            # a heavier one can run a server out of memory.
            local i
            for i in "${!steps[@]}"; do
                for w in "${ws[@]}"; do run_task_cell "${prefix}" "${w}" "rate:$(( i + 1 ))"; done
            done
        else
            # Stacked: fewest users first, as the grid does, so every workload at 1 user is in
            # hand before a larger users count can run a server out of memory.
            for c in "${cs[@]}"; do for w in "${ws[@]}"; do run_task_cell "${prefix}" "${w}" "${c}"; done; done
        fi
    fi
    if [[ "${axes}" == *",conc,"* ]]; then
        IFS=',' read -r -a xs <<<"${CONC_LIST}"
        for x in "${xs[@]}"; do run_cell "${prefix}" conc "${x}" "${SCALE_BASE_INPUT}" "${SCALE_BASE_OUTPUT}" "${x}"; done
    fi
    if [[ "${axes}" == *",input,"* ]]; then
        local max_ctx; max_ctx=$(model_max_ctx "${id}")   # here, not once: scratchy's run downloads the model
        IFS=',' read -r -a xs <<<"${SCALE_INPUT}"
        for x in "${xs[@]}"; do
            if (( max_ctx && x + SCALE_BASE_OUTPUT + 256 > max_ctx )); then
                printf '    %-16s skipped: past the model'"'"'s %s-token context\n' "input=${x}" "${max_ctx}"
                continue
            fi
            run_cell "${prefix}" input "${x}" "${x}" "${SCALE_BASE_OUTPUT}" "${BASE_CONC}"
        done
    fi
    if [[ "${axes}" == *",output,"* ]]; then
        IFS=',' read -r -a xs <<<"${SCALE_OUTPUT}"
        for x in "${xs[@]}"; do run_cell "${prefix}" output "${x}" "${SCALE_BASE_INPUT}" "${x}" "${BASE_CONC}"; done
    fi
    if [[ "${axes}" == *",grid,"* ]]; then
        IFS=',' read -r -a xs <<<"${SCALE_GRID_INPUT}"
        IFS=',' read -r -a os <<<"${SCALE_GRID_OUTPUT}"
        local c gmax uos=",${SCALE_GRID_USERS_OUTPUT:-${SCALE_GRID_OUTPUT}},"; local -a cs
        IFS=',' read -r -a cs <<<"${GRID_CONC_LIST}"
        gmax=$(model_max_ctx "${id}")
        # Fewest users first: the whole 1-user grid is in hand before a larger
        # count can run a server out of memory and end its sweep.
        # Above 1 user, only the answer lengths the users axis is read at
        # (--scale-grid-users-output): the overview's heat maps are users x
        # prompt at 64-token answers, and the long answers at many users
        # are most of a sweep's time. 1 user keeps every answer length, the
        # prompt x answer slice the sparklines read.
        for c in "${cs[@]}"; do for x in "${xs[@]}"; do for o in "${os[@]}"; do
            if (( c > 1 )) && [[ "${uos}" != *",${o},"* ]]; then
                continue
            fi
            if (( gmax && x + o + 256 > gmax )); then
                printf '    %-16s skipped: past the model'"'"'s %s-token context\n' "grid=${x}x${o}@${c}" "${gmax}"
                continue
            fi
            run_cell "${prefix}" grid "${x}x${o}@${c}" "${x}" "${o}" "${c}"
        done; done; done
    fi
}

# One comparison engine on one model: a warm-up start (so a download never lands
# inside a measurement, and to learn the name it serves the model under), the
# startup ladder, then one server per scaling axis, sized for that axis.
# The name the running server lists MODEL under: its repo name, or the repo id with / as --
# (oMLX lists its --model-dir entries by repo name, and every Hugging Face cache model besides,
# by id). Never just the first listed: oMLX's list starts with whatever cache model sorts first,
# and requests to that name failed every gpt-oss-20b and granite-4.2-3b cell on the base M5.
served_name() { # MODEL
    curl -fsS -m 10 "http://127.0.0.1:${PORT}/v1/models" | python3 -c '
import json, sys
model = sys.argv[1]
ids = [m["id"] for m in json.load(sys.stdin)["data"]]
want = [model.rsplit("/", 1)[-1], model.replace("/", "--"), model]
print(next((w for w in want if w in ids), ""))' "$1" 2>/dev/null
}
prepare_failed() { serve_down; rm -rf "${RAW}/omlx-home-probe"; return 1; }
engine_prepare() { # key label model -> prints the name requests carry; fails if it cannot serve
    local key="$1" label="$2" model="$3" log="${RAW}/serve-$1-${stem}.log" name="" snap
    local up; up="$("${key}_cmd" "${model}" 0 0)"
    if [[ "${key}" == omlx || "${key}" == omlx_* ]]; then
        # Each variant starts from an empty home of its own; the name is learned
        # in a third, throwaway one, so nothing it writes (SSD cache, registry)
        # is in either variant's home when that variant is measured.
        rm -rf "$(omlx_home "${key}")" "${RAW}/omlx-home-probe"
        snap="${HF_HOME:-${HOME}/.cache/huggingface}/hub/models--${model//\//--}"
        [[ -f "${snap}/refs/main" ]] || return 1
        rm -rf "${RAW}/omlx-models" && mkdir -p "${RAW}/omlx-models/${model%%/*}"
        ln -s "${snap}/snapshots/$(cat "${snap}/refs/main")" "${RAW}/omlx-models/${model}"
        up="$(omlx_serve "${RAW}/omlx-home-probe" 0)"
    fi
    serve_up "${log}" "$("${key}_ready")" bash -c "exec ${up}" || { prepare_failed; return 1; }
    case "${key}" in
        mlx_lm|vllm_metal|splash) name="${model}" ;;   # splash: --served-model-name is the repo id
        ollama)
            show() { curl -fsS -m 10 "http://127.0.0.1:${PORT}/api/show" -d "{\"model\":\"${model}\"}"; }
            if ! show >/dev/null 2>&1; then
                (( OFFLINE )) && { prepare_failed; return 1; }
                echo "    pulling ${model} (first use)" >&2
                OLLAMA_HOST="127.0.0.1:${PORT}" "${OLLAMA_BIN}" pull "${model}" >>"${log}" 2>&1 || { prepare_failed; return 1; }
            fi
            # Its quantization and digest, one per line, in a file: this runs in
            # the subshell that prints the served name, so a variable is lost.
            { show 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["details"]["quantization_level"])' || echo
              curl -fsS -m 10 "http://127.0.0.1:${PORT}/api/tags" | python3 -c '
import json,sys; t=sys.argv[1]; t=t if ":" in t else t+":latest"
print(next((m["digest"] for m in json.load(sys.stdin)["models"] if m["name"]==t), ""))' "${model}" 2>/dev/null || echo
            } >"${RAW}/served-ollama-${stem}"
            name="${model}" ;;
        *)  name="$(served_name "${model}")" ;;
    esac
    [[ -n "${name}" ]] || { echo "    ${label} does not list ${model} — not serving it" >&2; prepare_failed; return 1; }
    if [[ "${key}" == omlx || "${key}" == omlx_* ]]; then
        # /v1/models naming the model proves nothing: oMLX loads lazily, so its
        # memory guard has not been asked yet. One tiny request makes it try,
        # against this throwaway home, so a model the guard will not admit is
        # caught here instead of failing the ladder's rungs and every cell
        # (measured: glm-4.5-air-3bit on a 64 GB Mac with other apps resident —
        # "does not fit under the dynamic memory ceiling", HTTP 507, before any
        # weights move). The probe loads the model once, which the ladder's
        # rungs each do anyway; any other answer, or a timeout, changes nothing.
        local probe status
        probe="$(curl -sS -m 600 -w '\n%{http_code}' "http://127.0.0.1:${PORT}/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"${name}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":1,\"temperature\":0}" 2>&1 || true)"
        status="${probe##*$'\n'}"
        if [[ "${status}" == 507 ]] || grep -q -e 'does not fit under the dynamic memory ceiling' -e 'prefill_memory_exceeded' <<<"${probe}"; then
            printf '%s\n' "$(python3 -c 'import json,sys; print(json.load(sys.stdin)["error"]["message"])' <<<"${probe%$'\n'*}" 2>/dev/null \
                || echo "its memory guard refused the model (HTTP ${status})")" >"${RAW}/declined-${key}-${stem}"
            prepare_failed; return 1
        fi
    fi
    serve_down
    rm -rf "${RAW}/omlx-home-probe"
    [[ "${key}" == omlx_* && -n "${name}" ]] && omlx_write_settings "${key}" "${name}"
    [[ -n "${name}" ]] && echo "${name}"
}
# Whether a full run can leave this rival out for this model: the newest run of this Mac on the
# site branch that timed it for this model ran the same version and pin of it, on the same
# checkpoint, served it the same files, and measured the cells and tasks the page compares the same
# way (the fields its borrowing matches). Prints one line either way; on a reuse, records that run's
# time in reused-<key>-<stem>, which the model's JSON keeps (rivals_reused).
rival_reused() { # key label model
    (( REUSE_RIVALS )) || return 1
    [[ -n "${SITE_REF}" ]] || { echo "--- $2: timing ${stem}: ${REUSE_OFF}"; return 1; }
    local v="V_$1" pl="$2"; [[ "$1" == omlx_* ]] && pl=oMLX
    python3 - "${ROOT}" "${SITE_REF}" "data/metal/${slug}/" "${JSON}" "${stem}" "${id}" "$1" "$2" "$3" \
        "${!v:-}" "$(pin_for "${pl}")" "${RAW}/reused-$1-${stem}" "$(engine_runtime "$1")" \
        "$([[ "$1" == omlx_* ]] && omlx_settings "$1" "${stem}")" <<'PY' || return 1
import gzip, json, subprocess, sys
root, ref, folder, js, stem, mid, key, label, served, version, pin, out, runtime, settings = sys.argv[1:15]
SAME = ("axes", "grid_input", "grid_conc", "grid_users_output", "grid_output", "base", "workloads",
        "task_max_prompt", "task_min_prompts", "min_rounds_per_cell", "accuracy_tasks", "task_sample",
        "grid_dataset", "sharegpt", "task_template_kwargs")
# The Mac's own state that decides an engine's speed: its OS (Metal's driver and shader compiler),
# its GPU wired limit and its power source.
MACHINE = ("macos", "gpu_wired_limit_mb", "power")
def snapshot(repo):
    """The revision of a repo's files in the local Hugging Face cache, as the run records it."""
    import os
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    ref = os.path.join(hub, "models--" + repo.split(":", 1)[0].replace("/", "--"), "refs", "main")
    return open(ref).read().strip() if os.path.exists(ref) else None
def bench_code(sha):
    """Whether the bench client that measured that run (crates/benches/src) differs from the one
    this run builds, uncommitted edits included."""
    run = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True).returncode
    if not sha or run("cat-file", "-e", f"{sha}^{{commit}}"):
        return "unknown"
    return "changed" if run("diff", "--quiet", sha, "--", "crates/benches/src") else None
def git(*a):
    return subprocess.run(["git", "-C", root, *a], capture_output=True, check=True).stdout
def timing(why):
    print(f"--- {label}: timing {stem}: {why}")
    sys.exit(1)
# An engine on MLX whose runtime could not be read is timed: an unknown runtime matches nothing.
if (key == "mlx_lm" or key.startswith("omlx")) and not runtime:
    timing("its MLX runtime could not be read")
try:
    runs = [json.loads(gzip.decompress(git("show", f"{ref}:{p}")))
            for p in git("ls-tree", "--name-only", ref, folder).decode().split() if p.endswith(".json.gz")]
    timed = [(r, m) for r in runs for m in r["models"] if m["stem"] == stem
             and any(m.get(f"{f}_{key}") for f in ("cache_ladder", "scaling", "tasks"))]
    if not timed:
        timing(f"no run of this Mac on {ref} timed it")
    r, m = max(timed, key=lambda t: t[0]["generated_utc"])
    run = json.load(open(js))
    now, then = run["config"], r["config"]
    eng = next((e for e in then.get("engines") or [] if e["key"] == key), {})
    old, new = then.get("scaling") or {}, now.get("scaling") or {}
    changed = [f"{what} {a} -> {b}" for what, a, b in [
        ("version", eng.get("version"), version), ("pin", eng.get("pin"), pin),
        ("runtime", eng.get("runtime"), runtime or None),
        *((f, r["machine"].get(f), run["machine"].get(f)) for f in MACHINE),
        ("checkpoint", m.get("model_id"), mid),
        ("checkpoint revision", (m.get("model_files") or {}).get("revision"), snapshot(mid)),
        ("served revision", (((m.get("engine_models") or {}).get(key) or {}).get("files") or {}).get("revision"),
         snapshot(served)),
        ("bench code since " + (r.get("repo") or {}).get("sha", "?")[:9], None, bench_code((r.get("repo") or {}).get("sha"))),
        ("served", ((m.get("engine_models") or {}).get(key) or {}).get("model"), served),
        ("settings", ((m.get("engine_models") or {}).get(key) or {}).get("settings"),
         json.loads(settings) if settings else None),
        ("scenarios", then.get("scenarios"), now.get("scenarios")),
        *((f, old.get(f), new.get(f)) for f in SAME)] if a != b]
except Exception as e:
    timing(f"could not read the runs on {ref} ({e})")
day = r["generated_utc"][:10]
if changed:
    timing(f"{'; '.join(changed)} (since {day})")
open(out, "w").write(r["generated_utc"] + "\n")
print(f"--- {label}: reusing {day}'s numbers for {stem} (same version, runtime, checkpoint, tasks and Mac state)")
PY
    # --resume keeps an earlier attempt's cells; a reused rival has none of this run's.
    rm -f "${RAW}/scale-$1-${stem}".*.json
}

run_engine() { # key label
    local key="$1" label="$2" model name ax par ctx
    model="$("${key}_model" "${stem}" "${id}")"
    [[ -n "${model}" ]] || { echo "--- ${label}: nothing to serve for ${stem}, skipped"; return 0; }
    rival_reused "${key}" "${label}" "${model}" && return 0
    echo "--- ${label}: ${model}"
    if ! name="$(engine_prepare "${key}" "${label}" "${model}")"; then
        if [[ -f "${RAW}/declined-${key}-${stem}" ]]; then
            echo "    ${label} declined ${model} — its own memory guard refused it:" \
                 "$(cat "${RAW}/declined-${key}-${stem}")" >&2
        else
            echo "    ${label} cannot serve ${model} (offline, a failed download, or it would not start) — skipped;" \
                 "see ${RAW}/serve-${key}-${stem}.log" >&2
        fi
        return 0
    fi
    printf -v "M_${key}" '%s' "${model}"; export "M_${key}"
    [[ "${key}" == omlx_* ]] && { printf -v "S_${key}" '%s' "$(omlx_settings "${key}" "${stem}")"; export "S_${key}"; }
    if [[ -f "${RAW}/served-${key}-${stem}" ]]; then
        { read -r "Q_${key}" || true; read -r "R_${key}" || true; } <"${RAW}/served-${key}-${stem}"
        export "Q_${key}" "R_${key}"
    fi
    local evict=()
    [[ "${key}" == ollama && ",${SCENARIOS}," == *",frozen,"* ]] && evict=(--evict-path "${HOME}/.ollama/models/blobs")
    run_ladder "${label}" "${name}" "$("${key}_cmd" "${model}" 0 0)" "$([[ ${key} == mlx_lm ]] && echo mlx-lm || echo vllm)" \
        "${RAW}/exec-${key}-${stem}.json" ${evict[@]+"${evict[@]}"}
    (( SCALING )) || { omlx_clear "${key}"; return 0; }
    cell_model="${name}"; cell_tok="${id}"
    IFS=',' read -r -a axes <<<"${SCALE_AXES}"
    for ax in "${axes[@]}"; do
        par=""; ctx=""; read -r par ctx <<<"$(axis_size "${ax}")"
        [[ -n "${par}" ]] || { echo "--- scaling sweep, ${label}: no axis called ${ax}, skipped"; continue; }
        echo "--- scaling sweep, ${label} ${ax} (${par} at once, context ${ctx})"
        engine_axis_up() { serve_up "${RAW}/serve-${key}-${stem}.log" "$("${key}_ready")" bash -c "exec $("${key}_cmd" "${model}" "${par}" "${ctx}")"; }
        if engine_axis_up; then
            run_scale_cells "${RAW}/scale-${key}-${stem}" engine_axis_up 0 "${ax}"
        else
            echo "    ${label} server never became ready — ${RAW}/serve-${key}-${stem}.log" >&2
        fi
        serve_down
    done
    cell_model=""; cell_tok=""
    omlx_clear "${key}"
}

# ---- summary: one model's rows, or everything ----------------------------
summary() { # [stem]
python3 - "${JSON}" "${1:-}" <<'PY'
import json, statistics, sys
d, only = json.load(open(sys.argv[1])), sys.argv[2]
m = d["machine"]
if not only:
    print(f"{m['chip']} · {m['cores_total']} cores ({m['cores_performance']}P+{m['cores_efficiency']}E) "
          f"· {m['memory_gb']} GB · macOS {m['macos']}")
print(f"{'model':26}{'build':>7}{'MiB':>6}{'frozen':>9}{'cold':>8}{'1st req':>9}{'warm':>8}"
      f"{'TTFT':>8}{'TPOT':>8}{'tok/s':>8}")
def med(reps, scenario, field):
    vals = [r[field] for r in (reps or []) if r.get("scenario") == scenario and r.get(field) is not None]
    return statistics.median(vals) if vals else None
def ms(s):
    return None if s is None else s * 1000
def fmt(v, nd=0):
    return "-" if v is None else f"{v:.{nd}f}"
def cells(e, key, axis):
    return [c for c in (e.get(key) or []) if c["axis"] == axis]
for e in [x for x in d["models"] if x["stem"] == only or not only]:
    f, ladder, w = e["footprint"], e.get("cache_ladder"), e.get("warm_serving") or {}
    mib = round(f["binary_bytes"] / 1048576) if f["binary_bytes"] else None
    print(f"{e['stem']:26}{fmt(f['build_seconds']):>7}{fmt(mib):>6}"
          f"{fmt(med(ladder,'frozen','t_ready_s'), 2):>9}{fmt(med(ladder,'cold','t_ready_s'), 2):>8}"
          f"{fmt(med(ladder,'cold','ttft_from_send_s'), 2):>9}"
          f"{fmt(ms(med(ladder,'warm','ttft_from_send_s'))):>8}"
          f"{fmt(w.get('median_ttft_ms')):>8}{fmt(w.get('median_tpot_ms'), 1):>8}"
          f"{fmt(w.get('output_throughput'), 1):>8}")
    if not e["built"]:
        print("    BUILD FAILED — see the build log in this machine's raw/ directory")
    elif e.get("parity_mlx_lm") is False:
        print(f"    PARITY FAILED vs mlx-lm — not timed; see parity-{e['stem']}.log in raw/")
    elif ladder is None and not w and not e.get("scaling"):
        print("    NO SCRATCHY NUMBERS — the server never served; see the exec and serve logs in raw/")
    elif ladder is None:
        print("    cache ladder unavailable")
    # Every comparison engine the run recorded, in the runner's order.
    rivals = [(x["label"], f"scaling_{x['key']}") for x in d["config"].get("engines", [])
              if x["key"] != "scratchy"] or [("mlx-lm", "scaling_mlx_lm"), ("ollama", "scaling_ollama")]
    conc = sorted(cells(e, "scaling", "conc"), key=lambda c: c["rung"])
    if conc:
        # TPOT at the top rung vs conc<=2: the per-request cost of batching (~1.0 is good).
        top = conc[-1]
        base_tp = next((c["median_tpot_ms"] for c in conc if c["rung"] <= 2), None)
        line = f"    scaling: conc {top['rung']} -> {fmt(top.get('output_throughput'), 1)} tok/s"
        if top.get("median_tpot_ms") and base_tp:
            line += f" · TPOT x{top['median_tpot_ms'] / base_tp:.2f} vs conc<=2"
        print(line)
        for name, key in rivals:
            t = [c for c in cells(e, key, "conc") if c["rung"] == top["rung"]]
            if t and t[0].get("output_throughput"):
                print(f"    scaling {name}: conc {top['rung']} -> {fmt(t[0]['output_throughput'], 1)} tok/s")
    # Text heat maps: scratchy / engine output tok/s per grid cell (>1.00 = scratchy faster).
    # One user count in the text maps: the base one (grid cells carry their own).
    gbase = (e.get("scaling_limits") or {}).get("base_conc") or ((d["config"].get("scaling") or {}).get("base") or {}).get("conc")
    atbase = lambda cs: [c for c in cs if c.get("conc", gbase) == gbase]
    grid = {(c["input_len"], c["output_len"]): c for c in atbase(cells(e, "scaling", "grid"))}
    ins = sorted({k[0] for k in grid}); outs = sorted({k[1] for k in grid})
    for name, key in rivals:
        them = {(c["input_len"], c["output_len"]): c for c in atbase(cells(e, key, "grid"))}
        if not (grid and them):
            continue
        print(f"    grid, scratchy / {name} output tok/s (rows input, cols output):")
        print("      " + "in/out".rjust(8) + "".join(f"{o:>8}" for o in outs))
        for i in ins:
            row = ""
            for o in outs:
                a = grid.get((i, o), {}).get("output_throughput")
                b = them.get((i, o), {}).get("output_throughput")
                row += f"{a / b:>8.2f}" if (a and b) else f"{'-':>8}"
            print("      " + f"{i:>8}" + row)
if not only:
    print("\nfrozen/cold: startup s, launch -> ready (no request). 1st req: s, the cold launch's first"
          "\nrequest, send -> first token. warm: ms, send -> first token, median over unique prompts to a"
          "\nresident server. TTFT/TPOT ms and tok/s: `scr bench serve`, conc 1.")
    print(f"json -> {sys.argv[1]}")
PY
}

# ---- per model --------------------------------------------------------------
for entry in "${MODELS[@]}"; do
    stem="${entry%%=*}"; rest="${entry#*=}"
    id="${rest%%:*}"; quant="${rest#*:}"; [[ "${quant}" == "${rest}" ]] && quant=""
    echo; echo "################ ${stem} ################"
    need=$(model_min_gb "${stem}")
    if (( need && MEM_GB < need )); then
        echo "    skipped: needs ${need} GB, this Mac has ${MEM_GB} GB"
        python3 - "${JSON}" "${stem}" "${id}" "${need}" <<'PY'
import json, sys
js, stem, mid, need = sys.argv[1:5]
d = json.load(open(js))
d.setdefault("skipped_models", []).append(
    {"stem": stem, "model_id": mid, "reason": f"needs {need} GB of memory"})
json.dump(d, open(js, "w"), indent=2)
PY
        continue
    fi
    # Fewer users at once for a model whose KV cache would not fit more.
    BASE_CONC=${SCALE_BASE_CONC}; CONC_LIST=${SCALE_CONC}; cap=$(model_max_conc "${stem}")
    if (( cap )); then
        (( BASE_CONC > cap )) && BASE_CONC=${cap}
        CONC_LIST=$(tr ',' '\n' <<<"${SCALE_CONC}" | awk -v c="${cap}" '$1 <= c' | paste -sd, -)
        [[ -n "${CONC_LIST}" ]] || CONC_LIST=${cap}
        echo "    at most ${cap} users at once: users ${CONC_LIST}, ${BASE_CONC} on the other sweeps"
    fi
    # The grid's user counts: as asked, else 1 and the base count; never past the cap.
    GRID_CONC_LIST=$(tr ',' '\n' <<<"${SCALE_GRID_CONC:-1,${BASE_CONC}}" \
        | awk -v c="${cap:-0}" 'NF && (c == 0 || $1 <= c)' | sort -nu | paste -sd, -)
    [[ -n "${GRID_CONC_LIST}" ]] || GRID_CONC_LIST=${BASE_CONC}

    # metrics: scratchy's /metrics, whose speculative-decoding counters each cell reads (therm_now).
    feats="fetch,serve,metrics,bench-datasets,model/$(model_preset "${stem}")${quant:+,quant/${quant}}"
    build_secs=""; bytes=""; built=1
    if (( ! SKIP_BUILD )) && ! (( RIVALS_ONLY && client_built )); then
        echo "--- build -F ${feats}"
        t0=$(date +%s)
        if cargo build --manifest-path "${METAL}/Cargo.toml" --release -p scratchy-target-metal-cli --features "${feats}" >"${RAW}/build-${stem}.log" 2>&1; then
            build_secs=$(( $(date +%s) - t0 ))
            bytes=$(stat -f%z "${BIN}")
            echo "    ${build_secs}s · $((bytes/1024/1024)) MiB"
            client_built=1
        else
            built=0
            echo "    BUILD FAILED — ${RAW}/build-${stem}.log" >&2
            tail -3 "${RAW}/build-${stem}.log" | sed 's/^/    /' >&2
            (( FAIL_FAST )) && die "--fail-fast: stopping at ${stem}'s build failure"
        fi
    fi
    # The next build overwrites ${BIN}, so each model keeps its own copy.
    model_bin="${RAW}/scr-${stem}"
    (( built )) && cp "${BIN}" "${model_bin}"

    # Every per-model file an earlier run into this directory left, a declined
    # engine's included: a decline is this run's finding, not a sticky one.
    # --resume keeps the scaling cells, the ones it is there to keep (run_cell).
    rm -f "${RAW}"/exec*-"${stem}".json "${RAW}/serve-${stem}.json" "${RAW}"/served-*-"${stem}" "${RAW}"/declined-*-"${stem}" \
        "${RAW}"/reused-*-"${stem}" \
        "${RAW}/serve-${stem}.log"
    (( RESUME )) || rm -f "${RAW}"/scale*-"${stem}".*.json
    cell_model=""; cell_tok=""
    for row in "${ENGINE_ROWS[@]}"; do IFS='|' read -r key _ _ <<<"${row}"; unset "M_${key}" "Q_${key}" "R_${key}"; done

    # The comparison engines only need a working `scr` client, not this model's build.
    if ! { [[ -x "${BIN}" ]] && "${BIN}" bench startup --help 2>/dev/null | grep -q -- '--exec'; }; then
        echo "    no scr with \`bench startup --exec\` — nothing to measure with" >&2
        continue
    fi
    ladder=(--exec --mode server --port "${PORT}"
            --input-len "${INPUT_LEN}" --output-len "${OUTPUT_LEN}" --warm-requests "${WARM_REQUESTS}"
            --ready-timeout-s "${READY_TIMEOUT_S}"
            --remove-path "${HOME}/.cache/scratchy/metal-aligned-weights")
    [[ -n "${EVICT}" ]]    && ladder+=(--evict "${EVICT}")
    [[ -n "${SETTLE_S}" ]] && ladder+=(--settle-s "${SETTLE_S}")
    [[ -n "${SEED}" ]]     && ladder+=(--seed "${SEED}")
    for ep in ${EVICT_PATH[@]+"${EVICT_PATH[@]}"}; do ladder+=(--evict-path "${ep}"); done
    # FROZEN deletes the caches COLD needs settled, and the harness primes only
    # once and never after FROZEN, so the ladder runs as up to three calls:
    # FROZEN alone, a throwaway COLD call to settle the caches, then the rest.
    # The kept calls' runs are joined into one file.
    run_ladder() { # label model child-cmd backend out_json [extra...]
        echo "--- scr bench startup --exec, $1 (${SCENARIOS})"
        local label="$1" model="$2" cmd="$3" backend="$4" out="$5"; shift 5
        local frozen="" rest="" sc parts=()
        for sc in ${SCENARIOS//,/ }; do
            if [[ "${sc}" == frozen ]]; then frozen=frozen; else rest+="${rest:+,}${sc}"; fi
        done
        rm -f "${out}" "${out%.json}".{frozen,rest,prime}.json
        startup() { # scenarios reps out_json [extra...]
            local scs="$1" reps="$2" o="$3"; shift 3
            "${BIN}" bench startup --model "${model}" "${ladder[@]}" --scenarios "${scs}" --reps "${reps}" "$@" \
                --child-cmd "${cmd}" --backend "${backend}" --output-json "${o}"
        }
        show_report() {
            awk '/^ *scenario +mode/{n=0} {l[n++]=$0} END{for(i=(n>6&&!h?n-6:0);i<n;i++)print l[i]} /^ *scenario +mode/{h=1}' \
                | sed 's/^/    /'
        }
        if [[ -n "${frozen}" ]]; then
            startup frozen "${REPS}" "${out%.json}.frozen.json" "$@" 2>&1 | show_report \
                || echo "    ${label} --exec frozen returned non-zero (validity gate, or a real failure); see above" >&2
            parts+=("${out%.json}.frozen.json")
        fi
        if [[ -n "${rest}" ]]; then
            if (( PRIME > 1 )); then
                echo "    priming: $(( PRIME > 2 ? PRIME : 3 )) discarded launches"
                startup cold $(( PRIME > 2 ? PRIME - 2 : 1 )) "${out%.json}.prime.json" "$@" \
                    >>"${RAW}/prime-${label}.log" 2>&1 \
                    || echo "    ${label} priming returned non-zero; see ${RAW}/prime-${label}.log" >&2
            fi
            startup "${rest}" "${REPS}" "${out%.json}.rest.json" "$@" 2>&1 | show_report \
                || echo "    ${label} --exec returned non-zero (validity gate, or a real failure); see above" >&2
            parts+=("${out%.json}.rest.json")
        fi
        python3 - "${out}" ${parts[@]+"${parts[@]}"} <<'PY'
import json, os, statistics, sys
runs = [r for p in sys.argv[2:] if os.path.exists(p) for r in json.load(open(p))]
if runs:
    json.dump(runs, open(sys.argv[1], "w"), indent=2)
# FROZEN and COLD ran as separate harness calls, so the harness's own
# frozen-vs-cold checks never saw both; repeat them here, same rules.
def med(sc, k):
    v = [r[k] for r in runs if r.get("scenario") == sc and r.get(k) is not None]
    return statistics.median(v) if v else None
ff, fc = med("frozen", "major_faults"), med("cold", "major_faults")
tf, tc = med("frozen", "ttft_exec_s"), med("cold", "ttft_exec_s")
if ff is not None and fc is not None:
    print("    frozen vs cold")
    print(f"    - {'PASS' if ff > fc else '**FAIL**'} — FROZEN major faults {ff:.0f} vs COLD {fc:.0f} "
          f"({'eviction took effect' if ff > fc else 'eviction did NOT take effect'})")
    if tf is not None and tc is not None:
        print(f"    - {'PASS' if tf > tc else '**FAIL**'} — FROZEN ttft_exec {tf:.3f}s vs COLD {tc:.3f}s"
              f"{'' if tf > tc else '  (a frozen start should never be faster)'}")
PY
    }

    # ---- parity gate, blocking: a broken dequant path can be fast and wrong,
    # so scratchy and mlx-lm must agree on the same greedy prompts before
    # anything is timed. The gate needs `{prompt}` in both commands, so it is
    # its own CLI-mode call, not part of the server-mode ladder; only its exit
    # code matters. A failure skips every engine for this model: with no
    # scratchy numbers there is nothing to compare against. PARITY gates it:
    # the mlx-lm side reloads the whole checkpoint once per prompt, so a
    # scratchy-only run — the quick form — skips it (see PARITY above).
    parity_ok=1
    if (( built && PARITY )) && [[ -n "${MLX_PYTHON}" ]]; then
        echo "--- parity gate vs mlx-lm (blocking)"
        # The gate only means "same load path" if both sides render the SAME
        # prompt; see mlx_parity_config for where mlx-lm's defaults diverge
        # from the checkpoint template `scr chat` renders.
        pconfig="$(mlx_parity_config "${stem}")"
        if "${BIN}" bench startup --model "${id}" --exec --mode cli --scenarios warm --port "${PORT}" \
                --child-cmd "${model_bin} chat -m ${id} -q {prompt} --max-tokens {output_len} --temperature 0" \
                --backend scratchy \
                --parity-cmd "${MLX_PYTHON} -m mlx_lm.generate --model ${id} --prompt {prompt} --max-tokens {output_len} --temp 0${pconfig:+ --chat-template-config ${pconfig}}" \
                --parity-backend mlx-lm \
                --parity-score-cmd "${MLX_PYTHON} -I ${HERE}/parity_ties.py --model ${id} --prompt {prompt} --tokens {tokens}${pconfig:+ --chat-template-config ${pconfig}}" \
                >"${RAW}/parity-${stem}.log" 2>&1; then
            # One line per prompt (name, OK or TIE, agree n/m chars), whatever the prompts are,
            # and each near-tie token.
            grep -E "^ +[^ ]+ +(OK|TIE) +(agree|every) |^ +token +[0-9]+:|PARITY OK" "${RAW}/parity-${stem}.log" | sed 's/^/    /'
        else
            parity_ok=0
            echo "    PARITY FAILED — not timing ${stem}; ${RAW}/parity-${stem}.log" >&2
            grep -E " (OK|TIE|FAIL) +(agree|every) |^ +token +[0-9]+:| a: | b: |crashed|Error" "${RAW}/parity-${stem}.log" | head -16 | sed 's/^/    /' >&2
            (( FAIL_FAST )) && die "--fail-fast: stopping at ${stem}'s parity-gate failure"
        fi
    elif (( built && ! RIVALS_ONLY )) && [[ -n "${MLX_PYTHON}" ]]; then
        echo "--- parity gate vs mlx-lm: skipped (scratchy alone; --parity forces it)"
    fi

    # ---- scratchy
    if (( built && parity_ok && ! RIVALS_ONLY )); then
        run_ladder scratchy "${id}" \
            "${model_bin} serve ${id} --port ${PORT}${KV_CACHE_DTYPE:+ --kv-cache-dtype ${KV_CACHE_DTYPE}}${SERVE_ARGS:+ ${SERVE_ARGS}}" \
            scratchy "${RAW}/exec-${stem}.json"
        echo "--- scr bench serve (warm steady state, greedy, conc 1)"
        if scratchy_up; then
            "${BIN}" bench serve --base-url "http://127.0.0.1:${PORT}" --model "${id}" \
                --num-prompts "${NUM_PROMPTS}" --input-len "${INPUT_LEN}" --output-len "${OUTPUT_LEN}" \
                --max-concurrency 1 --temperature 0 \
                --seed "$(printf '%s' "${SCALE_SEED_BASE}:${stem}:warm" | cksum | cut -d' ' -f1)" \
                --percentile-metrics ttft,tpot,e2el --metric-percentiles "${PERCENTILES}" \
                --output-json "${RAW}/serve-${stem}.json" --disable-tqdm >>"${RAW}/cells-${stem}.log" 2>&1 \
                && { printf '    '; numbers "${RAW}/serve-${stem}.json"; } \
                || echo "    bench serve failed (see ${RAW}/cells-${stem}.log)" >&2
            serve_down
            # A fresh server per axis, in --scale-axes order, as the rivals get:
            # a failure that ends one axis's sweep (usually out of memory) must
            # not cost scratchy the axes after it while the rivals keep theirs.
            if (( SCALING )); then
                IFS=',' read -r -a scratchy_axes <<<"${SCALE_AXES}"
                for ax in "${scratchy_axes[@]}"; do
                    echo "--- scaling sweep, scratchy ${ax}"
                    if scratchy_up; then
                        cell_scratchy=1   # scratchy's own workloads too (WORKLOADS_SCRATCHY)
                        run_scale_cells "${RAW}/scale-${stem}" scratchy_up 1 "${ax}"
                        cell_scratchy=""
                    else
                        echo "    server never became ready — ${RAW}/serve-${stem}.log" >&2
                    fi
                    serve_down
                done
            fi
        else
            echo "    server never became ready — ${RAW}/serve-${stem}.log" >&2
            serve_down
        fi
    fi

    # ---- comparison engines, in page order; none when the parity gate failed
    if (( parity_ok )); then
        for row in "${ENGINE_ROWS[@]}"; do
            IFS='|' read -r key label binvar <<<"${row}"
            if engine_on "${key}" "${binvar}"; then run_engine "${key}" "${label}"; fi
        done
    fi

    ENGINE_KEYS="$(for row in "${ENGINE_ROWS[@]}"; do echo "${row%%|*}"; done)"; export ENGINE_KEYS
    OFFLINE="${OFFLINE}" BASE_CONC="${BASE_CONC}" CONC_LIST="${CONC_LIST}" GRID_CONC_LIST="${GRID_CONC_LIST}" PARITY="${PARITY}" \
    POWER_LOG="${POWER_LOG}" HERE="${HERE}" \
    python3 - "${JSON}" "${RAW}" "${stem}" "${id}" "${quant}" "${feats}" "${built}" \
              "${build_secs}" "${bytes}" "${parity_ok}" "${MLX_PYTHON}" <<'PY'
import glob, json, os, re, sys
js, raw, stem, mid, quant, feats, built, secs, size, parity_ok, mlx_python = sys.argv[1:12]
env = os.environ
# Each cell's energy, from the power log over the wall clock its requests ran (cell_energy.py).
# Read once a model is done: the sampler has written every second of its cells by then.
sys.path.insert(0, env["HERE"])
import cell_energy
power_rows = cell_energy.read(env["POWER_LOG"]) if os.path.exists(env["POWER_LOG"]) else []
def energy(reps):
    """A cell's energy over all its repeats: the joules and windows of each, summed, then per
    request, token and right answer over the cell's whole. None where any repeat has none."""
    parts = []
    for j in reps:
        if j.get("started_unix_s") is None or j.get("ended_unix_s") is None:
            return None
        e = cell_energy.window(power_rows, float(j["started_unix_s"]), float(j["ended_unix_s"]))
        if e is None:
            return None
        parts.append(e)
    if not parts:
        return None
    total = {k: round(sum(p[k] for p in parts), 2) for k in ("cpu_j", "gpu_j", "ane_j", "soc_j")}
    total |= {"window_s": round(sum(p["window_s"] for p in parts), 3),
              "samples": sum(p["samples"] for p in parts),
              "uncovered_s": round(sum(p.get("uncovered_s", 0.0) for p in parts), 3)}
    whole = {k: sum(j.get(k) or 0 for j in reps) for k in ("completed", "failed", "total_output_tokens")}
    if reps[0].get("accuracy") is not None:
        whole |= {"accuracy": reps[0]["accuracy"], "num_tasks": reps[0].get("num_tasks")}
    return cell_energy.per(whole, total)
# Per-token speed is TPOT, from the server's token count, never ITL: ITL is
# the gap between stream chunks, and once an engine streams several tokens a
# chunk (multi-token prediction, speculative decoding) one gap spans several.
KEEP = ["median_ttft_ms", "median_tpot_ms",
        "median_e2el_ms", "output_throughput", "request_throughput", "request_rate",
        "completed", "failed", "total_output_tokens", "duration", "unstreamed_requests",
        "server_mem_peak_mib", "server_mem_median_mib",
        # A cell the client never finished (--cell-timeout-s), so its requests count as failed.
        "timed_out",
        # A cell whose server answered with almost nothing (run_cell): no measurement.
        "dead_server",
        # The Mac's thermal state around the cell (run_rep): {} where pmset reports no warning, a
        # CPU speed limit where the Mac was throttled. Over repeats, the first's before and the
        # last's after (pooled).
        "thermal",
        # Scratchy's speculative decoding over the cell: draft tokens proposed and accepted, and
        # their ratio (therm_record); absent where the server counted none. Over repeats, summed.
        "spec_decode"]
CELL = re.compile(r"\.(conc|input|output|grid)-(\d+)(?:x(\d+))?(?:@(\d+))?\.json$")
def load(name):
    p = os.path.join(raw, name)
    return json.load(open(p)) if os.path.exists(p) else None
# Every percentile --metric-percentiles asked for (PERCENTILES), so the spread across requests
# reaches the site rather than its middle and its tail alone.
PCT = re.compile(r"p[0-9.]+_(ttft|tpot|e2el)_ms")
def metrics(j):
    return {k: v for k, v in j.items() if k in KEEP or PCT.fullmatch(k)} if j else None
def pct(xs, p):
    """numpy.percentile(method='linear'), as bench serve computes its own."""
    if not xs:
        return None
    xs = sorted(xs); k = (len(xs) - 1) * p / 100; f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)
def requests(reps):
    """Every request of a cell's repeats, from bench serve's --save-detailed: parallel arrays in
    request order, ms. A timing is null where it was never seen: the request failed, or (TTFT
    and TPOT) all its tokens came in one chunk, which bench serve leaves out of them too."""
    out = {k: [] for k in ("rep", "start_s", "ttft_ms", "tpot_ms", "e2el_ms", "output_tokens")}
    for r, j in enumerate(reps):
        starts = j.get("start_times") or [None] * len(j["ttfts"])
        for s0, t, e2, n, ch, err in zip(starts, j["ttfts"], j["latencies"], j["output_lens"], j["chunks"], j["errors"]):
            ok, streamed = not err, not (n > 1 and ch <= 1)
            out["rep"].append(r)
            # When it was sent, seconds from its repeat's start: an open loop's schedule, or a
            # closed loop's bursts, so an arrival's effect can be told from an engine's.
            out["start_s"].append(None if s0 is None else round(s0, 3))
            out["ttft_ms"].append(round(t * 1000, 1) if ok and streamed else None)
            out["tpot_ms"].append(round((e2 - t) * 1000 / (n - 1), 2) if ok and streamed and n > 1 else None)
            out["e2el_ms"].append(round(e2 * 1000, 1) if ok else None)
            out["output_tokens"].append(n)
    return out
def pooled(reps):
    """A cell's figures over every request of all its repeats, as bench serve figures one."""
    if len(reps) == 1 or not all("errors" in j for j in reps):
        return metrics(reps[0])
    m = metrics(reps[0]) | {k: sum(j.get(k) or 0 for j in reps)
                            for k in ("completed", "failed", "total_output_tokens", "duration", "unstreamed_requests")}
    m["output_throughput"] = m["total_output_tokens"] / m["duration"] if m["duration"] else None
    m["request_throughput"] = m["completed"] / m["duration"] if m["duration"] else None
    q = requests(reps)
    for name in ("ttft", "tpot", "e2el"):
        xs = [x for x in q[f"{name}_ms"] if x is not None]
        m[f"median_{name}_ms"] = pct(xs, 50)
        for p in (int(x) for x in env["PERCENTILES"].split(",")):
            m[f"p{p}_{name}_ms"] = pct(xs, p)
    for k in ("timed_out", "dead_server"):
        if any(j.get(k) for j in reps):
            m[k] = True
    # The Mac's thermal state around the whole cell: before its first repeat, after its last.
    if any("thermal" in j for j in reps):
        m["thermal"] = {"before": (reps[0].get("thermal") or {}).get("before"),
                        "after": (reps[-1].get("thermal") or {}).get("after")}
    if all("spec_decode" in j for j in reps):
        drafted = sum(j["spec_decode"]["draft_tokens"] for j in reps)
        accepted = sum(j["spec_decode"]["accepted_tokens"] for j in reps)
        m["spec_decode"] = {"draft_tokens": drafted, "accepted_tokens": accepted,
                            "acceptance": round(accepted / drafted, 4) if drafted > 0 else None}
    return m
grid_users = {int(x) for x in env["GRID_CONC_LIST"].split(",")}
grid_inputs = {int(x) for x in env["SCALE_GRID_INPUT"].split(",") if x}
def scaling(engine):
    cells = []
    for p in sorted(glob.glob(os.path.join(raw, f"scale{engine}-{stem}.*.json"))):
        m = CELL.search(p)
        if not m or not (j := load(os.path.basename(p))):
            continue
        axis, a, b, users = m.groups()
        # The output is shared across runs, so a cell at a users count or prompt this run did not
        # ask for (an earlier run's, at another --scale-grid-conc or -input) is not this run's.
        if axis == "grid" and (int(users or env["BASE_CONC"]) not in grid_users
                               or int(a) not in grid_inputs):
            continue
        where = ({"rung": f"{a}x{b}", "input_len": int(a), "output_len": int(b),
                  "conc": int(users or env["BASE_CONC"])}
                 if axis == "grid" else {"rung": int(a)})
        # Its repeats after the first (run_rep), in order, up to the first missing one.
        reps = [j]
        while len(reps) < int(env["SCALE_REPEATS"]) and (r := load(os.path.basename(p)[:-5] + f".r{len(reps)}.json")):
            reps.append(r)
        cell = {"axis": axis, **where, **pooled(reps), "repeats": len(reps)}
        if (e := energy(reps)) is not None:
            cell["energy"] = e
        if all("errors" in r for r in reps):
            cell["requests"] = requests(reps)
        cells.append(cell)
    return cells or None
# What a dataset cell keeps: the serving metrics, then what a task measures.
TASK_KEEP = KEEP + ["dataset", "task_seed", "num_tasks", "request_rate", "timed_answers",
                    "start_times", "ttfts_ms", "e2els_ms", "prompt_tokens", "tpots_ms", "decode_tokens", "mean_output_tokens", "mean_prompt_tokens", "mean_cached_tokens",
                    "accuracy", "empty_answers", "thinking_answers", "capped_answers",
                    # Task by task, where the dataset names its tasks: so engines can be compared
                    # on the same tasks, and accuracy read by MuSiQue's hops.
                    "task_ids", "task_groups", "task_right", "accuracy_by_group", "task_share"]
TASK_CELL = re.compile(r"\.tasks-([a-z0-9-]+)@(\d+|base)\.json$")
def tasks(engine):
    cells = []
    for p in sorted(glob.glob(os.path.join(raw, f"scale{engine}-{stem}.tasks-*.json"))):
        m = TASK_CELL.search(p)
        if not m or not (j := load(os.path.basename(p))):
            continue
        workload, key = m.groups()
        # A cell's load: "base", the 1-user closed-loop cell the rates are fractions of; with
        # --open-loop, a rate step (1, 2, ...) of TASK_RATE_STEPS; or a users count, stacked (every
        # cell without --open-loop). conc is the step (0 for base) or the users count, so a cell is
        # keyed by workload and load as before.
        step = 0 if key == "base" else int(key)
        kind = "base" if key == "base" else "rate" if env["OPEN_LOOP"] == "1" else "users"
        cell = {"workload": workload, "conc": step, "load": kind,
                **{k: v for k, v in j.items() if k in TASK_KEEP or PCT.fullmatch(k)}}
        if (e := energy([j])) is not None:
            cell["energy"] = e
            # Each request's share of those joules, in the order sent: the summary map's joules
            # a correct answer by prompt length.
            if (joules := cell_energy.per_request(j, power_rows)) is not None:
                cell["task_joules"] = joules
            # Where its requests ran one at a time, each one's joules before and after its first
            # token: prefill and decode energy, measured (cell_energy.per_phase).
            if (phases := cell_energy.per_phase(j, power_rows)) is not None:
                cell["task_prefill_joules"], cell["task_decode_joules"] = phases
        cells.append(cell)
    return cells or None
def spec_decode():
    """What scratchy's server drafted with, from its own startup line: the drafter (dflash2,
    mtp), its repo, and the tokens it drafts a step; or none, and why, where it said; null where
    its log says nothing (a server from before it did, or one that never started)."""
    p = os.path.join(raw, f"serve-{stem}.log")
    if not os.path.exists(p):
        return None
    drafts = off = None
    for line in open(p, errors="replace"):
        if m := re.search(r"spec-decode: \S+ drafts (\d+) tokens a step with (.+?)\.\s*$", line):
            drafts, off = m, None
        elif "spec-decode:" in line and "serving without drafting" in line:
            drafts, off = None, line.split("spec-decode:", 1)[1].strip()
    if drafts:
        source = drafts.group(2)
        repo = source.rsplit(" ", 1)[-1] if " head " in source and "/" in source else None
        kind = "dflash2" if "dflash" in source.lower() else "mtp"
        return {"drafter": kind, "repo": repo, "drafts_per_step": int(drafts.group(1))}
    if off:
        return {"drafter": None, "why": off}
    return None
def parity_ties():
    """From the gate's log: {prompt: [gap, ...]} for each prompt that passed as a near-tie."""
    p = os.path.join(raw, f"parity-{stem}.log")
    # PARITY too: a skipped gate leaves the previous run's log in place (RAW is
    # shared across runs), and parity_ok alone cannot tell stale ties from none.
    if parity_ok != "1" or env.get("PARITY") != "1" or not os.path.exists(p):
        return None
    ties, name = {}, None
    for line in open(p):
        if m := re.match(r"\s+(\S+)\s+(OK|TIE|FAIL)\s+agree ", line):
            name = m.group(1) if m.group(2) == "TIE" else None
        elif name and (m := re.match(r"\s+token\s+\d+:.*?([0-9.]+) logits behind", line)):
            ties.setdefault(name, []).append(float(m.group(1)))
    return ties or None
d = json.load(open(js))
keys = env["ENGINE_KEYS"].split()
engines = {f"cache_ladder_{k}": load(f"exec-{k}-{stem}.json") for k in keys}
engines |= {f"scaling_{k}": scaling(f"-{k}") for k in keys}
engines |= {f"tasks_{k}": tasks(f"-{k}") for k in keys}
def revision(repo):
    """Which version of a Hugging Face repo's files this run used: the snapshot
    already downloaded, else (llama.cpp keeps its own cache) the repo's main at
    run time, which is what it fetches. None offline or when neither answers."""
    hub = os.path.join(env.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    ref = os.path.join(hub, "models--" + repo.replace("/", "--"), "refs", "main")
    if os.path.exists(ref):
        return {"revision": open(ref).read().strip(), "from": "downloaded snapshot"}
    if env.get("OFFLINE") == "1":
        return None
    try:
        import urllib.request
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/main", timeout=10) as r:
            return {"revision": json.load(r)["sha"], "from": "hub main at run time"}
    except Exception:
        return None
def files(k, model):
    if env.get(f"R_{k}"):                       # ollama: the tag's manifest digest
        return {"revision": env[f"R_{k}"], "from": "ollama digest"}
    return revision(model.split(":", 1)[0])     # GGUF engines name repo:file
# An oMLX variant's per-model settings (omlx_settings): what it ran as, beside what it served.
served = {k: {"model": env[f"M_{k}"], "quantization": env.get(f"Q_{k}") or None,
              "files": files(k, env[f"M_{k}"]),
              **({"settings": json.loads(env[f"S_{k}"])} if env.get(f"S_{k}") else {})}
          for k in keys if env.get(f"M_{k}")}
# Engines whose own memory guard refused the model outright (oMLX declining a
# load), with the engine's message; their cells are absent by refusal.
declined = {k: open(os.path.join(raw, f"declined-{k}-{stem}")).read().strip()
            for k in keys if os.path.exists(os.path.join(raw, f"declined-{k}-{stem}"))}
d["models"].append({
    "stem": stem, "model_id": mid, "model_files": revision(mid), "quant": quant or None, "features": feats,
    "built": built == "1",
    # null = gate not run (no mlx-lm, no build, or a scratchy-only run —
    # parity_skipped says which); false = gate failed, nothing timed.
    "parity_mlx_lm": ((parity_ok == "1") if (env.get("PARITY") == "1" and mlx_python and built == "1") else None),
    # Why the gate did not judge this model, where the runner skipped it on
    # purpose; the site's model line renders it next to the null above.
    "parity_skipped": ("scratchy alone in this run; --parity forces the gate"
                       if built == "1" and mlx_python and env.get("PARITY") != "1" else None),
    # The prompts that passed on near-ties, each with its tokens' logit gaps; null for none.
    "parity_ties": parity_ties(),
    # What scratchy's server drafted with (speculative decoding): its drafter, repo and tokens a
    # step, or none and why; each cell keeps its own acceptance ("spec_decode").
    "spec_decode": spec_decode(),
    "footprint": {"build_seconds": int(secs) if secs else None,
                  "binary_bytes": int(size) if size else None,
                  "container_image_bytes": None,
                  "note": "no container image: Metal is not available in Linux containers"},
    "cache_ladder": load(f"exec-{stem}.json"),
    "warm_serving": metrics(load(f"serve-{stem}.json")),
    "scaling": scaling(""),
    # The dataset workloads' cells, per workload and users count (the tasks axis).
    "tasks": tasks(""),
    "engine_models": served,
    # null = no engine declined; else per engine key, why it refused the model.
    "engine_declined": declined or None,
    # null = every selected rival was timed; else per engine key, when the site's run whose
    # numbers this run reuses for it ran (rival_reused).
    "rivals_reused": {k: open(os.path.join(raw, f"reused-{k}-{stem}")).read().strip()
                      for k in keys if os.path.exists(os.path.join(raw, f"reused-{k}-{stem}"))} or None,
    # The shape this model ran at, when a limit made it differ from config.scaling.
    "scaling_limits": None if (env["BASE_CONC"] == env["SCALE_BASE_CONC"] and env["CONC_LIST"] == env["SCALE_CONC"])
                      else {"base_conc": int(env["BASE_CONC"]),
                            "conc": [int(x) for x in env["CONC_LIST"].split(",")],
                            "grid_conc": [int(x) for x in env["GRID_CONC_LIST"].split(",")]},
    **engines,
})
json.dump(d, open(js, "w"), indent=2)
PY
    echo "    recorded"
    summary "${stem}"
done

echo; echo "================================================================"
summary
fold_power
# The run as the site keeps it, one file a model and server (split_run.py), in a folder of its own:
# <run>.tree/<machine>/<model>/<spec>/<server>/<start>-<sha8>.json.gz, to copy into the site
# branch's data/metal/ as it is.
TREE="${JSON%.json}.tree"
if python3 "${HERE}/split_run.py" "${JSON}" "${TREE}/${slug}" >/dev/null; then
    echo "tree -> ${TREE}"
else
    echo "    the site's tree was not written; see split_run.py" >&2
fi

# A model scratchy never served must fail the run, not sit in the table as a
# row of dashes: a preset that matches no checkpoint looks exactly like that.
python3 - "${JSON}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if d["config"].get("rivals_only"):
    sys.exit(0)
bad = [e["stem"] for e in d["models"] if not e["built"]
       or (not e.get("cache_ladder") and not e.get("warm_serving") and not e.get("scaling"))]
if bad:
    why = {e["stem"]: " (parity gate failed)" for e in d["models"] if e.get("parity_mlx_lm") is False}
    print(f"\nFAILED: scratchy produced no numbers for {', '.join(b + why.get(b, '') for b in bad)} "
          "(results still in the json)", file=sys.stderr)
    sys.exit(1)
PY
