# The H100 drivers

Each run is one Kubernetes pod with one H100: `drive.sh` creates it from `pod-template.yml`, copies
a run script and its helpers in, waits for the script's last line, copies the logs and results
out, and deletes the pod, always (also on failure or Ctrl-C).

## What to set

| variable | for | default |
|---|---|---|
| `NAMESPACE` | the namespace the pod runs in | required |
| `KUBE_CONTEXT` | the kubectl context | kubectl's current one |
| `WORKDIR` | where `logs/<pod>/` is written | the current directory |
| `IMAGE` | the pod's image (CUDA 12.8+ devel) | `nvidia/cuda:12.9.1-devel-ubuntu22.04` |
| `NODE_SELECTOR_KEY`, `NODE_SELECTOR_VALUE` | the H100 node pool | `cloud.google.com/gke-accelerator`, `nvidia-h100-80gb` (GKE) |
| `TOLERATION_KEY`, `TOLERATION_VALUE` | the pool's `NoSchedule` taint | `nvidia.com/gpu`, `present` (GKE) |
| `HF_SECRET` | a Kubernetes Secret holding a Hugging Face token under the key `token` (optional: the pinned checkpoints are public) | `hf-token` |
| `REPO_URL` | the git repository the pod clones | required |
| `SHA` (`kernels.sh`, `matrix.sh`; `start.sh` for every scratchy run; `images.sh`), `SHA_A`, `SHA_B` (`e2e.sh`) | full commit SHAs | required |
| `BASE` (`kernels.sh`, `matrix.sh`) | a second SHA whose GPU suite (`kernels.sh`), or whose server's matrix cells (`matrix.sh`, side A), are compared with `SHA`'s | none |
| `FETCH_REFS` | branches to fetch first, when a SHA is not otherwise fetchable | none |
| `BASELINE_COHERENCE` | a local `coherence-scr.json` from an earlier run, whose tokens `e2e.sh` compares against | none |
| `SCRATCHY_IMAGE_REPO` (`start.sh` s1, s2 scratchy; `images.sh`) | where the scratchy runtime images (`Dockerfile`) were pushed, e.g. `quay.io/<you>/scratchy-cuda`; each model's image is `<repo>:<sha8>-<stem>` at `SHA` (`models.sh`'s `scratchy_image`) | required |
| `VLLM_IMAGE` (`start.sh` s1, s2), `VLLM_VERSION`, `VLLM_PIP` (`start.sh` s3, `e2e.sh`) | vLLM's image, the version pip installs, and everything pip installs for it: vLLM plus the nvcc wheels pinned to its torch's CUDA, which move with `VLLM_VERSION` | `models.sh`'s: `vllm/vllm-openai:v<VLLM_VERSION>`, `0.31.0`, `vllm==<VLLM_VERSION> nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88` |
| `DOWNLOADER_IMAGE`, `CUDA_DEVEL_IMAGE` (`start.sh`) | the shared weights downloader (s1, s2), and s3's base | `python:3.12-slim`, `nvidia/cuda:12.9.1-devel-ubuntu22.04` |
| `DRY_RUN` (`start.sh`) | `1`: render the pod and print it through `kubectl --dry-run=client -o yaml`, creating nothing | unset |

A token is never written to a file: the pod reads it from the Secret, as `HF_TOKEN`.

`models.sh` states once what every script serves: each model's pinned checkpoint, revision,
scratchy model feature and pin file (`model_pins`), the context (`CONTEXT`, 8,192 tokens), both
engines' server flags (`SFLAGS`, vLLM's `VFLAGS` at that context, `VBATCH_SFLAGS` for vLLM's
batching server, `MATRIX_SFLAGS`, up to `MATRIX_SEQS` sequences (256, the matrix's top row), for
both engines' matrix servers, and `MATRIX_VFLAGS` for vLLM's, with its tokenizer directory
(`VLLM_TOKENIZER`, made by `vllm_tokenizer`), the two together its whole command line
`MATRIX_VLLM_FLAGS`; `sflags SEQS` and `vflags LIMIT` render them), the bench client's flags
(`bench_args IN OUT CONC`), the matrix's shape (`MATRIX_CONC`, `MATRIX_IN`, `MATRIX_OUT` and
`QUEUED_ROWS_MAX`) with its row rule (`row_runs C L`: whether a server of sequence limit `L` runs
concurrency `C`), its repetitions (`MATRIX_REPS`) and its cell (`MATRIX_WARMUPS` warm-up requests,
then `cell_requests C`), the settings a matrix run records for comparisons against kept vLLM
results (`matrix_key`), and scratchy's runtime image (`scratchy_image`). `chain.sh`, `start.sh`, `images.sh` and `vllm-ref.sh`
source it on the driver; `drive.sh` copies it into the pod, where `e2e.sh`, `nsys.sh`
and `matrix.sh` source it as `/work/models.sh`.

`pod.sh` states once what the pod-side scripts do the same way: the `PATH`, `CUDA_COMPUTE_CAP` and
`SCRATCHY_GPU` exports, `run` (a step and its `EXIT` line), `stop` (the `STOP:` line, then the
script's done marker, `DONE`), GPU hygiene (`gpu_clean`, `gpu_wait_clean`), the server helpers
(`waitready`, `kill_server`, `mem_start`/`mem_stop`, `server_json`, and `server_start`/`server_stop`,
which start a fresh server with all of them around it and end it), the clone (`clone_then`: the
repository and every SHA a script needs; `clone_at SHA [BASE]`: `/root/pr` checked out at `SHA`,
`/root/base` a worktree at `BASE`, each checked), and the setup steps (apt and rustup, each script
naming its own extra packages and components; vLLM's pip in the background, `vllm_pip_start` and
`vllm_pip_wait`; the `huggingface_hub` venv and the checkpoint). `drive.sh` copies it in beside
`models.sh`, and `e2e.sh`, `kernels.sh`, `nsys.sh` and `matrix.sh` source it as `/work/pod.sh`.
`kernels.sh` serves no model, so it does not source `models.sh`.

## The order

```bash
NAMESPACE=… REPO_URL=… SHA=… BASE=… ./drive.sh scratchy-cuda-k kernels.sh -
NAMESPACE=… REPO_URL=… SHA_A=… SHA_B=… ./chain.sh
NAMESPACE=… SHA=… SCRATCHY_IMAGE_REPO=… ./start.sh s1 scratchy 27b 1    # and vllm, s2, s3 (REPO_URL)
SHA=… SCRATCHY_IMAGE_REPO=… ./images.sh
NAMESPACE=… REPO_URL=… SHA=… MODEL=gemma ./drive.sh scratchy-cuda-nsys-gemma nsys.sh pins/gemma-4-26b-a4b-it.txt [IN OUT [host]]
NAMESPACE=… REPO_URL=… SHA=… [BASE=…] MODEL=35b ./drive.sh scratchy-cuda-matrix-35b matrix.sh pins/qwen3.6-35b-a3b.txt [C:IN ...]
NAMESPACE=… REPO_URL=… SHA=… MODEL=27b ./drive.sh scratchy-cuda-smoke-27b matrix.sh pins/qwen3.8-27b.txt smoke C:IN [C:IN ...]
```

1. `kernels.sh`, the GPU suite at `SHA`: the build, the ThunderKittens source check, ptxas over
   every kernel (0 spills), every CUDA test binary built with `nvcc` (and at `BASE`, compared by
   `ab.py`), the FP8 tape tests, and the CLI build, which must link no cuBLAS or cuDNN.
2. `chain.sh`, the end-to-end A/B: `e2e.sh` once per model (`MODEL=27b|35b|gemma`, the checkpoint
   pinned to `pins/`), one pod each, one after another. Both SHAs build in one pod and serve on the
   same GPU, A1, B1, A2, B2; vLLM serves the same checkpoint in the same pod as the reference, twice,
   a fresh server each, with its prefix cache off (`--no-enable-prefix-caching`; scratchy has none).
   `report.py` writes `results/ab.md`. Every timing is a JSON file in `results/`:
   - `ab-<side>-r<n>-<in>-<out>.json`, `vllm-r<n>-<in>-<out>.json`: the latency cells (128 and 2,048
     in, 128 out, 2 warm-ups then 10 requests, concurrency 1), the bench client's own JSON;
   - `france-<tag>.json`: "What is the capital of France?" through `/v1/chat/completions`, streamed,
     temperature 0 sent explicitly, max_tokens 32, 10 requests, on every server; each request's
     TTFT (the client's clock from the request to the first chunk with generated text), its answer
     and whether it holds "Paris";
   - `conc-<tag>-c4.json`, `conc-<tag>-c16.json`: 128 in / 128 out, 10 x c requests, on scratchy's
     B runs (queued at `--max-num-seqs 1`) and on a second vLLM server per run with vLLM's default
     batching (`vllm-batch-r<n>`);
   - `mem-<tag>.csv` and `mem-<tag>.json`: GPU memory used, sampled every 200 ms from before each
     server starts to after it is killed, and its peak; `server-<tag>.json`: its start and ready
     times;
   - `cuda-<side>` and `binary-<side>.json`: each side's built binary, its sha256 and size, what
     the `Dockerfile` copies.
3. `start.sh SCENARIO ENGINE MODEL [REP]`, start time from an empty pod to the first answer, one pod
   per call, for `scratchy` and `vllm`:
   - `s1`, weights on disk: the engine's image; the pinned checkpoint downloaded and sha256-checked
     first into the pod's own `emptyDir`, outside the clock (its time is kept as the `weights`
     phase); the start time is schedule + pull + server init + first answer;
   - `s2`, weights downloaded: the same, with the download inside the clock (creation to answer);
   - `s3`, install: `nvidia/cuda:12.9.1-devel-ubuntu22.04`, then apt, rustup, clone and `cargo build`
     (scratchy at `SHA`) or a venv and `pip install $VLLM_PIP`, then the download, all on
     the clock.

   In `s1` and `s2` both engines take their weights from the same init container
   (`DOWNLOADER_IMAGE` + `hf download`) on the same node-local disk; no claim is mounted. The
   pod's entry script stamps each phase (`date -u +%s.%N`) and talks HTTP through bash's
   `/dev/tcp`, so neither image needs curl. `start.sh` writes `logs/<pod>/start-<scenario>-<engine>-
   <model>.json`: the pod's `creationTimestamp`, its `PodScheduled` time, its events (the engine
   image's pull, and whether it was already present: `image_cached`), scratchy's `commit`, the
   stamps, the phases (schedule, pull, install, weights, server init, first answer), the start
   time, the wall clock, what no phase covers, whether the answer was HTTP 200 and held "Paris",
   and whether scheduling took over 60 s (a node being added: run it again). A start time compares
   at one pull state only: the site pairs a cold pull with a cold one and a cached with a cached,
   so a run whose pull state the other engine lacks needs that engine run again until it has it.

`nsys.sh [IN OUT]`, one model's server profiled with Nsight Systems at `SHA`, for finding where a
latency goes: it builds the `cuda` CLI with `nvcc`, serves the pinned checkpoint under `nsys launch`
(each kernel a CUDA graph replays traced as its own node), sends 2 warm-up requests, and captures
exactly one request of `IN` prompt and `OUT` output tokens (default 2048 1, one prefill) between
`nsys start` and `nsys stop`. It writes `nsys-<model>-<IN>x<OUT>.nsys-rep` (open it in the Nsight
Systems GUI), its per-kernel summary and GPU trace as CSV (`nsys stats`), and the bench client's JSON
for the captured request, and the SQLite export of every event. `host` as a third argument also traces the
OS runtime and samples the CPU, for what the server does on the host around the GPU work. The bench client sends its own test request first, so the capture holds two
identical requests, split at the idle gap in the GPU trace. Its numbers are under the profiler, so its
TTFT is not the page's.

`matrix.sh [C:IN ...]`, one model's concurrency x prompt-length matrix against vLLM, one pod per
model: it builds the `cuda` CLI with `nvcc` at `SHA` (side B, the page's) and, when `BASE` is set,
at `BASE` (side A) in a second worktree, and waits for vLLM's background install, so no pip runs
beside a measured cell. scratchy serves first, a fresh server per repetition (A1, B1, A2, B2 with
`BASE`; B1, B2 without), then vLLM twice; every server starts with `MATRIX_SFLAGS`
(vLLM adds `MATRIX_VFLAGS`: `VFLAGS`, so its context limit is `CONTEXT` and its prefix cache off,
and `--tokenizer VLLM_TOKENIZER`). `VLLM_TOKENIZER` (`/ck/vllm-tokenizer`) is a copy of the
checkpoint's files but its weights whose `tokenizer_config.json` names `TOKENIZER_CLASS`
(`TokenizersBackend`), made once after the download, so vLLM tokenizes with the checkpoint's own
`tokenizer.json`, as scratchy's server and the bench client do, for every model. The class a
checkpoint names can rebuild the tokenizer with a split pattern of its own: transformers'
`Qwen2Tokenizer` splits words at combining marks, and gave the Qwen3.8-27B's random prompts ~5%
more tokens (#1660). Each server's sequence limit `L` comes from the server: scratchy's is
`max_num_seqs` in `GET /server_info?config_format=json` (a server that omits it, or sends `null` or 0, counts as 1,
as every CUDA server before batching runs), vLLM's is its `--max-num-seqs`, which it refuses to
start below. Then, per prompt length (`MATRIX_IN`: 128, 1,024 and `CONTEXT` - `MATRIX_OUT`,
7,936) and concurrency `C` in ascending order (`MATRIX_CONC`: 1, 4, 16, 64, 256), the server runs
the cell when `row_runs C L`: `C <= L`, or `C <= QUEUED_ROWS_MAX` (16). A row above the limit is
queued, and past 16 a queued cell takes hours and measures only the queue. A cell is 2 warm-up
requests, then max(4 x `C`, 40) requests of `MATRIX_OUT` (256) output tokens, each call under
`timeout 3600`, through `bench_args` and B's client for every server. The arguments `C:IN` (each in
the matrix's shape, or `drive.sh` creates no pod and the run never starts) run only those cells, still on both engines twice, for a PR's check (for example `1:1024
16:1024 64:1024`); none runs them all. Its files, all in `results/`, begin `matrix-` or are the
`mem-`, `server-` or `server-info-` record of a `matrix-` tag, so a model's matrix folder merges
with its `e2e.sh` folder:
- `matrix-scr-<a|b>-r<n>-c<C>-<IN>-256.json`, `matrix-vllm-r<n>-c<C>-<IN>-256.json`: one cell, the
  bench client's saved result (its `max_concurrency` is `C`); the site reads side B's and vLLM's;
- `server-info-matrix-scr-<a|b>-r<n>.json`: the raw `/server_info` answer behind each `SEQS` line;
- `mem-<tag>.csv`/`.json` and `server-<tag>.json` per server, as in `e2e.sh`;
- `matrix-gpu-bus.txt`, `matrix-vllm-versions.txt`, `matrix-gpu-hygiene.txt`.

Beside its logs (not in `results/`, which the site reads), every matrix run and smoke writes
`key.json` (`models.sh`'s `matrix_key`): the checkpoint and its revision, a digest of its tokenizer
files, the GPU (name, memory, MIG mode, clock, driver), what pip installs for vLLM, the flags the
matrix's vLLM serves at (`MATRIX_VLLM_FLAGS`, which a smoke records too) and the tokenizer class
its tokenizer directory names (`TOKENIZER_CLASS`, as `vllm_tokenizer_class`), and the client's
flags. A probe that fails (no `nvidia-smi` answer, no `tokenizer*` file) records `null`, and never stops the
run. `vllm-ref.sh` matches on it.

`matrix.sh smoke C:IN [C:IN ...]`, the smoke run, answers one question on the H100 with the least
GPU time, between the CPU checks and a full matrix: one model, `SHA`'s server alone (no `BASE`),
once, at the named cells only, with no vLLM (no pip install, no tokenizer directory, no server).
Each cell runs exactly as in the full run (the same checkpoint, server flags, client, warm-ups,
request count and `row_runs`), so a smoke cell is the same measurement as one repetition of the matrix's. For a
batching change name `1:128 16:128`; add `1:7936` for anything that depends on the context length.
`drive.sh` checks the arguments before it creates the pod (`models.sh`'s `matrix_args`): `smoke`
first, at least one cell, every cell in the matrix's shape, and `BASE` unset; anything else exits 2
with no pod. Its files begin `smoke-` (`smoke-scr-b-r1-c<C>-<IN>-256.json`, `smoke-gpu-bus.txt`,
`smoke-gpu-hygiene.txt`) or are the `mem-`, `server-` or `server-info-` record of the
`smoke-scr-b-r1` tag, so the site's importer reads none of them: a smoke never updates the
published matrix, and vLLM's side of a question needs the full run or a kept reference
(`vllm-ref.sh`, below). Its verdict is the `SMOKE` line; `drive.sh` prints it, then `GPU_HELD`,
after the pod is deleted.

`vllm-ref.sh` compares a scratchy-only run against vLLM results kept from an earlier full matrix
run, on the laptop, from files. vLLM's numbers do not move when only scratchy changes, and
measuring them is about half of a full run's GPU time:

```bash
./vllm-ref.sh keep logs/scratchy-cuda-matrix-35b ~/cuda-refs/35b-<date>    # once, from a full run
./vllm-ref.sh compare ~/cuda-refs/35b-<date> logs/scratchy-cuda-smoke-35b   # each smoke after it
```

- `keep RUN REF` copies `RUN`'s raw `matrix-vllm-` results into the new directory `REF` (never a
  log, `env.sh` or credential), and writes `REF/ref.json`: the source run, its SHA, when vLLM was
  measured (its first request), when it was kept, each file's sha256, the cells it has no file for
  (missing, never zero) and the run's match key. `REF` is named on the command line, is written
  once (an existing `REF` is refused) and may not be under `/tmp` or `$TMPDIR`.
- `compare REF RUN` pairs each side-B cell of `RUN` (a smoke's `smoke-scr-b-`, or a matrix run's
  `matrix-scr-b-`) with `REF`'s cell of the same concurrency, prompt and output length, and prints
  a ratio only when every field of the match key is recorded on both sides, non-empty, and equal.
  Every field `matrix_key` writes is required, so one that neither side recorded is a miss. The key
  is the model, the checkpoint and its revision, the tokenizer files' digest, the GPU and its
  driver, the pod image, what pip installs for vLLM, the client's flags (dataset, seed, sampling,
  request rate), the bench client's source at each run's SHA (`crates/benches` and the tokenizer it
  loads, so a scratchy server-only change keeps the match and a client change loses it), vLLM's
  server flags (a reference's as its servers logged them, `RUN`'s as `key.json` records them) and
  the tokenizer class it reads, and per cell the URL the client sent to (the protocol), its warm-ups and request count. Every one of
  `REF`'s repetitions (`MATRIX_REPS`) must be there, unchanged since kept (sha256), with every
  request completed and none failed, and `RUN`'s repetitions the same. Anything else is `NO COMPARISON` with each reason.
- It starts no pod and no server, and writes nothing the site reads: a miss is answered by a full
  matrix run asked for on purpose. Every comparison names the reference's SHA and date, and says
  it was not measured at `RUN`'s SHA.

What it prints: `KEPT <n> vLLM files of <model> …` and one `MISSING c=<C> in=<IN> r<n>` per absent
file (`keep`); `REFERENCE …` (where and when the vLLM numbers were measured), one
`KEY MISS <field>: …` per run-level key field unrecorded or different, then per cell
`MATCH c=<C> in=<IN> out=<OUT> … output_throughput <scratchy>/<vLLM>=<ratio> median_ttft_ms …
median_tpot_ms …` (each side's mean over its repetitions) or `NO COMPARISON c=<C> in=<IN>
out=<OUT>: <why>; …`, and `COMPARED matched=<m> missed=<x>` (`compare`, which exits 0 only when
every cell matched). A refused argument exits 2.

A run before `key.json` existed records no checkpoint revision, tokenizer, GPU, vLLM install or client
flags, so it can be kept but never matches. The 2026-12-09 runs also served vLLM without
`--tokenizer` (as their serve logs say), so it tokenized the Qwen3.8-27B's prompts with
transformers' own split pattern (#1660), where today's matrix serves it with `MATRIX_VFLAGS`'s
`--tokenizer VLLM_TOKENIZER`: the key reports that as `KEY MISS vLLM tokenizer`, with no exception
for it.
`vllm-ref-test.sh [RUNS]` is the CPU check: synthetic runs for each rule, and, given a folder of real
full matrix runs (`27b`, `35b`, `gemma`), those kept and compared against a smoke at today's settings.

`Dockerfile` builds the scratchy runtime image from that binary: `nvidia/cuda:12.9.1-base-ubuntu22.04`
plus `COPY cuda`, amd64, one image per model (the model is fixed when the binary is compiled).
Each is pushed as `$SCRATCHY_IMAGE_REPO:<sha8>-<stem>`, the tag `start.sh` pulls for that commit.
`images.sh` reads every model's scratchy image and vLLM's image from the registry and writes
`logs/images-<sha8>.json`: the linux/amd64 manifest's layers summed, per model, in the form the site's
`cuda-import --images` reads, with each image's digest and exact bytes beside it.

Either SHA may predate `backends/cuda`: both scripts build the CUDA crates from the root workspace
then.

`accuracy_vs_vllm.py` is the accuracy evidence against vLLM over HTTP (an agreement set and a
teacher-forced score of `testdata/`'s text), run against one server at a time; its docstring has
the usage.

## The log lines

Every step appends to the pod's `/logs/exits.txt`, copied to `logs/<pod>/exits.txt`:

- `EXIT <step> <code> WALL=<s>`: one step, its exit code and wall time (`/logs/<step>.log` holds
  its output);
- `STOP: <why>`: a step the run cannot go on without failed; the script ends there;
- `K_DONE` (`kernels.sh`), `MODEL_DONE` (`e2e.sh`), `NSYS_DONE` (`nsys.sh`), `MATRIX_DONE`
  (`matrix.sh`): the script's last line, which `drive.sh` waits for;
- `SEQS <tag> <L> server_info|unreported|flag` (`matrix.sh`): a server's sequence limit and where it
  came from: scratchy's `/server_info`, a scratchy server that did not report one or
  reported 0 (read as 1), or vLLM's `--max-num-seqs`;
- `CELL <tag> c=<C> in=<IN> out=<OUT> n=<N> tok_s=<…> median_ttft_ms=<…> median_tpot_ms=<…>`
  (`matrix.sh`): one measured cell, from its saved result (`tok_s` is `output_throughput`);
- `NOT RUN <tag> c=<C> in=<IN>: serves <L> sequences at a time; queued rows run up to 16`
  (`matrix.sh`): a cell `row_runs` leaves out;
- `WARN cell <tag> c=<C> in=<IN>: <why>` (`matrix.sh`): a cell whose warm-up or measurement failed,
  timed out, saved no result or saved `failed` above 0; the run goes on. For a cell that left no
  file it is the only record. The site refuses a folder holding a result with failed requests:
  run that model again, or remove the file on purpose;
- `SMOKE PASS cells=<n> elapsed_s=<s>` or `SMOKE FAIL, no CELL line for: <C:IN ...>, cells=<n>
  elapsed_s=<s>` (`matrix.sh smoke`): the
  smoke's verdict, a PASS only when every cell asked for has its `CELL` line (a `NOT RUN` or `WARN`
  cell has none), and the script's seconds from its start; a smoke that stopped first has none, and
  `drive.sh` writes `SMOKE FAIL, no verdict: <its STOP line>` instead;
- `GPU_HELD <s>s <pod>` (`drive.sh`, a smoke only): the seconds from `kubectl apply` to the pod's
  deletion, its scheduling and image pull included, so an upper bound on the GPU time the smoke
  used. A `drive.sh` that exits early (the pod never Ready, the pod gone, Ctrl-C) writes none;
- `TAPE <side> <sha256>|missing` and `TAPES A vs B: equal|differ|not compared` (`e2e.sh`): each
  side's `TAPE_DUMP_ALL` hash from `tape_dump` (`/logs/tape-<side>.log`), and whether they match;
  `CUDA SOURCE A vs B: same|changed`: whether `backends/cuda` outside `scripts/` (the kernels and
  the runtime, which no tape holds) differs between the SHAs;
- `TTFT_MS <ms>` and `KERNEL <share>% total_ns=<ns> n=<count> <name>` (`nsys.sh`): the captured request's TTFT under the profiler, and its 15 kernels with the most GPU time;
- `GATE A vs B tokens identical: <n>/<m> prompts PASS|FAIL` (`e2e.sh`): whether A's and B's
  coherence tokens match, which must PASS when the tapes are equal and the CUDA source the same;
- `FRANCE <tag> mean_ttft_ms=<ms> all_paris=<bool>` (`e2e.sh`): one server's France cell;
- `WARN …` (`e2e.sh`): a vLLM or concurrency cell that failed, or a tape dump that gave no hash
  (`WARN tape-<side>`), which does not stop the run;
- `START_DONE <pod>` (`start.sh`): the record was written; `POD NOT READY` / `POD GONE`: the pod
  never ran its script, or disappeared;
- `POD GONE` (`drive.sh`): the pod disappeared mid-run; `NOT RUN: … already exists`: a pod of that
  name was already there, so nothing ran and nothing was deleted (`start.sh` also prints `NOT RUN`
  for an argument or a variable it needs and lacks).
