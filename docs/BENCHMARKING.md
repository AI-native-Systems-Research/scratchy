# Benchmarking scratchy against other frameworks

Methodology for the head-to-head comparisons, and the metric definitions they
report.

| harness | question | scenarios |
|---|---|---|
| [`scripts/bench_serve_compare.sh`](../scripts/bench_serve_compare.sh) | steady-state serving throughput and latency under load | input × output × concurrency sweep |
| `bench_serve_compare.sh --multi-turn-cells` | how much prefix reuse cuts TTFT on a conversation's later turns | system prompt × turns × concurrency ([multi-turn cells](#multi-turn-prefix-reuse-cells)) |
| `scr bench startup --exec` | how long from `exec` until the user sees a word | frozen / cold / warm cache ladder |
| `scr bench startup` (no `--exec`) | in-process engine construction cost | cold / warm iterations |

## `--exec` vs plain `bench startup` — two different measurements

`scr bench startup` without `--exec` mirrors
[vLLM's `bench startup`](https://docs.vllm.ai/en/latest/cli/bench/startup/) down to
`--num-iters-cold` / `--num-iters-warmup` / `--num-iters-warm`. The two modes are
not interchangeable:

| | plain `bench startup` | `bench startup --exec` |
|---|---|---|
| timed region | `LLMBuilder::build()`, in-process (`crates/benches/src/startup.rs`) | `exec` → first content byte of the first token |
| process | one process, N engine constructions | fresh `fork`/`exec` per measurement |
| generates tokens | no — never sends a request, so **there is no TTFT to report** | yes; the clock stops on the first token byte |
| what "cold" means | a fresh engine object; the HF cache is explicitly *not* wiped and the page cache is untouched | the FROZEN/COLD rungs below, with the eviction *verified* |
| sees `exec`, dyld, first-touch faults | no, by construction | yes — these dominate a real first launch |
| other frameworks | no; it constructs scratchy's own `LLM` | yes, via `--child-cmd` |

They are complementary. Plain `bench startup` is the cheap, repeatable way to
watch engine-init cost for regressions — no sudo, no second framework,
percentiles over iterations in one process. `--exec` is what a *user-perceived*
or *cross-framework* claim requires.

**Do not put their numbers in the same table.** Plain `bench startup` will always
look faster, for the uninteresting reason that it is measuring less.

---

## 1. The cache ladder

"Cold start" is not one thing — it is a stack of caches, each independently warm.
Naming a single "cold" number without saying which were populated is how startup
benchmarks become unfalsifiable. So the ladder is explicit:

| surface | FROZEN | COLD | WARM |
|---|---|---|---|
| OS page cache (weights, binary, dylibs) | evicted | warm | warm |
| derived on-disk caches (`--remove-path`) | **removed** | present | present |
| checkpoint on disk | present | present | present |
| process | fresh `exec` | fresh `exec` | resident, ≥1 request served |
| pipelines / KV pool / warmup | rebuilt | rebuilt | done |

- **FROZEN** — first run ever on this machine, short of downloading weights.
- **COLD** — the honest everyday case: you ran it before, the machine has been
  busy but not enough to evict the weights, and you launch again.
- **WARM** — a server already up and serving. Isolates request latency from all
  startup cost.

COLD and WARM say "you ran this before", so when nothing has run yet the harness
performs **one throwaway priming launch** and discards it. Without that, the
first repetition of a fresh run measures FROZEN while being labelled COLD — on a
Metal run before priming existed, COLD rep 0 took 7.935 s with ~31,570 major
faults and rep 1 took 1.218 s with ~0, and the rung's median averaged the two. A
FROZEN repetition earlier in the list already populates the caches, so priming is
skipped in that case.

### Eviction is platform-specific, and one obvious choice is wrong

`--evict purge` (macOS) drops the whole unified buffer cache. It is symmetric: it
evicts CPython and a framework's dylibs exactly as it evicts the scratchy binary,
which is what makes a cross-framework FROZEN fair. **`purge` requires root**, so
it runs as `sudo -n purge` — cache the credential with `sudo -v` before starting.
The `-n` is deliberate: a benchmark must not block on a password prompt partway
through, and a FROZEN run is checked for the credential up front rather than
failing after it has already disturbed the cache state it needed.

`--evict fadvise` (Linux) calls `posix_fadvise(POSIX_FADV_DONTNEED)` over
`--evict-path`. It is deliberately **not** `drop_caches`: that file is not
namespaced, so writing it from a container evicts the *host's* entire page cache
and perturbs every other workload on a shared node. fadvise is unprivileged and
surgical, and read-only mmap'd weight shards are exactly the clean-page case
where `DONTNEED` is reliable. It needs `--evict-path`, and says so rather than
silently evicting nothing.

`--evict none` leaves the page cache alone; FROZEN then collapses toward COLD.

## 2. Metrics

One external stopwatch, held by the benchmark process, with **the same code for
every backend**. That single shared implementation is the fairness guarantee:
nothing is self-reported.

- **`ttft_exec`** — seconds from `exec` to the first token byte. The headline.
  Spans process init, weight load, pipeline compile, KV allocation, warmup,
  prefill and the first sample as one measured span, because that is what a user
  experiences.
- **`t_ready`** — `exec` until `GET /v1/models` answers 200. Splits `ttft_exec`
  into "getting ready" and "doing the work". Note this is an HTTP 200, not a TCP
  accept: a listener can bind before the model is resident.
  `--poll-interval-ms` (default 20) is the only quantization and is reported
  alongside.
- **`TTFT`** — first token measured from **request send** against a running
  server: TTFT in the usual sense, and the startup-independent half of
  `ttft_exec`.
- **`tpot`** — per-token decode interval over N−1 intervals, matching
  `crates/benches/src/serve.rs`. `decode tok/s` is `1000/tpot`. N is the
  server's own token count (`usage.completion_tokens`), never the number of
  stream chunks, so TPOT holds when a chunk carries several tokens, as it does
  under multi-token prediction or speculative decoding. ITL, the gap between
  chunks, does not: one gap then spans several tokens, so it reads slow. The
  Metal matrix neither asks `bench serve` for ITL nor keeps it.
  - `bench serve` keeps ITL per chunk, one rule for every engine, and reports
    beside it how many tokens a chunk carried: `median_tokens_per_chunk`, and
    `multi_token_chunk_requests`, the requests averaging over 1.5. ITL reads per
    token only where a chunk is one token. A chunk count can't tell speculative
    decoding from a server holding tokens back.
  - `--save-detailed` adds every request's own figures to the results JSON, in
    `vllm bench serve --save-detailed`'s layout: `input_lens`, `output_lens`,
    `ttfts`, `itls`, `latencies`, `start_times`, `generated_texts` and `errors`,
    parallel arrays in seconds. It also adds `chunks`, which vLLM doesn't keep,
    so an odd aggregate can be checked afterwards.
- **`peak_rss`** / **`major_faults`** — the child's own `ru_maxrss` /
  `ru_majflt`, read via `wait4(2)` when it is reaped, same call for every
  backend. It has to be `wait4` rather than `getrusage(RUSAGE_CHILDREN)`: the
  latter's `ru_maxrss` is a high-water mark over *every* child the process has
  reaped, so per-repetition figures silently break after the first one — a Metal
  run reported a live WARM server at 1 MiB because an earlier COLD repetition had
  already pushed the mark to ~270 MiB.
- **`evicted`** — KiB that left the page cache when a FROZEN repetition's
  eviction ran, from `/proc/meminfo` `Cached` sampled either side of it.
- **`power`** — whole-run energy, from the workspace's own
  [`scratchy-power-sampler`](../crates/targets/metal/power-sampler) binary: Apple's
  IOReport energy counters (no root, no third-party tool),
  sampled at 10 Hz (every 100 ms) from before the first build to after the last
  server is down, so the number covers everything the run cost — the same window
  for every engine. Reported per rail (`cpu_j`, `gpu_j`, `ane_j`) and as their
  sum (`soc_j`, `soc_wh`, `soc_avg_w`, `soc_peak_w`): CPU + GPU + ANE, the
  rails every reader has. DRAM and display are not in it. 100 ms because a
  request's prefill and decode each last about a second: a 1 s sample straddles
  them, and a 10 ms one often reads zero on an idle GPU (one counter step).
- **`task_joules`, `task_prefill_joules`, `task_decode_joules`** — a task cell's
  energy request by request (`scripts/cell_energy.py`): each 100 ms sample's
  joules shared among the requests in flight over it, by the time each was in
  flight in it. Where no two requests were in flight at once (a 1-user cell),
  each request's joules also split at its first token into prefill and decode
  joules: measured, since every joule a sample holds is one request's one phase.
  Where requests overlap, a step's energy is its whole batch's (one request's
  prompt tokens beside another's decode tokens), which no counter splits, so
  there is no phase split, rather than a share by tokens or time.
- **`decode_tokens`** — each request's tokens after its first: what its TPOT
  divides its decode time by (`bench serve`'s one `task_decode`), so its decode
  joules read per token over the same tokens. On macOS 27 it reads
  the CLPC counters (cumulative nJ, per-chip-driver ids), because there the
  "Energy Model" group's `CPU Energy` channel reads 0 under load; on every
  other release it reads the "Energy Model" group's `CPU Energy`, `GPU Energy`
  and `ANE` channels by name. A rail with no live channel stops the sampler,
  and the run, instead of reporting zeros.

### Proving the eviction happened

A FROZEN number is worthless unless the eviction demonstrably took effect, so the
run asserts it and exits non-zero on failure. **Where `evicted` is available it is
the evidence, and `major_faults` is not gated on.** That ordering is deliberate:

`ru_majflt` only counts faults on *memory-mapped* pages, and on Linux readahead
plus fault-around will satisfy a sequential scan of a fully-evicted mmap'd file
from within a single major fault. Measured on a Linux H100 node: a `Cached` drop of
511,560 kB for a 512,000 kB file — a 99.9% eviction — produced `majflt=1`, against
`majflt=0` warm. Gating on `1 > 0` would be gating on noise, and tightening the
threshold instead would reject correctly-evicted Linux runs.

On macOS there is no `/proc/meminfo`, so the fault delta carries the argument —
and there it is strong, because `purge` drops everything and a real loader's
access pattern defeats readahead: 11,426 faults against 0 on a real checkpoint.
`read()`-based children never produce major faults at all, whatever the cache
state, so a FROZEN rung measured with `cat`/`dd`/`wc` is not measuring anything.

Cells are reported as `median (p10–p90) ×reps`, never a bare mean — a mean hid a
bimodal ITL distribution in this repo for a week
(`crates/cli/scr/src/commands/chat.rs`).

## 3. Fairness rules

1. **Unique prompt per request.** A shared prefix lets a prefix cache serve the
   repeat and TTFT collapses. Prompts are seeded: identical across backends,
   unique per rep. This is not hypothetical — a `bench serve` run against a
   shared-prefix dataset reported a 98% prefix-cache hit rate, which inflated
   throughput 1.84× and understated TTFT 11× before it was caught. Pass
   `--no-prefix-caching` to the server under test as well. `scr bench serve`
   sends its pre-flight and warmup requests throwaway prompts from a seed
   disjoint from `--seed`, for every dataset, so no measured prompt is cached
   before it is timed.

   **Exception: [multi-turn cells](#multi-turn-prefix-reuse-cells).** There
   the reuse *is* the measurement, so prefix caching stays **on** for every
   backend (`scratchy-nocache` is the deliberate baseline). Sharing is still
   confined: a request repeats only its own conversation's earlier turns, plus
   the one system prompt every conversation shares; pre-flight and warmups use
   disjoint throwaway conversations with a system prompt of their own. The
   backends do not reuse at the same granularity, and the published numbers
   must say so:

   - **scratchy** reuses whole 16-token KV blocks. On recurrent hybrids
     (Gated-DeltaNet: Qwen3.5/3.6; Mamba-2: Nemotron-H) a hit can resume only
     from a recurrent-state snapshot, taken at `floor((N-8)/16)*16` of an
     earlier N-token prompt — up to ~23 tokens short of the shared prefix.
   - **mlx-lm** reuses through its own prompt cache, on its own rules. Read
     the `cached_tokens` it reports rather than assuming it matches scratchy.
2. **Pin the sampling params.** Every request is greedy (`temperature 0`).
   Leaving temperature *unset* is the trap: the field is omitted, each **server**
   applies its own default, and the backends get timed on different sampling
   paths. Measured on scratchy:

   | | TTFT p50 | TPOT p50 |
   |---|---|---|
   | `temperature 0` (argmax) | 44.3 ms | 12.96 ms |
   | `temperature 1.0` | 47.0 ms | 15.81 ms |
   | unset (server default) | 71.2 ms | 15.81 ms |

   That spread is larger than most differences anyone would report, and it is
   pure measurement artifact. Greedy also matches what the parity gate verifies,
   so what is timed is what was checked.
3. **Parity gate, blocking** (`--parity-cmd`). A broken dequant path can be
   *fast*, so timing a wrong computation is worse than not timing at all. The
   gate enforces exact agreement on short high-confidence prompts and does not
   gate on drift deep inside open-ended generations: greedy argmax legitimately
   splits at near-ties between two kernel stacks. For real numerical fidelity
   work use the golden-reference tooling (`scripts/generate_mlx_goldens.py`,
   `tools/vision_parity/`) instead. The gate only means "same load path" if
   both sides render the *same* prompt: `scr chat` follows the checkpoint
   template's declared defaults, while `mlx_lm.generate` forces
   `enable_thinking` on for any vocab with think tokens — gemma-4's template
   defaults it off and prefills an empty thought channel — so the matrix gives
   the mlx-lm side a per-model `--chat-template-config`
   (`mlx_parity_config` in `scripts/bench_metal_matrix.sh`) wherever the two
   disagree. The two sides also run **different KV caches by design** on
   metal: scratchy's build carries TurboQuant 4-bit KV, the reference fp16.
   That difference is real quantization noise, not a load-path error — on
   GLM-4.5-Air-3bit it flips a 0.25-logit near-tie inside the model's own
   thought preamble (a no-TurboQuant build is byte-identical to mlx-lm on the
   same 40 tokens), so that model gates on prompts chosen so the noise cannot
   reach the argmax: its set swaps the count prompt, whose procedural
   preamble ties at 0.0–0.5 logits at 3 bits, for a third short factual one
   with a 1.25-logit minimum margin (`parity_prompts` in
   `crates/benches/src/startup_exec/mod.rs`).

   The gate runs where its verdict guards a comparison: any run timing a
   comparison engine (every full run, one that reuses a rival's earlier
   numbers too), or `--parity` forcing it (the smoke run's setup check). A scratchy-only quick run skips it — the mlx-lm side
   reloads the whole checkpoint once per gate prompt, which on the large
   models can outlast the run itself — and records `parity_mlx_lm: null`
   with `parity_skipped` saying why.

   Some models tie on every prompt: gpt-oss and Nemotron-3 think before they
   answer, and their thought opens on near-ties of 0.0–0.75 logits whatever
   the question. For them no prompt choice helps, so where the two answers'
   text differs the gate asks the reference to judge (`--parity-score-cmd`,
   `scripts/parity_ties.py`): mlx-lm runs one forward over the prompt and
   scratchy's own answer token ids, teacher-forced, and scores the whole
   answer as its mean log-probability per token, next to mlx-lm's own greedy
   answer of the same length. A prompt passes when scratchy's answer scores
   within `SCORE_NATS` (0.5) nats a token of the reference's. A correct
   stack that broke a near-tie differently writes text the reference finds
   about as likely as its own; a wrong computation writes text it finds far
   less likely at nearly every token. On granite-4.2-3b's count answer (base
   M5) the reference's own answer scores -0.079 a token, scratchy's under
   TurboQuant 4-bit KV -0.141 — 0.06 below, though one of its thought
   tokens sits 1.5 logits behind the reference's top, which the earlier
   per-token bar (1.0 logits, at most 4 such tokens) failed although a
   no-TurboQuant build matches mlx-lm byte for byte — and the same answer
   with its ids shifted by one -12.17, 12.1 below. Judging the whole answer
   keeps one drifted near-tie from failing an exact load path, and still
   fails a defect by a factor of twenty. Each token where the two part is
   still printed, with its logit gap, and the run records them as
   `parity_ties`; the page says the model matched up to near-ties.
   Where no token differs at all, scratchy's answer is the reference's own
   greedy answer and the prompt passes as `OK`: the text differs only in how
   the two print it (mlx_lm.generate shows gpt-oss's `<|channel|>` tokens,
   `scr chat` drops them).
4. **Same weights, matching preset.** scratchy must be built with the preset
   matching the checkpoint's `config.json`.
5. **One model resident at a time**, and `HF_HUB_OFFLINE=1` for both — left
   online, some frameworks make a hub round trip per launch and network jitter
   lands inside the measurement.
6. **A settle delay before WARM** (`--settle-s`), so lazy post-ready
   initialization does not land in the steady-state sample.

## 4. Known asymmetries — disclose, do not hide

These favour one side or the other and must travel with any published number.

- **scratchy compiles the model at build time.** `#[forward]` expands the whole
  forward pass during `cargo build`, so work other engines do at runtime is
  already in the binary. A real engineering advantage, and also why startup
  numbers flatter scratchy. The build cost is a one-off; record it as a footnote
  rather than folding it into a scenario.
- **Derived on-disk caches have no cross-framework equivalent.** scratchy can
  keep an aligned-weights sidecar; `--remove-path` puts it on the FROZEN rung so
  it is neither charged per launch nor hidden. Measured caveat: for
  `Llama-3.2-3B-Instruct-4bit` the sidecar is neither needed nor rebuilt —
  scratchy writes it only from the realign-*copy* path
  (`crates/targets/metal/src/metal_allocator.rs`) and that checkpoint loads
  648/648 tensors zero-copy from the HF mmap. For that model FROZEN→COLD is a
  page-cache delta only. It is *not* inert for checkpoints needing realignment
  (the code cites Qwen3.5-35B at 18.99 GiB). **Re-check per model.**
- **KV-cache dtype is not matched by default.** A default metal build stores
  KV as TurboQuant codes (3-bit for the Llama family, 4-bit otherwise; the
  `turboquant` feature) while mlx-lm uses an uncompressed cache — a *quality*
  difference as well as a perf one. It is fixed at build time, so match it with
  a build without the feature, not a runtime flag. The Metal matrix runs oMLX
  both ways for this reason: **oMLX TurboQuant** (4-bit KV, set per model in
  its `model_settings.json`) is the like-for-like rival for a default
  scratchy build, and **oMLX** as shipped (FP16 KV) the like-for-like one for
  mlx-lm.
- **oMLX is the Metal matrix's default rival, at its own defaults,** from
  jundot/omlx 0.7.3, the first release that takes `ignore_eos`: see "Not every
  engine answers to length". Its own
  caching stays on (the SSD cache kept in the run's output, a fresh one per
  variant, so nothing carries between runs), because `--no-cache` drops it to
  plain mlx-lm batching. Its memory guard stays at its default tier and
  rejects a prompt it estimates will not fit. The guard is not raised:
  requests it refuses inside a cell count as failed (‡ on the page, and the
  cell's numbers cover only the rest), and a cell it refuses outright has no
  numbers. The guard can also refuse the *model* itself, before any weights
  move: each load is planned against a dynamic ceiling derived from
  system-reclaimable memory minus a reserve — not the Metal cap, so raising
  `iogpu.wired_limit_mb` does not move it — and a model near the size of the
  Mac's memory is admitted only on a near-idle machine. Measured on
  GLM-4.5-Air-3bit (45.75 GB) on a 64 GB M5 Max with normal residents: HTTP
  507, "does not fit under the dynamic memory ceiling" (43.2 GB at the
  time). A refusal like that is not a cell failure: preparing the engine
  sends one tiny request first, and a refusal is recorded as
  `engine_declined` with the engine's own message and that engine's cells
  skipped for the model — the page says "Declined before serving" instead of
  ‡'d cells that never ran. `--engines all` adds mlx-lm,
  vllm-metal, ollama, llama.cpp, mistral.rs and Splash.
- **Splash runs on the Qwen models only, and only when asked.** It is not one
  of a full run's defaults: `--engines all` times it, or naming it. Inco AI's
  engine serves the Qwen family and nothing else in the matrix, so such a run
  times it on those and leaves its column empty elsewhere. It runs as it ships: with the DFlash
  draft model it pairs with each checkpoint (it has no switch to turn the
  draft off), its INT8 KV and its own batching, the way a user gets it. Its
  speed with one user is speculative decoding's, as scratchy's is with an
  MTP head; TPOT, from the server's token count, covers both the same way.
- **Not every engine serves the same files.** oMLX, mlx-lm, vllm-metal and Splash load
  the same mlx-community checkpoint as scratchy; ollama's `-mlx` tags are
  ollama's own MLX builds (`gemma4:26b-mlx` is NVFP4, not 4-bit affine); llama.cpp
  and mistral.rs run a Q4_K_M GGUF. The run records each engine's quantization
  and file revision, and the page names them on its row.
- **Not every engine answers to length.** `bench serve` asks every engine to
  ignore EOS (`ignore_eos: true`), so each request decodes its full
  `--output-len`. scratchy does.
  - oMLX releases before 0.7.3 take no `ignore_eos` over HTTP. Their own flag of
    that name, added in oMLX 2026-10-21 (#4687 there), is internal to their admin
    benchmark, so their answers stop at EOS: on the M1 Max run in #479,
    qwen3.6-35b-a3b's oMLX cells delivered 62–64% of the tokens asked for. 0.7.3
    takes it (jundot/omlx#4978), and the matrix runs that release; published runs
    on an earlier oMLX still stop at EOS.
  - From 0.7.3, oMLX sends its prefill keepalive as an ordinary chunk of the request
    (jundot/omlx#4797), at once and while it prefills, so the matrix runs oMLX with
    `--sse-keepalive-mode comment` (#1056): a completions keepalive (empty `text`)
    looks like oMLX's text-stripped gpt-oss reasoning, which is a token, so it is sent
    as an SSE comment, which `bench serve` skips. A chat stream also opens with a chunk
    that only names its role, before prefill, whatever the keepalive mode: `bench serve`
    does not count it as a token (#1051). Before them, every 0.7.3 cell's TTFT read a
    few ms, and its TPOT took in the prefill.
  - ollama ignores `ignore_eos` too, and mlx-lm sometimes stops short.
  - Such a cell measures less decode than its label says, over shorter answers
    with smaller KV, which flatters tok/s. So the page marks every number from a
    live cell under 99% of its asked-for answer tokens with §, and says what
    share it delivered.
- **Prefix caching differs by engine and model**, so `bench serve` warms up
  and checks connectivity with prompts outside the measured set: replaying a
  measured prompt let an engine with a prefix cache serve it as a full hit
  (#344). scratchy turns prefix caching off for Gated-DeltaNet hybrids
  (Qwen3.5/3.6), as vLLM does.
- **Process shape differs.** scratchy is one static binary; mlx-lm is a CPython
  interpreter plus imports. FROZEN evicts both, which is the real-world cost, but
  it is not a like-for-like measurement of model loading alone.
- **Weight download is out of scope.** The checkpoint is on disk in all three
  scenarios.
- **An agentic workload adds asymmetries of its own**, and resolves the
  quantization rungs to concrete per-engine artifacts: see
  [`CLAUDE_CODE_BENCH.md`](CLAUDE_CODE_BENCH.md), which carries the Claude Code
  comparison's pins, disclosures and blocked cells. Its method is promoted into
  this file as a §7 once that epic's phase 5 lands. The trace replay adds one
  of its own
  ([What the replay enforces](CLAUDE_CODE_BENCH.md#what-the-replay-enforces-lane-a)):
  it sends a session's overlapping requests one at a time. It clears both
  engines' prefix caches before every pass, but differently: scratchy has a
  reset endpoint, while ollama has to unload and reload the model.

## 5. Running it

Any backend is named by `--child-cmd`, using the same shell-words convention as
`scr sweep --serve-cmd`, so nothing here is scratchy-specific.

```bash
# scratchy, cold + warm, 3 reps each
scr bench startup --exec -m "$MODEL" \
    --child-cmd "scr serve $MODEL --port 8731 --no-prefix-caching" \
    --scenarios cold,warm --reps 3 --output-json out/scratchy.json

# the same measurement against vLLM — no new code, just a different child
scr bench startup --exec -m "$MODEL" \
    --child-cmd "python -m vllm.entrypoints.openai.api_server --model $MODEL --port 8731 --no-enable-prefix-caching" \
    --scenarios cold,warm --reps 3 --output-json out/vllm.json

# FROZEN on Linux: evict the weights and the binary, and prove it happened
scr bench startup --exec -m "$MODEL" \
    --child-cmd "scr serve $MODEL --port 8731" \
    --scenarios frozen,cold --reps 3 \
    --evict fadvise \
    --evict-path "$HF_HOME/hub/models--org--name/snapshots" \
    --evict-path target/release/scr

# FROZEN on macOS: `sudo -v` first, or the up-front check refuses to start
sudo -v
scr bench startup --exec -m "$MODEL" \
    --child-cmd "target/release/scr serve $MODEL --port 8731 --no-prefix-caching" \
    --scenarios frozen,cold --reps 2 --evict purge

# CLI mode needs {prompt}; add a blocking parity gate against mlx-lm.
# Thinking models: pin mlx-lm to the checkpoint template's own default
# (scr chat renders it; mlx_lm.generate turns thinking on) — e.g. gemma-4
# needs --chat-template-config '{"enable_thinking":false}'.
sudo -v
scr bench startup --exec -m "$MODEL" --mode cli \
    --child-cmd "target/release/scr chat -m $MODEL -q {prompt} --max-tokens {output_len}" \
    --parity-cmd "python -m mlx_lm.generate --model $MODEL --prompt {prompt} --max-tokens {output_len}" \
    --scenarios frozen,cold --evict purge
```

A run whose validity checks fail prints them and exits non-zero. That is
intentional: a FROZEN rep that faulted no more than COLD did not measure a frozen
start, and reporting it would be worse than reporting nothing.

### Dataset cells: open loop at fixed rates (`--open-loop`)

By default the matrix's real-dataset cells (`--scale-axes tasks`, its default sweep) are sent
**stacked**, at 1, 2 and 4 users: each user sends its next request the moment its last answer
returns. With `--open-loop`, the matrix times each engine **open loop** instead: requests arrive
on a Poisson schedule (`bench serve --request-rate R`, gamma inter-arrivals with
`--burstiness 1`), at rates set before the run, the same for every engine. The run file records
which (`config.scaling.open_loop`).

Why it's there: stacked users fall into lockstep. An engine that batches its users finishes them
together and gets them back as a burst every round, so one prompt prefills alone and the rest
queue behind it. Its TTFT then measures the loop's synchronization, not its prefill: on a base M5
the closed-loop grid read scratchy 0.70× to 0.81× of oMLX at 4 users and short prompts, though
scratchy is 1.24× to 2.6× faster to its first token at 1 user on every model.

**The rule, per model and workload, with `--open-loop`:**
- **Base rate:** scratchy's own 1-user closed-loop request rate on that model and workload, a
  `base` cell measured first: completed requests over its duration. Measured on scratchy alone,
  and read by every other engine.
- **Rates:** fractions of the base rate, `TASK_RATE_STEPS`: 0.5 and 1 in a quick run, 0.25, 0.5,
  0.75 and 1 with `--full`. The same absolute rates on every engine, so engines are compared at
  the same offered load. An engine that cannot keep up shows it as rising TTFT and queueing, which
  is the comparison.
- **Cap:** `--max-concurrency` is the grid's largest users count. It bounds in-flight requests;
  it does not set the load.
- **A conversation** (`sharegpt-multi-turn`) arrives as one unit: its start is on the schedule,
  its turns follow one another, each after the last has answered.

**Comparable answers:** a timed cell forces every answer to its task's length
(`bench serve --timed-answers`: `ignore_eos`), the same on every engine: a conversation turn's
recorded reply, a shared-prefix question's 32. Answers ending on their own are each engine's own
length, so their total time is not like for like, and accuracy is not scored on timed cells.

**MuSiQue's cells answer on their own and are graded**, every one, at every users count, the
same way. An engine's answer is its own length, and whether it was right is its accuracy: an
engine that answers right in fewer tokens has done the useful work sooner, and one whose short
answer is wrong shows it in its accuracy. So two engines' end-to-end times and energy a request
compare at any answer length, and energy a right answer is what an answer's useful work cost.
Forcing MuSiQue's answers to 64 tokens broke two things:

- **The padding was what got timed** (#1208). A real MuSiQue answer is about 6 to 12 tokens, so
  most of each forced answer was text past where the model would have stopped. An engine that
  drafts tokens ahead (scratchy's MTP heads, Splash's DFlash draft) guesses that text far worse
  than the answer itself: on qwen3.6-35b-a3b at 1 user, 76% of its drafts were accepted inside
  the answer and 23% past it. So TPOT measured the padding, and made drafting look slower than
  decoding without it, when on the real answers it is faster (3.5 against 4.6 ms a token).
- **The users fell into rounds** (#994). Answers all one length end the requests that decoded
  together on one step, so a closed loop's users came back together and stayed that way for the
  whole cell. A request's TTFT was then its place in its round, not the engine's prefill. On
  llama-3.2-1b at 4 users, 48 tasks, 25 of 47 requests started within 30 ms of the one before,
  and TTFT by place in the round ran 394, 786, 804 and 1200 ms (median 804). Answering on their
  own, the same tasks' answers ran 22 tokens on average, 11 of 47 requests started that close
  (the first rounds, before the lengths spread them), and TTFT's median was 436 ms.

Engines' answers do run different lengths on the same model, by 10 to 60% in the published runs
(granite-4.2-3b at 1 user: 122 tokens against oMLX's 97). That is the engines', and their
accuracy says what it bought.

**Joules per correct answer:** each request's joules is its share of the power log while it ran
(`scripts/cell_energy.py` `per_request`): every one-second sample's joules within the cell are
split among the requests in flight during it, by how long each was in flight in it, so a cell's
requests sum to its joules. A failed request has no timing, so no joules of its own: its seconds go
to the requests in flight beside it, or to none where it ran alone. In a prompt-length bucket,
joules per correct answer is the joules its requests took, a wrong one's too, over how many were
right. The page's summary map compares scratchy's against its rival's at 2 and 4 users, where
end-to-end time was before. A run from before per-request joules shows each cell's whole joules
per right answer in every bucket. A cell whose answers were forced was not scored; a cell the
accuracy table does not score, most of its answers cut off at the length limit or answered in
reasoning, has no accuracy to divide by; and a cell the power log missed part of has no energy. None
of them has a ratio, and its square says which.

**Each MuSiQue cell its own share of the dev set:** `bench serve --task-share i/k` splits the dev
set's questions that fit into k disjoint shares, one a cell, each in the dev set's mix of 2-, 3-
and 4-hop questions, by a seed of the model alone. No server meets a prompt an earlier cell sent,
and no question is graded twice. A share's questions come in a fixed order whose every head
keeps that mix, and a cell asks the head of its share (`--accuracy-tasks` a cell): 100 on a
quick run; on a full run, the whole share on a Mac of 64 GB or more (the dev set's 2,417 over 1,
2 and 4 users, about 805 a cell, within about 3.5 points of accuracy), and 200 on a smaller one.
So a quick run's cells are the first questions of a full run's, and a quick run that borrows a
full run's rival takes the rival's cell cut to those first questions: its times and accuracy
over them alone, its energy the whole cell's. A full run leaves a default rival out for a model,
and the page borrows it the same way, where the site's newest run of that Mac that timed it ran
the same version and pin of it, on the same checkpoint and served files, and asked the same
cells and tasks: the runner prints each decision and records a reuse as `rivals_reused` on the
model. `--retime-rivals` times them anyway. The accuracy table has a row a users count: at
temperature 0 accuracy should not move with load, and the rows show whether it did.

Runs before these changes forced MuSiQue's cells above 1 user, and the 1-user cell before #1208,
and their rows say "MuSiQue, timed"; they graded one separate cell (`rag-accuracy`, "MuSiQue,
scored") at the largest users count. The page reads both. A forced cell's end-to-end time is set
against another forced cell's only where both ran about one length (within 10%), and never
against a cell whose answers were their own.

With `--workloads-scratchy rag-spans`, scratchy's span-reuse row draws its tasks apart from the
shares, so on a full run, whose shares cover the whole dev set, its cells meet prompts the MuSiQue
cells sent. It is scratchy's own row, not compared.

**The same prompt on every engine:** `bench serve` sends a multi-document QA task (MuSiQue,
HotpotQA, 2WikiMultihopQA, MS MARCO) as a system message and **one** user message holding every
document and then the question, each its own paragraph. oMLX merges consecutive user messages
into one, joined by a blank line (`_merge_consecutive_roles`, `omlx/api/utils.py`), where scratchy
renders each as its own turn, as the checkpoint's chat template does. Sent a document a message,
as `bench serve` did before, the two engines' models read different prompts: scratchy's 60 to 100
tokens longer on MuSiQue (a turn's template tokens, about 20 times), and differently laid out.
On granite-4.2-3b, its answers ran 85 tokens on average against oMLX's 54, 21 of 100 hit the
256-token cap against 10. Sent as the one message oMLX would make of them, scratchy's ran 55 and
11. Accuracy and answer length in runs before this change carry that difference. The span row
(`rag-spans`) and the in-process dataset benchmarks (`scr bench musique` and the rest) still send
each document as its own turn: those compare scratchy's span cache with its plain path, on the
one prompt both take.

A request whose whole answer arrives in one chunk has no time between tokens, so it has no
TPOT: `bench serve` leaves it out rather than recording 0 ms. Natural answers are short, and a
drafting engine can send one in a single chunk; counted as 0 ms, those requests pulled its median
down, the opposite of the skew above.

**Timeouts:** with `--open-loop`, a cell's limit adds its arrival schedule's own span (its requests over the
rate), so a low rate is not taken for a hung server: 16 tasks at 0.03/s take 534 s before any is
served.

**Recorded:** each cell's offered `request_rate` (null when stacked), and per request its send time
(`start_times`, seconds from the cell's start), TTFT and end-to-end time, so an arrival's
effect can be told from an engine's from the run file alone.

### The grid: natural text, and open loop above 1 user with `--open-loop`

The diagnostic grid (`--random`, prompts × answers × users) keeps its fixed shapes, for long
prompts, regressions and attribution. Its prompts are natural text, and with `--open-loop` its
cells above 1 user run open loop:

- **Natural text, not random token IDs.** Each prompt is a slice of exactly its length of real
  text (`bench serve --dataset-name natural`: the ShareGPT file's human turns, cut at seeded
  offsets, the same prompts on every engine). Random token IDs route a mixture-of-experts model's
  experts unlike any real prompt, and every model of the small set is MoE.
- **Open loop above 1 user (`--open-loop`).** Without it, every grid cell is stacked, *u* users
  at once. With it, a cell at *u* users offers `GRID_LOAD` (1) × the rate of scratchy's
  own 1-user cell at the same prompt and answer length, on a Poisson schedule; *u* is only its cap
  in flight. The 1-user cells stay closed loop: one user has no lockstep, and they are the base
  rates. Every engine is offered scratchy's rates, so the comparison is at the same load; an engine
  with no scratchy cell at that shape to take its rate from is not run there.
- **The rate is not scaled up by the users count.** An offered load above what the server
  sustains fills the cap, and a full cap holds arrivals back and sends them in bursts, which is
  the lockstep again. On an M3 Pro, granite-4.2-3b at 1024-token prompts and 4 users: *u* × 0.5 ×
  the 1-user rate (0.83/s) saturated the server, 60% of sends within 50 ms of the last and TTFT
  5.4 s; 1× (0.42/s) kept Poisson arrivals, 7%, and TTFT 1.45 s against one user's 1.37 s. Each
  cell's log line gives its share of sends within 50 ms of the last (`burst`), so a cell whose cap
  held its arrivals back shows it.

### Multi-turn prefix-reuse cells

`scr bench serve --dataset-name multi-turn` runs closed-loop conversations: each
request is a non-streaming POST to `/v1/chat/completions` (unless `--endpoint`
says otherwise) whose `messages` are the system prompt, user 1, assistant 1, …,
user k. The server renders its own chat template; the client never does.

| flag | default | meaning |
|---|---|---|
| `--num-prompts` | 1000 | conversations |
| `--multi-turn-system-len` | 2048 | tokens (approx.) in the one system prompt every conversation shares |
| `--multi-turn-turns` | 3 | requests per conversation; turn k+1 is sent once turn k has answered |
| `--multi-turn-user-len` | 128 | tokens (approx.) per user message |
| `--multi-turn-reply-len` | 256 | tokens (approx.) per assistant reply in the history |
| `--chat-template-kwargs` | not sent | JSON object sent as `chat_template_kwargs` |
| `--max-concurrency` | unbounded | conversations in flight |
| `--request-rate` | `inf` | paces conversation starts |
| `--num-warmups` | 0 | warmup requests, walking throwaway conversations turn by turn |

- Messages are whole words from a fixed list, cut to length with the model's
  tokenizer — never decoded token ids, which can spell out special tokens. The
  assistant replies in the history are seeded text, not what the model said,
  so every backend is sent byte-identical requests on every turn.
- Nothing streams, so the request latency is reported as the TTFT. It is one
  only at `--output-len 1`, which the compare script always uses.
- Latency is reported per turn only, so `--percentile-metrics` does not apply.
  The results JSON holds the run's totals (`completed`, `duration`, token
  counts, throughputs) and, per turn k (1-based): `completed_turn{k}`,
  `median_ttft_ms_turn{k}`, `p{P}_ttft_ms_turn{k}` for each
  `--metric-percentiles` value, `mean_prompt_tokens_turn{k}`
  (`usage.prompt_tokens`) and `mean_cached_tokens_turn{k}`
  (`usage.prompt_tokens_details.cached_tokens`). The cached count is null when
  the server reported none in the whole run; scratchy leaves the field out on a
  full miss, so once a run has reported one, a missing count reads as 0.
- Turn 1 is not uniformly cold: the first `--max-concurrency` conversations
  prefill the system prompt, and later ones can reuse it.
  `mean_cached_tokens_turn1` shows how much they did.

```bash
# scratchy against itself without reuse, and against mlx-lm. Qwen3.5/3.6: pin
# thinking off so both servers render the same prompt (mlx_lm.server reads a
# request's chat_template_kwargs; scr serve merges them over its defaults).
scripts/bench_serve_compare.sh --model mlx-community/Qwen3.5-9B-4bit \
    --backends scratchy,scratchy-nocache,mlx-lm \
    --multi-turn-cells 2048x3x1,2048x3x4 \
    --chat-template-kwargs '{"enable_thinking":false}'
```

Each cell (`SYSxTURNSxCONC`) gets its own seed, shared across backends, and
each of the script's `--warmups` is one whole throwaway conversation. The
summary reports each turn's median TTFT and cached/prompt tokens, plus every
later turn's TTFT as a ratio of turn 1's.

## 6. Reproducing without a GPU

Everything above assumes real hardware, but the harness itself is process
management, not inference: it spawns a child, waits for a port or a line of
stdout, samples `getrusage`, and tears the process group down afterwards. None of
that needs a backend, and the crate is built so that it doesn't — `default = []`
and there is no backend `cfg` in the crate. So the full test suite builds on any
Linux or macOS box, and so does the common CLI core carrying `bench startup
--exec` (a binary links one target: `scr`, on a Mac, renders it too):

```bash
cargo test -p scratchy-bench --features datasets   # the whole suite; no GPU
cargo build -p scratchy-cli --no-default-features --features bench
cargo build -p scratchy-target-metal-cli --no-default-features --features bench,model/smollm2-135m
./target/debug/scr bench startup --help   # renders the `--exec` section
```

`datasets` is the optional feature behind the parquet-backed
`hotpotqa`/`multihop`/`msmarco` subcommands, and it needs no GPU either.
Featureless (`cargo test -p scratchy-bench`) drops only the tests of their
parquet readers — nothing that touches the startup harness, whose process
handling these tests are the only executable coverage of. `linux-workspace` in
`.github/workflows/rust.yml` runs the same test command and lints the crate
both with and without `datasets`, so reviewing the harness on a laptop runs the
same gate CI does.
Don't add `--locked`; the featureless resolution differs from the committed
lockfile.

**What this does not give you is a measurement.** Reviewing the harness's
behaviour and publishing a number are different activities:

- **A fake child measures nothing.** Per [Proving the eviction
  happened](#proving-the-eviction-happened), a `read()`-based child never
  produces major faults whatever the cache state — so a FROZEN rung driven by
  `cat`/`dd`/`wc` is not measuring page-cache eviction, it is measuring `cat`.
  Standing up a stub OpenAI server would validate the plumbing and nothing past
  it.
- **`--evict fadvise` is Linux-only** (`crates/benches/src/startup_exec/mod.rs`).
  On macOS, FROZEN needs `--evict purge` and a live `sudo` ticket.
- **Which rungs a GPU-less box may publish: none.** COLD and WARM still want a
  real loader touching real weights, and FROZEN additionally wants the eviction
  to have demonstrably taken effect. The reference figures stay the runs recorded
  on real hardware — an M5 Max for Metal.
