#!/bin/bash
# One FP8 model end to end, SHA A against SHA B on ONE GPU (pod-side; run through drive.sh or
# chain.sh, README.md):
#   MODEL=27b|35b|gemma REPO_URL=… SHA_A=… SHA_B=… ./drive.sh scratchy-cuda-e2e-27b e2e.sh pins/qwen3.8-27b.txt
#   1. the checkpoint at its pinned revision, its files checked against the pin's sha256s;
#   2. both SHAs' CLI built in two worktrees of one clone, each its own target dir, and each
#      side's tape dump (tape_dump, no GPU), A's and B's compared;
#   3. per run (A1, B1, A2, B2) a fresh server: `bench serve` 128x128 and 2048x128 (2 warm-ups,
#      then 10 requests), and at the first run of each SHA the 5 coherence prompts (coh.py scr);
#   4. vLLM in the same pod, twice, a fresh server each (--no-enable-prefix-caching): its 5
#      coherence prompts with top-2 logprobs (the D2 reference, run 1), and the same cells as
#      scratchy's; then a second vLLM server per run that batches (up to 64 sequences) for the
#      concurrency cells;
#   5. report.py: /results/ab.md (TTFT and TPOT per SHA and run, the means, the delta, the drift;
#      D2 per SHA against vLLM, and each SHA's first differing token against the baseline's, when
#      drive.sh was given BASELINE_COHERENCE); then the gate that A's and B's tokens are identical.
# Every tool by absolute path or on PATH for the subprocesses; GPU hygiene before every server start
# and after every kill; `stop` on every failure; MODEL_DONE at the end.
# Around every server, both engines: GPU memory every 200 ms (/results/mem-<tag>.csv, its peak in
# mem-<tag>.json) and its start and ready times (server-<tag>.json). On every server the France cell
# (france-<tag>.json); at concurrency 4 and 16, 128 in / 128 out, 10 x c requests (conc-<tag>-c<c>.json)
# on scratchy's B runs (it queues them at --max-num-seqs 1) and on vLLM's batching server. The built
# binaries are kept as /results/cuda-<side> beside binary-<side>.json (sha256, size). Every timing is
# a JSON file in /results; the bench client writes its own.
set -o pipefail
mkdir -p /logs /work /results /ck
[ -f /work/env.sh ] && . /work/env.sh
stop() { echo "STOP: $1" | tee -a /logs/exits.txt; cp /logs/gpu-hygiene.txt /results/ 2>/dev/null; echo MODEL_DONE >> /logs/exits.txt; exit 1; }
[ -n "$REPO_URL" ] && [ -n "$SHA_A" ] && [ -n "$SHA_B" ] || stop "REPO_URL, SHA_A and SHA_B must be set"
# The model's pins and both engines' server flags: models.sh, which drive.sh copies in.
[ -f /work/models.sh ] || stop "no /work/models.sh (drive.sh copies it in)"
. /work/models.sh
model_pins "$MODEL" || stop "MODEL must be 27b, 35b or gemma"
TAG=$MODEL; CK=/ck/$TAG
export SHA_A SHA_B MODEL
export PATH=/usr/local/cuda/bin:/root/.cargo/bin:/opt/hf/bin:$PATH CUDA_COMPUTE_CAP=90 SCRATCHY_GPU=h100
run() { local name=$1 t0 rc; shift; t0=$(date +%s); "$@" >/logs/$name.log 2>&1; rc=$?; echo "EXIT $name $rc WALL=$(( $(date +%s)-t0 ))s" | tee -a /logs/exits.txt; return $rc; }
gpu_clean() {
  local procs used
  procs=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "$(date +%T) $1 used_mib=$used procs=[$procs]" >> /logs/gpu-hygiene.txt
  [ -z "$procs" ] && [ "${used:-99999}" -lt 1024 ]
}
gpu_wait_clean() { local i; for i in $(seq 1 12); do gpu_clean "$1 (try $i)" && return 0; sleep 5; done; stop "GPU busy: $1"; }
waitready() { local i; for i in $(seq 1 $1); do curl -s -o /dev/null http://127.0.0.1:8000/v1/models && return 0; kill -0 $2 2>/dev/null || return 1; sleep 5; done; return 1; }
kill_server() { kill $1 2>/dev/null; wait $1 2>/dev/null; gpu_wait_clean "after killing $2"; }
# The clock every timing below reads: bash's own, no fork per stamp.
[ -n "$EPOCHREALTIME" ] || stop "bash 5 (EPOCHREALTIME) is needed for the timings"
# GPU memory used (MiB) every 200 ms, from before a server starts to after it is killed.
mem_start() { MEMTAG=$1; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 >/results/mem-$1.csv 2>/logs/mem-$1.err & MEMP=$!; }
mem_stop() {
  local peak n
  kill $MEMP 2>/dev/null; wait $MEMP 2>/dev/null
  peak=$(tr -d ' ' </results/mem-$MEMTAG.csv | grep -E '^[0-9]+$' | sort -n | tail -1); n=$(grep -c . /results/mem-$MEMTAG.csv)
  jq -n --arg tag "$MEMTAG" --argjson peak "${peak:-null}" --argjson n "${n:-0}" \
    '{tag: $tag, interval_ms: 200, samples: $n, peak_mib: $peak}' >/results/mem-$MEMTAG.json
}
# A server's start (process launched) and ready (GET /v1/models answers) times.
server_json() {
  jq -n --arg tag "$1" --arg engine "$2" --argjson start "$3" --argjson ready "$4" \
    '{tag: $tag, engine: $engine, start_s: $start, ready_s: $ready, init_s: ($ready - $start)}' >/results/server-$1.json
}
# The France cell: "What is the capital of France?" through /v1/chat/completions (each server's own
# chat template), streamed, temperature 0 sent explicitly, max_tokens 32, 10 requests one after
# another. Each SSE line is stamped as it arrives; TTFT is from the request to the first chunk that
# carries generated text (content, or a reasoning field), e2e to the end of the stream.
france() {
  local tag=$1 model body i t0 t1 line code raw=/work/france-$1.raw out=/work/france-$1.jsonl
  model=$(curl -s http://127.0.0.1:8000/v1/models | jq -r '.data[0].id')
  body=$(france_body "$model" | jq -c '.stream = true')
  : >$out
  for i in $(seq 1 10); do
    : >$raw; code=""
    t0=$EPOCHREALTIME
    while IFS= read -r line; do
      line=${line%$'\r'}
      case $line in
        "data: [DONE]") ;;
        "data: "*) printf '%s\t%s\n' "$EPOCHREALTIME" "${line#data: }" >>$raw ;;
        HTTP_CODE=*) code=${line#HTTP_CODE=} ;;
      esac
    done < <(curl -sN --max-time 120 -H 'Content-Type: application/json' -d "$body" -w '\nHTTP_CODE=%{http_code}\n' http://127.0.0.1:8000/v1/chat/completions)
    t1=$EPOCHREALTIME
    jq -Rs --argjson i $i --argjson t0 $t0 --argjson t1 $t1 --arg code "$code" '
      def text(d): (d.choices[0].delta.content // "");
      def think(d): (d.choices[0].delta.reasoning_content // d.choices[0].delta.reasoning // "");
      [split("\n")[] | select(length > 0) | capture("^(?<t>[^\t]+)\t(?<j>.*)$") | {t: (.t | tonumber), d: (.j | fromjson? // {})}] as $ev
      | ($ev | map(select((text(.d) + think(.d)) != "")) | first) as $f
      | {request: $i, http: $code, sent_s: $t0, done_s: $t1,
         ttft_ms: (if $f then ($f.t - $t0) * 1000 else null end), e2e_ms: (($t1 - $t0) * 1000),
         content: ($ev | map(text(.d)) | add // ""), reasoning: ($ev | map(think(.d)) | add // ""), chunks: ($ev | length)}
      | .paris = ((.content + .reasoning) | test("Paris"))' $raw >>$out
  done
  jq -s --arg tag "$tag" --arg model "$model" --argjson req "$body" '{tag: $tag, model: $model, prompt: $req.messages[0].content,
      temperature: $req.temperature, max_tokens: $req.max_tokens, requests: ., mean_ttft_ms: (map(.ttft_ms) | add / length), all_paris: all(.paris)}' \
    $out >/results/france-$tag.json
  echo "FRANCE $tag mean_ttft_ms=$(jq -r '.mean_ttft_ms' /results/france-$tag.json) all_paris=$(jq -r '.all_paris' /results/france-$tag.json)" | tee -a /logs/exits.txt
}
# Concurrency 4 and 16: 128 in / 128 out, 2 warm-ups then 10 x c requests, through the same client.
# $1 the client binary, $2 the tag; a failed cell is a warning, not a stop.
conc_cells() {
  local c A
  for c in 4 16; do
    A="bench serve --base-url http://127.0.0.1:8000 --tokenizer $CK --dataset-name random --ignore-eos --max-concurrency $c --request-rate inf --seed 0 --temperature 0 --input-len 128 --output-len 128"
    run warm-$2-c$c $1 $A --num-prompts 2 || echo "WARN warm-up $2 c=$c failed" | tee -a /logs/exits.txt
    run conc-$2-c$c $1 $A --num-prompts $((10 * c)) --save-result --result-dir /results --result-filename conc-$2-c$c.json || echo "WARN cell $2 c=$c failed" | tee -a /logs/exits.txt
  done
}

# ── setup ───────────────────────────────────────────────────────────
run apt sh -c 'apt-get update -qq && apt-get install -y -qq git curl jq pkg-config libssl-dev ca-certificates build-essential python3 python3-venv python3-pip binutils' || stop apt
run rustup sh -c 'curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal' || stop rustup
run env sh -c 'nvidia-smi; nvcc --version; rustc --version'
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm --format=csv,noheader > /results/gpu-bus.txt
cat /results/gpu-bus.txt | tee -a /logs/exits.txt
gpu_clean "pod start" || stop "GPU busy at pod start"
python3 -m venv /opt/vllm
# vLLM installs in the background while scratchy builds and runs (pip only downloads).
( t0=$(date +%s); /opt/vllm/bin/pip install vllm==$VLLM_VERSION >/logs/vllm-pip.log 2>&1; rc=$?; echo "EXIT vllm-pip $rc WALL=$(( $(date +%s)-t0 ))s" >> /logs/exits.txt ) &
VPIP=$!
python3 -m venv /opt/hf
run hfpip /opt/hf/bin/pip install huggingface_hub || stop "huggingface_hub"
WANT=$(pin_want /work/pin.txt)
run ckpt fetch /opt/hf/bin/hf /logs/hf-download.log || stop "checkpoint download or sha mismatch ($(tail -1 /logs/hf-download.log))"

# ── 1. build both SHAs, one clone, two worktrees (each its own target dir) ─
run clone sh -c "git clone $REPO_URL /root/pr && cd /root/pr && git fetch origin ${FETCH_REFS:-} && for s in $SHA_A $SHA_B; do git cat-file -e \$s^{commit} 2>/dev/null || git fetch origin \$s; done && git worktree add --detach /root/a $SHA_A && git worktree add --detach /root/b $SHA_B && git -C /root/a submodule update --init --recursive && git -C /root/b submodule update --init --recursive" || stop clone
[ "$(git -C /root/a rev-parse HEAD)" = $SHA_A ] && [ "$(git -C /root/b rev-parse HEAD)" = $SHA_B ] || stop "worktree SHAs"
for p in backends/metal/crates/e2e/testdata/prompts.txt crates/targets/metal/e2e/testdata/prompts.txt crates/e2e/testdata/prompts.txt; do
  [ -f /root/b/$p ] && { cp /root/b/$p /work/prompts.txt; break; }
done
[ -s /work/prompts.txt ] || stop "no e2e prompts file at B"
# Each side's CLI by its layout: `cuda` from backends/cuda, or `scr --device cuda` from the root
# workspace before backends/cuda existed.
for side in a b; do
  if [ -f /root/$side/backends/cuda/Cargo.toml ]; then
    cd /root/$side/backends/cuda
    run build-$side cargo build --release --features "$(scratchy_features)" || stop "cuda build ($side)"
    eval "BIN_$side=/root/$side/backends/cuda/target/release/cuda; DEV_$side="
  else
    cd /root/$side
    run build-$side cargo build --release -p scratchy-cli --features "$(scratchy_features)" || stop "scr build ($side)"
    eval "BIN_$side=/root/$side/target/release/scr; DEV_$side='--device cuda'"
  fi
  bin=BIN_$side
  ldd ${!bin} > /results/ldd-$side.txt 2>&1
  run ldd-$side sh -c "cat /results/ldd-$side.txt; ! grep -i -E 'cublas|cudnn' /results/ldd-$side.txt" || stop "the $side binary links cuBLAS or cuDNN"
  # The binary the runtime image is built from (Dockerfile), with its digest and size.
  cp ${!bin} /results/cuda-$side
  sha=SHA_${side^^}
  jq -n --arg side $side --arg commit "${!sha}" --arg stem $STEM --arg features "$(scratchy_features)" --arg sha256 "$(sha256sum /results/cuda-$side | cut -d' ' -f1)" \
    --argjson size "$(stat -c %s /results/cuda-$side)" \
    '{side: $side, commit: $commit, model: $stem, features: $features, sha256: $sha256, size_bytes: $size}' \
    >/results/binary-$side.json
done
# What could move bits between A and B: each side's tape dump (backends/cuda/crates/models/tests/
# tape_dump.rs, no GPU), its TAPE_DUMP_ALL hash and whether A's and B's are equal; and whether
# the CUDA backend's own source (its kernels and runtime, which no tape holds) changed. Equal tapes
# and the same source launch the same steps, so the token gate in step 4 must PASS; otherwise the
# change may move bits on purpose, and the gate is a report.
for side in a b; do
  h=""
  if [ -f /root/$side/backends/cuda/crates/models/tests/tape_dump.rs ]; then
    cd /root/$side/backends/cuda
    run tape-$side cargo test --release -p scratchy-target-cuda-models --features "$(tape_features)" \
      --test tape_dump -- --include-ignored --nocapture
    # `--include-ignored`: the dump is an `#[ignore]`d tool at an older SHA and a test at a newer
    # one, which fails on a hash its golden does not pin but prints its lines first either way.
    # TAPE_DUMP_ALL, not TAPE_DUMP_MODEL: the build compiles this one model, and the per-model line
    # names the registry entry (`qwen3.8-27b-fp8-dynamic-per-channel`), not $STEM.
    h=$(grep -h -o "TAPE_DUMP_ALL sha256=[0-9a-f]*" /logs/tape-$side.log | cut -d= -f2)
    [ -n "$h" ] || echo "WARN tape-$side: no TAPE_DUMP_ALL line (/logs/tape-$side.log)" | tee -a /logs/exits.txt
  fi
  echo "TAPE $side ${h:-missing}" | tee -a /logs/exits.txt
  eval "TAPE_$side=\$h"
done
if [ -z "$TAPE_a" ] || [ -z "$TAPE_b" ]; then echo "TAPES A vs B: not compared"
elif [ "$TAPE_a" = "$TAPE_b" ]; then echo "TAPES A vs B: equal"
else echo "TAPES A vs B: differ"; fi | tee -a /logs/exits.txt
if git -C /root/pr diff --quiet $SHA_A $SHA_B -- backends/cuda ':!backends/cuda/scripts'; then
  echo "CUDA SOURCE A vs B: same"
else echo "CUDA SOURCE A vs B: changed"; fi | tee -a /logs/exits.txt
cd /work

# ── 2. the A/B: A1, B1, A2, B2, each a fresh server on this GPU ─────
CELLS="128:128 2048:128"
for rs in a:1 b:1 a:2 b:2; do
  side=${rs%%:*}; rn=${rs##*:}; tag=$side-r$rn; bin=BIN_$side; dev=DEV_$side; SCR=${!bin}
  gpu_clean "before serve $tag" || gpu_wait_clean "before serve $tag"
  mem_start scr-$tag
  t_start=$EPOCHREALTIME
  $SCR serve $CK ${!dev} $SFLAGS >/logs/serve-$tag.log 2>&1 &
  SP=$!
  waitready 360 $SP || { tail -40 /logs/serve-$tag.log | tee -a /logs/exits.txt; kill $SP 2>/dev/null; mem_stop; stop "serve $tag did not come up"; }
  server_json scr-$tag scratchy $t_start $EPOCHREALTIME
  echo "$(date +%T) serve $tag up" | tee -a /logs/exits.txt
  for c in $CELLS; do
    cin=${c%%:*}; cout=${c##*:}
    A="bench serve --base-url http://127.0.0.1:8000 --tokenizer $CK --dataset-name random --ignore-eos --max-concurrency 1 --request-rate inf --seed 0 --temperature 0 --input-len $cin --output-len $cout"
    run warm-$tag-$cin-$cout $SCR $A --num-prompts 2 || { kill_server $SP $tag; stop "warm-up $tag $cin x $cout"; }
    run cell-$tag-$cin-$cout $SCR $A --num-prompts 10 --save-result --result-dir /results --result-filename ab-$tag-$cin-$cout.json || { kill_server $SP $tag; stop "cell $tag $cin x $cout"; }
    [ -s /results/ab-$tag-$cin-$cout.json ] || { kill_server $SP $tag; stop "cell $tag $cin x $cout wrote no result"; }
    nvidia-smi --query-gpu=memory.used,clocks.sm,temperature.gpu --format=csv,noheader >> /results/gpu-during-ab.txt
  done
  if [ $rn = 1 ]; then
    run coh-$side python3 -I /work/coh.py scr $CK /results/coherence-$side.json || { kill_server $SP $tag; stop "coherence $side"; }
    if [ $MODEL = gemma ]; then
      # Report-only (never a stop): the prompt ids as this server encodes them, and the
      # chat-templated coherence (the template adds Gemma's <bos>).
      run pids-scr-$side python3 -I /work/pids.py scr $side /results/prompt-ids-scr-$side.json
      grep -h "^PROMPT_IDS" /logs/pids-scr-$side.log | tee -a /logs/exits.txt
      run coh-chat-scr-$side python3 -I /work/coh.py scr-chat $CK /results/coherence-chat-scr-$side.json
    fi
  fi
  france scr-$tag
  # The page's commit (B) also takes the concurrency cells, queued at --max-num-seqs 1.
  [ $side = b ] && conc_cells $SCR scr-$tag
  kill_server $SP $tag
  mem_stop
done

# ── 3. vLLM in the same pod, twice, each a fresh server: the D2 reference and its speed ─────
# Same flags as scratchy, prefix caching off (scratchy has none on): the latency cells, the France
# cell and, at run 1, the coherence. Then, per run, a second server that batches (up to 64 sequences)
# (no --max-num-seqs 1) for the concurrency cells only. The client is scratchy's, as for scratchy.
wait $VPIP
grep -q "EXIT vllm-pip 0" /logs/exits.txt || stop "vllm pip install"
/opt/vllm/bin/pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers) ' > /results/vllm-versions.txt
bin=BIN_b; CLIENT=${!bin}
for rn in 1 2; do
  tag=vllm-r$rn
  gpu_clean "before $tag" || gpu_wait_clean "before $tag"
  mem_start $tag
  t_start=$EPOCHREALTIME
  PATH=/opt/vllm/bin:$PATH /opt/vllm/bin/vllm serve $CK $SFLAGS $VFLAGS >/logs/vllm-serve-r$rn.log 2>&1 &
  VP=$!
  waitready 480 $VP || { tail -40 /logs/vllm-serve-r$rn.log | tee -a /logs/exits.txt; kill $VP 2>/dev/null; mem_stop; stop "$tag did not come up"; }
  server_json $tag vllm $t_start $EPOCHREALTIME
  echo "$tag up" | tee -a /logs/exits.txt
  if [ $rn = 1 ]; then
    run coh-vllm /opt/vllm/bin/python -I /work/coh.py vllm $CK /results/coherence-vllm.json || { kill_server $VP vllm; mem_stop; stop "vllm coherence"; }
    if [ $MODEL = gemma ]; then
      # Report-only, as scratchy's: vLLM's prompt ids, and its chat-templated coherence (the reference).
      run pids-vllm /opt/vllm/bin/python -I /work/pids.py vllm ref /results/prompt-ids-vllm-ref.json
      grep -h "^PROMPT_IDS" /logs/pids-vllm.log | tee -a /logs/exits.txt
      run coh-chat-vllm /opt/vllm/bin/python -I /work/coh.py vllm-chat $CK /results/coherence-chat-vllm.json
    fi
  fi
  for c in $CELLS; do
    cin=${c%%:*}; cout=${c##*:}
    A="bench serve --base-url http://127.0.0.1:8000 --tokenizer $CK --dataset-name random --ignore-eos --max-concurrency 1 --request-rate inf --seed 0 --temperature 0 --input-len $cin --output-len $cout"
    run warm-$tag-$cin-$cout $CLIENT $A --num-prompts 2 || echo "WARN $tag warm-up $cin x $cout failed" | tee -a /logs/exits.txt
    run cell-$tag-$cin-$cout $CLIENT $A --num-prompts 10 --save-result --result-dir /results --result-filename $tag-$cin-$cout.json || echo "WARN $tag cell $cin x $cout failed" | tee -a /logs/exits.txt
  done
  france $tag
  kill_server $VP $tag
  mem_stop
  # vLLM batching up to 64 sequences (VBATCH_SFLAGS, models.sh), for the concurrency cells only.
  tag=vllm-batch-r$rn
  gpu_clean "before $tag" || gpu_wait_clean "before $tag"
  mem_start $tag
  t_start=$EPOCHREALTIME
  PATH=/opt/vllm/bin:$PATH /opt/vllm/bin/vllm serve $CK $VBATCH_SFLAGS $VFLAGS >/logs/vllm-serve-batch-r$rn.log 2>&1 &
  VP=$!
  waitready 480 $VP || { tail -40 /logs/vllm-serve-batch-r$rn.log | tee -a /logs/exits.txt; kill $VP 2>/dev/null; mem_stop; stop "$tag did not come up"; }
  server_json $tag vllm $t_start $EPOCHREALTIME
  conc_cells $CLIENT $tag
  kill_server $VP $tag
  mem_stop
done

if [ $MODEL = gemma ]; then
  # The chat-templated coherence per side against vLLM's (report-only).
  for side in a b; do
    mkdir -p /work/chat-$side
    cp /results/coherence-chat-scr-$side.json /work/chat-$side/coherence-scr-chat.json 2>/dev/null
    cp /results/coherence-chat-vllm.json /work/chat-$side/coherence-vllm-chat.json 2>/dev/null
    run cmp-chat-$side python3 -I /work/cmp.py --chat $TAG-$side /work/chat-$side /results/coherence-chat-$side.md
    n=$(grep -h -o "Coherence (chat): [0-9]*/[0-9]*" /results/coherence-chat-$side.md 2>/dev/null | grep -o "[0-9]*/[0-9]*")
    echo "COH_CHAT $side ${n:-missing}" | tee -a /logs/exits.txt
  done
fi

# ── 4. the report ───────────────────────────────────────────────────
run report python3 -I /work/report.py /results /work/baseline-coherence.json /results/ab.md
# The gate for a change that must not move a bit: every coherence prompt's tokens match between A
# and B. Printed whatever the change. With `TAPES A vs B: equal` and `CUDA SOURCE A vs B: same` it
# must PASS; otherwise a change that moves bits on purpose reads it as a report.
python3 -I - <<'PY' 2>&1 | tee /results/ab-tokens.txt | tee -a /logs/exits.txt
import json
a = json.load(open("/results/coherence-a.json"))["records"]; b = json.load(open("/results/coherence-b.json"))["records"]
bad = 0
for ra, rb in zip(a, b):
    ta, tb = ra.get("token_ids") or [], rb.get("token_ids") or []
    d = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None if len(ta) == len(tb) else min(len(ta), len(tb)))
    bad += d is not None
    print(f"AB_TOKENS prompt {ra['idx']}: {'identical' if d is None else f'first difference at {d}'} ({len(ta)} vs {len(tb)} tokens)")
print(f"GATE A vs B tokens identical: {len(a) - bad}/{len(a)} prompts {'PASS' if bad == 0 and len(a) == len(b) and a else 'FAIL'}")
PY
cp /logs/gpu-hygiene.txt /results/
grep -h -E "delta |drift|Coherence, |Problems|^- missing|coherence" /results/ab.md | tee -a /logs/exits.txt
echo MODEL_DONE >> /logs/exits.txt
