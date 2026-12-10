#!/bin/bash
# One FP8 model's concurrency x prompt-length matrix, scratchy against vLLM on ONE GPU (pod-side; run
# through drive.sh, README.md):
#   MODEL=27b|35b|gemma REPO_URL=… SHA=… [BASE=…] ./drive.sh scratchy-cuda-matrix-35b matrix.sh pins/qwen3.6-35b-a3b.txt [smoke] [C:IN ...]
#   1. the checkpoint at its pinned revision, its files checked against the pin's sha256s, and vLLM's
#      tokenizer directory (models.sh's vllm_tokenizer); vLLM's pip in the background, finished
#      before the first server;
#   2. the `cuda` CLI built with nvcc at SHA (side B, the page's) and, when BASE is set, at BASE
#      (side A) in a second worktree, each its own target dir;
#   3. scratchy, a fresh server per repetition (A1, B1, A2, B2 with BASE; B1, B2 without), then vLLM
#      twice (--no-enable-prefix-caching), every server at MATRIX_SFLAGS (models.sh);
#   4. per server its sequence limit L (SEQS): scratchy's from GET /server_info's max_num_seqs (absent,
#      null or 0 reads as 1, every CUDA server before batching), vLLM's its --max-num-seqs;
#   5. per prompt length (MATRIX_IN), then concurrency C ascending (MATRIX_CONC), the cell when
#      row_runs C L (models.sh): 2 warm-ups, then max(4 x C, 40) requests of MATRIX_OUT output
#      tokens, the client's saved result /results/<tag>-c<C>-<IN>-<OUT>.json and a CELL line.
# The cells C:IN as arguments (each in the matrix's shape) run only those; none runs them all. A cell
# that fails, times out (3600 s) or saves failed > 0 is a WARN and the run goes on; STOP only for
# setup, a build or a server that never comes up. Around every server (pod.sh's server_start and
# server_stop): GPU hygiene, GPU memory every 200 ms (mem-<tag>.csv/.json), its start and ready
# times (server-<tag>.json). Every file in /results begins matrix-, or is the mem-, server- or
# server-info- record of a matrix- tag, so this folder merges with e2e.sh's. /logs/key.json records the
# settings vllm-ref.sh matches a kept vLLM reference on (models.sh's matrix_key). MATRIX_DONE at the end.
# `smoke` first, then at least one cell, is the smoke run: SHA's server alone (no BASE), once, at
# those cells, through the same cell and server steps, and no vLLM (no pip, no tokenizer directory,
# no server). Its files begin smoke- (or are the mem-, server- or server-info- record of a smoke-
# tag), never a matrix round's. Its verdict, SMOKE PASS or SMOKE FAIL, passes only when every cell
# asked for has its CELL line.
set -o pipefail
mkdir -p /logs /work /results /ck
[ -f /work/env.sh ] && . /work/env.sh
# run, stop, GPU hygiene, the server helpers, the clone and the setup steps: pod.sh (drive.sh copies it).
DONE=MATRIX_DONE
. /work/pod.sh || { printf 'STOP: no /work/pod.sh (drive.sh copies it in)\n%s\n' $DONE >> /logs/exits.txt; exit 1; }
[ -n "$REPO_URL" ] && [ -n "$SHA" ] || stop "REPO_URL and SHA must be set"
# The model's pins, the servers' flags, the bench client's flags, the matrix's shape and row_runs.
[ -f /work/models.sh ] || stop "no /work/models.sh (drive.sh copies it in)"
. /work/models.sh
model_pins "$MODEL" || stop "MODEL must be 27b, 35b or gemma"
CK=/ck/$MODEL
[ -n "$EPOCHREALTIME" ] || stop "bash 5 (EPOCHREALTIME) is needed for the timings"
# The mode and the cells asked for (models.sh's matrix_args, which drive.sh ran before the pod).
why=$(matrix_args "$@") || stop "$why"
MODE=matrix; [ "$1" = smoke ] && { MODE=smoke; shift; }
PICK=${*:+ $* }

# One cell on the running server: $1 its tag, $2 the concurrency, $3 the prompt length.
cell() {
  local tag=$1 c=$2 in=$3 n A f rc why=""
  n=$(cell_requests $c); f=$tag-c$c-$in-$MATRIX_OUT.json; A=$(bench_args $in $MATRIX_OUT $c)
  run warm-$tag-c$c-$in timeout 3600 $CLIENT $A --num-prompts $MATRIX_WARMUPS || {
    echo "WARN cell $tag c=$c in=$in: warm-up exited $?" | tee -a /logs/exits.txt; return; }
  run cell-$tag-c$c-$in timeout 3600 $CLIENT $A --num-prompts $n --save-result --result-dir /results --result-filename $f
  rc=$?
  if [ $rc = 124 ]; then why="timed out after 3600 s"
  elif [ $rc != 0 ]; then why="exited $rc"
  elif [ ! -s /results/$f ]; then why="saved no result"
  elif ! jq -e '.failed == 0' /results/$f >/dev/null; then why="$(jq -r '"\(.failed) failed, \(.completed) completed"' /results/$f)"
  fi
  if [ -n "$why" ]; then echo "WARN cell $tag c=$c in=$in: $why"; else
    jq -r --arg tag $tag --arg c $c --arg in $in --arg out $MATRIX_OUT --arg n $n \
      '"CELL \($tag) c=\($c) in=\($in) out=\($out) n=\($n) tok_s=\(.output_throughput) median_ttft_ms=\(.median_ttft_ms) median_tpot_ms=\(.median_tpot_ms)"' /results/$f
  fi | tee -a /logs/exits.txt
}

# One fresh server and its cells: $1 its tag, $2 its engine (scratchy or vllm), $3 how many 5 s
# waits it gets to answer, the rest its command.
server() {
  local tag=$1 engine=$2 wait=$3 L src c in; shift 3
  server_start $tag $engine $tag /logs/serve-$tag.log $wait "$@"
  # Its sequence limit, from the server itself, never a flag someone remembers to change.
  if [ $engine = vllm ]; then
    # vLLM refuses to start below its --max-num-seqs (MATRIX_SEQS) rather than cap it.
    L=$MATRIX_SEQS src=flag
  else
    curl -s --max-time 60 -o /results/server-info-$tag.json 'http://127.0.0.1:8000/server_info?config_format=json'
    L=$(jq -r '.max_num_seqs | numbers | select(. > 0 and . == floor)' /results/server-info-$tag.json 2>/dev/null) src=server_info
    # A server that cannot say (an older one, or 0) runs one sequence: the cautious answer.
    [ -n "$L" ] || L=1 src=unreported
  fi
  echo "SEQS $tag $L $src" | tee -a /logs/exits.txt
  for in in $MATRIX_IN; do
    for c in $MATRIX_CONC; do
      [ -z "$PICK" ] || [[ $PICK == *" $c:$in "* ]] || continue
      if row_runs $c $L; then cell $tag $c $in
      else echo "NOT RUN $tag c=$c in=$in: serves $L sequences at a time; queued rows run up to $QUEUED_ROWS_MAX" | tee -a /logs/exits.txt
      fi
    done
  done
  server_stop $tag
}

# ── setup ───────────────────────────────────────────────────────────
apt_setup python3 python3-venv python3-pip
rustup_setup
run env sh -c 'nvidia-smi; nvcc --version; rustc --version'
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm --format=csv,noheader > /results/$MODE-gpu-bus.txt
cat /results/$MODE-gpu-bus.txt | tee -a /logs/exits.txt
gpu_clean "pod start" || stop "GPU busy at pod start"
[ $MODE = smoke ] || vllm_pip_start
ckpt_setup
[ $MODE = smoke ] || run vllm-tokenizer vllm_tokenizer || stop "vLLM's tokenizer directory"
# The settings vllm-ref.sh matches a kept vLLM reference on (models.sh's matrix_key), a smoke's too.
# A probe that fails records nothing (matrix_key's null), and never stops the run.
gpu=$(nvidia-smi --query-gpu=name,memory.total,mig.mode.current,clocks.max.sm,driver_version --format=csv,noheader 2>/dev/null) || gpu=""
tok=$(cd $CK && sha256sum tokenizer* 2>/dev/null) && tok=$(echo "$tok" | sha256sum | cut -d' ' -f1) || tok=""
matrix_key "$gpu" "$tok" > /logs/key.json

# ── build SHA (side B) and, with BASE, BASE (side A) in a second worktree ─
clone_at "$SHA" "$BASE"
SIDES="b:/root/pr"; [ -n "$BASE" ] && SIDES="a:/root/base $SIDES"
for s in $SIDES; do
  side=${s%%:*}; cd ${s#*:}/backends/cuda || stop "no backends/cuda at side $side"
  run build-$side cargo build --release --features "$(scratchy_features)" || stop "cuda build ($side)"
done
cd /work || stop "no /work"
# One client for every server, B's: side A's server differs from B's by the server alone.
CLIENT=/root/pr/backends/cuda/target/release/cuda
# vLLM's install finishes before any server, so its pip never shares the host with a measured cell.
if [ $MODE = matrix ]; then
  vllm_pip_wait
  /opt/vllm/bin/pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers) ' > /results/matrix-vllm-versions.txt
fi

# ── scratchy, a fresh server per repetition, then vLLM in the same pod, twice (a smoke: B once) ─
REPS=$MATRIX_REPS; [ $MODE = smoke ] && REPS=${MATRIX_REPS%% *}
for rn in $REPS; do
  for s in $SIDES; do
    tag=$MODE-scr-${s%%:*}-r$rn
    server $tag scratchy 360 ${s#*:}/backends/cuda/target/release/cuda serve $CK $MATRIX_SFLAGS
  done
done
if [ $MODE = matrix ]; then
  for rn in $MATRIX_REPS; do
    server matrix-vllm-r$rn vllm 480 env PATH=/opt/vllm/bin:$PATH /opt/vllm/bin/vllm serve $CK $MATRIX_VLLM_FLAGS
  done
else
  # A cell asked for and skipped (NOT RUN), failed (WARN) or missing has no CELL line on the smoke's
  # one server ($tag, the loop's): the smoke fails.
  miss=""
  for cell in "$@"; do grep -q "^CELL $tag c=${cell%%:*} in=${cell#*:} " /logs/exits.txt || miss+=" $cell"; done
  verdict=PASS; [ -z "$miss" ] || verdict="FAIL, no CELL line for:$miss,"
  echo "SMOKE $verdict cells=$# elapsed_s=$SECONDS" | tee -a /logs/exits.txt
fi
cp /logs/gpu-hygiene.txt /results/$MODE-gpu-hygiene.txt
echo MATRIX_DONE >> /logs/exits.txt
