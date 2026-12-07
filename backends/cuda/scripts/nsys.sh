#!/bin/bash
# One FP8 model's server under Nsight Systems, at one SHA (pod-side; run through drive.sh, README.md):
#   NAMESPACE=… MODEL=27b|35b|gemma REPO_URL=… SHA=… ./drive.sh scratchy-cuda-nsys-gemma nsys.sh pins/gemma-4-26b-a4b-it.txt [IN OUT [host]]
# Builds the `cuda` CLI at SHA with nvcc, serves the pinned checkpoint under `nsys launch` (every
# kernel a CUDA graph replays traced as its own node), sends 2 warm-up requests, then captures exactly
# one request of IN prompt tokens and OUT output tokens (default 2048 1: one prefill and its first
# token) between `nsys start` and `nsys stop`. The bench client sends its own test request first, so
# the capture holds two identical requests; split them at the idle gap in the GPU trace. With `host`
# as the third argument it also traces the OS runtime (sockets, waits, syscalls) and samples the CPU
# with context switches, for what the server does on the host around the GPU work; its CUDA API
# and OS runtime summaries come out beside the kernel ones. Every event, the samples included, is in
# the SQLite export `nsys stats` writes (<name>.sqlite). Writes /results/nsys-<model>-<IN>x<OUT>.nsys-rep, its
# per-kernel summary and GPU trace (`nsys stats`, CSV), and the bench client's JSON for the captured
# request; the summary's top kernels also go to exits.txt. NSYS_DONE at the end.
set -o pipefail
mkdir -p /logs /work /results /ck
[ -f /work/env.sh ] && . /work/env.sh
stop() { echo "STOP: $1" | tee -a /logs/exits.txt; echo NSYS_DONE >> /logs/exits.txt; exit 1; }
[ -n "$REPO_URL" ] && [ -n "$SHA" ] || stop "REPO_URL and SHA must be set"
[ -f /work/models.sh ] || stop "no /work/models.sh (drive.sh copies it in)"
. /work/models.sh
model_pins "$MODEL" || stop "MODEL must be 27b, 35b or gemma"
IN=${1:-2048}; OUT=${2:-1}; MODE=${3:-gpu}; CK=/ck/$MODEL; NAME=nsys-$MODEL-${IN}x$OUT
case $MODE in
  gpu)  TRACE=cuda,nvtx; COLLECT="--sample=none --cpuctxsw=none"; REPORTS="cuda_gpu_kern_sum cuda_gpu_trace" ;;
  host) TRACE=cuda,nvtx,osrt; COLLECT="--sample=process-tree --cpuctxsw=process-tree"; NAME=$NAME-host
        REPORTS="cuda_gpu_kern_sum cuda_gpu_trace cuda_api_sum osrt_sum" ;;
  *) stop "the third argument is gpu or host, not $MODE" ;;
esac
export PATH=/usr/local/cuda/bin:/root/.cargo/bin:/opt/hf/bin:$PATH CUDA_COMPUTE_CAP=90 SCRATCHY_GPU=h100
run() { local name=$1 t0 rc; shift; t0=$(date +%s); "$@" >/logs/$name.log 2>&1; rc=$?; echo "EXIT $name $rc WALL=$(( $(date +%s)-t0 ))s" | tee -a /logs/exits.txt; return $rc; }
waitready() { local i; for i in $(seq 1 $1); do curl -s -o /dev/null http://127.0.0.1:8000/v1/models && return 0; kill -0 $2 2>/dev/null || return 1; sleep 5; done; return 1; }

# ── setup: the toolchain, Nsight Systems (from the CUDA apt repository the image carries), the checkpoint
run apt sh -c 'apt-get update -qq && apt-get install -y -qq git curl jq pkg-config libssl-dev ca-certificates build-essential python3-venv' || stop apt
command -v nsys >/dev/null || run nsys-apt sh -c 'apt-get install -y -qq cuda-nsight-systems-12-9 || apt-get install -y -qq nsight-systems' || stop "Nsight Systems install"
NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys /usr/local/cuda/bin/nsys 2>/dev/null | head -1)
[ -x "$NSYS" ] || stop "no nsys binary after the install"
run versions sh -c "nvidia-smi; nvcc --version; $NSYS --version" || stop "nvidia-smi, nvcc or nsys"
run rustup sh -c 'curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal' || stop rustup
python3 -m venv /opt/hf
run hfpip /opt/hf/bin/pip install huggingface_hub || stop "huggingface_hub"
WANT=$(pin_want /work/pin.txt)
run ckpt fetch /opt/hf/bin/hf /logs/hf-download.log || stop "checkpoint download or sha mismatch ($(tail -1 /logs/hf-download.log))"

# ── build the one SHA
run clone sh -c "git clone $REPO_URL /root/pr && cd /root/pr && git fetch origin ${FETCH_REFS:-} && { git cat-file -e $SHA^{commit} 2>/dev/null || git fetch origin $SHA; } && git checkout --detach $SHA && git submodule update --init --recursive" || stop clone
[ "$(git -C /root/pr rev-parse HEAD)" = "$SHA" ] || stop "checkout is not $SHA"
cd /root/pr/backends/cuda || stop "no backends/cuda at $SHA"
run build cargo build --release --features "$(scratchy_features)" || stop "cuda build"
BIN=/root/pr/backends/cuda/target/release/cuda

# ── serve under nsys, warm up, capture one request
"$NSYS" launch --session-new=scr --trace=$TRACE --cuda-graph-trace=node \
  $BIN serve $CK $SFLAGS >/logs/serve.log 2>&1 &
SP=$!
waitready 360 $SP || { tail -40 /logs/serve.log | tee -a /logs/exits.txt; stop "serve did not come up under nsys"; }
A="bench serve --base-url http://127.0.0.1:8000 --tokenizer $CK --dataset-name random --ignore-eos --max-concurrency 1 --request-rate inf --seed 0 --temperature 0 --input-len $IN --output-len $OUT"
run warm $BIN $A --num-prompts 2 || stop "warm-up"
# CPU sampling and context switches are start-time settings: off for the GPU timeline, on for `host`.
run nsys-start "$NSYS" start --session=scr $COLLECT --output=/results/$NAME --force-overwrite=true || stop "nsys start"
run capture $BIN $A --num-prompts 1 --save-result --result-dir /results --result-filename $NAME-bench.json || stop "captured request"
run nsys-stop "$NSYS" stop --session=scr || stop "nsys stop"
kill $SP 2>/dev/null; wait $SP 2>/dev/null
[ -s /results/$NAME.nsys-rep ] || stop "no report written"
run stats "$NSYS" stats $(printf -- '--report %s ' $REPORTS) --format csv --output /results/$NAME /results/$NAME.nsys-rep || stop "nsys stats"
echo "TTFT_MS $(jq -r '.mean_ttft_ms' /results/$NAME-bench.json) (the captured request, under nsys)" | tee -a /logs/exits.txt
# The 15 kernels with the most GPU time: share %, total ns, instances, name.
f=$(ls /results/${NAME}_cuda_gpu_kern_sum*.csv 2>/dev/null | head -1)
# Its columns are bare numbers, then the quoted name (which may hold commas).
[ -n "$f" ] && sed -n '2,16p' "$f" | awk -F, '{n=$9; for (i=10; i<=NF; i++) n=n "," $i; printf "KERNEL %s%% total_ns=%s n=%s %s\n", $1, $2, $3, n}' | tee -a /logs/exits.txt
echo NSYS_DONE >> /logs/exits.txt
