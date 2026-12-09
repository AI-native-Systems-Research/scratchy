# What every pod-side run script does the same way, stated once: the exports, a step (`run`), a stop
# (`stop`), GPU hygiene, the server helpers, the clone and the setup steps. drive.sh copies it in
# beside models.sh; e2e.sh, kernels.sh, nsys.sh and matrix.sh source it as /work/pod.sh, after
# setting DONE (their last line, which drive.sh waits for). Sourcing it defines functions and
# exports; it runs nothing.
# shellcheck shell=bash

export PATH=/usr/local/cuda/bin:/root/.cargo/bin:/opt/hf/bin:$PATH CUDA_COMPUTE_CAP=90 SCRATCHY_GPU=h100

# Step $1: the rest of the arguments run with their output in /logs/$1.log, and its exit code and
# wall time in exits.txt.
run() { local name=$1 t0 rc; shift; t0=$(date +%s); "$@" >/logs/$name.log 2>&1; rc=$?; echo "EXIT $name $rc WALL=$(( $(date +%s)-t0 ))s" | tee -a /logs/exits.txt; return $rc; }
# A step the run cannot go on without failed: why, the GPU hygiene so far (a script with no /results,
# or no hygiene file, copies nothing), and the script's DONE marker.
stop() { echo "STOP: $1" | tee -a /logs/exits.txt; cp /logs/gpu-hygiene.txt /results/ 2>/dev/null; echo $DONE >> /logs/exits.txt; exit 1; }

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
# A fresh server, its pid in SP: GPU hygiene first, its memory sampled from before it starts, and
# its start and ready times. $1 its tag (mem-<tag>, server-<tag>.json), $2 its engine, $3 its name
# in the hygiene log and the STOP line, $4 its log, $5 how many 5 s waits it gets to answer, the
# rest its command. server_stop ($1 its name in the hygiene log) kills it and ends the sampling.
server_start() {
  local tag=$1 engine=$2 name=$3 log=$4 wait=$5 t0; shift 5
  gpu_clean "before $name" || gpu_wait_clean "before $name"
  mem_start "$tag"
  t0=$EPOCHREALTIME
  "$@" >"$log" 2>&1 &
  SP=$!
  waitready "$wait" "$SP" || { tail -40 "$log" | tee -a /logs/exits.txt; kill "$SP" 2>/dev/null; mem_stop; stop "$name did not come up"; }
  server_json "$tag" "$engine" "$t0" "$EPOCHREALTIME"
}
server_stop() { kill_server "$SP" "$1"; mem_stop; }

# ── setup steps; each script runs them in its own order
# apt: the packages every script needs, then its own ($@).
apt_setup() { run apt sh -c "apt-get update -qq && apt-get install -y -qq git curl jq pkg-config libssl-dev ca-certificates build-essential $*" || stop apt; }
# rustup's minimal profile, plus the components $1 names (comma-separated), if any.
rustup_setup() { run rustup sh -c "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal${1:+ -c $1}" || stop rustup; }
# vLLM installs in the background while scratchy builds and runs (pip only downloads);
# vllm_pip_wait waits for it, and stops the run if it failed.
vllm_pip_start() {
  python3 -m venv /opt/vllm
  ( t0=$(date +%s); /opt/vllm/bin/pip install $VLLM_PIP >/logs/vllm-pip.log 2>&1; rc=$?; echo "EXIT vllm-pip $rc WALL=$(( $(date +%s)-t0 ))s" >> /logs/exits.txt ) &
  VPIP=$!
}
vllm_pip_wait() { wait "$VPIP"; grep -q "EXIT vllm-pip 0" /logs/exits.txt || stop "vllm pip install"; }
# Step `clone`: REPO_URL into /root/pr, FETCH_REFS fetched, and each SHA in $2… the clone lacks
# fetched, then the git commands $1 in /root/pr (the checkout or worktrees the script builds from).
clone_then() { local then=$1; shift; run clone sh -c "git clone $REPO_URL /root/pr && cd /root/pr && git fetch origin ${FETCH_REFS:-} && for s in $*; do git cat-file -e \$s^{commit} 2>/dev/null || git fetch origin \$s; done && $then" || stop clone; }
# /root/pr checked out at $1 and, when $2 is given, /root/base a worktree at $2 (step `base`), each
# checked against the SHA it was asked for.
clone_at() {
  clone_then "git checkout --detach $1 && git submodule update --init --recursive" "$1" ${2:+"$2"}
  if [ -n "$2" ]; then
    run base sh -c "cd /root/pr && git worktree add --detach /root/base $2 && git -C /root/base submodule update --init --recursive" || stop base
    [ "$(git -C /root/base rev-parse HEAD)" = "$2" ] || stop "the base worktree is not at BASE"
  fi
  [ "$(git -C /root/pr rev-parse HEAD)" = "$1" ] || stop "the checkout is not at SHA"
}
# The huggingface_hub venv, then the pinned checkpoint into $CK (models.sh's pin_want and fetch).
ckpt_setup() {
  python3 -m venv /opt/hf
  run hfpip /opt/hf/bin/pip install huggingface_hub || stop "huggingface_hub"
  WANT=$(pin_want /work/pin.txt)
  run ckpt fetch /opt/hf/bin/hf /logs/hf-download.log || stop "checkpoint download or sha mismatch ($(tail -1 /logs/hf-download.log))"
}
