#!/bin/bash
# usage: drive.sh POD SCRIPT PIN|- [script args...]
# Runs SCRIPT (kernels.sh, e2e.sh, nsys.sh or matrix.sh) in a fresh H100 pod named POD, waits for
# its last line, copies its logs and results to $WORKDIR/logs/POD, and deletes the pod, always.
# One pod per call. matrix.sh's arguments are checked before the pod is created; its smoke run
# (matrix.sh smoke C:IN ...) ends with its SMOKE verdict and GPU_HELD, the seconds the pod existed.
#
# Environment (README.md): NAMESPACE (required), KUBE_CONTEXT (default: kubectl's current one),
# WORKDIR (default: the current directory), the pod template's fields (IMAGE, NODE_SELECTOR_KEY,
# NODE_SELECTOR_VALUE, TOLERATION_KEY, TOLERATION_VALUE, HF_SECRET), and what the run script reads
# (REPO_URL, SHA, BASE, SHA_A, SHA_B, MODEL, FETCH_REFS, VLLM_VERSION, VLLM_PIP), handed to the pod as /work/env.sh.
# BASELINE_COHERENCE, if set, is a local coherence-scr.json e2e.sh compares its tokens against.
set -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
: "${NAMESPACE:?set NAMESPACE}"
WORKDIR=${WORKDIR:-$PWD}
export IMAGE=${IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu22.04}
export NODE_SELECTOR_KEY=${NODE_SELECTOR_KEY:-cloud.google.com/gke-accelerator}
export NODE_SELECTOR_VALUE=${NODE_SELECTOR_VALUE:-nvidia-h100-80gb}
export TOLERATION_KEY=${TOLERATION_KEY:-nvidia.com/gpu}
export TOLERATION_VALUE=${TOLERATION_VALUE:-present}
export HF_SECRET=${HF_SECRET:-hf-token}
k(){ kubectl ${KUBE_CONTEXT:+--context "$KUBE_CONTEXT"} -n "$NAMESPACE" "$@"; }
POD=$1; SCR=$2; PIN=$3; shift 3
[ -n "$POD" ] && [ -f "$SCR" ] && [ "$PIN" = - -o -f "$PIN" ] || { echo "usage: drive.sh POD SCRIPT PIN|- [args...]"; exit 2; }
# matrix.sh's mode and cells are checked here, before any pod exists (models.sh's matrix_args).
SMOKE=""
if [ "$(basename "$SCR")" = matrix.sh ]; then
  ( . "$SD/models.sh" && matrix_args "$@" ) || exit 2
  [ "$1" = smoke ] && SMOKE=1
fi
abs(){ echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
SCR=$(abs "$SCR"); [ "$PIN" = - ] || PIN=$(abs "$PIN")
[ -z "$BASELINE_COHERENCE" ] || BASELINE_COHERENCE=$(abs "$BASELINE_COHERENCE")
cd "$WORKDIR" || exit 1
mkdir -p logs/$POD
render=logs/$POD/pod.yml
sed "s|\${POD}|$POD|; s|\${NAMESPACE}|$NAMESPACE|; s|\${IMAGE}|$IMAGE|; s|\${NODE_SELECTOR_KEY}|$NODE_SELECTOR_KEY|; s|\${NODE_SELECTOR_VALUE}|$NODE_SELECTOR_VALUE|; s|\${TOLERATION_KEY}|$TOLERATION_KEY|; s|\${TOLERATION_VALUE}|$TOLERATION_VALUE|; s|\${HF_SECRET}|$HF_SECRET|" \
  "$SD/pod-template.yml" > $render || exit 1
grep -q "^  name: $POD$" $render && ! grep -q '\${' $render || { echo "pod template did not render: $render"; exit 1; }
env_sh=logs/$POD/env.sh
for v in REPO_URL SHA BASE SHA_A SHA_B MODEL FETCH_REFS VLLM_VERSION VLLM_PIP; do
  [ -n "${!v}" ] && printf 'export %s=%q\n' "$v" "${!v}"
done > $env_sh
alive(){ for i in 1 2 3 4 5; do k get pod $POD >/dev/null 2>&1 && return 0; /bin/sleep 60; done; return 1; }
! k get pod $POD >/dev/null 2>&1 || { echo "NOT RUN: $POD already exists"; exit 1; }
# From here the pod is this run's: delete it on every exit.
trap 'k delete pod $POD --ignore-not-found' EXIT
T0=$(date +%s)
k apply -f $render && k wait --for=condition=Ready pod/$POD --timeout=900s || exit 1
k exec $POD -- mkdir -p /work
[ "$PIN" != - ] && k cp "$PIN" $POD:/work/pin.txt
[ -n "$BASELINE_COHERENCE" ] && k cp "$BASELINE_COHERENCE" $POD:/work/baseline-coherence.json
k cp $env_sh $POD:/work/env.sh
k cp "$SCR" $POD:/work/run.sh
for f in ab.py coh.py cmp.py report.py pids.py models.sh pod.sh; do k cp "$SD/$f" $POD:/work/$f; done
k exec $POD -- sh -c "nohup bash /work/run.sh $* >/work/run.out 2>&1 &"
until k exec $POD -- grep -q -E "MODEL_DONE|K_DONE|NSYS_DONE|MATRIX_DONE|STOP" /logs/exits.txt 2>/dev/null; do alive || { echo "POD GONE: $POD"; k get events --field-selector involvedObject.name=$POD 2>&1 | tail -5; exit 1; }; /bin/sleep 45; done
k exec $POD -- sh -c 'cat /logs/exits.txt' > logs/$POD/exits.txt
for f in $(k exec $POD -- sh -c 'ls /logs'); do k exec $POD -- cat /logs/$f > logs/$POD/$f 2>/dev/null; done
# The results come out in two parts: one tar of everything but the built binaries and Nsight files,
# then each of those on its own. A single stream that carried the ~55 MB binaries arrived cut short
# (2026-12-02).
mkdir -p logs/$POD/results/results
k exec $POD -- tar cf - -C /results --exclude='./cuda-*' --exclude='./scr-*' --exclude='./*.nsys-rep' --exclude='./*.sqlite' . 2>/dev/null | tar xf - -C logs/$POD/results/results
for b in $(k exec $POD -- sh -c 'cd /results && ls -d cuda-* scr-* *.nsys-rep *.sqlite 2>/dev/null'); do
    k exec $POD -- cat /results/$b > logs/$POD/results/results/$b
done
want=$(k exec $POD -- sh -c 'ls /results | wc -l')
got=$(ls logs/$POD/results/results | wc -l)
[ "$want" -eq "$got" ] || echo "RESULTS SHORT: $got of $want files copied from $POD" | tee -a logs/$POD/exits.txt
k delete pod $POD; k get pods
# A smoke's verdict (none when it stopped first) and the seconds from `k apply` to the pod's deletion,
# scheduling and the image pull included: an upper bound on its GPU time.
if [ -n "$SMOKE" ]; then
  grep '^SMOKE ' logs/$POD/exits.txt || echo "SMOKE FAIL, no verdict: $(grep -m1 '^STOP' logs/$POD/exits.txt)" | tee -a logs/$POD/exits.txt
  echo "GPU_HELD $(( $(date +%s) - T0 ))s $POD" | tee -a logs/$POD/exits.txt
fi
echo POD_DONE $POD
