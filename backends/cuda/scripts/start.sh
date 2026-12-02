#!/bin/bash
# usage: start.sh SCENARIO ENGINE MODEL [REP]
#        start.sh record DIR...   (rebuild each pod logs DIR's start-*.json from its saved files)
#   SCENARIO s1 (the engine's image, weights on disk: downloaded first, outside the clock) | s2
#            (the engine's image, weights downloaded, inside the clock) | s3 (installed from source
#            or PyPI in a minimal CUDA pod, weights downloaded in the pod)
#            In s1 and s2 the weights come from one init container both engines share, into the
#            pod's own emptyDir (node-local scratch, as e2e.sh's /ck): no claim, no shared volume.
#   ENGINE   scratchy | vllm;  MODEL 27b | 35b | gemma;  REP the repetition (default 1)
# Times one pod from creation to the first answer (README.md, "Start time"): it renders a variant
# of pod-template.yml (the engine's image, an entry script that stamps each phase with
# `date -u +%s.%N`, the downloader init container and its emptyDir), creates the pod, waits for the entry
# script's START_DONE, and writes $WORKDIR/logs/POD/start-SCENARIO-ENGINE-MODEL.json from the pod's
# creationTimestamp, its PodScheduled condition, its events and the in-pod stamps. The pod is
# deleted always (also on failure or Ctrl-C); a pod of that name that already exists is a NOT RUN.
#
# Environment (README.md): NAMESPACE (required), KUBE_CONTEXT, WORKDIR, the pod template's fields
# (NODE_SELECTOR_KEY, NODE_SELECTOR_VALUE, TOLERATION_KEY, TOLERATION_VALUE, HF_SECRET), and:
#   SHA             the full commit every scratchy run times: s3 builds it, and s1 and s2 pull its
#                   image, models.sh's scratchy_image (SCRATCHY_IMAGE_REPO:<sha8>-<stem>)
#   SCRATCHY_IMAGE_REPO  where that image was pushed (s1, s2 scratchy), e.g. quay.io/<you>/scratchy-cuda
#   VLLM_IMAGE      default vllm/vllm-openai:v0.31.0;   VLLM_VERSION (s3) default 0.31.0
#   DOWNLOADER_IMAGE (s1, s2) default python:3.12-slim;   CUDA_DEVEL_IMAGE (s3) default
#                   nvidia/cuda:12.9.1-devel-ubuntu22.04
#   REPO_URL        the repository s3 clones scratchy from
#   DRY_RUN=1       render the pod and print it through `kubectl --dry-run=client -o yaml`; create
#                   nothing
set -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
SCEN=$1; ENGINE=$2; MODEL=$3; REP=${4:-1}
k(){ kubectl ${KUBE_CONTEXT:+--context "$KUBE_CONTEXT"} -n "$NAMESPACE" "$@"; }
notrun(){ echo "NOT RUN: $*"; exit 2; }
# ── the record: Kubernetes' times (1 s resolution) and the pod's own stamps. One rule for a run that
# just ended and for `start.sh record DIR...`: it reads only the pod's saved pod.json, events.json and
# phases.txt (the scenario, engine, model and repetition from the pod's name; the image and the
# checkpoint from its spec), so a record can be rebuilt with no kubectl. ──
record() {
  local d=$1 pod scen engine model rep
  [ -s "$d/pod.json" ] && [ -f "$d/events.json" ] && [ -f "$d/phases.txt" ] ||
    { echo "NOT RECORDED: $d lacks pod.json, events.json or phases.txt"; return 1; }
  pod=$(jq -r .metadata.name "$d/pod.json")
  IFS=- read -r scen engine model rep <<<"${pod#scratchy-cuda-start-}"
  jq -n --arg scenario "$scen" --arg engine "$engine" --arg model "$model" --argjson rep "${rep#r}" --arg pod "$pod" \
    --slurpfile podjson "$d/pod.json" --slurpfile events "$d/events.json" --rawfile phases "$d/phases.txt" '
  def t: sub("\\.[0-9]+"; "") | sub("(?<z>[+-][0-9]{2}:[0-9]{2}|Z)$"; "Z") | fromdateiso8601;
  ($podjson[0]) as $p
  | ($p.spec.containers | map(select(.name == "engine")) | first) as $engine_c
  | ($engine_c.env // [] | map({key: .name, value: .value}) | from_entries) as $env
  | ($p.metadata.creationTimestamp | t) as $created
  | ($p.status.conditions // [] | map(select(.type == "PodScheduled")) | first | .lastTransitionTime | t?) as $scheduled
  | ($events[0].items // [] | map({reason, message, at: ((.eventTime // .firstTimestamp // .lastTimestamp) | t?), container: .involvedObject.fieldPath})) as $ev
  | ($phases | split("\n") | map(select(test("^[a-z_]+ [0-9.]+$")) | split(" ") | {key: .[0], value: (.[1] | tonumber)}) | from_entries) as $ph
  | ($ev | map(select(.reason == "Pulling" and (.container // "" | test("engine")))) | first | .at) as $pulling
  | ($ev | map(select(.reason == "Pulled" and (.container // "" | test("engine")))) | first) as $pulled
  | {scenario: $scenario, engine: $engine, model: $model, rep: $rep, pod: $pod, image: $engine_c.image, checkpoint: "\($env.REPO)@\($env.REV)",
     commit: (if $engine == "scratchy" and ($env.SHA // "") != "" then $env.SHA else null end),
     created_s: $created, scheduled_s: $scheduled, node: $p.spec.nodeName,
     image_cached: (($pulled.message // "") | test("already present")),
     pulled_message: $pulled.message,
     stamps: $ph, events: $ev,
     answer: {http_200: ($phases | test("HTTP 200")), paris: ($phases | test("PARIS yes")), failed: ($phases | test("FAILED"))},
     phases: {
       schedule: (if $scheduled then $scheduled - $created else null end),
       # An image already on the node pulls in no time: 0, with image_cached saying so.
       pull: (if $pulling and $pulled.at then $pulled.at - $pulling
              elif (($pulled.message // "") | test("already present")) then 0 else null end),
       install: (if $ph.install_done then $ph.install_done - $ph.install_start else null end),
       weights: (if $ph.weights_done then $ph.weights_done - $ph.weights_start else null end),
       server_init: (if $ph.server_ready then $ph.server_ready - $ph.server_start else null end),
       first_answer: (if $ph.france_back then $ph.france_back - $ph.france_sent else null end)},
     wall_s: (if $ph.france_back then $ph.france_back - $created else null end),
     scheduling_over_60s: (if $scheduled then ($scheduled - $created) > 60 else null end)}
  # The start time. s1 (weights on disk): schedule + pull + server init + first answer, the download
  # before it recorded as its own phase and left out. s2, s3: the wall clock, creation to answer.
  | .clock = (if $scenario == "s1" then "schedule + pull + server_init + first_answer (the download is outside)" else "creation to answer" end)
  | .total_s = (if $scenario == "s1" then
        (if ([.phases.schedule, .phases.pull, .phases.server_init, .phases.first_answer] | all(. != null))
         then .phases.schedule + .phases.pull + .phases.server_init + .phases.first_answer else null end)
      else .wall_s end)
  # What no phase covers on the wall clock (the container start after the pull, the downloader'"'"'s
  # own setup, the gaps between stamps), so a sum of phases never passes for the wall clock unseen.
  | .unaccounted_s = (if .wall_s then .wall_s - ([.phases[] | numbers] | add) else null end)' \
    > "$d/start-$scen-$engine-$model.json" || { echo "could not assemble the record: $d"; return 1; }
}
# `start.sh record DIR...`: rebuild each DIR's start-*.json from its saved files.
if [ "$1" = record ]; then
  shift
  [ $# -gt 0 ] || notrun "record needs a pod's logs directory"
  for d in "$@"; do record "$d" || exit 1; done
  exit 0
fi
case "$SCEN" in s1|s2|s3) ;; *) notrun "SCENARIO must be s1, s2 or s3";; esac
case "$ENGINE" in scratchy|vllm) ;; *) notrun "ENGINE must be scratchy or vllm";; esac
# The pins e2e.sh serves (the checkpoint, its revision, the scratchy model feature and the pin
# file) and both engines' server flags: models.sh, shared with e2e.sh.
# shellcheck source=models.sh
. "$SD/models.sh"
model_pins "$MODEL" || notrun "MODEL must be 27b, 35b or gemma"
: "${NAMESPACE:?set NAMESPACE}"
WORKDIR=${WORKDIR:-$PWD}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.31.0}
VLLM_VERSION=${VLLM_VERSION:-0.31.0}
DOWNLOADER_IMAGE=${DOWNLOADER_IMAGE:-python:3.12-slim}
CUDA_DEVEL_IMAGE=${CUDA_DEVEL_IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu22.04}
export NODE_SELECTOR_KEY=${NODE_SELECTOR_KEY:-cloud.google.com/gke-accelerator}
export NODE_SELECTOR_VALUE=${NODE_SELECTOR_VALUE:-nvidia-h100-80gb}
export TOLERATION_KEY=${TOLERATION_KEY:-nvidia.com/gpu}
export TOLERATION_VALUE=${TOLERATION_VALUE:-present}
export HF_SECRET=${HF_SECRET:-hf-token}
POD=scratchy-cuda-start-$SCEN-$ENGINE-$MODEL-r$REP

# ── the engine's image, where its weights are, and how it serves ──
if [ "$ENGINE" = scratchy ]; then
  [[ $SHA =~ ^[0-9a-f]{40}$ ]] || notrun "SHA must be the full commit for every scratchy run"
  case "$SCEN" in
    s3) [ -n "$REPO_URL" ] || notrun "REPO_URL must be set for s3 scratchy" ;;
    *) [ -n "$SCRATCHY_IMAGE_REPO" ] || notrun "SCRATCHY_IMAGE_REPO must be set for $SCEN scratchy" ;;
  esac
fi
case "$SCEN:$ENGINE" in
  s1:scratchy|s2:scratchy) IMAGE=$(scratchy_image) ;;
  s1:vllm|s2:vllm) IMAGE=$VLLM_IMAGE ;;
  s3:*) IMAGE=$CUDA_DEVEL_IMAGE ;;
esac
CK=/ck/$MODEL
case "$ENGINE" in
  scratchy) SERVE="cuda serve $CK $SFLAGS" ;;
  vllm) SERVE="vllm serve $CK $SFLAGS $VFLAGS" ;;
esac
WANT=$(grep -v '^[[:space:]]*$' "$SD/pins/$PIN.txt" | sort | tr '\n' ' ')

# ── the entry script, run as the container starts: every phase is a `<name> <epoch>` line in
# /results/phases.txt. HTTP goes through bash's /dev/tcp: neither engine's image is assumed to
# have curl. ──
read -r -d '' COMMON <<'EOS'
set -o pipefail
mkdir -p /results
stamp() { echo "$1 $(date -u +%s.%N)" >> /results/phases.txt; }
http() {
  exec 3<>/dev/tcp/127.0.0.1/8000 || return 1
  if [ -n "$3" ]; then
    printf '%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "$1" "$2" "${#3}" "$3" >&3
  else
    printf '%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' "$1" "$2" >&3
  fi
  cat <&3; exec 3<&- 3>&-
}
fail() { echo "FAILED $1" >> /results/phases.txt; echo START_DONE >> /results/phases.txt; sleep 14400; exit 1; }
# The pinned checkpoint, downloaded by the `hf` tool, and its safetensors checked against the pin.
fetch() {
  "$1" download "$REPO" --revision "$REV" --local-dir "$CK" > /results/download.log 2>&1 || return 1
  got=$(sha256sum "$CK"/*.safetensors | cut -d' ' -f1 | sort | tr '\n' ' ')
  [ "$got" = "$WANT" ]
}
EOS
read -r -d '' TAIL <<'EOS'
stamp server_start
$SERVE > /results/server.log 2>&1 &
SP=$!
until http GET /v1/models 2>/dev/null | head -1 | grep -q ' 200'; do
  kill -0 $SP 2>/dev/null || fail server_exited
  sleep 0.2
done
stamp server_ready
BODY="{\"model\":\"$CK\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}],\"temperature\":0,\"max_tokens\":32}"
stamp france_sent
http POST /v1/chat/completions "$BODY" > /results/france.txt 2>&1
stamp france_back
head -1 /results/france.txt | grep -q ' 200' && echo "HTTP 200" >> /results/phases.txt
grep -q Paris /results/france.txt && echo "PARIS yes" >> /results/phases.txt
echo START_DONE >> /results/phases.txt
sleep 14400
EOS
case "$SCEN:$ENGINE" in
  s1:*|s2:*) BODY_SCRIPT='stamp container_start
cat /ck/.phases >> /results/phases.txt 2>/dev/null' ;;
  s3:scratchy) BODY_SCRIPT='stamp container_start
stamp install_start
export DEBIAN_FRONTEND=noninteractive PATH=/root/.cargo/bin:$PATH
{ apt-get update -qq && apt-get install -y -qq git curl ca-certificates build-essential pkg-config libssl-dev python3-venv &&
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal &&
  git clone "$REPO_URL" /root/pr && git -C /root/pr checkout --detach "$SHA" && git -C /root/pr submodule update --init --recursive &&
  cd /root/pr/backends/cuda && cargo build --release --locked --features "nvcc,serve,model/$STEM,quant/fp8-dynamic-per-channel"; } > /results/install.log 2>&1 || fail install
export PATH=/root/pr/backends/cuda/target/release:$PATH
stamp install_done
stamp weights_start
{ python3 -m venv /opt/hf && /opt/hf/bin/pip install -q huggingface_hub; } > /results/hfpip.log 2>&1 && fetch /opt/hf/bin/hf || fail weights
stamp weights_done' ;;
  s3:vllm) BODY_SCRIPT='stamp container_start
stamp install_start
export DEBIAN_FRONTEND=noninteractive
{ apt-get update -qq && apt-get install -y -qq python3-venv python3-pip &&
  python3 -m venv /opt/vllm && /opt/vllm/bin/pip install "vllm==$VLLM_VERSION"; } > /results/install.log 2>&1 || fail install
export PATH=/opt/vllm/bin:$PATH
stamp install_done
stamp weights_start
/opt/vllm/bin/pip install -q huggingface_hub > /results/hfpip.log 2>&1 && fetch /opt/vllm/bin/hf || fail weights
stamp weights_done' ;;
esac
ENTRY="$COMMON
$BODY_SCRIPT
$TAIL"
# s1's and s2's shared downloader: the same init container for both engines, so the engine's image stays the
# engine. It stamps its own phases into the volume, which the engine's entry script copies.
INIT_SCRIPT='set -o pipefail
s() { echo "$1 $(date -u +%s.%N)" >> /ck/.phases; }
s weights_start
pip install -q huggingface_hub > /ck/.hfpip.log 2>&1 || exit 1
hf download "$REPO" --revision "$REV" --local-dir "$CK" > /ck/.download.log 2>&1 || exit 1
got=$(sha256sum "$CK"/*.safetensors | cut -d" " -f1 | sort | tr "\n" " ")
[ "$got" = "$WANT" ] || { echo "sha mismatch" >> /ck/.download.log; exit 1; }
s weights_done'

# ── render: pod-template.yml with drive.sh's substitutions, then the container's command, its
# environment and volumes, and (s1, s2) the init container ──
indent() { sed "s/^/$1/"; }
cd "$WORKDIR" || exit 1
mkdir -p logs/$POD
render=logs/$POD/pod.yml
env_block() {
  cat <<EOF
$1- name: REPO
$1  value: "$REPO"
$1- name: REV
$1  value: "$REV"
$1- name: STEM
$1  value: "$STEM"
$1- name: CK
$1  value: "$CK"
$1- name: WANT
$1  value: "$WANT"
$1- name: SERVE
$1  value: "$SERVE"
$1- name: REPO_URL
$1  value: "$REPO_URL"
$1- name: SHA
$1  value: "$SHA"
$1- name: VLLM_VERSION
$1  value: "$VLLM_VERSION"
EOF
}
{
  sed "s|\${POD}|$POD|; s|\${NAMESPACE}|$NAMESPACE|; s|\${IMAGE}|$IMAGE|; s|\${NODE_SELECTOR_KEY}|$NODE_SELECTOR_KEY|; s|\${NODE_SELECTOR_VALUE}|$NODE_SELECTOR_VALUE|; s|\${TOLERATION_KEY}|$TOLERATION_KEY|; s|\${TOLERATION_VALUE}|$TOLERATION_VALUE|; s|\${HF_SECRET}|$HF_SECRET|" \
    "$SD/pod-template.yml" |
    ENTRY_YAML=$(printf '%s\n' "$ENTRY" | indent '            ') awk '
      /^    - name: builder$/ { print "    - name: engine"; next }
      /^      command: \["sleep", "14400"\]$/ {
        print "      command: [\"bash\", \"-c\"]"; print "      args:"; print "        - |"; print ENVIRON["ENTRY_YAML"]; next }
      { print }'
  env_block '        '
  case "$SCEN" in
    s1|s2) printf '      volumeMounts:\n        - name: ck\n          mountPath: /ck\n'
        printf '  initContainers:\n    - name: weights\n      image: %s\n      command: ["bash", "-c"]\n      args:\n        - |\n' "$DOWNLOADER_IMAGE"
        printf '%s\n' "$INIT_SCRIPT" | indent '          '
        printf '      env:\n'; env_block '        '
        printf '        - name: HF_TOKEN\n          valueFrom:\n            secretKeyRef:\n              name: %s\n              key: token\n              optional: true\n' "$HF_SECRET"
        printf '      volumeMounts:\n        - name: ck\n          mountPath: /ck\n'
        printf '  volumes:\n    - name: ck\n      emptyDir: {}\n' ;;
  esac
} > $render || exit 1
# Every template field filled (the entry script's own ${…} expansions are not template fields).
grep -q "^  name: $POD$" $render && ! grep -q -E '\$\{(POD|NAMESPACE|IMAGE|NODE_SELECTOR_KEY|NODE_SELECTOR_VALUE|TOLERATION_KEY|TOLERATION_VALUE|HF_SECRET)\}' $render ||
  { echo "pod template did not render: $render"; exit 1; }

if [ -n "$DRY_RUN" ]; then
  k create --dry-run=client --validate=false -o yaml -f $render
  exit $?
fi

# ── run: drive.sh's rules — a pod of that name is someone else's; ours is deleted on every exit ──
! k get pod $POD >/dev/null 2>&1 || notrun "$POD already exists"
trap 'k delete pod $POD --ignore-not-found --wait=false' EXIT
k apply -f $render || exit 1
k wait --for=condition=Ready pod/$POD --timeout=3600s >/dev/null || { echo "POD NOT READY: $POD"; k get events --field-selector involvedObject.name=$POD 2>&1 | tail -8; exit 1; }
until k exec $POD -c engine -- grep -q START_DONE /results/phases.txt 2>/dev/null; do
  k get pod $POD >/dev/null 2>&1 || { echo "POD GONE: $POD"; exit 1; }
  /bin/sleep 5
done
out=logs/$POD
k get pod $POD -o json > $out/pod.json
k get events --field-selector involvedObject.name=$POD -o json > $out/events.json
for f in phases.txt france.txt server.log install.log download.log; do
  k exec $POD -c engine -- cat /results/$f > $out/$f 2>/dev/null || rm -f $out/$f
done
[ "$SCEN" != s3 ] && k logs $POD -c weights > $out/init-weights.log 2>&1

record $out || exit 1
jq -c '{pod, total_s, wall_s, phases, image_cached, answer, scheduling_over_60s}' $out/start-$SCEN-$ENGINE-$MODEL.json
echo START_DONE $POD
