#!/bin/bash
# vllm-ref.sh's CPU checks, on the laptop or any host with bash, jq and git (README.md):
#   ./vllm-ref-test.sh [RUNS]
# Synthetic runs, laid out as drive.sh copies them out of a pod (env.sh, pod.yml, key.json from
# models.sh's matrix_key, the client's cell and warm-up logs, vLLM's serve logs, results/results/),
# kept and compared: a matching pair is reused; a changed context limit, tokenizer, vLLM tokenizer,
# prefix-cache flag, client protocol or client misses; zero, failed, incomplete or mixed
# repetitions, and a reference changed since kept, never give a ratio. RUNS, when given, is a folder
# of real full matrix runs, one per model (27b, 35b, gemma: drive.sh's logs/<pod>, as the 2026-12-09
# 528300b4 runs are): each is kept, its missing cells listed, and a smoke at today's settings
# compared against it.
# Prints PASS or FAIL per check; exits 1 when any fails.
set -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=vllm-ref.sh
. "$SD/vllm-ref.sh"
# Not under the checkout: keep refuses a temporary directory, and a checkout may sit in one.
mkdir -p "$HOME/.cache" && W=$(mktemp -d "$HOME/.cache/vllm-ref-test.XXXXXX") || exit 1
trap 'rm -rf "$W"' EXIT
REF_SH="$SD/vllm-ref.sh" HEAD_SHA=$(git -C "$SD" rev-parse HEAD) FAILS=0
GPU="NVIDIA H100 80GB HBM3, 81559 MiB, Disabled, 1980 MHz, 580.178.04"

# A run folder $1 of model $2 as drive.sh writes it, at SHA $3 (default HEAD); its key.json is
# matrix_key's at today's models.sh, with tokenizer digest tok0.
mkrun() {
  mkdir -p "$1/results/results"
  printf 'export SHA=%s\nexport MODEL=%s\n' "${3:-$HEAD_SHA}" "$2" > "$1/env.sh"
  printf 'spec:\n  containers:\n    - name: run\n      image: the-pod-image\n' > "$1/pod.yml"
  ( model_pins "$2" && CK=/ck/$2 matrix_key "$GPU" tok0 ) > "$1/key.json"
}
# vLLM's serve log of repetition $2 in run $1, its "non-default args" line as vLLM writes it for flags $3.
served() {
  flag_args "$3" | jq -r --arg q "'" --arg ck "/ck/$(env_of "$1" MODEL)" '{model_tag: $ck, model: $ck} + .
    | "(APIServer pid=1) INFO 12-09 20:03:13 [api_utils.py:286] non-default args: {"
      + (to_entries | map("\($q)\(.key)\($q): " + (if .value == "false" then "False" elif .value == "true" then "True"
          elif (.value | test("^[0-9]+$")) then .value else "\($q)\(.value)\($q)" end)) | join(", ")) + "}"' \
    > "$1/serve-matrix-vllm-r$2.log"
}
# A full matrix run's vLLM side at today's flags: both servers, its resolved packages.
vllm_side() {
  local r; for r in $MATRIX_REPS; do served "$1" $r "$MATRIX_VLLM_FLAGS"; done
  printf 'torch 2.13.0\ntransformers 5.17.0\nvllm %s\n' "$VLLM_VERSION" > "$1/results/results/matrix-vllm-versions.txt"
}
# Run $1's cell of tag $2 at concurrency $3, prompt length $4: its result as the client saves it with
# output_throughput $5, then jq filter $6 applied, and its cell and warm-up logs (URL $URL if set).
cell() {
  local n; n=$(cell_requests "$3")
  jq -n --argjson c "$3" --argjson in "$4" --argjson out "$MATRIX_OUT" --argjson n "$n" --argjson tok "$5" \
    "{completed: \$n, failed: 0, max_concurrency: \$c, total_input_tokens: (\$n * \$in),
      total_output_tokens: (\$n * \$out), output_throughput: \$tok, median_ttft_ms: 50, median_tpot_ms: 5,
      started_unix_s: 1796847026} | ${6:-.}" > "$1/results/results/$2-c$3-$4-$MATRIX_OUT.json"
  printf 'API URL: %s\nnum_prompts: %s, input_len: %s\n' "${URL:-http://127.0.0.1:8000/v1/completions}" "$n" "$4" > "$1/cell-$2-c$3-$4.log"
  printf 'num_prompts: %s, input_len: %s\n' "$MATRIX_WARMUPS" "$4" > "$1/warm-$2-c$3-$4.log"
}
# The two cells every synthetic run has: 1:128 and 4:1024 (the matrix's first column and row).
C1=${MATRIX_CONC%% *} I1=${MATRIX_IN%% *} C2=$(echo $MATRIX_CONC | cut -d' ' -f2) I2=$(echo $MATRIX_IN | cut -d' ' -f2)
# The first and last repetition (models.sh).
RF=${MATRIX_REPS%% *} RL=${MATRIX_REPS##* }
# A reference run $1 (model 35b): vLLM at 200 tok/s, both repetitions of both cells.
refrun() { mkrun "$1" 35b "$2"; vllm_side "$1"; local r; for r in $MATRIX_REPS; do cell "$1" matrix-vllm-r$r $C1 $I1 200; cell "$1" matrix-vllm-r$r $C2 $I2 200; done; }
# A smoke run $1 (model 35b): scratchy at 100 tok/s, once, at both cells.
smokerun() { mkrun "$1" 35b "$2"; cell "$1" smoke-scr-b-r$RF $C1 $I1 100; cell "$1" smoke-scr-b-r$RF $C2 $I2 100; }

# keep RUN NAME: keeps RUN as $W/ref-NAME (out, rc). vs REF RUN: compares (out, rc).
keep_as() { out=$("$REF_SH" keep "$1" "$W/ref-$2" 2>&1); rc=$?; }
vs() { out=$("$REF_SH" compare "$1" "$2" 2>&1); rc=$?; }
# expect NAME RC PATTERN...: the last call exited RC and printed a line matching each PATTERN
# (grep -E), or none matching one written !PATTERN.
expect() {
  local name=$1 want=$2 p bad=""; shift 2
  [ "$rc" = "$want" ] || bad="exit $rc, not $want"
  for p in "$@"; do
    if [ "${p#!}" != "$p" ]; then ! grep -q -E -- "${p#!}" <<< "$out" || bad="$bad; a line matches ${p#!}"
    else grep -q -E -- "$p" <<< "$out" || bad="$bad; no line matches $p"; fi
  done
  if [ -z "$bad" ]; then echo "PASS $name"; else echo "FAIL $name: ${bad#; }"; echo "$out" | sed 's/^/    /'; FAILS=$((FAILS + 1)); fi
}

# ── a matching pair is reused, and says where its vLLM numbers come from ─
refrun "$W/r"; smokerun "$W/s"
keep_as "$W/r" base; expect "keep: both cells, both repetitions" 0 "^KEPT 4 vLLM files of 35b" "!^MISSING c=$C1 in=$I1 " "!^MISSING c=$C2 in=$I2 "
B=$W/ref-base
vs "$B" "$W/s"
expect "match: a ratio per cell, the reference's date and SHA, never this head's" 0 \
  "^REFERENCE vLLM cells of 35b measured 2026-[0-9-]+T.* at ${HEAD_SHA:0:8} .*: reused, not measured at this run's ${HEAD_SHA:0:8}" \
  "^MATCH c=$C1 in=$I1 out=$MATRIX_OUT scratchy r$RF vs vLLM r${MATRIX_REPS// /,r} of .*output_throughput 100/200=0.5 " \
  "^MATCH c=$C2 in=$I2 " "^COMPARED matched=2 missed=0$" "!KEY MISS"
# A scratchy-only change: the reference at the commit before, whose client is the same.
OLD=$(git -C "$SD" log -1 --format=%H "HEAD~1" 2>/dev/null)
if [ -n "$OLD" ] && [ "$(git -C "$SD" rev-parse "$OLD:crates/benches")" = "$(git -C "$SD" rev-parse HEAD:crates/benches)" ]; then
  refrun "$W/r-old" "$OLD"; keep_as "$W/r-old" old; vs "$W/ref-old" "$W/s"
  expect "a scratchy-only change still matches, labelled with the reference's SHA" 0 "at ${OLD:0:8} .*not measured at this run's ${HEAD_SHA:0:8}" "^COMPARED matched=2 missed=0$"
fi
# A client change: the reference at the commit before the bench client last changed.
CHG=$(git -C "$SD" log -1 --format=%H -- "$SD/../../../crates/benches" 2>/dev/null)
if [ -n "$CHG" ] && git -C "$SD" rev-parse -q --verify "$CHG~1" >/dev/null; then
  refrun "$W/r-cli" "$(git -C "$SD" rev-parse "$CHG~1")"; keep_as "$W/r-cli" cli; vs "$W/ref-cli" "$W/s"
  expect "a changed client misses" 1 "^KEY MISS client: reference crates/benches" "!^MATCH" "^COMPARED matched=0 missed=2$"
fi

# ── a changed key field misses, with its reason ─
cp -R "$W/s" "$W/s-ctx"; ( model_pins 35b && CK=/ck/35b MATRIX_VLLM_FLAGS=${MATRIX_VLLM_FLAGS/$CONTEXT/$((CONTEXT * 2))} matrix_key "$GPU" tok0 ) > "$W/s-ctx/key.json"
vs "$B" "$W/s-ctx"; expect "a changed context limit misses" 1 "^KEY MISS vLLM max_model_len: reference $CONTEXT, this run $((CONTEXT * 2))$" "!^MATCH" "^COMPARED matched=0 missed=2$"
cp -R "$W/s" "$W/s-tok"; jq '.tokenizer = "tok1"' "$W/s/key.json" > "$W/s-tok/key.json"
vs "$B" "$W/s-tok"; expect "a changed tokenizer misses" 1 "^KEY MISS tokenizer: reference tok0, this run tok1$" "!^MATCH"
cp -R "$W/s" "$W/s-cls"; ( model_pins 35b && CK=/ck/35b TOKENIZER_CLASS=Qwen2Tokenizer matrix_key "$GPU" tok0 ) > "$W/s-cls/key.json"
vs "$B" "$W/s-cls"; expect "a different vLLM tokenizer class misses" 1 "^KEY MISS vllm_tokenizer_class: reference $TOKENIZER_CLASS, this run Qwen2Tokenizer$" "!^MATCH"
cp -R "$W/s" "$W/s-pfx"; jq '.vllm_flags |= sub(" --no-enable-prefix-caching"; "")' "$W/s/key.json" > "$W/s-pfx/key.json"
vs "$B" "$W/s-pfx"; expect "a changed prefix-cache flag misses" 1 "^KEY MISS vLLM enable_prefix_caching: reference false, this run unrecorded$" "!^MATCH"
cp -R "$W/s" "$W/s-vtok"; jq '.vllm_flags |= sub(" --tokenizer [^ ]+"; "")' "$W/s/key.json" > "$W/s-vtok/key.json"
vs "$B" "$W/s-vtok"; expect "a vLLM without the tokenizer directory misses" 1 "^KEY MISS vLLM tokenizer: reference $VLLM_TOKENIZER, this run unrecorded$" "!^MATCH"
mkdir -p "$W/r-pfx"; cp -R "$W/r/." "$W/r-pfx"; for r in $MATRIX_REPS; do served "$W/r-pfx" $r "${MATRIX_VLLM_FLAGS/--no-/--}"; done
keep_as "$W/r-pfx" pfx; vs "$W/ref-pfx" "$W/s"; expect "a reference served with its prefix cache on misses" 1 "^KEY MISS vLLM enable_prefix_caching: reference true, this run false$" "!^MATCH"
cp -R "$W/s" "$W/s-url"; URL=http://127.0.0.1:8000/v1/chat/completions cell "$W/s-url" smoke-scr-b-r$RF $C1 $I1 100
vs "$B" "$W/s-url"; expect "a changed client protocol misses that cell" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: client protocol: .*/v1/chat/completions vs .*/v1/completions" "^MATCH c=$C2 in=$I2 " "^COMPARED matched=1 missed=1$"
cp -R "$W/s" "$W/s-old"; rm "$W/s-old/key.json"
vs "$B" "$W/s-old"; expect "a run that recorded no settings misses" 1 "^KEY MISS checkpoint: unrecorded in this run$" "^KEY MISS vLLM server flags: unrecorded in this run$" "!^MATCH"
cp -R "$W/s" "$W/s-mod"; printf 'export SHA=%s\nexport MODEL=gemma\n' "$HEAD_SHA" > "$W/s-mod/env.sh"
vs "$B" "$W/s-mod"; expect "another model misses" 1 "^KEY MISS model: reference 35b, this run gemma$" "!^MATCH"
# A field matrix_key records, deleted from both sides, or empty on both, is unrecorded: a miss.
for c in "deleted:del(.gpu)" "empty:.gpu = \"\""; do
  name=${c%%:*}; mkdir -p "$W/r-$name"; cp -R "$W/r/." "$W/r-$name"; cp -R "$W/s" "$W/s-$name"
  jq "${c#*:}" "$W/r/key.json" > "$W/r-$name/key.json"; jq "${c#*:}" "$W/s/key.json" > "$W/s-$name/key.json"
  keep_as "$W/r-$name" "$name"; vs "$W/ref-$name" "$W/s-$name"
  expect "a field $name on both sides misses" 1 "^KEY MISS gpu: unrecorded in the reference$" "!^MATCH"
done
# A probe that failed (matrix_key given nothing) records null, and the run it describes misses.
cp -R "$W/s" "$W/s-notok"; ( model_pins 35b && CK=/ck/35b matrix_key "$GPU" "" ) > "$W/s-notok/key.json"
vs "$B" "$W/s-notok"; expect "a run whose tokenizer is unrecorded misses" 1 "^KEY MISS tokenizer: unrecorded in this run$" "!^MATCH"
out=$(jq -c '.tokenizer' "$W/s-notok/key.json"); rc=0; expect "matrix_key records an empty probe as null" 0 "^null$"

# ── zero, failed, incomplete or mixed repetitions never give a ratio ─
mkdir -p "$W/r-bad"; cp -R "$W/r/." "$W/r-bad"
rm "$W/r-bad/results/results/matrix-vllm-r"*"-c$C2-$I2-$MATRIX_OUT.json"
cell "$W/r-bad" matrix-vllm-r$RL $C1 $I1 200 '.failed = 1 | .completed -= 1'
keep_as "$W/r-bad" bad; expect "keep lists what is missing" 0 "^KEPT 2 " "!^MISSING c=$C1 in=$I1 " "^MISSING c=$C2 in=$I2 r$RF: no file \(missing, not zero\)$" "^MISSING c=$C2 in=$I2 r$RL: "
vs "$W/ref-bad" "$W/s"
expect "a missing cell (both repetitions) and a failed repetition give no ratio" 1 \
  "^NO COMPARISON c=$C2 in=$I2 out=$MATRIX_OUT: reference has no r$RF \(missing, not zero\); reference has no r$RL" \
  "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: matrix-vllm-r$RL-c$C1-$I1-$MATRIX_OUT.json: 1 failed$" "!^MATCH"
# NAME:FILTER:REASON, FILTER applied to a reference's first repetition and REASON its NO COMPARISON's.
for c in "incomplete:.completed -= 1:completed" \
         "zero:.completed = 0 | .total_input_tokens = 0 | .total_output_tokens = 0 | .output_throughput = 0:0 completed" \
         "no-metric:del(.median_tpot_ms):a metric is missing" "wrong-length:.total_input_tokens += 1: in and "; do
  name=${c%%:*} rest=${c#*:}; mkdir -p "$W/r-$name"; cp -R "$W/r/." "$W/r-$name"
  cell "$W/r-$name" matrix-vllm-r$RF $C1 $I1 200 "${rest%:*}"
  keep_as "$W/r-$name" "$name"; vs "$W/ref-$name" "$W/s"
  expect "a repetition $name gives no ratio" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: matrix-vllm-r$RF-c$C1-$I1-$MATRIX_OUT.json: .*${rest##*:}" "^MATCH c=$C2 "
done
mkdir -p "$W/r-one"; cp -R "$W/r/." "$W/r-one"; rm "$W/r-one/results/results/matrix-vllm-r$RL-c$C1-$I1-$MATRIX_OUT.json"
keep_as "$W/r-one" one; vs "$W/ref-one" "$W/s"; expect "one repetition of two gives no ratio" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: reference has no r$RL \(missing, not zero\)$" "^MATCH c=$C2 "
mkdir -p "$W/r-mix"; cp -R "$W/r/." "$W/r-mix"; served "$W/r-mix" $RL "$(sflags 64) $MATRIX_VFLAGS"
keep_as "$W/r-mix" mix; vs "$W/ref-mix" "$W/s"; expect "two reference servers started differently give no ratio" 1 "^KEY MISS vLLM server args: the reference servers r${MATRIX_REPS// / and r} were started differently$" "!^MATCH"
mkdir -p "$W/r-warm"; cp -R "$W/r/." "$W/r-warm"; printf 'num_prompts: 1, input_len: %s\n' $I1 > "$W/r-warm/warm-matrix-vllm-r$RL-c$C1-$I1.log"
keep_as "$W/r-warm" warm; vs "$W/ref-warm" "$W/s"; expect "repetitions with different warm-ups give no ratio" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: client warmups: " "^MATCH c=$C2 "
cp -R "$W/s" "$W/s-two"; cell "$W/s-two" smoke-scr-b-r$RL $C1 $I1 100 '.failed = 1'
vs "$B" "$W/s-two"; expect "a failed repetition on this run's side gives no ratio" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: smoke-scr-b-r$RL-c$C1-$I1-$MATRIX_OUT.json: 1 failed$" "^MATCH c=$C2 "

# ── stale provenance: a kept file changed, or a reference that does not say where it came from ─
cp -R "$B" "$W/ref-stale"; jq '.output_throughput = 400' "$B/matrix-vllm-r$RF-c$C1-$I1-$MATRIX_OUT.json" > "$W/ref-stale/matrix-vllm-r$RF-c$C1-$I1-$MATRIX_OUT.json"
vs "$W/ref-stale" "$W/s"; expect "a kept file changed since keep gives no ratio" 1 "^NO COMPARISON c=$C1 in=$I1 out=$MATRIX_OUT: matrix-vllm-r$RF-c$C1-$I1-$MATRIX_OUT.json changed or gone since kept$" "^MATCH c=$C2 "
cp -R "$B" "$W/ref-anon"; jq 'del(.measured)' "$B/ref.json" > "$W/ref-anon/ref.json"
vs "$W/ref-anon" "$W/s"; expect "a reference without its date gives no ratio" 1 "^KEY MISS the reference does not say which run, SHA or date it came from$" "!^MATCH"

# ── keep keeps once, never in a temporary directory, and only a full matrix run ─
keep_as "$W/r" base; expect "keep never overwrites a reference" 2 "exists: a reference is kept once"
out=$("$REF_SH" keep "$W/r" "${TMPDIR:-/tmp}/vllm-ref-test-$$" 2>&1); rc=$?
expect "keep refuses a temporary directory" 2 "under a temporary directory"; [ ! -e "${TMPDIR:-/tmp}/vllm-ref-test-$$" ] || FAILS=$((FAILS + 1))
keep_as "$W/s" smoke; expect "keep refuses a run with no vLLM" 2 "no matrix-vllm results"; [ ! -e "$W/ref-smoke" ] || FAILS=$((FAILS + 1))

# ── the real runs, if given ─
if [ -n "$1" ]; then
  for m in $MODELS; do
    keep_as "$1/$m" "real-$m"
    # The 2026-12-09 runs: the 27B lacks both repetitions of the longest column; the others lack nothing.
    all=$(( $(wc -w <<< "$MATRIX_CONC") * $(wc -w <<< "$MATRIX_IN") * $(wc -w <<< "$MATRIX_REPS") )) miss=0
    [ "$m" != 27b ] || miss=$(( $(wc -w <<< "$MATRIX_REPS") * $(wc -w <<< "$MATRIX_CONC") ))
    expect "real $m: $((all - miss)) files kept, $miss listed missing" 0 "^KEPT $((all - miss)) vLLM files of $m " "!^MISSING c=[0-9]+ in=($I1|$I2) "
    [ "$(grep -c '^MISSING ' <<< "$out")" = $miss ] || { echo "FAIL real $m: not $miss MISSING lines"; FAILS=$((FAILS + 1)); }
    # Its servers said they ran at exactly the flags models.sh renders at CONTEXT, its limit then.
    out="$(jq -cS '.key.served | unique' "$W/ref-real-$m/ref.json") vs $(flag_args "$MATRIX_SFLAGS $(vflags $CONTEXT)" | jq -cS '[.]')"; rc=0
    expect "real $m: vLLM's logged args read as models.sh's flags at the context" 0 "^(.*) vs \1$"
    mkrun "$W/s-real-$m" "$m"; cell "$W/s-real-$m" smoke-scr-b-r$RF $C1 $I1 100; cell "$W/s-real-$m" smoke-scr-b-r$RF $C1 "${MATRIX_IN##* }" 100
    vs "$W/ref-real-$m" "$W/s-real-$m"
    expect "real $m: today's smoke misses, on vLLM's tokenizer and the settings the run did not record" 1 \
      "^KEY MISS vLLM tokenizer: reference unrecorded, this run $VLLM_TOKENIZER$" \
      "!^KEY MISS vLLM (max_model_len|dtype|kv_cache_dtype|max_num_seqs|enable_prefix_caching)" "^KEY MISS checkpoint: unrecorded in the reference$" "!^MATCH"
    [ "$m" != 27b ] || expect "real 27b: its ${MATRIX_IN##* }-token cells say missing, never zero" 1 "^NO COMPARISON c=$C1 in=${MATRIX_IN##* } .*reference has no r$RF \(missing, not zero\); reference has no r$RL"
  done
fi

[ $FAILS = 0 ] && echo "ALL PASS" || { echo "$FAILS FAILED"; exit 1; }
