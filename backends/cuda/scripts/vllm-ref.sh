#!/bin/bash
# vLLM's cells kept from one full matrix run, and a later scratchy-only run (a smoke, or a matrix run's
# side B) compared against them, on the laptop, from the runs' files (README.md):
#   vllm-ref.sh keep RUN REF       RUN: drive.sh's logs/<pod> of a full matrix run; REF: a new directory
#   vllm-ref.sh compare REF RUN    RUN: drive.sh's logs/<pod> of a smoke (or of a matrix run)
# keep copies RUN's raw vLLM results into REF, and no log, pod environment or credential, beside
# REF/ref.json: the source run, its SHA, when vLLM was measured, each file's sha256, the cells it lacks,
# and the run's match key. compare pairs each of RUN's side-B cells with REF's and prints a ratio only
# when every key field (matrix_key's, all required) is recorded, non-empty, on both sides and equal, and
# every one of REF's repetitions (MATRIX_REPS) is present, unchanged since kept and successful;
# otherwise NO COMPARISON and why. It starts no pod and no server: a miss is answered by a full
# matrix run, asked for on purpose. Nothing here writes the site's data.
set -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=models.sh
. "$SD/models.sh"

die() { echo "$1" >&2; exit 2; }
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
# The fields every key must record, matrix_key's own, but its vLLM flags (compared as vllm_args).
KEY_FIELDS=$(matrix_key "" "" | jq -c 'keys - ["vllm_flags"]')
# Run $1's value of $2 in its env.sh (drive.sh's `export V=…` lines), read, never sourced.
env_of() { sed -n "s/^export $2=//p" "$1/env.sh" 2>/dev/null; }

# vLLM server flags $1 as vLLM's "non-default args" log line names them (argparse's names: --a-b V is
# a_b, --no-x is x false), every value a string. Not --port: the address the client calls, which that
# line leaves out at its default.
flag_args() {
  jq -cn --arg f "$1" '[$f | splits(" +") | select(. != "")] as $t
    | reduce range(0; $t | length) as $i ({}; if $t[$i] | startswith("--") | not then . else
        ($t[$i][2:] | gsub("-"; "_")) as $k
        | if ($t[$i + 1] // "--") | startswith("--") then
            if $k | startswith("no_") then .[$k[3:]] = "false" else .[$k] = "true" end
          else .[$k] = $t[$i + 1] end end)
    | del(.port)'
}
# What the vLLM server whose log is $1 says it was started with (its "non-default args" line), every
# value a string, without the checkpoint's path (the key's checkpoint is its revision); null without it.
served_args() {
  local line
  line=$(grep -m1 -o "non-default args: {.*}" "$1" 2>/dev/null) || { echo null; return; }
  echo "${line#non-default args: }" | sed "s/'/\"/g; s/: False/: false/g; s/: True/: true/g; s/: None/: null/g" |
    jq -c 'del(.model, .model_tag) | map_values(tostring)' 2>/dev/null || echo null
}

# Run $1's match key: env.sh's model, key.json's settings (models.sh's matrix_key; none in a run older
# than it), the pod's image (drive.sh's pod.yml), the bench client's source at the run's SHA (B's client
# measures every server), and what each of its vLLM servers (one per repetition) said it was started with.
run_key() {
  local sha b t client=null
  sha=$(env_of "$1" SHA)
  # shortcut: the client is its crate and the tokenizer it loads; the rest it links is not hashed.
  # Widen it when a change there moves a vLLM number.
  b=$(git -C "$SD" rev-parse -q --verify "$sha:crates/benches" 2>/dev/null) &&
    t=$(git -C "$SD" rev-parse -q --verify "$sha:crates/serving/api/src/tokenizer.rs" 2>/dev/null) &&
    client="\"crates/benches $b, tokenizer.rs $t\""
  jq -cn --arg model "$(env_of "$1" MODEL)" --arg sha "$sha" --argjson client "$client" \
    --arg image "$(sed -n 's/^ *image: //p' "$1/pod.yml" 2>/dev/null | head -1)" \
    --argjson k "$(jq -cs 'first(.[0] | objects) // {}' 2>/dev/null < "$1/key.json" || echo '{}')" \
    --argjson served "$(for r in $MATRIX_REPS; do served_args "$1/serve-matrix-vllm-r$r.log"; done | jq -cs .)" \
    --argjson flags "$(f=$(jq -r '.vllm_flags // empty' 2>/dev/null < "$1/key.json") && [ -n "$f" ] && flag_args "$f" || echo null)" \
    'def v: if . == "" then null else . end;
     ($k | del(.vllm_flags)) + {model: ($model | v), sha: ($sha | v), image: ($image | v), client: $client,
       vllm_args: $flags, served: $served}'
}

# The results in directory $1 whose tag begins $3 (matrix-vllm, smoke-scr-b, matrix-scr-b), one JSON
# line each: its file, sha256, repetition, cell and result, and what the client logged in $2 for that
# cell: the URL it sent to (the protocol) and its warm-up requests.
cells() {
  local f b tag c in out
  for f in "$1/$3"-r*-c*-*-*.json; do
    [ -f "$f" ] || continue
    b=$(basename "$f" .json); tag=${b%-c*-*-*}
    IFS=- read -r c in out <<< "${b#"$tag"-c}"
    jq -cn --arg file "$(basename "$f")" --arg sha256 "$(sha256 "$f")" --arg rep "${tag##*-r}" \
      --arg c "$c" --arg in "$in" --arg out "$out" --rawfile r "$f" \
      --arg protocol "$(sed -n 's/^API URL: //p' "$2/cell-$tag-c$c-$in.log" 2>/dev/null)" \
      --arg warmups "$(sed -n 's/^num_prompts: \([0-9]*\),.*/\1/p' "$2/warm-$tag-c$c-$in.log" 2>/dev/null)" \
      '{file: $file, sha256: $sha256, rep: $rep, c: ($c | tonumber), in: ($in | tonumber), out: ($out | tonumber),
        protocol: $protocol, warmups: $warmups, result: ($r | try fromjson catch null)}'
  done
}

# Each concurrency's request count (models.sh's cell_requests), as JSON.
counts() { local c; for c in $MATRIX_CONC; do printf '{"%s":%s}' "$c" "$(cell_requests "$c")"; done | jq -cs add; }

keep() {
  local run=$1 ref=$2 tmp parent list manifest
  [ -d "$run/results/results" ] || die "no $run/results/results: RUN is drive.sh's logs/<pod> of a matrix run"
  parent=$(cd "$(dirname "$ref")" 2>/dev/null && pwd -P) || die "no directory $(dirname "$ref") for $ref"
  tmp=$(cd "${TMPDIR:-/tmp}" && pwd -P)
  case "$parent/" in /tmp/*|/private/tmp/*|"$tmp"/*) die "$ref is under a temporary directory: keep a reference where it lasts" ;; esac
  [ ! -e "$ref" ] || die "$ref exists: a reference is kept once, never overwritten"
  list=$(cells "$run/results/results" "$run" matrix-vllm) || die "could not read $run's results"
  [ -n "$list" ] || die "no matrix-vllm results in $run: keep takes a full matrix run"
  # missing: every cell of the matrix's shape at every repetition (models.sh) that RUN has no file for.
  manifest=$(jq -s --arg source "$(cd "$run" && pwd -P)" --argjson key "$(run_key "$run")" \
    --rawfile versions <(cat "$run/results/results/matrix-vllm-versions.txt" 2>/dev/null) \
    --arg conc "$MATRIX_CONC" --arg ins "$MATRIX_IN" --argjson out "$MATRIX_OUT" --arg reps "$MATRIX_REPS" \
    '{source: $source, sha: $key.sha, model: $key.model,
      measured: ([.[].result.started_unix_s | numbers] | min | if . then todate else null end),
      kept: (now | floor | todate), key: $key, vllm_versions: $versions,
      cells: map(del(.result)),
      missing: [($ins | splits(" ")) as $in | ($conc | splits(" ")) as $c | ($reps | splits(" ")) as $r
        | select(any(.[]; .c == ($c | tonumber) and .in == ($in | tonumber) and .out == $out and .rep == $r) | not)
        | "c=\($c) in=\($in) r\($r)"]}' <<< "$list") || die "could not read $run's settings"
  mkdir -p "$ref" && ref=$(cd "$ref" && pwd -P) || die "could not create $ref"
  jq -r '.file' <<< "$list" | while read -r f; do cp "$run/results/results/$f" "$ref/" || exit 1; done &&
    echo "$manifest" > "$ref/ref.json" || { rm -rf "$ref"; die "could not write $ref"; }
  jq -r --arg ref "$ref" '"KEPT \(.cells | length) vLLM files of \(.model) from \(.source) (vLLM measured \(.measured) at \(.sha[0:8] // "?")) in \($ref)",
    (.missing[] | "MISSING \(.): no file (missing, not zero)")' "$ref/ref.json"
}

compare() {
  local ref=$1 run=$2 p=smoke-scr-b
  [ -f "$ref/ref.json" ] || die "no $ref/ref.json: REF is a directory vllm-ref.sh keep wrote"
  [ -d "$run/results/results" ] || die "no $run/results/results: RUN is drive.sh's logs/<pod>"
  ls "$run/results/results/$p-"* >/dev/null 2>&1 || p=matrix-scr-b
  # REF's files as they are now, joined to what keep recorded of each (the client's log is not kept).
  jq -n -r --slurpfile ref "$ref/ref.json" --argjson this "$(run_key "$run")" --argjson n "$(counts)" --arg p "$p" --arg reps "$MATRIX_REPS" --argjson fields "$KEY_FIELDS" \
    --slurpfile now <(cells "$ref" /nonexistent matrix-vllm) --slurpfile scr <(cells "$run/results/results" "$run" "$p") '
    $ref[0] as $R | $R.key as $rk | $this as $tk
    # Why a result is not a complete, successful measurement of the cell its name says; null when it is.
    | def why: .result as $r | $n[.c | tostring] as $want
        | if $r == null then "\(.file) is not a result"
          elif $r.failed != 0 then "\(.file): \($r.failed) failed"
          elif $want == null or $r.completed != $want then "\(.file): \($r.completed) completed, \($want) expected"
          elif $r.max_concurrency != .c then "\(.file): concurrency \($r.max_concurrency), not \(.c)"
          elif $r.total_input_tokens != $want * .in or $r.total_output_tokens != $want * .out then
            "\(.file): \($r.total_input_tokens) in and \($r.total_output_tokens) out, not \($want) x \(.in) and x \(.out)"
          elif ([$r.output_throughput, $r.median_ttft_ms, $r.median_tpot_ms] | all(type == "number" and . > 0) | not) then
            "\(.file): a metric is missing"
          else null end;
      def rec: . != null and . != "";
      def side($f): if $f | rec then $f else "unrecorded" end;
      def mean($k): map(.result[$k]) | add / length;
      def r3: . * 1000 | round / 1000;
      # The run-level key: every field recorded on both sides and equal.
      [ (if ($R.sha // "") == "" or ($R.measured // "") == "" or ($R.source // "") == "" then
           "the reference does not say which run, SHA or date it came from" else empty end),
        # The fields of matrix_key, required, and every other field either side has but the scratchy SHA
        # (which differs by design) and the vLLM flags (below).
        ((([$fields[], ($rk, $tk | keys[])] | unique - ["sha", "served", "vllm_args"])[] as $f
        | if $rk[$f] | rec | not then "\($f): unrecorded in the reference"
          elif $tk[$f] | rec | not then "\($f): unrecorded in this run"
          elif $rk[$f] != $tk[$f] then "\($f): reference \($rk[$f]), this run \($tk[$f])" else empty end)),
        ($rk.served[0] as $a
          | if ($rk.served | length == 0 or any(. == null)) then "vLLM server args: unrecorded in a reference serve log"
            elif ($rk.served | unique | length) > 1 then "vLLM server args: the reference servers r\($reps | gsub(" "; " and r")) were started differently"
            elif $tk.vllm_args == null then "vLLM server flags: unrecorded in this run"
            else (($a + $tk.vllm_args) | keys[]) as $k | select($a[$k] != $tk.vllm_args[$k])
              | "vLLM \($k): reference \(side($a[$k])), this run \(side($tk.vllm_args[$k]))" end),
        (if ($R.vllm_versions // "") | split("\n") | any(startswith("vllm ")) | not then
           "vLLM resolved packages: unrecorded in the reference" else empty end) ] as $keymiss
    | ($now | INDEX(.file)) as $files
    | "REFERENCE vLLM cells of \($R.model) measured \($R.measured) at \($R.sha[0:8] // "?") (\($R.source)), kept \($R.kept): reused, not measured at this run'"'"'s \($tk.sha[0:8] // "?")",
      ($keymiss[] | "KEY MISS \(.)"),
      (if $scr == [] then "NO COMPARISON: this run has no \($p) results" else empty end),
      ($scr | group_by([.c, .in, .out])[] | . as $mine | .[0] as $x
        | [ ($reps | splits(" ")) as $r | $R.cells[] | select(.c == $x.c and .in == $x.in and .out == $x.out and .rep == $r) ] as $mk
        | [ $mk[] | .file as $f | $files[$f] // {file: $f, result: null} ] as $theirs
        | [ (if $keymiss != [] then "the run key differs (KEY MISS above)" else empty end),
            (($reps | splits(" ")) as $r | select(any($mk[]; .rep == $r) | not) | "reference has no r\($r) (missing, not zero)"),
            ($mk[] | select($files[.file] == null or $files[.file].sha256 != .sha256) | "\(.file) changed or gone since kept"),
            ($mine[], $theirs[] | why // empty),
            (["protocol", "warmups"][] as $f | [$mine[][$f]] + [$mk[][$f]] | unique
              | if any(. == "") then "client \($f): unrecorded in a cell log"
                elif length > 1 then "client \($f): \(join(" vs "))" else empty end) ] as $why
        | "c=\($x.c) in=\($x.in) out=\($x.out)" as $cell
        | if $why == [] then
            "MATCH \($cell) scratchy r\($mine | map(.rep) | join(",r")) vs vLLM r\($mk | map(.rep) | join(",r")) of \($R.measured):"
            + ([("output_throughput", "median_ttft_ms", "median_tpot_ms") as $k
                | " \($k) \($mine | mean($k) | r3)/\($theirs | mean($k) | r3)=\(($mine | mean($k)) / ($theirs | mean($k)) | r3)"] | join(""))
          else "NO COMPARISON \($cell): \($why | join("; "))" end)'
}

# Sourced (vllm-ref-test.sh), it only defines the functions above.
[ "${BASH_SOURCE[0]}" = "$0" ] || return 0
case "$1" in
  keep) [ $# = 3 ] || die "usage: vllm-ref.sh keep RUN REF"; keep "$2" "$3" ;;
  compare)
    [ $# = 3 ] || die "usage: vllm-ref.sh compare REF RUN"
    out=$(compare "$2" "$3") || exit 2
    echo "$out"
    m=$(grep -c '^MATCH ' <<< "$out"); x=$(grep -c '^NO COMPARISON ' <<< "$out")
    echo "COMPARED matched=$m missed=$x"
    [ "$x" = 0 ] && [ "$m" -gt 0 ] ;;
  *) die "usage: vllm-ref.sh keep RUN REF | vllm-ref.sh compare REF RUN" ;;
esac
