---
name: cuda-bench
description: CUDA H100 benchmark rounds, scratchy against vLLM in GKE pods. Use to measure a commit's latency, peak memory, start time and image size with backends/cuda/scripts (drive.sh + e2e.sh, start.sh, images.sh), or to put a round's numbers on the site's CUDA page (cuda.html) as data/cuda/<date>-<sha8>.json.gz on the site branch.
---

# CUDA H100 round (three pods → one JSON → the site)

`cuda.html` charts the newest file in `data/cuda/` on the repo's `site` branch and lists every
file in its About table. Everything the page says about one round comes from that round's file:
the cells, the models, and the text (what moved, the open levers, the notes under each section).
So a new round is **one new file and no code**. Never edit or delete an older round's file.

The scripts' variables, the files they write and their log lines are in
[`backends/cuda/scripts/README.md`](../../../backends/cuda/scripts/README.md). Read it before
step 3. What every script serves (the pinned checkpoints, both engines' server flags, vLLM's
version, scratchy's features and image tag) is `models.sh`.

Each step ends with a **Done when** check. Meet it before you start the next step.

**Who runs what:** a registry login, or anything else that asks for a password, needs the user at
a terminal. Give them the exact line to run as `! <command>`, then wait. When a push is refused,
give them the `! git push …` line instead. The agent runs everything else.

**The GPUs are shared.** The H100s are a Spot pool other people use. `drive.sh` and `start.sh`
create their own pods and delete them on every exit. Delete only pods this round created. A round
takes three pods for a little over 20 minutes each (step 3), then about 24 short pods (step 5; an s3 pod
runs about 8 minutes). Every scratchy build, both sides' and the tape dumps', runs in those pods;
only the site's own crate builds where the agent runs (steps 6 and 7).

**This file is checked by use.** When a round finds a step here wrong, fix the step in a PR to
`main` beside the round's data PR.

## The page's rules

- **One request at a time.** scratchy serves one sequence at a time (#1298), so every
  head-to-head cell is at concurrency 1. `e2e.sh` also measures concurrency 4 and 16. Those get
  no cell: the importer prints their means for the levers text.
- **The France prompt is the start time's first answer only.** It has no latency cell.
- **A start time compares at one pull state.** A cold pull is compared with a cold pull, and an
  image already on the node with the same. The importer refuses a cell that mixes the two, and
  leaves out a pull state only one engine had.
- **A cell needs both sides, measured in this round.** When one side can't run a cell, leave the
  cell out and say why in a note. A 0, a guess or an older round's number never goes in a cell.
  An older number can go in a note, with its date.

## 1. The commit

The page says "scratchy at `<commit>`", so the commit has to be one anybody can check out: on
upstream `main`, from a clean tree. Side B is that commit. Side A is the previous round's commit
(the newest file's `scratchy.commit`), so the same pods also show whether `main` moved the
numbers:

```bash
up=$(git remote -v | awk '/AI-native-Systems-Research\/scratchy(\.git)? \(fetch\)/ {print $1; exit}')
git fetch -q "$up" main site
git merge-base --is-ancestor HEAD "$up/main" && echo "on upstream main" || echo "NOT on upstream main"
git status --short
export SHA_B=$(git rev-parse HEAD)
export SHA_A=$(git show "$up/site:$(git ls-tree --name-only "$up/site" data/cuda/ | sort | tail -1)" | gunzip | jq -r .scratchy.commit)
```

**Done when:** it prints `on upstream main`, `git status --short` prints nothing (or the user has
said to measure this commit anyway), and `SHA_A` and `SHA_B` are both full 40-character SHAs.

## 2. Pre-flight

```bash
export KUBE_CONTEXT=<the H100 cluster's context> NAMESPACE=<your namespace>
k(){ kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" "$@"; }
k get pods                          # another round, or someone else's run, may be on the pool
k get secret "${HF_SECRET:-hf-token}" -o name
export SCRATCHY_IMAGE_REPO=<registry>/<namespace>/scratchy-cuda
```

- **The pods:** if a pod named `scratchy-cuda-bench-*` or `scratchy-cuda-start-*` is still there,
  it belongs to another round. Ask the user before you go on, because the scripts refuse that
  name (`NOT RUN: … already exists`).
- **The registry:** the pods pull the scratchy image without credentials, so
  `SCRATCHY_IMAGE_REPO` must be a public repository. A new repository on quay.io starts private.
  The user runs `! docker login <registry>`.
- **vLLM:** the round serves `models.sh`'s `VLLM_VERSION`. Ask the user whether this round keeps
  it. To change it, set `VLLM_VERSION` for every script in steps 3 to 5.

**Done when:** no earlier round's pod is left, the secret exists, and the user has logged in to the
registry and confirmed the commit and the vLLM version.

## 3. Latency and memory

One `e2e.sh` pod per model, all three at once:

```bash
cd backends/cuda/scripts && . ./models.sh
export REPO_URL=https://github.com/AI-native-Systems-Research/scratchy WORKDIR=/tmp/cuda-${SHA_B:0:8}
mkdir -p "$WORKDIR"
for m in $(echo $MODELS); do      # $(echo …) splits in zsh as well as bash
  ( model_pins $m; MODEL=$m ./drive.sh scratchy-cuda-bench-$m e2e.sh pins/$PIN.txt > "$WORKDIR/drive-$m.log" 2>&1 ) &
done; wait
grep -H -E 'MODEL_DONE|STOP|TAPES|CUDA SOURCE|GATE|Coherence, B|RESULTS SHORT|WARN|POD GONE' "$WORKDIR"/logs/scratchy-cuda-bench-*/exits.txt
```

- **`POD GONE`:** the Spot pool took the node back. Run that model again; `drive.sh` has
  already deleted its pod.
- **`STOP:`:** the run could not go on. Read that step's log in `logs/<pod>/` before you run it
  again.
- **`TAPES A vs B:` and `CUDA SOURCE A vs B:`** each pod dumps both sides' tapes (`tape_dump`, no
  GPU) after it builds them, and compares the CUDA backend's own source (its kernels and runtime).
  - `equal` and `same`: CUDA launches the same steps at A and at B. The token gate must then read
    PASS, and a number that moves past the runs' noise comes from the GPU or the pool, not from
    the code.
  - anything else (a CUDA change between the rounds, or tapes `not compared`): the gate line is a
    report for the commit message. B's answers are then held to vLLM's instead, by the D2 line
    `## Coherence, B (<sha8>) …: n/5 PASS` (`n` is how many of the 5 prompts pass).
- **`WARN`:** a vLLM or concurrency cell failed and the run went on. That cell has no file, so
  it can't go on the page. If a latency cell failed, run the model again. `WARN tape-<side>` is
  a tape dump that gave no hash: read `/logs/tape-<side>.log` in the pod's logs, because the gate
  then reads as a report.

**Done when:** each of the three `exits.txt` has `MODEL_DONE`, no `STOP:`, no `RESULTS SHORT`
and both comparison lines, and:
- where the tapes are `equal` and the source `same`, `GATE A vs B tokens identical: n/n prompts
  PASS`. A FAIL there means the same steps gave other tokens: stop and tell the user;
- anywhere else, B's `n` is at least the model's `coherence` in the newest data file, and you
  have noted the gate line for step 8. A lower `n`: stop and tell the user.

You have also listed every `WARN`.

## 4. Images

Each model's runtime image is its side-B binary on CUDA's base image (`Dockerfile`), tagged with
the commit (`models.sh`'s `scratchy_image`). Push them, then measure them from the registry:

```bash
export SHA=$SHA_B
for m in $(echo $MODELS); do
  model_pins $m; d=$WORKDIR/img/$STEM; r=$WORKDIR/logs/scratchy-cuda-bench-$m/results/results
  mkdir -p "$d" && cp "$r/cuda-b" "$d/cuda"
  [ "$(shasum -a 256 "$d/cuda" | cut -d' ' -f1)" = "$(jq -r .sha256 "$r/binary-b.json")" ] || echo "BINARY DIFFERS: $m"
  docker buildx build --platform linux/amd64 -f Dockerfile -t "$(scratchy_image)" --push "$d"
done
./images.sh
```

**Done when:** no `BINARY DIFFERS`, `images.sh` printed `IMAGES_DONE`, and its file lists both
engines' compressed size for every model.

## 5. Start time

`start.sh` times one pod per call, from creation to the first answer. Run one chain per model,
with the three chains at once. A rerun takes the next `REP`, because pod names carry it:

```bash
for m in $(echo $MODELS); do
  ( while read -r sc engine rep; do ./start.sh "$sc" "$engine" $m "$rep"; done <<'RUNS'
s1 scratchy 1
s1 vllm 1
s1 scratchy 2
s1 vllm 2
s2 scratchy 1
s2 vllm 1
s3 scratchy 1
s3 vllm 1
RUNS
  ) > "$WORKDIR/start-$m.log" 2>&1 &
done; wait
jq -r '[.scenario, .engine, .model, .rep, (if .image_cached then "cached" else "cold" end),
        .total_s, .answer.http_200, .scheduling_over_60s] | @tsv' \
  "$WORKDIR"/logs/scratchy-cuda-start-*/start-*.json | sort
```

- **`scheduling_over_60s` true:** the pod waited for a node being added, so run it again.
- **`http_200` false:** the server never answered. Read the pod's `server.log` before you run it
  again.
- **A pull state only one engine had:** you can't force a cold pull. The first run on a node
  without the image is cold, and a later run on the same node usually finds it cached. Run the
  engine that lacks it again, with the next `REP`, until both engines share a pull state, or
  leave that scenario out and say so in the start notes. The importer adds every extra run as a
  rep.
- **A record that needs fixing** is rebuilt from the pod's saved files, with no cluster:
  `./start.sh record <logs dir>`.

**Done when:** for every model, s1 has a cold pull on both engines, every record answered HTTP 200
with no slow scheduling, and you have listed each scenario left with one engine only.

## 6. Write the file

Work in a worktree of the `site` branch at `site/` in this checkout, on a branch from upstream
`site` named `data/cuda-<date>-<sha8>`: use spyre-bench's step 3 block
(`.claude/skills/spyre-bench/SKILL.md`) with that branch name.

The spec is the newest data file, unpacked, holding everything the results don't. The importer
replaces its cells and each model's coherence and binary. Edit everything else so it is true of
**this** round:
- `date`, `host`;
- `vllm` (`measured`, `version`, `harness`) and `scratchy` (`measured`, `commit`, `harness`,
  which names SHA_A and SHA_B and the gate);
- `models`, only if a pin moved;
- `since`, `moved`, `levers` and `notes`.

```bash
cd site
gunzip -c "$(ls data/cuda/*.json.gz | sort | tail -1)" > /tmp/<date>-<sha8>-spec.json   # then edit it
L=$WORKDIR/logs/scratchy-cuda-bench
cargo run --release -- cuda-import /tmp/<date>-<sha8>-spec.json data/cuda \
  --start "$WORKDIR/logs" --images "$WORKDIR/logs/images-<sha8>.json" \
  qwen3.8-27b-text-only=$L-27b/results/results qwen3.6-35b-a3b=$L-35b/results/results \
  gemma-4-26b-a4b-it=$L-gemma/results/results
```

- **The importer refuses rather than drops.** It refuses a result file it doesn't know, a side B
  at another commit, a start record from another commit, and a mixed pull. Fix the input; never
  edit the written file by hand.
- **Its "not on the page" lines** are the numbers the text may cite: the concurrency-16 means,
  the France TTFTs and each one-engine start scenario.
- **Every number in the text must match this round's cells**, or name the file it comes from.
  - A lever this round closed comes out, and probably goes into `moved`.
  - When you don't know a field's new text, leave the field out (the page leaves its section
    out) and ask the user. Don't carry the old text over.

**Done when:** `data/cuda/<date>-<sha8>.json.gz` is written, and every number in its text fields
matches a cell or names its source.

## 7. Build and preview

```bash
cargo run --locked --release          # prints `cuda page: N runs`, one more than before
./open.sh --port 8001 --no-open       # in the background; then http://localhost:8001/cuda.html
```

Check the page against the file:
- the intro names the new date, commit and `since`;
- every model has its tiles and its glance grid, and the only empty squares are cells you left
  out;
- each start bar names its pull, and the headline is cold against cold;
- "Where vLLM leads" and "Open levers" read as this round's;
- the About table lists the new round at the top.

**Done when:** all five hold.

## 8. PR

Commit only the new file, in the site worktree, push the branch, and open the PR to `site`. From
a fork, add `--head <fork owner>:<branch>`:

```bash
gh pr create -R AI-native-Systems-Research/scratchy --base site --title "data(site): CUDA H100 run at <sha8>"
```

The commit message says:
- when and where each side ran (the GPU, the pool, the vLLM version);
- each model's tape comparison, and its A-vs-B gate line (a gate, or a report when the tapes
  differ), with B's coherence against vLLM;
- which cells are missing, and why.

**Done when:** the user has the PR link.
