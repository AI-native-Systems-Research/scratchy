---
name: omlx-bench
description: oMLX-only benchmark runs on a Mac. Use to time oMLX as shipped, with 8-bit KV (affine8) and with speculative decoding (DFlash2), without rerunning scratchy, via backends/metal/scripts/bench_metal_matrix.sh --rivals-only. For scratchy's own runs, and for the setup, pre-flight and site steps this skill points to, use metal-bench.
---

# oMLX run (one Mac → oMLX's numbers alone)

scratchy and oMLX are timed in separate runs, so either can be rerun alone.
This skill is the oMLX side. It shares the script, the setup and the site
with `metal-bench`; only the run and its checks differ. Each step ends with
a **Done when** check. Meet it before you start the next step.

## The setups

| `--engines` key | What oMLX runs | `model_settings.json` the script writes |
|---|---|---|
| `omlx` | as shipped: FP16 KV, no drafting | none |
| `omlx_kv8` | 8-bit KV, as scratchy's int8 KV codec | `turboquant_kv_enabled`, `turboquant_kv_scheme: affine8`, `turboquant_kv_bits: 8` |
| `omlx_spec` | DFlash2 speculative decoding | `dflash_enabled`, `dflash_draft_model` = the draft as `<repo>@<revision>` (its snapshot path only in oMLX's own settings file), draft quantized at load to 4-bit g64 |
| `omlx_tq` | TurboQuant 4-bit KV, an ablation | `turboquant_kv_enabled`, `turboquant_kv_bits: 4` |
| `omlx_kv8_spec` | 8-bit KV and DFlash2 together | `omlx_kv8`'s and `omlx_spec`'s, in one object |
| `omlx_tq_spec` | TurboQuant 4-bit KV and DFlash2 together | `omlx_tq`'s and `omlx_spec`'s, in one object |

Each setup gets its own oMLX home (`raw/omlx-home-<setup>`), so one setup's
settings never reach another. The model's JSON records the settings each
setup ran with (`engine_models.<key>.settings`), and a change to them
re-times that setup.

**Which models draft.** `omlx_spec` runs only where the script knows a draft
(`omlx_draft`): qwen3.6-35b-a3b, with `incoai/Qwen3.6-35B-A3B-DFlash2`. The
mlx-community 4-bit copy of that draft does not load in oMLX (its config
lacks `num_target_layers`), so oMLX quantizes incoai's bf16 draft instead.
GLM-4.7-Flash has MTP weights, but oMLX's MTP path doesn't take
`glm4_moe_lite`, and gpt-oss and nemotron have no draft: on those models
`omlx_spec` and the two combined setups are not run, and the page shows no square for them.

**Which models quantize KV.** oMLX keeps an fp16 KV cache for a model with
multi-head latent attention (its config sets `kv_lora_rank`, as GLM-4.7-Flash's
does) whatever scheme is set, and TurboQuant keeps one for a model with
attention sinks (a weight named `sinks`, as gpt-oss's are; 8-bit KV takes
sinks). So `omlx_kv8` and `omlx_kv8_spec` skip a latent-attention model, and
`omlx_tq` and `omlx_tq_spec` skip that and a sink model (`model_kv_kinds`):
they would be oMLX as shipped under another name. The check fetches the
model's `config.json` and weight index if they are not cached, and a model it
cannot read stops the run rather than being served.

**Drafting is measured per cell.** oMLX logs each finished request's
drafting (`MTP[i] ... accept=<accepted>/<drafted>`); the script sums the log
before and after each cell and records it as the cell's `spec_decode`, as
scratchy's `/metrics` counters are.

## 1. Setup

oMLX installed from source at 0.8.5 (`318f6c65`), as `metal-bench` step 1
says. Then the draft, once per Mac:

```bash
hf download incoai/Qwen3.6-35B-A3B-DFlash2
```

**Done when:** `omlx --version` runs, `git -C ~/omlx rev-parse --short=8 HEAD`
prints `318f6c65`, and `ls ~/.cache/huggingface/hub/models--incoai--Qwen3.6-35B-A3B-DFlash2/refs/main` exists.

## 2. Pre-flight

`metal-bench` step 2, and two more:

- **Close other apps** (browsers, Slack, other Claude sessions' runs).
  oMLX's memory guard refuses a model larger than what is reclaimable right
  now, and qwen3.6 with a draft is close to that line on a 36 GB Mac: with a
  browser open it answers 507 and the cell is recorded as declined.
- **The GPU lock:** take `~/granite/.gpu-lock` (`mkdir`; `rmdir` after) so no
  other run shares the GPU.

**Done when:** `metal-bench` step 2's check holds, `pgrep -x 'Google Chrome' Slack`
prints nothing, and you hold the lock.

## 3. Run

```bash
source ~/.venvs/mlx/bin/activate
./backends/metal/scripts/bench_metal_matrix.sh --full --rivals-only --engines omlx,omlx_kv8,omlx_spec,omlx_kv8_spec \
  [--models full] --pin scratchy=<sha> --pin oMLX=318f6c65 2>&1 | tee ~/omlx-run.log
echo "exit ${PIPESTATUS[0]}"
```

`--rivals-only` skips scratchy's per-model build, the parity gate and
scratchy's cells. It builds the `scr` client the cells are timed with once,
for the first model, and scratchy's pin is that client's commit. It needs
`--engines`, and refuses `--open-loop` (whose rival rates are scratchy's own).
Pin oMLX as `318f6c65`, 8 characters, so later runs match it.

To rerun one setup, name it alone: `--engines omlx_spec`.

**Smoke run** (minutes, never on the site):

```bash
./backends/metal/scripts/bench_metal_matrix.sh --rivals-only --engines omlx_spec,omlx_kv8 --models qwen3.6-35b-a3b \
  --scenarios cold --reps 1 --prime 1 --scale-axes grid --scale-grid-input 512 --scale-grid-output 64 \
  --scale-grid-conc 1 --scale-num-prompts 8 --scale-rounds 1 --scale-warmups 1 \
  --pin oMLX=318f6c65 --unpinned --out-dir /tmp/omlx-smoke
```

**Done when:** the run printed `exit 0`, and the header lists each setup you
named with a real `omlx` path.

## 4. Check the JSON

```bash
f=$(grep -o 'json -> .*' ~/omlx-run.log | tail -1 | cut -d' ' -f3)
python3 - "$f" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); c = d["config"]
print("chip   ", d["machine"]["chip"], "|", d["machine"]["power"], "| rivals_only", c.get("rivals_only"))
for e in c.get("engines") or []:
    if e.get("installed") and e["key"].startswith("omlx"):
        print("engine ", f"{e['label']:18}", e.get("version") or "-", "pin=" + (e.get("pin") or "-"))
print("pinned ", c.get("pinned"), c.get("pin_problems") or "")
for m in d["models"]:
    for k, s in (m.get("engine_models") or {}).items():
        cells = m.get(f"scaling_{k}") or []
        drafted = sum((x.get("spec_decode") or {}).get("draft_tokens") or 0 for x in cells)
        accepted = sum((x.get("spec_decode") or {}).get("accepted_tokens") or 0 for x in cells)
        print("model  ", f"{m['stem']:24} {k:10}", f"{len(cells)} cells",
              f"settings={json.dumps(s.get('settings')) if s.get('settings') else '-'}",
              f"accepted {accepted}/{drafted}" if drafted else "")
    for k, why in (m.get("engine_declined") or {}).items():
        print("declined", m["stem"], k, why)
EOF
```

**Done when:** you've reported every line. For the site: `AC Power`,
`rivals_only True`, `pinned True`, every setup has cells on every model it
runs, and `omlx_spec` and each combined setup show accepted tokens (a spec setup with none drafted
did not draft: its settings did not take). A declined model means the
memory guard refused it: close what is open and rerun that setup alone.

## 5. Copy into the site

A rivals-only run goes in its Mac's folder beside scratchy's runs, copied from
its tree as `metal-bench` step 5 says (same worktree of the `site` branch at
`site/`, the run's `<run>.tree` folder): one file a model and setup, at
`<model>/<spec>/<server>/<start>-<sha8>.json.gz`, e.g.
`qwen3.6-35b-a3b/dflash2/omlx-spec/`, the sha being the `scr` client's commit.
Nothing else moves. The page never shows it as a run of its own. It lends its setups' numbers to scratchy's runs on that Mac: to the newest
one if it ran after it, else to the ones after it. Each square says which run
the numbers are from.

It lends only to a scratchy run whose Mac was in the same state: the same
macOS, GPU wired-memory limit and power source. Check that against the newest
scratchy run of this Mac on the site before copying:

```bash
m=$(basename "$f" | sed -E 's/-[0-9]{4}-[0-9]{2}-[0-9]{2}(T[0-9]{6}Z)?-[0-9a-f]{8}\.json$//')   # e.g. apple-m3-pro
python3 - "$f" site/data/metal/$m <<'EOF'
import glob, gzip, json, os, sys
state = lambda d: {k: d["machine"].get(k) for k in ("macos", "gpu_wired_limit_mb", "power")}
ours = json.load(open(sys.argv[1]))
theirs = [json.loads(gzip.decompress(open(p, "rb").read())) for p in glob.glob(os.path.join(sys.argv[2], "**", "*.json.gz"), recursive=True)]
scratchy = max((d for d in theirs if not d["config"].get("rivals_only")), key=lambda d: d["generated_utc"], default=None)
if scratchy is None:
    print("no scratchy run of this Mac on the site: nothing to pair with yet")
else:
    print("pairs with", scratchy["generated_utc"], "| same Mac state:", state(ours) == state(scratchy))
    for k in state(ours):
        if state(ours)[k] != state(scratchy)[k]:
            print("  differs:", k, repr(state(scratchy)[k]), "->", repr(state(ours)[k]))
EOF
```

If the state differs (a macOS update, the wired limit, battery), tell the user:
the run would pair with no scratchy run until scratchy is rerun on this state.
Copy it only if they say so.

Never copy a smoke run, or anything under `/tmp/omlx-smoke`.

Then commit on a branch of the `site` branch and open the PR as `metal-bench`
step 7 says for a full run, titled `data(site): <machine> oMLX run at <sha8>`.

**Done when:** the pairing check says `same Mac state: True` (or the user chose
otherwise), `git -C site status --short data/metal` shows only the run's tree files as
added, and the site builds (`metal-bench` step 6) with the run's setups on its
models' squares.
