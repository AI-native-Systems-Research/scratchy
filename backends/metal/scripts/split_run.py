#!/usr/bin/env python3
"""Split a run of bench_metal_matrix.sh into the site's tree, one file per model and server (the
bench writes it at the end of every run, as <run>.tree/):

    <machine dir>/<model>/<spec>/<server>/<start>-<sha8>.json.gz

Each file is the whole run, but for the other models and servers. <spec> is the drafting the
server ran: scratchy's helper as its run recorded it, an oMLX setup's from its settings (dflash2),
else none. <server> is the engine's key, with hyphens. The site joins a run's files back into the run.

    backends/metal/scripts/split_run.py <run.json> site/data/metal/<machine>
"""
import copy, gzip, json, os, sys

# A model's fields, per engine: <prefix> for scratchy, <prefix>_<key> for the others.
PREFIXES = ("cache_ladder", "scaling", "tasks")
# Per engine key, in one dict.
KEYED = ("engine_models", "engine_declined", "rivals_reused")
# What a server's file keeps of its model besides its own fields.
IDENTITY = ("stem", "model_id", "built", "quant", "model_files")


def spec(key, model):
    if key == "scratchy":
        return (model.get("spec_decode") or {}).get("drafter") or "none"
    s = ((model.get("engine_models") or {}).get(key) or {}).get("settings") or {}
    return "dflash2" if s.get("dflash_enabled") else "none"


def pieces(run):
    keys = [e["key"] for e in run["config"].get("engines") or [] if e["key"] != "scratchy"]
    owned = {f"{p}_{k}": k for p in PREFIXES for k in keys}
    for m in run["models"]:
        own = {k: {f: m[f] for f in IDENTITY if f in m} for k in keys}
        mine = {}
        for f, v in m.items():
            if f in owned:
                own[owned[f]][f] = v
            elif f in KEYED:
                for k in keys:
                    if k in (v or {}):
                        own[k][f] = {k: v[k]}
                mine[f] = {k: x for k, x in (v or {}).items() if k not in keys} or None
            else:
                mine[f] = v
        if not run["config"].get("rivals_only"):
            yield "scratchy", mine, False
        for k, piece in own.items():
            measured = any(piece.get(f"{p}_{k}") for p in PREFIXES) or "engine_declined" in piece
            if measured:
                yield k, piece, True


def main(src, out):
    run = json.load(open(src))
    t = run["generated_utc"]
    name = f"{t[:10]}T{t[11:19].replace(':', '')}Z-{run['repo']['sha'][:8]}.json.gz"
    files = []
    for key, model, rivals_only in pieces(run):
        piece = copy.deepcopy(run)
        piece["models"] = [model]
        piece["config"]["rivals_only"] = rivals_only
        server = key.replace("_", "-")
        files.append((os.path.join(out, model["stem"], spec(key, model), server, name), piece))
    there = [p for p, _ in files if os.path.exists(p)]
    if there:
        sys.exit("already there, nothing written: " + ", ".join(there))
    for path, piece in files:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(gzip.compress(json.dumps(piece, indent=2).encode(), compresslevel=9, mtime=0))
        print(path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
