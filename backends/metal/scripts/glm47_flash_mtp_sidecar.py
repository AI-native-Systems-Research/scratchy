#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Builds GLM-4.7-Flash's MTP head (HF `model.layers.47.*`) as an `mtp.safetensors` sidecar for an
mlx-lm-layout quant, and the quant's config.json naming it. How `scratchery/GLM-4.7-Flash-OptiQ-3bit`
got its head: an OptiQ convert (like every mlx-lm conversion) drops the layer.

Usage: ~/git/mlx-lm/.venv/bin/python backends/metal/scripts/glm47_flash_mtp_sidecar.py <quant repo or dir> <out_dir>

The head goes through mlx-lm's own glm4_moe_lite sanitize (experts stacked, kv_b_proj split per head
into embed_q / unembed_out, from bf16), then is quantized at the quant's section default codes, every
quantizable weight alike, and written under `mtp.layers.0.*`. The head's own `embed_tokens` and
`shared_head.head` are left out: they are the target's tensors, which the runtime lends. The config
gains `mtp_file` and `mtplx_mtp_quantization` (OptiQ's statement of a sidecar's codes). Only the bf16
shards holding the head's tensors are downloaded.
"""

import json
import os
import sys

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten
from mlx_lm.models import glm4_moe_lite as G
from mlx_lm.utils import quantize_model

quant_src, out_dir = sys.argv[1], sys.argv[2]
quant_dir = quant_src if os.path.isdir(quant_src) else snapshot_download(quant_src, allow_patterns=["config.json"])
qcfg = json.load(open(f"{quant_dir}/config.json"))
quant = qcfg["quantization"]
default = {"group_size": quant["group_size"], "bits": quant["bits"], "mode": quant.get("mode", "affine")}

BASE = "zai-org/GLM-4.7-Flash"
idx_dir = snapshot_download(BASE, allow_patterns=["config.json", "model.safetensors.index.json"])
cfg = json.load(open(f"{idx_dir}/config.json"))
L = cfg["num_hidden_layers"]  # the head is the layer past the target's last
p_in = f"model.layers.{L}."
LENT = ("embed_tokens", "shared_head.head")  # the target's tensors: never stored twice
weight_map = json.load(open(f"{idx_dir}/model.safetensors.index.json"))["weight_map"]
wanted = {k: f for k, f in weight_map.items() if k.startswith(p_in) and not k[len(p_in):].startswith(LENT)}
src = snapshot_download(BASE, allow_patterns=sorted(set(wanted.values())))

w = {}
for f in sorted(set(wanted.values())):
    for k, v in mx.load(f"{src}/{f}").items():
        if k in wanted:
            w["model.layers.0." + k[len(p_in):]] = v

EXTRA = ("enorm", "hnorm", "eh_proj", "shared_head")
extra = {k: w.pop(k) for k in list(w) if k.split(".")[3] in EXTRA}


def pred(path, module):
    # Its one layer at the section default; the random embed_tokens / lm_head are never written.
    return default if path.startswith("model.layers.0.") else False


args = G.ModelArgs.from_dict({**cfg, "num_hidden_layers": 1, "first_k_dense_replace": 0})
model = G.Model(args)
w = model.sanitize(w)
model.model.layers[0].load_weights([(k[len("model.layers.0."):], v) for k, v in w.items()])
model, _ = quantize_model(model, {}, default["group_size"], default["bits"], quant_predicate=pred)

out = {f"mtp.layers.0.{k}": v for k, v in tree_flatten(model.model.layers[0].parameters())}
eh_w, eh_s, eh_b = mx.quantize(
    extra["model.layers.0.eh_proj.weight"], group_size=default["group_size"], bits=default["bits"]
)
out.update(
    {
        "mtp.layers.0.eh_proj.weight": eh_w,
        "mtp.layers.0.eh_proj.scales": eh_s,
        "mtp.layers.0.eh_proj.biases": eh_b,
    }
)
for leaf in ("enorm", "hnorm", "shared_head.norm"):
    out[f"mtp.layers.0.{leaf}.weight"] = extra[f"model.layers.0.{leaf}.weight"]
os.makedirs(out_dir, exist_ok=True)
mx.save_safetensors(f"{out_dir}/mtp.safetensors", out, metadata={"format": "mlx"})

qcfg["mtp_file"] = "mtp.safetensors"
qcfg["mtplx_mtp_quantization"] = default
json.dump(qcfg, open(f"{out_dir}/config.json", "w"), indent=2)
open(f"{out_dir}/config.json", "a").write("\n")
print(len(out), "head tensors;", sorted({k.split(".")[3] for k in out}))
