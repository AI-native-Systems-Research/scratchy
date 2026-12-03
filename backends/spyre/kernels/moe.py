# SPDX-License-Identifier: Apache-2.0
"""Routed experts: a port of spyre-inference's MoE (`spyre_inference/moe.py`, "R").

The premises this port rests on, each cited, are in
`docs/superpowers/plans/2026-12-02-gemma4-moe-v3-premises.md`.

The inputs are the reference's (R:1122-1128): `x [TOKENS, H]` and `router_logits [TOKENS, E]`, the
router projection already applied. The recipe is gemma-4's: `full_softmax` routing and `gelu_tanh`.

THE WEIGHTS ARE THE REFERENCE'S STAGED POOLS (R:1028-1044), derived once at load from the
checkpoint's `gate_up_proj [E, 2I, H]`, `down_proj [E, H, I]` and `per_expert_scale [E]`:

* `gate_w [E, H, I]`: `gate_w[e, h, i] = gate_up_proj[e, i, h]` (R:1029, R:1031).
* `up_w [E, H, I]`: `up_w[e, h, i] = gate_up_proj[e, I + i, h]` (R:1029, R:1032).
* `down_w [E, I, H]`: `down_w[e, i, h] = per_expert_scale[e] * down_proj[e, h, i]`, gemma's output
  scale folded in at load (`models/gemma4.py:152-156`), then transposed (R:1037-1043).

Two entry points, chosen by token count as the reference's `apply_monolithic` chooses
(R:1153-1176):

* `moe_gathered` — few tokens: the reference's gathered form (R:394-431), run one token at a time
  (R:622-631). Its chunk split (R:396-404) is torch-spyre's division of the work across cores, not
  the routed-expert math, and is not ported (premises 3.5).
* `moe_persistent` — many tokens: a dense route, then every expert over every token (R:483-534).
  The route is stored expert-major, `route_buf [E, TOKENS]`, as the reference stores it
  (R:497 `route.permute(1, 0, 2).contiguous()`), and the expert loop reads expert e's row as its
  `[TOKENS, 1]` tile (R:506-511). A row is `TOKENS * 2` bytes, which Triton's 16-byte descriptor
  floor admits for `TOKENS >= 8`: the persistent form runs only past the gathered form's 8 tokens
  (R:1155, envs.py:44).
"""

import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # R:342-343 `F.gelu(x, approximate="tanh")`: x / (1 + exp(-2 sqrt(2/pi) (x + 0.044715 x^3))),
    # the cubic in fp32, as `elementwise.py`'s `gelu_fwd` spells it.
    x32 = x.to(tl.float32)
    v = 1.5957691216057308 * (x32 + 0.044715 * x32 * x32 * x32)
    e = tl.exp(-v).to(tl.float16)
    return tl.fdiv(x, 1.0 + e)


@triton.jit
def _probs(logits, E: tl.constexpr, STICK: tl.constexpr):
    # R:321-322 `softmax(router_logits.to(reduce_dtype)).to(router_logits.dtype)`, `reduce_dtype`
    # fp32 when the experts are whole sticks (R:304-310), else the logits' own.
    if E % STICK == 0:
        z = logits.to(tl.float32)
    else:
        z = logits
    m = tl.max(z, 1)
    ex = tl.exp(z - m[:, None])
    p = ex / tl.sum(ex, 1)[:, None]
    return p.to(logits.dtype)


@triton.jit
def moe_gathered(x, router_logits, gate_w, up_w, down_w, out,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, STICK: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    l_rows = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[1, E])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    # One row per expert: expert e's whole [H, I] (gate, up) or [I, H] (down) block.
    g_rows = tl.make_tensor_descriptor(gate_w, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    u_rows = tl.make_tensor_descriptor(up_w, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    d_rows = tl.make_tensor_descriptor(down_w, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    # The expert lanes and top-k slots as fp16 values: the device's compare (`equal`) and select
    # (`where3`) are float ops (`broadcast_ops.ddl:36-42`), and every lane index below 2048 is exact
    # in fp16 — stated, not assumed.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    # R:625-631: one token at a time.
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        # R:393 `_routing_weights(..., "full_softmax")`: the probs, their top-k, renormalized.
        probs = _probs(l_rows.load([t, 0]), E, STICK)
        # R:300 `torch.topk(probs, top_k)`: TOP_K rounds of the row max and the lowest lane equal
        # to it, that lane then masked out.
        v = probs
        values = tl.zeros([1, TOP_K], dtype=probs.dtype)
        indices = tl.zeros([1, TOP_K], dtype=tl.float16)
        for j in tl.static_range(TOP_K):
            # Each reduction in the probs' own dtype, as the reference's `torch.topk` keeps it
            # (triton-spyre widens an fp16 reduce to fp32; the narrow closes that island).
            mx = tl.max(v, 1).to(probs.dtype)
            idx = tl.min(tl.where(v == mx[:, None], lanes, E), 1).to(lanes.dtype)
            values = tl.where(slots == j, mx[:, None], values)
            indices = tl.where(slots == j, idx[:, None], indices)
            v = tl.where(lanes == idx[:, None], float("-inf"), v)
        # R:333 `weights = selected_values / selected_values.sum(-1, keepdim=True)`.
        weights = tl.fdiv(values, tl.sum(values, 1).to(values.dtype)[:, None])
        # R:412-413 / R:426 `gate[slice_index]`, `up[slice_index]`, `down[slice_index]`: the
        # selected experts' whole blocks.
        experts = tl.reshape(indices.to(tl.int32), [TOP_K])
        gate = tl.reshape(g_rows.gather(experts, 0), [TOP_K, H, I])
        up = tl.reshape(u_rows.gather(experts, 0), [TOP_K, H, I])
        down = tl.reshape(d_rows.gather(experts, 0), [TOP_K, I, H])
        # R:406-411 `inputs`: the token's row once per selected expert. Triton-spyre's `tl.dot`
        # needs M >= 4 (premises 4.1), so the row is stated 4 times: a contraction's rows are
        # independent, so every one of the 4 is the token's own result, bit for bit, and the
        # reference's zero rows (R:298-301) contribute nothing it keeps.
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [TOP_K, 4, H])
        # R:412-416 `torch.bmm(inputs, gate[...])`, `torch.bmm(inputs, up[...])`.
        gate_out = tl.dot(inputs, gate, out_dtype=tl.float16)
        up_out = tl.dot(inputs, up, out_dtype=tl.float16)
        # R:423 `_activation(gate_out, up_out, "gelu_tanh")`.
        activated = _gelu_tanh(gate_out) * up_out
        # R:426 `parts = torch.bmm(act_rep, down[slice_index])`.
        parts = tl.dot(activated, down, out_dtype=tl.float16)
        # R:429-431 `(expert_out * weights[..., None]).sum(dim=1)`: each expert's rows weighted,
        # summed over the experts, and then the token's row of the 4 — they are equal, and the
        # max of equal values is that value exactly.
        weighted = parts * tl.reshape(weights, [TOP_K, 1])[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_persistent(x, router_logits, gate_w, up_w, down_w, out, route_buf,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, STICK: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    # Expert e's tile: rows e*H.. of gate/up `[E*H, I]`, rows e*I.. of down `[E*I, H]`.
    g_tiles = tl.make_tensor_descriptor(gate_w, shape=[E * H, I], strides=[I, 1],
                                        block_shape=[H, I])
    u_tiles = tl.make_tensor_descriptor(up_w, shape=[E * H, I], strides=[I, 1],
                                        block_shape=[H, I])
    d_tiles = tl.make_tensor_descriptor(down_w, shape=[E * I, H], strides=[H, 1],
                                        block_shape=[I, H])
    r_all = tl.make_tensor_descriptor(route_buf, shape=[E, TOKENS], strides=[TOKENS, 1],
                                      block_shape=[E, TOKENS])
    r_row = tl.make_tensor_descriptor(route_buf, shape=[E, TOKENS], strides=[TOKENS, 1],
                                      block_shape=[1, TOKENS])
    xv = x_desc.load([0, 0])
    # R:1165-1166 `probs = _probs(router_logits, route_dtype)`.
    probs = _probs(l_desc.load([0, 0]), E, STICK)
    # R:433-446 `_moe_persistent_routing`: the top-k probs kept by index, zero elsewhere,
    # renormalized. Its relu / identity-matmul layout step (R:447-448) is torch-spyre's
    # (premises 3.3); the route is the dense [TOKENS, E] it computes.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    v = probs
    kept = tl.zeros([TOKENS, E], dtype=probs.dtype)
    for j in tl.static_range(TOP_K):
        mx = tl.max(v, 1).to(probs.dtype)
        idx = tl.min(tl.where(v == mx[:, None], lanes, E), 1).to(lanes.dtype)
        hit = lanes == idx[:, None]
        kept = tl.where(hit, probs, kept)
        v = tl.where(hit, float("-inf"), v)
    route = tl.fdiv(kept, tl.sum(kept, 1).to(kept.dtype)[:, None])
    # R:497 `route.permute(1, 0, 2).contiguous()`: the route, expert-major.
    r_all.store([0, 0], tl.trans(route))
    # R:483-513: every expert over every token, accumulated in the activations' dtype.
    acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
    for e in tl.range(0, E, 1):
        # R:526-534 `_expert_tile`.
        gate_out = tl.dot(xv, g_tiles.load([e * H, 0]), out_dtype=tl.float16)
        up_out = tl.dot(xv, u_tiles.load([e * H, 0]), out_dtype=tl.float16)
        expert_out = tl.dot(_gelu_tanh(gate_out) * up_out, d_tiles.load([e * I, 0]),
                            out_dtype=tl.float16)
        # R:504 `acc + (expert_out * route_tile)`.
        acc = acc + expert_out * tl.reshape(r_row.load([e, 0]), [TOKENS, 1])
    o_desc.store([0, 0], acc)
