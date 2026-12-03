# SPDX-License-Identifier: Apache-2.0
"""Routed experts: the tape's MoE block from its router logits to its expert combine, in the two
forms spyre-inference runs it in (`spyre_inference/moe.py`, "R").

THE MATH IS THE TAPE'S, op for op (`crates/compiler/subtile/src/subtile_ir.rs`, each `SubOp`'s doc):

* `RouteArgsort` + `RouteTopK`: each row's indices sorted by ascending score, the last `TOP_K` of
  them. So the `TOP_K` slots hold the top scores in ASCENDING order, and a tie at the cut goes to
  the higher index (a stable ascending sort places it later).
* `RouteGatherScores`: the logits at the chosen indices.
* `RouteScale`: times `ROUTE_SCALE`, the constant the op states.
* `RouteSoftmax`: a softmax over the `TOP_K` gathered scores.
* `RouteExpertScale`: each weight times its expert's `per_expert_scale`.
* `ExpertMatmul` gate / up, `ExpertGatedAct` (gelu), `ExpertMatmul` down: per selected expert.
* `ExpertCombine`: the experts' outputs weighted and summed, in slot order.

THE OPERANDS ARE THE TAPE'S OWN SOURCES (the shared expert bundle's tensors, staged as every target
stages them; nothing is staged for this kernel): `x [TOKENS, H]`, `router_logits [TOKENS, E]` (the
router projection already applied, the reference's boundary, R:1122-1128), the experts' `gate` and
`up` banks `[E·I, H]` and `down` bank `[E·H, I]` (each expert's rows one after another), and
`per_expert_scale [1, E]`. The banks are out-major (`[out, in]`), so the kernel contracts against
their transposes.

Two entry points, chosen by token count as the reference's `apply_monolithic` chooses
(R:1153-1176):

* `moe_gathered` — few tokens: the reference's gathered form (R:394-431), one token at a time
  (R:622-631): the selected experts' blocks gathered, one batched contraction per projection.
* `moe_persistent` — many tokens: a dense route, then every expert over every token (R:483-534).
  The route is stored expert-major, `route_buf [E, TOKENS]` (R:497), and the expert loop reads
  expert e's row as its `[TOKENS, 1]` tile (R:506-511).
"""

import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # `ExpertGatedAct` gelu, the tanh form (R:342-343): x / (1 + exp(-2 sqrt(2/pi) (x + 0.044715 x^3))),
    # the cubic in fp32, as `elementwise.py`'s `gelu_fwd` spells it.
    x32 = x.to(tl.float32)
    v = 1.5957691216057308 * (x32 + 0.044715 * x32 * x32 * x32)
    e = tl.exp(-v).to(tl.float16)
    return tl.fdiv(x, 1.0 + e)


@triton.jit
def _route(logits, pes, lanes, slots, ROUTE_SCALE: tl.constexpr, TOP_K: tl.constexpr,
           SLOTS: tl.constexpr):
    """The routing ops over `logits [R, E]`: the `[R, SLOTS]` weights and expert indices (fp16).

    The `TOP_K` picks fill the last `TOP_K` of the `SLOTS >= TOP_K` slots; a slot before them is
    a pad: score `-inf` (so its softmax weight is exactly 0), expert 0, scale 0."""
    v = logits
    scores = tl.zeros([logits.shape[0], SLOTS], dtype=logits.dtype) - float("inf")
    scales = tl.zeros([logits.shape[0], SLOTS], dtype=logits.dtype)
    indices = tl.zeros([logits.shape[0], SLOTS], dtype=tl.float16)
    for j in tl.static_range(TOP_K):
        # `RouteArgsort` + `RouteTopK`: round `j` takes the `j`-th largest, into slot
        # `SLOTS - 1 - j`, the highest lane among equals. Each reduction narrowed back to the
        # logits' dtype (triton-spyre widens an fp16 reduce to fp32).
        mx = tl.max(v, 1).to(logits.dtype)
        idx = tl.max(tl.where(v == mx[:, None], lanes, -1), 1).to(lanes.dtype)
        slot = slots == SLOTS - 1 - j
        chosen = lanes == idx[:, None]
        # `RouteGatherScores`.
        scores = tl.where(slot, mx[:, None], scores)
        indices = tl.where(slot, idx[:, None], indices)
        # `RouteExpertScale`'s per-expert scale, read at the chosen lane.
        pick = tl.max(tl.where(chosen, pes, float("-inf")), 1).to(logits.dtype)
        scales = tl.where(slot, pick[:, None], scales)
        v = tl.where(chosen, float("-inf"), v)
    # `RouteScale`, then `RouteSoftmax` over the `TOP_K` scores (a pad's `-inf` adds an exact 0):
    # the exponent in fp32 (the device's `exp` is fp32), the reductions at the scores' own dtype.
    s = scores * ROUTE_SCALE
    m = tl.max(s, 1).to(s.dtype)
    ex = tl.exp((s - m[:, None]).to(tl.float32)).to(s.dtype)
    weights = tl.fdiv(ex, tl.sum(ex, 1).to(ex.dtype)[:, None])
    # `RouteExpertScale`.
    return weights * scales, indices


@triton.jit
def moe_gathered(x, router_logits, gate, up, down, per_expert_scale, out,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    l_rows = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[1, E])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    p_desc = tl.make_tensor_descriptor(per_expert_scale, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One row per expert: expert e's `[I, H]` gate and up blocks and its `[H, I]` down block.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    # The expert lanes and top-k slots as fp16 values: the device's compare (`equal`) and select
    # (`where3`) are float ops (`broadcast_ops.ddl:36-42`), and every lane index below 2048 is exact
    # in fp16 — stated, not assumed.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    # A descriptor gather takes whole groups of 8 rows (Triton: "descriptor gather must have at
    # least 8 rows"), so the selected experts ride `SLOTS`, `TOP_K` rounded up to them; each pad
    # slot gathers expert 0 at weight 0, which adds an exact 0 to the combine.
    SLOTS: tl.constexpr = ((TOP_K + 7) // 8) * 8
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, SLOTS)[None, :].to(tl.float16)
    pes = p_desc.load([0, 0])
    # R:625-631: one token at a time.
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        weights, indices = _route(l_rows.load([t, 0]), pes, lanes, slots, ROUTE_SCALE, TOP_K,
                                  SLOTS)
        # R:412-413 / R:426: the selected experts' whole blocks.
        experts = tl.reshape(indices.to(tl.int32), [SLOTS])
        g = tl.reshape(g_rows.gather(experts, 0), [SLOTS, I, H])
        u = tl.reshape(u_rows.gather(experts, 0), [SLOTS, I, H])
        dn = tl.reshape(d_rows.gather(experts, 0), [SLOTS, H, I])
        # R:406-411 `inputs`: the token's row once per selected expert. Triton-spyre's `tl.dot`
        # needs M >= 4 (premises 4.1), so the row is stated 4 times: a contraction's rows are
        # independent, so every one of the 4 is the token's own result, bit for bit.
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [SLOTS, 4, H])
        # `ExpertMatmul` gate / up against the out-major blocks.
        gate_out = tl.dot(inputs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
        up_out = tl.dot(inputs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
        activated = _gelu_tanh(gate_out) * up_out
        # `ExpertMatmul` down.
        parts = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
        # `ExpertCombine`: each expert's rows weighted, summed over the experts in slot order, and
        # then the token's row of the 4 — they are equal, and the max of equal values is that
        # value exactly.
        weighted = parts * tl.reshape(weights, [SLOTS, 1])[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, per_expert_scale, out, route_buf,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    p_desc = tl.make_tensor_descriptor(per_expert_scale, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # Expert e's tiles: its rows `e·I ..` of the `gate` and `up` banks `[E·I, H]`, and its rows
    # `e·H ..` of the `down` bank `[E·H, I]`.
    g_tiles = tl.make_tensor_descriptor(gate, shape=[E * I, H], strides=[H, 1],
                                        block_shape=[I, H])
    u_tiles = tl.make_tensor_descriptor(up, shape=[E * I, H], strides=[H, 1],
                                        block_shape=[I, H])
    d_tiles = tl.make_tensor_descriptor(down, shape=[E * H, I], strides=[I, 1],
                                        block_shape=[H, I])
    r_all = tl.make_tensor_descriptor(route_buf, shape=[E, TOKENS], strides=[TOKENS, 1],
                                      block_shape=[E, TOKENS])
    r_row = tl.make_tensor_descriptor(route_buf, shape=[E, TOKENS], strides=[TOKENS, 1],
                                      block_shape=[1, TOKENS])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    xv = x_desc.load([0, 0])
    # No gather here, so the slots are the `TOP_K` picks alone.
    weights, indices = _route(l_desc.load([0, 0]), p_desc.load([0, 0]), lanes, slots,
                              ROUTE_SCALE, TOP_K, TOP_K)
    # The dense `[TOKENS, E]` route (R:433-446): each slot's weight at its expert's lane, zero
    # elsewhere.
    route = tl.zeros([TOKENS, E], dtype=weights.dtype)
    for j in tl.static_range(TOP_K):
        slot = slots == j
        w = tl.sum(tl.where(slot, weights, 0.0), 1).to(weights.dtype)
        idx = tl.sum(tl.where(slot, indices, 0.0), 1).to(indices.dtype)
        route = tl.where(lanes == idx[:, None], w[:, None], route)
    # R:497 `route.permute(1, 0, 2).contiguous()`: the route, expert-major.
    r_all.store([0, 0], tl.trans(route))
    # R:483-513: every expert over every token, accumulated in the activations' dtype.
    acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
    for e in tl.range(0, E, 1):
        # R:526-534 `_expert_tile`, against the out-major tiles.
        gate_out = tl.dot(xv, tl.trans(g_tiles.load([e * I, 0])), out_dtype=tl.float16)
        up_out = tl.dot(xv, tl.trans(u_tiles.load([e * I, 0])), out_dtype=tl.float16)
        expert_out = tl.dot(_gelu_tanh(gate_out) * up_out, tl.trans(d_tiles.load([e * H, 0])),
                            out_dtype=tl.float16)
        # R:504 `acc + (expert_out * route_tile)`.
        acc = acc + expert_out * tl.reshape(r_row.load([e, 0]), [TOKENS, 1])
    o_desc.store([0, 0], acc)
