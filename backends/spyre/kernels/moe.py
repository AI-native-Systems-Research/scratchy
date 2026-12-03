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

Two entry points, chosen by token count (the reference's `apply_monolithic`, R:1153-1176, whose
gathered kernel runs at one token, `_gathered_tokens`):

* `moe_gathered` — one token: the reference's gathered form (R:394-431): the selected experts'
  blocks gathered, one batched contraction per projection.
* `moe_persistent` — a batch: a dense route, then every expert over every token (R:483-534).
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
    """The routing ops over `logits [R, E]` (fp16), `pes [1, E]` (fp16), the expert `lanes [1, E]`
    (fp16) and the `slots [1, SLOTS]` (fp32): the `[R, SLOTS]` weights and expert indices, fp32 and
    standard order, and the dense `[R, E]` route (fp32, in the logits' widened lane order).

    The `TOP_K` picks fill the last `TOP_K` of the `SLOTS >= TOP_K` slots; a slot before them is
    a pad: score `-inf` (so its softmax weight is exactly 0), expert 0, scale 0.

    THE ROUTING RUNS IN fp32, AND ITS ARRANGEMENT IS ONE. The device widens fp16 to fp32 through
    `dl16tofp32`, which writes its lanes staggered (a measured device fact); the three `[·, E]`
    rows are each widened from fp16, so they carry the SAME stagger and stay lane-for-lane with
    each other, and every value the rounds keep is a reduction over them (order-free) or a slot
    table the kernel states in fp32 — so the picks, the softmax and the narrowed weights are all
    standard order. Widening is exact, so every comparison is the fp16 one.

    EVERY REDUCTION RUNS OVER THE `E` LANES, NEVER THE `SLOTS`: the device masks a sub-stick
    reduction's padding at fp16 alone, so an fp32 reduce over the few slots would fold the pad
    lanes in. The softmax's max is the top score (the logits' own max), and its sum runs over the
    lanes the rounds selected.

    `RouteScale` scales the 16-bit scores, as the tape states it: the logits are scaled at fp16
    and widened beside the others, and each round reads its pick's scaled score at the chosen
    lane, while the picks themselves compare the unscaled logits."""
    v = logits.to(tl.float32)
    scaled = (logits * ROUTE_SCALE).to(tl.float32)
    lanes32 = lanes.to(tl.float32)
    pes32 = pes.to(tl.float32)
    # The lanes the rounds select, 1.0 where chosen (a splat is lane for lane with anything).
    selected = tl.zeros([logits.shape[0], logits.shape[1]], dtype=tl.float32)
    scores = tl.zeros([logits.shape[0], SLOTS], dtype=tl.float32) - float("inf")
    scales = tl.zeros([logits.shape[0], SLOTS], dtype=tl.float32)
    indices = tl.zeros([logits.shape[0], SLOTS], dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        # `RouteArgsort` + `RouteTopK`: round `j` takes the `j`-th largest, into slot
        # `SLOTS - 1 - j`, the highest lane among equals.
        mx = tl.max(v, 1)
        idx = tl.max(tl.where(v == mx[:, None], lanes32, -1.0), 1)
        slot = slots == SLOTS - 1 - j
        chosen = lanes32 == idx[:, None]
        # `RouteGatherScores` then `RouteScale`: the scaled score at the chosen lane.
        score = tl.max(tl.where(chosen, scaled, float("-inf")), 1)
        if j == 0:
            # The softmax's max: the top score.
            m = score
        scores = tl.where(slot, score[:, None], scores)
        indices = tl.where(slot, idx[:, None], indices)
        # `RouteExpertScale`'s per-expert scale, read at the chosen lane.
        pick = tl.max(tl.where(chosen, pes32, float("-inf")), 1)
        scales = tl.where(slot, pick[:, None], scales)
        selected = tl.where(chosen, 1.0, selected)
        v = tl.where(chosen, float("-inf"), v)
    # `RouteSoftmax` over the `TOP_K` scores: each slot's exponent over the sum of the selected
    # lanes' (a pad's `-inf` score is an exact 0 weight).
    lane_ex = tl.where(selected == 1.0, tl.exp(scaled - m[:, None]), 0.0)
    total = tl.sum(lane_ex, 1)
    weights = tl.fdiv(tl.exp(scores - m[:, None]), total[:, None])
    # `RouteExpertScale`: the slots' weights, and the same weights at their experts' lanes (zero
    # elsewhere, lane for lane with the logits) — the dense route.
    return weights * scales, indices, tl.fdiv(lane_ex, total[:, None]) * pes32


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
    # The expert lanes as fp16 values (widened beside the logits, `_route`) and the top-k slots as
    # fp32: the device's compare (`equal`) and select (`where3`) are float ops
    # (`broadcast_ops.ddl:36-42`), and every lane index below 2048 is exact in fp16 — stated, not
    # assumed. The indices come back fp32, which converts to the gather's int32 directly.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    # A descriptor gather takes whole groups of 8 rows (Triton: "descriptor gather must have at
    # least 8 rows"), so the selected experts ride `SLOTS`, `TOP_K` rounded up to them; each pad
    # slot gathers expert 0 at weight 0, which adds an exact 0 to the combine.
    SLOTS: tl.constexpr = ((TOP_K + 7) // 8) * 8
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, SLOTS)[None, :].to(tl.float32)
    pes = p_desc.load([0, 0])
    # R:625-631: one token at a time.
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        weights, indices, _ = _route(l_rows.load([t, 0]), pes, lanes, slots, ROUTE_SCALE, TOP_K,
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
        weighted = parts * tl.reshape(weights.to(parts.dtype), [SLOTS, 1])[:, :, None]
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
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float32)
    xv = x_desc.load([0, 0])
    # The dense `[TOKENS, E]` route (R:433-446): each selected expert's weight at its lane, zero
    # elsewhere — `_route`'s own, narrowed to the activations' dtype (the narrow inverts the
    # widen's lane order, so the stored route is standard).
    _, _, route = _route(l_desc.load([0, 0]), p_desc.load([0, 0]), lanes, slots,
                         ROUTE_SCALE, TOP_K, TOP_K)
    # R:497 `route.permute(1, 0, 2).contiguous()`: the route, expert-major.
    r_all.store([0, 0], tl.trans(route.to(xv.dtype)))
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
