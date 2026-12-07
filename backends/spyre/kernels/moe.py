# SPDX-License-Identifier: Apache-2.0
"""Routed experts: the tape's MoE block from its router logits to its expert combine, in the two
forms spyre-inference runs it in (`spyre_inference/moe.py`, "R").

THE MATH IS THE TAPE'S, op for op (`crates/compiler/subtile/src/subtile_ir.rs`, each `SubOp`'s doc):

* `RouteArgsort` + `RouteTopK`: each row's `TOP_K` top scores. The tape states no tie rule; the
  kernel takes the reference's, `torch.topk` (R:296-302): descending, ties to the lower index —
  the device top-k pair's own order, measured on the card.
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
(R:1153-1176), at the count where the gathered form stops moving fewer expert bytes than the
persistent one — each gathered block read, written as its value and read again, each persistent
block read once where the bank holds it (`3 · tokens · TOP_K <= E`, the splice's
`RoutedBlockGeometry::gathered`):

* `moe_gathered` — few tokens: the reference's gathered form (R:394-431), one token after another
  in one program as `_gathered_tokens` runs it (R:622-631): the selected experts' blocks gathered,
  one batched contraction per projection.
* `moe_persistent` — many tokens: a dense route, then every expert over every token (R:483-534),
  `GROUP` experts a trip as the reference's `for_each_tile` (`tile_size=group`) walks them: each
  trip `GROUP` batch entries of a batched contraction per projection, against those experts' blocks
  where their bank holds them, each expert's rows weighted by its row of the dense route
  (R:433-448, R:497) and added to its running sum; at one expert a trip (R:582-590) the one sum is
  the output, and past one the group's sums are added after the walk (R:578). The splice binds
  `GROUP`.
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
def moe_gathered(x, router_logits, gate, up, down, per_expert_scale, out,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                 STICK: tl.constexpr):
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
        logits = l_rows.load([t, 0])
        # `RouteArgsort` + `RouteTopK` (R:296-302, `torch.topk`): round `s` takes the largest logit
        # among the experts not yet taken, and the lowest expert holding it, into slot `s`.
        taken = tl.zeros([1, E], dtype=tl.float16)
        top_v = tl.zeros([1, SLOTS], dtype=tl.float16)
        indices = tl.zeros([1, SLOTS], dtype=tl.float16)
        for s in tl.static_range(SLOTS):
            free = taken == 0.0
            # In the logits' dtype, as `torch.topk` returns them: exact, each is one of the row's
            # own values or lanes.
            m = tl.max(tl.where(free, logits, float("-inf")), 1).to(logits.dtype)
            i = tl.min(tl.where(free, tl.where(logits == m[:, None], lanes, E), E), 1).to(logits.dtype)
            top_v = tl.where(slots == s, m[:, None], top_v)
            indices = tl.where(slots == s, i[:, None], indices)
            taken = tl.where(lanes == i[:, None], 1.0, taken)
        # `RouteGatherScores` is the values the rounds took; `RouteScale` scales the 16-bit
        # scores; `RouteSoftmax` runs over the `TOP_K` picks (a pad slot's `-inf` is weight 0).
        scores = tl.where(slots < TOP_K, top_v.to(tl.float16) * ROUTE_SCALE, float("-inf"))
        scores = scores.to(tl.float32)
        ex = tl.exp(scores - tl.max(scores, 1)[:, None])
        probs = ex / tl.sum(ex, 1)[:, None]
        # `RouteExpertScale`: each pick's 16-bit weight (the reference's, in the logits' dtype)
        # times its expert's own scale.
        scale = tl.sum(tl.where(tl.reshape(indices, [SLOTS, 1]) == lanes, pes, 0.0), 1)
        weights = tl.reshape(probs.to(x_row.dtype), [SLOTS, 1]) * scale.to(x_row.dtype)[:, None]
        # R:412-415: each selected expert's index across one stick (`STICK`, the device's, as the
        # reference's `spyre_moe_stick`), widened, and taken as the max over the stick — every lane
        # holds the entry, so the max is the entry whatever order the widen holds the lanes in —
        # then the int32 index. One chunk: `chunk_scale` is 1 and `chunk_offsets` 0.
        expert_fp32 = tl.broadcast_to(tl.reshape(indices, [SLOTS, 1]), [SLOTS, STICK]).to(tl.float32)
        experts = tl.max(expert_fp32, 1).to(tl.int32)
        # R:426: the selected experts' whole blocks.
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
        weighted = parts * weights[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, per_expert_scale, out,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                   STICK: tl.constexpr, GROUP: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    p_desc = tl.make_tensor_descriptor(per_expert_scale, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One expert's whole block a row — the gathered form's rows (`g_rows`): expert e's `[I, H]`
    # gate and up blocks and its `[H, I]` down block, row e, read one row a trip.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    xv = x_desc.load([0, 0])
    logits = l_desc.load([0, 0])
    pes = p_desc.load([0, 0])
    # `RouteArgsort` + `RouteTopK` (R:296-302, `torch.topk`): round `s` takes each row's largest
    # logit among the experts not yet taken, and the lowest expert holding it, into slot `s` — the
    # gathered form's rounds, every token's row at once.
    taken = tl.zeros([TOKENS, E], dtype=tl.float16)
    top_v = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    indices = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    # `RouteExpertScale`'s scale of each pick's expert, taken in the round that picks it.
    pick_scale = tl.zeros([TOKENS, TOP_K], dtype=pes.dtype)
    for s in tl.static_range(TOP_K):
        free = taken == 0.0
        # In the logits' dtype, as `torch.topk` returns them: exact, each is one of the row's own
        # values or lanes.
        m = tl.max(tl.where(free, logits, float("-inf")), 1).to(logits.dtype)
        i = tl.min(tl.where(free, tl.where(logits == m[:, None], lanes, E), E), 1).to(logits.dtype)
        top_v = tl.where(slots == s, m[:, None], top_v)
        indices = tl.where(slots == s, i[:, None], indices)
        # The one lane the pick names holds its expert's scale; every other lane adds an exact 0.
        pick_scale = tl.where(slots == s, tl.sum(tl.where(lanes == i[:, None], pes, 0.0), 1)[:, None],
                              pick_scale)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    # `RouteGatherScores` is the values the rounds took; `RouteScale` scales the 16-bit scores;
    # `RouteSoftmax` runs over the `TOP_K` picks.
    scores = (top_v.to(tl.float16) * ROUTE_SCALE).to(tl.float32)
    ex = tl.exp(scores - tl.max(scores, 1)[:, None])
    probs = ex / tl.sum(ex, 1)[:, None]
    # `RouteExpertScale`: each pick's 16-bit weight times its expert's own scale.
    weights = probs.to(xv.dtype) * pick_scale.to(xv.dtype)
    if GROUP > 1:
        # R:561-578: `GROUP` experts a trip on a leading axis (R:574 `tile_size=group`), which the
        # body's ops broadcast over, from x's per-group copy (R:569 `x.expand(group, *x.shape)`)
        # into `GROUP` accumulators from zeros (R:575 `init=x.new_zeros(group, *x.shape)`), summed
        # after the walk (R:578 `result.sum(0)`). The group divides the experts (R:200
        # `local_num_experts % group`).
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        g_grp = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        u_grp = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        d_grp = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                          block_shape=[GROUP, H * I])
        # The group's lanes once, a column; each trip compares them against the picks shifted down
        # by the trip's first expert (exact: both are integers below 2048 in fp16).
        lane3 = tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)[:, :, None]
        xg = tl.broadcast_to(tl.reshape(xv, [1, TOKENS, H]), [GROUP, TOKENS, H])
        acc_g = tl.zeros([GROUP, TOKENS, H], dtype=xv.dtype)
        for t in tl.static_range(E // GROUP):
            # R:433-448, the trip's `GROUP` rows of the dense route (R:497, tile t): expert
            # `t·GROUP + g`'s weight in each token's slots, or an exact 0.
            shifted = indices - t * GROUP
            route_gt = tl.sum(tl.where(shifted[None, :, :] == lane3, weights[None, :, :], 0.0), 2)
            # R:526-534 `_expert_tile`, against the trip's experts' out-major blocks.
            g = tl.reshape(g_grp.load([t * GROUP, 0]), [GROUP, I, H])
            u = tl.reshape(u_grp.load([t * GROUP, 0]), [GROUP, I, H])
            dn = tl.reshape(d_grp.load([t * GROUP, 0]), [GROUP, H, I])
            gate_out = tl.dot(xg, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xg, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gelu_tanh(gate_out) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc_g = acc_g + expert_out * route_gt[:, :, None]
        o_desc.store([0, 0], tl.sum(acc_g, 0))
    else:
        # R:483-513: every expert over every token, one expert a trip (`for_each_tile`,
        # `tile_size=1`), each trip's output weighted by its route row (R:504
        # `acc + expert_out * route_tile`) and added to the running sum from zeros (R:509
        # `init=torch.zeros_like(x)`).
        # Each trip's tiles at `[1, T, C]` (R:577-578): the token rows, one batch entry.
        xs = tl.reshape(xv, [1, TOKENS, H])
        acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
        for e in tl.static_range(E):
            # R:433-448 `_moe_persistent_routing`, expert e's row of the dense route (R:497, tile
            # e): each token's pick of e — its one slot whose index is e, or none. One slot at most
            # holds e, so the sum is that one weight or an exact 0.
            route_e = tl.sum(tl.where(indices == e, weights, 0.0), 1)[:, None]
            # R:526-534 `_expert_tile`, against expert e's out-major blocks.
            g = tl.reshape(g_rows.load([e, 0]), [1, I, H])
            u = tl.reshape(u_rows.load([e, 0]), [1, I, H])
            dn = tl.reshape(d_rows.load([e, 0]), [1, H, I])
            gate_out = tl.dot(xs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gelu_tanh(gate_out) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc = acc + tl.reshape(expert_out, [TOKENS, H]) * route_e
        o_desc.store([0, 0], acc)
