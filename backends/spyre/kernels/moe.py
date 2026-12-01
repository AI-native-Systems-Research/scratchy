# SPDX-License-Identifier: Apache-2.0
"""spyre-inference's gathered MoE (`spyre_inference/moe.py`, `_moe_gathered`), in Triton, at its
gemma-4 recipe (`spyre_inference/models/gemma4.py`, `configure_gemma4_moe_layers`):
`activation="gelu_tanh"`, `routing="full_softmax"`, the per-expert scale folded into the down
stack before the kernel ever runs (`_fold_gemma4_expert_scale`).

Their kernel, statement for statement; each block below names the line it is. The operands are
theirs, in their order:

* `x` `[TOKENS, H]`, the experts' input (the pre-feed-forward-normed hidden state);
* `router_logits` `[TOKENS, E]`, the router's output — the router projection stays the plain
  matmul it is, outside this kernel;
* `gate`, `up` the CHUNKED pools `[E * CHUNKS, H / CHUNKS, I]`, entry `e * CHUNKS + c` chunk `c` of
  expert `e`'s rows of the hidden axis;
* `down` the chunked pool `[E * CHUNKS, I, H / CHUNKS]`, the per-expert scale already in it;
* `out` `[TOKENS, H]`.

`CHUNKS` is theirs too (`_derive_moe_chunks`): the fewest stick-legal chunks of the hidden axis
that spread the `TOP_K * CHUNKS` gathered entries over the most cores. The caller computes it.

Where Triton spells a torch op differently, the spelling is Triton's and the op is theirs:

* `torch.topk` is `TOP_K` rounds over the row: the row maximum, the lane holding it (the highest
  lane among equal values), then that lane masked out — slot 0 the maximum, as `topk` returns.
* Their entry index is computed in float32 lanes and read back as a stick's maximum
  (`expert_fp32`, `entries.amax(-1)`): a torch-spyre spelling of `e * chunks + c`. Here the
  routed expert id is stored once as int32 and read back through a pointer (the slab gather's
  index view), and the entry is `e * CHUNKS + c`.
* Their `bmm` over the `rows * chunks` entries, then `sum(dim=1)` over the chunks, is the
  per-entry dot accumulated over the chunks; their `activated` rows are staged in `act`; their
  down `bmm` writes each entry's part at its own `[c * H/CHUNKS, (c + 1) * H/CHUNKS)` slice of
  the hidden axis, and each token's `TOP_K` parts of a slice are summed by their weights
  (`(expert_out * weights[..., None]).sum(dim=1)`).
* `tl.exp` takes f32, so the softmax is the f32 island their `_route_reduce_dtype` asks for at
  `E` a whole number of sticks, narrowed back as their `.to(router_logits.dtype)` narrows it.

Every loop is `tl.static_range`: every offset but the routed expert id is a trace-time constant,
and the id is the only data-dependent address in the program.

THE SPLICE'S OWN CONTRACT:

* PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out`, then the scratch the
  program round-trips through memory: `ids` `[TOKENS, TOP_K]`, the routed expert ids as int32
  (the slab gather reads its index through a pointer); `wts` `[TOKENS, TOP_K]`, the routing
  weights; `act` `[TOKENS * TOP_K, I]`, the activated rows (their `activated`).
* CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`.
* GRID: `[1]`.
"""

import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(g, ROWS: tl.constexpr, N: tl.constexpr):
    """`F.gelu(x, approximate="tanh")` (`_activation`'s `gelu_tanh`): the tanh form through the
    sigmoid identity, `x / (1 + exp(-2·√(2/π)·(x + 0.044715·x³)))`, the cubic in the f32 island
    (an f16 x³ overflows at |x| ≥ 41). The `1` is an f16 tile of `g`'s own `[ROWS, N]` shape,
    so the divide stays f16 and nothing broadcasts."""
    g32 = g.to(tl.float32)
    v = 1.5957691216057308 * (g32 + 0.044715 * g32 * g32 * g32)
    e = tl.exp(-v).to(tl.float16)
    return tl.fdiv(g, tl.full([ROWS, N], 1.0, tl.float16) + e)


@triton.jit
def moe_gathered(x, router_logits, gate, up, down, out,  #
                 ids, wts, act,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr):
    S: tl.constexpr = H // CHUNKS

    # ── `_routing_weights`, `full_softmax` ────────────────────────────────────────
    # `_probs`: `torch.softmax(router_logits.to(reduce_dtype), dim=-1).to(router_logits.dtype)`.
    lg_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                        block_shape=[TOKENS, E])
    lg = lg_desc.load([0, 0]).to(tl.float32)
    ex = tl.exp(lg - tl.max(lg, 1)[:, None])
    probs = tl.fdiv(ex, tl.sum(ex, 1)[:, None]).to(tl.float16)

    # `selected_values, indices = _topk(probs, top_k)`, `TOP_K` rounds (see the module doc).
    # Every select is tile-on-tile f16: a bare Python float in a `tl.where` becomes an f32 tensor.
    # A per-lane value enters a `[TOKENS, E]` select as itself (`tl.where` broadcasts it), never
    # as `offs + zeros`: that add of a zero splat is the shape upstream's `reorder-broadcast`
    # rewrites, and staying out of its reach keeps our make_ttir and theirs one form.
    offs = tl.arange(0, E).to(tl.float16)
    koffs = tl.arange(0, TOP_K).to(tl.float16)
    vals = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    idsf = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    neg_inf = tl.full([TOKENS, E], float("-inf"), tl.float16)
    no_lane = tl.full([TOKENS, E], -1.0, tl.float16)
    one_k = tl.full([TOP_K], 1.0, tl.float16)
    zero_k = tl.zeros([TOP_K], dtype=tl.float16)
    p = probs
    for j in tl.static_range(0, TOP_K):
        mx = tl.max(p, 1).to(tl.float16)
        lanes = tl.where(p == mx[:, None], offs[None, :], no_lane)
        idx = tl.max(lanes, 1).to(tl.float16)
        oh = tl.where(koffs == j, one_k, zero_k)[None, :]
        vals = vals + mx[:, None] * oh
        idsf = idsf + idx[:, None] * oh
        p = tl.where(offs[None, :] == idx[:, None], neg_inf, p)

    # `weights = selected_values / selected_values.sum(-1, keepdim=True)`.
    weights = tl.fdiv(vals, tl.sum(vals, 1).to(tl.float16)[:, None])

    # The routed ids land as int32: the slab gather reads them back through a pointer.
    ids_desc = tl.make_tensor_descriptor(ids, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                         block_shape=[TOKENS, TOP_K])
    ids_desc.store([0, 0], idsf.to(tl.int32))

    # ── the gathered experts ─────────────────────────────────────────────────────────
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, S])
    gate_desc = tl.make_tensor_descriptor(gate, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                          block_shape=[1, S, I])
    up_desc = tl.make_tensor_descriptor(up, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                        block_shape=[1, S, I])
    down_desc = tl.make_tensor_descriptor(down, shape=[E * CHUNKS, I, S], strides=[I * S, S, 1],
                                          block_shape=[1, I, S])
    out_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                         block_shape=[1, S])
    act_desc = tl.make_tensor_descriptor(act, shape=[TOKENS * TOP_K, I], strides=[I, 1],
                                         block_shape=[1, I])
    w_desc = tl.make_tensor_descriptor(wts, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[1, TOP_K])
    w_desc_all = tl.make_tensor_descriptor(wts, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                           block_shape=[TOKENS, TOP_K])
    w_desc_all.store([0, 0], weights)

    # `activated = _activation(gate_out, up_out, "gelu_tanh")` for every routed row
    # `t * TOP_K + j`, staged in `act` as their `activated` is a tensor of those rows.
    for t in tl.static_range(0, TOKENS):
        for j in tl.static_range(0, TOP_K):
            e = tl.load(ids + (t * TOP_K + j))
            # `gate_out = torch.bmm(inputs, gate[slice_index])`, summed over the chunks
            # (`gate_out.reshape(rows, chunks, 1, inter).sum(dim=1)`); `up_out` the same.
            gate_out = tl.zeros([1, I], dtype=tl.float16)
            up_out = tl.zeros([1, I], dtype=tl.float16)
            for c in tl.static_range(0, CHUNKS):
                xc = x_desc.load([t, c * S])
                g = tl.reshape(gate_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
                u = tl.reshape(up_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
                gate_out = tl.dot(xc, g, gate_out)
                up_out = tl.dot(xc, u, up_out)
            act_desc.store([t * TOP_K + j, 0], _gelu_tanh(gate_out, 1, I) * up_out)

    # `parts = torch.bmm(act_rep, down[slice_index])`: entry `e * CHUNKS + c` writes chunk c of the
    # hidden axis; `(expert_out * weights[..., None]).sum(dim=1)` sums each token's TOP_K parts.
    for t in tl.static_range(0, TOKENS):
        wrow = w_desc.load([t, 0])
        for c in tl.static_range(0, CHUNKS):
            acc = tl.zeros([1, S], dtype=tl.float16)
            for j in tl.static_range(0, TOP_K):
                e = tl.load(ids + (t * TOP_K + j))
                d = tl.reshape(down_desc.load([e * CHUNKS + c, 0, 0]), [I, S])
                part = tl.dot(act_desc.load([t * TOP_K + j, 0]), d,
                              tl.zeros([1, S], dtype=tl.float16))
                w = tl.sum(tl.where(koffs[None, :] == j, wrow,
                                    tl.zeros([1, TOP_K], tl.float16)), 1)
                acc = acc + part * w[:, None]
            out_desc.store([t, c * S], acc)


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, out,  #
                   act,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr):
    """spyre-inference's persistent MoE (`_moe_persistent`, reached from `apply_monolithic`'s
    `full_softmax` arm: `_probs`, `_route`, `_experts`): every expert over every token, each
    token's output the sum of the experts' outputs at its dense route weight, zero off its
    top-k.

    The operands are `moe_gathered`'s, read through the same chunked pools: their gathered
    and persistent forms read one set of expert bytes (`_chunk_pool_alias`,
    `_down_chunk_pool_alias` are views of the persistent pools), so here the whole expert is
    its `CHUNKS` entries. An expert's gate/up is its entries' dots summed over the chunks;
    its down writes each chunk of the hidden axis from its own entry.

    THE SPLICE'S OWN CONTRACT:

    * PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out` (as
      `moe_gathered`'s), then `act` `[E * TOKENS, I]`, every expert's activated rows
      (`_expert_tile`'s `_activation(gate_out, up_out, ...)`, staged per expert).
    * CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`.
    * GRID: `[1]`.
    """
    S: tl.constexpr = H // CHUNKS

    # ── `_route(layer, _probs(router_logits, route_dtype))` ─────────────────────────
    # `_probs`: the f32 softmax narrowed back, as `moe_gathered`'s.
    lg_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                        block_shape=[TOKENS, E])
    lg = lg_desc.load([0, 0]).to(tl.float32)
    ex = tl.exp(lg - tl.max(lg, 1)[:, None])
    probs = tl.fdiv(ex, tl.sum(ex, 1)[:, None]).to(tl.float16)

    # `_moe_persistent_routing`: `_, selected = _topk(values, top_k)`, `TOP_K` rounds as
    # `moe_gathered`'s; `keep_by_index(values, selected, -1, 0.0)` keeps each selected lane's
    # probability and zeroes the rest; `weights / weights.sum(-1, keepdim=True)`.
    offs = tl.arange(0, E).to(tl.float16)
    neg_inf = tl.full([TOKENS, E], float("-inf"), tl.float16)
    no_lane = tl.full([TOKENS, E], -1.0, tl.float16)
    zero_e = tl.zeros([TOKENS, E], dtype=tl.float16)
    kept = zero_e
    p = probs
    for j in tl.static_range(0, TOP_K):
        mx = tl.max(p, 1).to(tl.float16)
        lanes = tl.where(p == mx[:, None], offs[None, :], no_lane)
        idx = tl.max(lanes, 1).to(tl.float16)
        sel = offs[None, :] == idx[:, None]
        kept = tl.where(sel, probs, kept)
        p = tl.where(sel, neg_inf, p)
    route = tl.fdiv(kept, tl.sum(kept, 1).to(tl.float16)[:, None])

    # ── `_experts`: `for_each_tile` over the experts ──────────────────────────────────
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, S])
    gate_desc = tl.make_tensor_descriptor(gate, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                          block_shape=[1, S, I])
    up_desc = tl.make_tensor_descriptor(up, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                        block_shape=[1, S, I])
    down_desc = tl.make_tensor_descriptor(down, shape=[E * CHUNKS, I, S], strides=[I * S, S, 1],
                                          block_shape=[1, I, S])
    out_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                         block_shape=[TOKENS, S])
    act_desc = tl.make_tensor_descriptor(act, shape=[E * TOKENS, I], strides=[I, 1],
                                         block_shape=[TOKENS, I])

    # `_expert_tile`'s `gate_out = x @ gate_tile`, `up_out = x @ up_tile` over the expert's
    # chunk entries, and `_activation(gate_out, up_out, "gelu_tanh")`, staged per expert.
    for e in tl.static_range(0, E):
        gate_out = tl.zeros([TOKENS, I], dtype=tl.float16)
        up_out = tl.zeros([TOKENS, I], dtype=tl.float16)
        for c in tl.static_range(0, CHUNKS):
            xc = x_desc.load([0, c * S])
            g = tl.reshape(gate_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
            u = tl.reshape(up_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
            gate_out = tl.dot(xc, g, gate_out)
            up_out = tl.dot(xc, u, up_out)
        act_desc.store([e * TOKENS, 0], _gelu_tanh(gate_out, TOKENS, I) * up_out)

    # `out = act @ down_tile`, `acc + expert_out * route_tile` over the experts, chunk c of
    # the hidden axis from each expert's entry `e * CHUNKS + c`. `route_tile` is the route's
    # column e, read off the `[TOKENS, E]` tile by a one-hot reduce (a `[TOKENS, 1]` window is
    # under the 16-byte block floor).
    for c in tl.static_range(0, CHUNKS):
        acc = tl.zeros([TOKENS, S], dtype=tl.float16)
        for e in tl.static_range(0, E):
            d = tl.reshape(down_desc.load([e * CHUNKS + c, 0, 0]), [I, S])
            part = tl.dot(act_desc.load([e * TOKENS, 0]), d,
                          tl.zeros([TOKENS, S], dtype=tl.float16))
            w = tl.sum(tl.where(offs[None, :] == e, route, zero_e), 1)
            acc = acc + part * w[:, None]
        out_desc.store([0, c * S], acc)
