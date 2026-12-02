# SPDX-License-Identifier: Apache-2.0
"""spyre-inference's MoE (`spyre_inference/moe.py`), in Triton, at its gemma-4 recipe
(`spyre_inference/models/gemma4.py`, `configure_gemma4_moe_layers`): `activation="gelu_tanh"`,
`routing="full_softmax"`. Two forms, theirs: `moe_gathered` (`_moe_gathered`, a decode step's few
tokens) and `moe_persistent` (`_moe_persistent`, every expert over a prompt's tokens).

Their kernels, statement for statement; each block names the line it is. The operands are
theirs, in their order:

* `x` `[TOKENS, H]`, the experts' input (the pre-feed-forward-normed hidden state);
* `router_logits` `[TOKENS, E]`, the router's output — the router projection stays the plain
  matmul it is, outside these kernels;
* `gate`, `up` the CHUNKED pools `[E * CHUNKS, H / CHUNKS, I]`, entry `e * CHUNKS + c` chunk `c` of
  expert `e`'s rows of the hidden axis (`_chunk_pool_alias`);
* `down` the chunked pool `[E * CHUNKS, I, H / CHUNKS]` (`_down_chunk_pool_alias`);
* `out` `[TOKENS, H]`;
* `expert_scale` `[1, E]`, gemma-4's `per_expert_scale`: their recipe folds it into the down stack
  (`_fold_gemma4_expert_scale`); this tape states it on the route (`× scale[ids]` after the
  softmax), so each routed weight is taken at it. Their router's temperature (`hidden ** -0.5`,
  applied before the router's projection there) is the tape's on the route too: the constexpr
  `LOGIT_SCALE`, on the logits before the softmax.

`CHUNKS` is theirs too (`_derive_moe_chunks`): the fewest stick-legal chunks of the hidden axis
that spread the `TOP_K * CHUNKS` gathered entries over the most cores. The caller computes it.

THE CONSTANT INPUTS. Their region takes its constant tensors as INPUTS (`_chunk_entry_constants`:
"Inputs rather than in-graph scalars, so the region needs no per-call constants";
`spyre_moe_route_identity`), and so do these kernels — the device has no op that generates an
index, so every index these programs compare against is a staged constant:

* `lanes` `[1, E]`, each expert's ONE-BASED lane number `e + 1` (both forms).

The gathered form's, every one a function of the geometry alone. Its `RC = TOP_K * CHUNKS`
entries are held in a tile `ENT` wide (`RC` in whole sticks), in two orders: gate and up read them
in (chunk, row) order, entry `r = c * TOP_K + j` chunk `c` of slot `j`; down in their own (row,
chunk) order, entry `r = j * CHUNKS + c`:

* `slots` `[1, SLOTS]`, each slot's number `j`;
* `spread_cr` `[SLOTS, ENT]`, `CHUNKS` at `[r % TOP_K, r]`, and `entry_off_cr` `[1, ENT]`,
  `r // TOP_K` — their `expert_fp32 * chunk_scale + chunk_offsets` over the (chunk, row) entries;
* `spread_rc`, `entry_off_rc` — the same over the (row, chunk) entries: `CHUNKS` at
  `[r // CHUNKS, r]`, and `r % CHUNKS`;
* `slot_eye` `[RC, SLOTS]`, 1 at `[r, r // CHUNKS]` — the (row, chunk) entry's slot weight, read
  off a token's row;
* `slot_rows` `[RC]` int32, `r // CHUNKS` — the (row, chunk) entry's slot, the activation row their
  `act_rep` expands it from;
* `chunk_rows` `[TOKENS * RC]` int32, `t * CHUNKS + r // TOP_K` at `t * RC + r` — token `t`'s
  (chunk, row) entry's row of `x` read as `[TOKENS * CHUNKS, H / CHUNKS]` chunks, the one their
  `inputs` expands it from.

Every entry past `RC` is 0 in each of them.

Where Triton spells a torch op differently, the spelling is Triton's and the op is theirs:

* `torch.topk` is `TOP_K` rounds over the row: the row maximum, the HIGHEST lane holding it,
  then that lane masked out — slot 0 the maximum, as `topk` returns.
* A token's top-k values and ids are a tile `SLOTS` wide, `TOP_K` in whole sticks (the device
  computes over whole sticks, as their persistent route widens its weights to `stick` lanes).
  Slot `j < TOP_K` holds the `j`-th pick; the rest weigh 0 and are never read.
* `tl.exp` takes f32, so the softmax is the f32 island their `_route_reduce_dtype` asks for at `E`
  a whole number of sticks, narrowed back as their `.to(router_logits.dtype)` narrows it.
* A compare is the 0/1 tile `(a == b).to(f16)` (the device's `Equal`), every value is 2-D, and a
  value broadcast across a row or column is a reduce's result with its unit dim inserted or a load
  one row high.
* The card reduces a rank-3 tile over its leading axis, so each sum is stated over axis 0: gate
  and up sum the (chunk, row) entries over the chunks; down's parts are the (row, chunk) entries,
  so the weighted sum (`(expert_out * weights[..., None]).sum(dim=1)`) is over the slots.
* Their `.expand` of a tensor across a new axis is a row gather — the device's replication is a
  copy: the inputs are `x`'s chunks gathered at `chunk_rows`, the activations' rows, each
  repeated per chunk, the stored activations gathered at `slot_rows`.

Every loop is `tl.static_range`: every address is a trace-time constant but the gathered entries,
which are an index tensor read back through memory (the paged kernels' gather).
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
def _probs(router_logits, TOKENS: tl.constexpr, E: tl.constexpr, LOGIT_SCALE: tl.constexpr):
    """`_probs`: `torch.softmax(router_logits.to(reduce_dtype), dim=-1).to(router_logits.dtype)`,
    over the logits at the router's temperature `LOGIT_SCALE` (gemma-4's `hidden ** -0.5`, which
    their router applies before its projection and this tape states on the route)."""
    lg_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                        block_shape=[TOKENS, E])
    lg = lg_desc.load([0, 0]).to(tl.float32) * LOGIT_SCALE
    ex = tl.exp(lg - tl.max(lg, 1)[:, None])
    return tl.fdiv(ex, tl.sum(ex, 1)[:, None]).to(tl.float16)


@triton.jit
def _whole(p, R: tl.constexpr, C: tl.constexpr):
    """The whole `[R, C]` tensor at `p`."""
    return tl.make_tensor_descriptor(p, shape=[R, C], strides=[C, 1],
                                     block_shape=[R, C]).load([0, 0])


@triton.jit
def _take_max(p, lanes):
    """One round of `torch.topk` over `p` `[TOKENS, E]`: each row's maximum `[TOKENS, 1]`, the
    highest lane holding it `[TOKENS, 1]`, and that lane's one-hot `[TOKENS, E]` mask. `lanes` is
    the ONE-BASED lane number `[1, E]`, and so is the lane returned: `max(hit · lanes)`, exact for
    every lane an f16 holds as an integer (up to 2048), one-based so that a lane missing from `hit`
    (a 0) never ties one in it."""
    mx = tl.max(p, 1).to(tl.float16)[:, None]
    hit = (p == mx).to(tl.float16)
    pick = tl.max(hit * lanes, 1).to(tl.float16)[:, None]
    sel = (lanes == pick).to(tl.float16)
    return mx, pick, sel


@triton.jit
def _mask_taken(p, sel, TOKENS: tl.constexpr, E: tl.constexpr):
    """The round's lane taken out of the next: a probability lies in `[0, 1]`, so the taken lane
    pushed down by 2 lies below every lane still in the row."""
    return p - sel * tl.full([TOKENS, E], 2.0, tl.float16)


@triton.jit
def moe_gathered(x, router_logits, gate, up, down, out, expert_scale,  #
                 lanes, slots, spread_cr, entry_off_cr, spread_rc, entry_off_rc, slot_eye,  #
                 slot_rows, chunk_rows,  #
                 ids, wts, entries, acts, xc,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr,  #
                 SLOTS: tl.constexpr, ENT: tl.constexpr, LOGIT_SCALE: tl.constexpr):
    """`_moe_gathered`, one token at a time (`_gathered_tokens`).

    THE SPLICE'S OWN CONTRACT:

    * PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out`, `expert_scale`;
      the constants `lanes`, `slots`, `spread_cr`, `entry_off_cr`, `spread_rc`, `entry_off_rc`,
      `slot_eye`, `slot_rows`, `chunk_rows` (the module doc); then the scratch the program
      round-trips through memory: `ids` `[TOKENS, SLOTS]` (the routed ids), `wts`
      `[TOKENS, SLOTS]` (their weights), `entries` `[TOKENS, 2 * ENT]` int32 (their
      `slice_index`, in each of the two entry orders), `acts` `[TOP_K, I]` (their `activated`),
      `xc` `[TOKENS * CHUNKS, S]` (`x`'s rows cut into the chunks the entries contract over).
    * CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`; `SLOTS` (`TOP_K` in whole sticks),
      `ENT` (`TOP_K * CHUNKS` in whole sticks); `LOGIT_SCALE`.
    * GRID: `[1]`.
    """
    S: tl.constexpr = H // CHUNKS
    RC: tl.constexpr = TOP_K * CHUNKS

    # ── `weights, raw_indices = _routing_weights(router_logits, top_k, "full_softmax", ...)` ──
    probs = _probs(router_logits, TOKENS, E, LOGIT_SCALE)
    ln = _whole(lanes, 1, E)
    es = _whole(expert_scale, 1, E)
    koffs = _whole(slots, 1, SLOTS)
    vals = tl.zeros([TOKENS, SLOTS], dtype=tl.float16)
    picks = tl.zeros([TOKENS, SLOTS], dtype=tl.float16)
    scales = tl.zeros([TOKENS, SLOTS], dtype=tl.float16)
    p = probs
    for j in tl.static_range(0, TOP_K):
        mx, pick, sel = _take_max(p, ln)
        oh = (koffs == j).to(tl.float16)
        vals = vals + mx * oh
        picks = picks + pick * oh
        scales = scales + tl.sum(sel * es, 1).to(tl.float16)[:, None] * oh
        p = _mask_taken(p, sel, TOKENS, E)
    # The one-based picks, back to expert ids; `weights = values / values.sum(-1, keepdim=True)`,
    # each at its expert's `per_expert_scale` (gemma-4's, which their recipe folds into the down
    # stack and this tape states on the route).
    idsf = picks - tl.full([TOKENS, SLOTS], 1.0, tl.float16)
    weights = tl.fdiv(vals, tl.sum(vals, 1).to(tl.float16)[:, None]) * scales
    tl.make_tensor_descriptor(ids, shape=[TOKENS, SLOTS], strides=[SLOTS, 1],
                              block_shape=[TOKENS, SLOTS]).store([0, 0], idsf)
    tl.make_tensor_descriptor(wts, shape=[TOKENS, SLOTS], strides=[SLOTS, 1],
                              block_shape=[TOKENS, SLOTS]).store([0, 0], weights)

    spread_cr_t = _whole(spread_cr, SLOTS, ENT)
    eoff_cr = _whole(entry_off_cr, 1, ENT)
    spread_rc_t = _whole(spread_rc, SLOTS, ENT)
    eoff_rc = _whole(entry_off_rc, 1, ENT)
    eye = _whole(slot_eye, RC, SLOTS)
    rep = tl.make_tensor_descriptor(slot_rows, shape=[RC], strides=[1], block_shape=[RC]).load([0])
    acts_all = tl.make_tensor_descriptor(acts, shape=[TOP_K, I], strides=[I, 1],
                                         block_shape=[TOP_K, I])
    acts_rows = tl.make_tensor_descriptor(acts, shape=[TOP_K, I], strides=[I, 1],
                                          block_shape=[1, I])
    id_row = tl.make_tensor_descriptor(ids, shape=[TOKENS, SLOTS], strides=[SLOTS, 1],
                                       block_shape=[1, SLOTS])
    w_row = tl.make_tensor_descriptor(wts, shape=[TOKENS, SLOTS], strides=[SLOTS, 1],
                                      block_shape=[1, SLOTS])
    ent_row = tl.make_tensor_descriptor(entries, shape=[TOKENS, 2 * ENT], strides=[2 * ENT, 1],
                                        block_shape=[1, ENT])
    ent_vec = tl.make_tensor_descriptor(entries, shape=[TOKENS * 2 * ENT], strides=[1],
                                        block_shape=[RC])
    gate_rows = tl.make_tensor_descriptor(gate, shape=[E * CHUNKS, S * I], strides=[S * I, 1],
                                          block_shape=[1, S * I])
    up_rows = tl.make_tensor_descriptor(up, shape=[E * CHUNKS, S * I], strides=[S * I, 1],
                                        block_shape=[1, S * I])
    down_rows = tl.make_tensor_descriptor(down, shape=[E * CHUNKS, I * S], strides=[I * S, 1],
                                          block_shape=[1, I * S])
    # `x.reshape(tokens, 1, chunks, slice_rows)`: `x` is read at its own `[TOKENS, H]` shape and
    # cut into its chunks in the program, so the chunk rows the gather below reads are a buffer
    # this program laid out — never a second view of a buffer its producer laid out.
    x_all = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                      block_shape=[TOKENS, H]).load([0, 0])
    tl.make_tensor_descriptor(xc, shape=[TOKENS * CHUNKS, S], strides=[S, 1],
                              block_shape=[TOKENS * CHUNKS, S]).store(
                                  [0, 0], tl.reshape(x_all, [TOKENS * CHUNKS, S]))
    x_chunks = tl.make_tensor_descriptor(xc, shape=[TOKENS * CHUNKS, S], strides=[S, 1],
                                         block_shape=[1, S])
    xr = tl.make_tensor_descriptor(chunk_rows, shape=[TOKENS * RC], strides=[1],
                                   block_shape=[RC])
    out_row = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                        block_shape=[1, H])

    for t in tl.static_range(0, TOKENS):
        # `entries = (expert_fp32[:, None, :] * chunk_scale + chunk_offsets)`;
        # `slice_index = entries.amax(-1).to(torch.int32)`.
        ent = tl.dot(id_row.load([t, 0]), spread_cr_t, eoff_cr)
        ent_row.store([t, 0], ent.to(tl.float32).to(tl.int32))
        rows = ent_vec.load([t * 2 * ENT])

        # `inputs = x.reshape(tokens, 1, chunks, slice_rows).expand(tokens, top_k, chunks, ...)`:
        # the (chunk, row) entry `r`'s row of `x`'s chunks, `t * CHUNKS + r // TOP_K`.
        inputs = tl.reshape(x_chunks.gather(xr.load([t * RC]), 0), [RC, 1, S])

        # `gate_out = torch.bmm(inputs, gate[slice_index])`, summed over the chunks
        # (`.reshape(rows, chunks, 1, inter).sum(dim=1)`); `up_out` the same.
        # Each gathered kernel is read by its one dot before the next is gathered: an entry is a
        # megabyte, one a core, and the plan keeps one live in a core's LX at a time.
        g = tl.reshape(gate_rows.gather(rows, 0), [RC, S, I])
        gate_out = tl.dot(inputs, g, tl.zeros([RC, 1, I], dtype=tl.float16))
        u = tl.reshape(up_rows.gather(rows, 0), [RC, S, I])
        up_out = tl.dot(inputs, u, tl.zeros([RC, 1, I], dtype=tl.float16))
        gate_out = tl.sum(tl.reshape(gate_out, [CHUNKS, TOP_K, I]), 0).to(tl.float16)
        up_out = tl.sum(tl.reshape(up_out, [CHUNKS, TOP_K, I]), 0).to(tl.float16)

        # `activated = _activation(gate_out, up_out, "gelu_tanh")`;
        # `act_rep = activated[:, None].expand(rows, chunks, 1, inter)`, in their (row, chunk)
        # order, as the down entries are.
        acts_all.store([0, 0], _gelu_tanh(gate_out, TOP_K, I) * up_out)
        act_rep = tl.reshape(acts_rows.gather(rep, 0), [RC, 1, I])

        # `parts = torch.bmm(act_rep, down[slice_index])`, entry `j * CHUNKS + c` chunk `c` of the
        # hidden axis for slot `j`; `expert_out = parts.reshape(tokens, top_k, hidden)`;
        # `(expert_out * weights[..., None]).sum(dim=1)`.
        down_ent = tl.dot(id_row.load([t, 0]), spread_rc_t, eoff_rc)
        ent_row.store([t, ENT], down_ent.to(tl.float32).to(tl.int32))
        d = tl.reshape(down_rows.gather(ent_vec.load([t * 2 * ENT + ENT]), 0), [RC, I, S])
        parts = tl.reshape(tl.dot(act_rep, d, tl.zeros([RC, 1, S], dtype=tl.float16)), [RC, S])
        w = tl.sum(eye * w_row.load([t, 0]), 1).to(tl.float16)[:, None]
        o = tl.sum(tl.reshape(parts * w, [TOP_K, CHUNKS, S]), 0).to(tl.float16)
        out_row.store([t, 0], tl.reshape(o, [1, H]))


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, out, expert_scale,  #
                   lanes, expert_eye,  #
                   act,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr,  #
                   LOGIT_SCALE: tl.constexpr):
    """spyre-inference's persistent MoE (`_moe_persistent`, reached from `apply_monolithic`'s
    `full_softmax` arm: `_probs`, `_route`, `_experts`): every expert over every token, each
    token's output the sum of the experts' outputs at its dense route weight, zero off its
    top-k.

    The pools are `moe_gathered`'s: their gathered and persistent forms read one set of expert
    bytes (`_chunk_pool_alias`, `_down_chunk_pool_alias` are views of the persistent pools), so
    here the whole expert is its `CHUNKS` entries. An expert's gate/up is its entries' dots
    summed over the chunks; its down writes each chunk of the hidden axis from its own entry.

    THE SPLICE'S OWN CONTRACT:

    * PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out`, `expert_scale`;
      the constants `lanes` (the module doc) and `expert_eye` `[E, E]`, 1 at `[e, e]`; then `act`
      `[TOKENS, I]`, the trip's expert's activated rows (`_expert_tile`'s `_activation(...)`).
    * The walk: one trip an expert (`tl.range`), the trip's reads at its expert's entries, `out`
      the sum carried through memory from one trip to the next.
    * CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`, `LOGIT_SCALE`.
    * GRID: `[1]`.
    """
    S: tl.constexpr = H // CHUNKS

    # ── `_route(layer, _probs(router_logits, route_dtype))` ─────────────────────────
    probs = _probs(router_logits, TOKENS, E, LOGIT_SCALE)

    # `_moe_persistent_routing`: `_, selected = _topk(values, top_k)`, `TOP_K` rounds as
    # `moe_gathered`'s; `keep_by_index(values, selected, -1, 0.0)` keeps each selected lane's
    # probability and zeroes the rest; `weights / weights.sum(-1, keepdim=True)`.
    # A lane is taken at most once, so adding each round's one-hot share of `probs` keeps every
    # selected lane's probability exactly and leaves the rest 0.
    ln = tl.make_tensor_descriptor(lanes, shape=[1, E], strides=[E, 1],
                                   block_shape=[1, E]).load([0, 0])
    kept = tl.zeros([TOKENS, E], dtype=tl.float16)
    p = probs
    for j in tl.static_range(0, TOP_K):
        mx, pick, sel = _take_max(p, ln)
        kept = kept + probs * sel
        p = _mask_taken(p, sel, TOKENS, E)
    # Each kept weight at its expert's `per_expert_scale`, as the gathered form's.
    route = tl.fdiv(kept, tl.sum(kept, 1).to(tl.float16)[:, None]) * _whole(expert_scale, 1, E)

    # ── `_experts`: `for_each_tile` over the experts, one trip an expert ─────────────────
    # An expert is its `CHUNKS` entries: its gate and up are their dots accumulated over the
    # hidden axis's chunks, its down writes each chunk of the hidden axis from its own entry.
    x_chunk = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                        block_shape=[TOKENS, S])
    gate_desc = tl.make_tensor_descriptor(gate, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                          block_shape=[1, S, I])
    up_desc = tl.make_tensor_descriptor(up, shape=[E * CHUNKS, S, I], strides=[S * I, I, 1],
                                        block_shape=[1, S, I])
    down_desc = tl.make_tensor_descriptor(down, shape=[E * CHUNKS, I, S], strides=[I * S, S, 1],
                                          block_shape=[1, I, S])
    out_chunk = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                          block_shape=[TOKENS, S])
    eye_row = tl.make_tensor_descriptor(expert_eye, shape=[E, E], strides=[E, 1],
                                        block_shape=[1, E])
    act_all = tl.make_tensor_descriptor(act, shape=[TOKENS, I], strides=[I, 1],
                                        block_shape=[TOKENS, I])

    # `init=torch.zeros_like(x)`.
    for c in tl.static_range(0, CHUNKS):
        out_chunk.store([0, c * S], tl.zeros([TOKENS, S], dtype=tl.float16))
    for e in tl.range(0, E, 1):
        # `_expert_tile`: `gate_out = x @ gate_tile`, `up_out = x @ up_tile`,
        # `_activation(gate_out, up_out, "gelu_tanh")`.
        gate_out = tl.zeros([TOKENS, I], dtype=tl.float16)
        up_out = tl.zeros([TOKENS, I], dtype=tl.float16)
        for c in tl.static_range(0, CHUNKS):
            xc = x_chunk.load([0, c * S])
            g = tl.reshape(gate_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
            gate_out = tl.dot(xc, g, gate_out)
            u = tl.reshape(up_desc.load([e * CHUNKS + c, 0, 0]), [S, I])
            up_out = tl.dot(xc, u, up_out)
        act_all.store([0, 0], _gelu_tanh(gate_out, TOKENS, I) * up_out)
        # `acc + (expert_out * route_tile)`: `route_tile` is the route's column `e`, read off the
        # `[TOKENS, E]` tile against `expert_eye`'s row `e` (a `[TOKENS, 1]` window is under the
        # 16-byte block floor).
        w = tl.sum(route * eye_row.load([e, 0]), 1).to(tl.float16)[:, None]
        a = act_all.load([0, 0])
        for c in tl.static_range(0, CHUNKS):
            d = tl.reshape(down_desc.load([e * CHUNKS + c, 0, 0]), [I, S])
            part = tl.dot(a, d, tl.zeros([TOKENS, S], dtype=tl.float16))
            out_chunk.store([0, c * S], out_chunk.load([0, c * S]) + part * w)
