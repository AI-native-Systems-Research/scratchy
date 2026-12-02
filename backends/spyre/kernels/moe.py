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

The gathered form's, every one a function of the geometry alone. All `TOKENS` tokens' entries are
gathered at once, a chunk of the hidden axis at a time: each chunk's `KT = TOKENS * TOP_K`
entries are one block of a tile `ENT` wide, the block `KTP` lanes (`KT` in whole int32 sticks),
block `c` at lane `c * KTP`. Gate and up read a chunk's entries in (token, slot) order, entry
`g = c * KTP + t * TOP_K + j`; down in (slot, token) order, entry `d = c * KTP + j * TOKENS + t`,
so its sum over the slots runs down a leading axis:

* `slots` `[TOKENS, SLOTS]`, each slot's number `j` on every token's row (so each round's one-hot
  is whole-height, never a computed row broadcast down the tokens);
* `spread_g` `[SLOTS, ENT]`, `CHUNKS` at `[j, g]`; `mask_g` `[TOKENS, ENT]`, 1 at `[t, g]`; and
  `off_g` `[TOKENS, ENT]`, `c` at `[t, g]` — their `expert_fp32 * chunk_scale + chunk_offsets`, each
  token's entries on its own row, summed down the tokens;
* `spread_d`, `mask_d`, `off_d` — the same over the (slot, token) entries;
* `eye_w` `[KT, SLOTS]`, 1 at `[j * TOKENS + t, j]` — a down entry's slot, its weight's lane of
  its token's row of the routed weights;
* `x_rows` `[1, ENT]` int32, `t * CHUNKS + c` at `g` — a gate entry's row of `x` read as
  `[TOKENS * CHUNKS, H / CHUNKS]` chunks, the one their `inputs` expands it from;
* `act_rows` `[1, KTP]` int32, `t * TOP_K + j` at `j * TOKENS + t` — a down entry's activation
  row, the one their `act_rep` expands it from;
* `tok_rows` `[1, KTP]` int32, `t` at `j * TOKENS + t` — a down entry's token, its row of the
  routed weights.

Every lane past a block's entries is 0 in each of them.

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
  and up sum the (chunk, token, slot) entries over the chunks; down's parts are the (slot, token,
  chunk) entries, so the weighted sum (`(expert_out * weights[..., None]).sum(dim=1)`) is over
  the slots, and the entries themselves are summed down the tokens.
* Their `.expand` of a tensor across a new axis is a row gather — the device's replication is a
  copy: the inputs are `x`'s chunk rows gathered at `x_rows`, the stored activations at
  `act_rows`, the routed weights' rows at `tok_rows`.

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
def _entries(idsf, spread, mask, off, buf, TOKENS: tl.constexpr, SLOTS: tl.constexpr,
             ENT: tl.constexpr):
    """`entries = (expert_fp32[:, None, :] * chunk_scale + chunk_offsets)`;
    `slice_index = entries.amax(-1).to(torch.int32)`, for every token at once: each token's
    entries on its own row of a `[TOKENS, ENT]` tile (the spread, kept on the token's own row by
    its mask, plus its chunk offsets), summed down the tokens into the one row of every entry and
    stored to `buf`, whose blocks the gathers read back as their index."""
    e = tl.dot(idsf, _whole(spread, SLOTS, ENT), tl.zeros([TOKENS, ENT], dtype=tl.float16))
    e = e * _whole(mask, TOKENS, ENT) + _whole(off, TOKENS, ENT)
    e = tl.sum(tl.reshape(e, [TOKENS, 1, ENT]), 0).to(tl.float16)
    tl.make_tensor_descriptor(buf, shape=[1, ENT], strides=[ENT, 1],
                              block_shape=[1, ENT]).store([0, 0], e.to(tl.float32).to(tl.int32))


@triton.jit
def moe_gathered(x, router_logits, gate, up, down, out, expert_scale,  #
                 lanes, slots, spread_g, mask_g, off_g, spread_d, mask_d, off_d, eye_w,  #
                 x_rows, act_rows, tok_rows,  #
                 ids, wts, ent_g, ent_d, acts, xc,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr,  #
                 SLOTS: tl.constexpr, ENT: tl.constexpr, LOGIT_SCALE: tl.constexpr):
    """`_moe_gathered` over `TOKENS` tokens at once (their `_gathered_tokens`, a token at a time).

    THE SPLICE'S OWN CONTRACT:

    * PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out`, `expert_scale`;
      the constants `lanes`, `slots`, `spread_g`, `mask_g`, `off_g`, `spread_d`, `mask_d`, `off_d`,
      `eye_w`, `x_rows`, `act_rows`, `tok_rows` (the module doc); then the scratch the program round-trips
      through memory: `ids` `[TOKENS, SLOTS]` (the routed ids), `wts` `[TOKENS * TOP_K, SLOTS]`
      (their weights, a token's at its row), `ent_g`, `ent_d` `[1, ENT]` int32 (their
      `slice_index` in each entry order), `acts` `[TOKENS * TOP_K, I]` (their `activated`), and
      `xc` `[TOKENS * CHUNKS, S]` (`x`'s rows cut into the chunks the entries contract over).
    * CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`; `SLOTS` (`TOP_K` in whole sticks),
      `ENT` (`CHUNKS` blocks of `TOKENS * TOP_K` entries, each block in whole int32 sticks, the
      whole in whole f16 sticks); `LOGIT_SCALE`.
    * GRID: `[1]`.
    """
    S: tl.constexpr = H // CHUNKS
    # One chunk's (token, slot) entries, and their block of the entry rows in whole int32 sticks.
    KT: tl.constexpr = TOKENS * TOP_K
    KTP: tl.constexpr = (KT + 31) // 32 * 32

    # ── `weights, raw_indices = _routing_weights(router_logits, top_k, "full_softmax", ...)` ──
    probs = _probs(router_logits, TOKENS, E, LOGIT_SCALE)
    ln = _whole(lanes, 1, E)
    es = _whole(expert_scale, 1, E)
    koffs = _whole(slots, TOKENS, SLOTS)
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
    # `wts` holds a row for each of the `KT` entries its gather below reads through (one stick wide,
    # so its rows are its bytes in order); each token's routed weights are its first rows.
    tl.make_tensor_descriptor(wts, shape=[KT, SLOTS], strides=[SLOTS, 1],
                              block_shape=[TOKENS, SLOTS]).store([0, 0], weights)

    _entries(idsf, spread_g, mask_g, off_g, ent_g, TOKENS, SLOTS, ENT)
    _entries(idsf, spread_d, mask_d, off_d, ent_d, TOKENS, SLOTS, ENT)
    # A chunk's entries, one stick-aligned block of `ent_g` / `ent_d` each.
    g_rows = tl.make_tensor_descriptor(ent_g, shape=[ENT], strides=[1], block_shape=[KT])
    d_rows = tl.make_tensor_descriptor(ent_d, shape=[ENT], strides=[1], block_shape=[KT])
    acts_all = tl.make_tensor_descriptor(acts, shape=[KT, I], strides=[I, 1],
                                         block_shape=[KT, I])
    acts_rows = tl.make_tensor_descriptor(acts, shape=[KT, I], strides=[I, 1],
                                          block_shape=[1, I])
    w_rows = tl.make_tensor_descriptor(wts, shape=[KT, SLOTS], strides=[SLOTS, 1],
                                       block_shape=[1, SLOTS])
    # `x.reshape(tokens, 1, chunks, slice_rows)`: `x` read at its own `[TOKENS, H]` shape and cut
    # into its chunks in the program, so the chunk rows the gathers read are a buffer this program
    # laid out — never a second view of a buffer its producer laid out.
    x_all = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                      block_shape=[TOKENS, H]).load([0, 0])
    tl.make_tensor_descriptor(xc, shape=[TOKENS * CHUNKS, S], strides=[S, 1],
                              block_shape=[TOKENS * CHUNKS, S]).store(
                                  [0, 0], tl.reshape(x_all, [TOKENS * CHUNKS, S]))
    x_chunks = tl.make_tensor_descriptor(xc, shape=[TOKENS * CHUNKS, S], strides=[S, 1],
                                         block_shape=[1, S])
    xr_rows = tl.make_tensor_descriptor(x_rows, shape=[ENT], strides=[1], block_shape=[KT])
    out_cols = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                         block_shape=[TOKENS, S])
    gate_rows = tl.make_tensor_descriptor(gate, shape=[E * CHUNKS, S * I], strides=[S * I, 1],
                                          block_shape=[1, S * I])
    up_rows = tl.make_tensor_descriptor(up, shape=[E * CHUNKS, S * I], strides=[S * I, 1],
                                        block_shape=[1, S * I])
    down_rows = tl.make_tensor_descriptor(down, shape=[E * CHUNKS, I * S], strides=[I * S, 1],
                                          block_shape=[1, I * S])
    # `inputs = x.reshape(tokens, 1, chunks, slice_rows).expand(tokens, top_k, chunks, ...)`, a
    # chunk at a time: each (token, slot) entry's chunk row of `x`.
    # `gate_out = torch.bmm(inputs, gate[slice_index])`, summed over the chunks
    # (`.reshape(rows, chunks, 1, inter).sum(dim=1)`); `up_out` the same. Each gathered kernel is
    # read by its one dot: an entry is a megabyte, one a core, and the plan keeps one live in a
    # core's LX at a time.
    gate_out = tl.zeros([KT, I], dtype=tl.float16)
    up_out = tl.zeros([KT, I], dtype=tl.float16)
    for c in tl.static_range(0, CHUNKS):
        inputs = tl.reshape(x_chunks.gather(xr_rows.load([c * KTP]), 0), [KT, 1, S])
        rows = g_rows.load([c * KTP])
        g = tl.reshape(gate_rows.gather(rows, 0), [KT, S, I])
        gate_out = gate_out + tl.reshape(
            tl.dot(inputs, g, tl.zeros([KT, 1, I], dtype=tl.float16)), [KT, I])
        u = tl.reshape(up_rows.gather(rows, 0), [KT, S, I])
        up_out = up_out + tl.reshape(
            tl.dot(inputs, u, tl.zeros([KT, 1, I], dtype=tl.float16)), [KT, I])

    # `activated = _activation(gate_out, up_out, "gelu_tanh")`, a row per (token, slot);
    # `act_rep = activated[:, None].expand(rows, chunks, 1, inter)`, at each (slot, token) entry.
    acts_all.store([0, 0], _gelu_tanh(gate_out, KT, I) * up_out)
    ar = tl.make_tensor_descriptor(act_rows, shape=[KTP], strides=[1], block_shape=[KT]).load([0])
    act_rep = tl.reshape(acts_rows.gather(ar, 0), [KT, 1, I])

    # Each (slot, token) entry's routed weight: its token's row of `wts` (a row gather) at its slot
    # (`eye_w`'s one-hot), summed over the slots.
    tr = tl.make_tensor_descriptor(tok_rows, shape=[KTP], strides=[1], block_shape=[KT]).load([0])
    w = tl.sum(w_rows.gather(tr, 0) * _whole(eye_w, KT, SLOTS), 1).to(tl.float16)[:, None]

    # `parts = torch.bmm(act_rep, down[slice_index])`, a chunk of the hidden axis at a time;
    # `(expert_out * weights[..., None]).sum(dim=1)`: each entry at its routed weight, summed over
    # the slots — the entries run (slot, token), so the slots are the leading axis, leaving the
    # chunk's `[TOKENS, S]` columns of `out`.
    for c in tl.static_range(0, CHUNKS):
        d = tl.reshape(down_rows.gather(d_rows.load([c * KTP]), 0), [KT, I, S])
        parts = tl.reshape(tl.dot(act_rep, d, tl.zeros([KT, 1, S], dtype=tl.float16)), [KT, S])
        o = tl.sum(tl.reshape(parts * w, [TOP_K, TOKENS, S]), 0).to(tl.float16)
        out_cols.store([0, c * S], o)


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, out, expert_scale,  #
                   lanes, expert_eye, expert_rows,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, CHUNKS: tl.constexpr,  #
                   LOGIT_SCALE: tl.constexpr):
    """spyre-inference's persistent MoE (`_moe_persistent`, reached from `apply_monolithic`'s
    `full_softmax` arm: `_probs`, `_route`, `_experts`): every expert over every token, each
    token's output the sum of the experts' outputs at its dense route weight, zero off its
    top-k.

    The pools are `moe_gathered`'s: their gathered and persistent forms read one set of expert
    bytes (`_chunk_pool_alias`, `_down_chunk_pool_alias` are views of the persistent pools), so
    here an expert is its `CHUNKS` consecutive entries — ONE row of each pool read as
    `[E, CHUNKS * ...]`. Its gate/up entries are its rows of the hidden axis in order, so that row
    is its whole `[H, I]` projection; its down writes each chunk of the hidden axis from that
    chunk's entry, into an accumulator held `[CHUNKS, TOKENS, H / CHUNKS]` across the walk and laid
    back to `[TOKENS, H]` after it.

    THE WALK IS THE DEVICE'S LOOP (`for_each_tile`): one trip an expert, its row read through
    `expert_rows` as the paged walk reads its page through the page table — so the trip's reads
    are the trip's own, and the body is one body however many experts it walks.

    THE SPLICE'S OWN CONTRACT:

    * PARAMETERS, IN ORDER: `x`, `router_logits`, `gate`, `up`, `down`, `out`, `expert_scale`;
      the constants `lanes` (the module doc), `expert_eye` `[E, E]`, 1 at `[e, e]`, and
      `expert_rows` `[E, 32]` int32, `e` at `[e, 0]` — one entry a stick, the page table's own
      layout. A walk advances every table it reads per trip by ONE step, and on the card that step
      is one stick row: the eye's row `e` sits one stick row along in its stick-major frame, as
      the row table's entry `e` does in its own.
    * CONSTEXPRS: `TOKENS`, `H`, `I`, `E`, `TOP_K`, `CHUNKS`, `LOGIT_SCALE`.
    * GRID: `[1]`.
    """
    S: tl.constexpr = H // CHUNKS
    # The row table's row: one int32 stick.
    ROW: tl.constexpr = 32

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
    x_all = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                      block_shape=[TOKENS, H]).load([0, 0])
    # `x` by chunk of its hidden axis, `[CHUNKS, TOKENS, S]` — laid out once, before the walk.
    x_cts = tl.trans(tl.reshape(x_all, [TOKENS, CHUNKS, S]), (1, 0, 2))
    gate_rows = tl.make_tensor_descriptor(gate, shape=[E, CHUNKS * S * I],
                                          strides=[CHUNKS * S * I, 1],
                                          block_shape=[1, CHUNKS * S * I])
    up_rows = tl.make_tensor_descriptor(up, shape=[E, CHUNKS * S * I],
                                        strides=[CHUNKS * S * I, 1],
                                        block_shape=[1, CHUNKS * S * I])
    down_rows = tl.make_tensor_descriptor(down, shape=[E, CHUNKS * I * S],
                                          strides=[CHUNKS * I * S, 1],
                                          block_shape=[1, CHUNKS * I * S])
    eye_row = tl.make_tensor_descriptor(expert_eye, shape=[E, E], strides=[E, 1],
                                        block_shape=[1, E])
    # `init=torch.zeros_like(x)`, held by chunk.
    acc = tl.zeros([CHUNKS * TOKENS, S], dtype=tl.float16)
    for e in tl.range(0, E, 1):
        row = tl.load(expert_rows + e * ROW)
        # `_expert_tile`: `gate_out = x @ gate_tile`, `up_out = x @ up_tile`,
        # `_activation(gate_out, up_out, "gelu_tanh")` — each a sum over the chunks' entries.
        # Each of an expert's `CHUNKS` gate entries contracts its chunk of `x`'s hidden axis — one
        # batched contraction over the chunks — and the chunks' partials sum down them.
        g = tl.reshape(gate_rows.load([row, 0]), [CHUNKS, S, I])
        gate_out = tl.sum(tl.dot(x_cts, g, out_dtype=tl.float16), 0).to(tl.float16)
        u = tl.reshape(up_rows.load([row, 0]), [CHUNKS, S, I])
        up_out = tl.sum(tl.dot(x_cts, u, out_dtype=tl.float16), 0).to(tl.float16)
        # `acc + (expert_out * route_tile)`: `route_tile` is the route's column `e`, read off the
        # `[TOKENS, E]` tile against `expert_eye`'s row `e` (a `[TOKENS, 1]` window is under the
        # 16-byte block floor). The weight scales the activation, which the down projection
        # carries linearly to the expert's output.
        w = tl.sum(route * eye_row.load([e, 0]), 1).to(tl.float16)[:, None]
        a = _gelu_tanh(gate_out, TOKENS, I) * up_out * w
        d = tl.reshape(down_rows.load([row, 0]), [CHUNKS, I, S])
        # The sum over the walk is the ADD it is: the card's contraction writes `a · d`, never
        # into an accumulator (a non-zero dot accumulator is refused at the door), so each trip's
        # part is its own value, added to the running sum.
        part = tl.dot(tl.broadcast_to(a[None, :, :], [CHUNKS, TOKENS, I]), d,
                      out_dtype=tl.float16)
        acc = acc + tl.reshape(part, [CHUNKS * TOKENS, S])
    tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                              block_shape=[TOKENS, H]).store(
        [0, 0],
        tl.reshape(tl.trans(tl.reshape(acc, [CHUNKS, TOKENS, S]), (1, 0, 2)), [TOKENS, H]))
