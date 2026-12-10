# SPDX-License-Identifier: Apache-2.0
"""ONE KERNEL PER GENERAL LOWERING the routed-experts port reached — each the op on its own, with no
expert, router or model in it (`triton-ktir-superdsc/tests/ladder_ops_lower.rs` lowers each and
pins the device ops it emits).

* `row_min`            — a row minimum (`summeanmaxexx2.ddl:47`), sprayed back as a per-row scalar.
* `lane_ramp_row`      — `tl.arange` read as fp16 values along the stick: a float constant buffer.
* `lane_ramp_column`   — `tl.arange` down the rows: the ramp staged at the `[R, 1]` shape it is read at.
* `narrow_row`         — a pointwise op over an 8-element row, under one stick.
* `broadcast_into_dot` — a row broadcast (`tl.broadcast_to`) a batched contraction reads.
* `row_scalars_inner`  — a per-row scalar repeated in a row down the axis before the stick.
* `route_rows`         — one row of a table per unrolled trip, read as a row vector.
* `shared_index`       — one computed index read by two gathers.
* `fold_to_store`      — a leading-axis fold whose result is stored.
"""

import triton
import triton.language as tl


@triton.jit
def row_min(x, out, R: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    v = xd.load([0, 0])
    od.store([0, 0], v - tl.min(v, 1).to(v.dtype)[:, None])


@triton.jit
def lane_ramp_row(x, out, R: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od.store([0, 0], xd.load([0, 0]) + tl.arange(0, N)[None, :].to(tl.float16))


@triton.jit
def lane_ramp_column(x, out, R: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od.store([0, 0], xd.load([0, 0]) + tl.arange(0, R)[:, None].to(tl.float16))


@triton.jit
def narrow_row(x, out, W: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[1, W], strides=[W, 1], block_shape=[1, W])
    od = tl.make_tensor_descriptor(out, shape=[1, W], strides=[W, 1], block_shape=[1, W])
    v = xd.load([0, 0])
    od.store([0, 0], v * v)


@triton.jit
def broadcast_into_dot(x, w, out, B: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                       N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[1, K], strides=[K, 1], block_shape=[1, K])
    wd = tl.make_tensor_descriptor(w, shape=[B * K, N], strides=[N, 1], block_shape=[B * K, N])
    od = tl.make_tensor_descriptor(out, shape=[B * M, N], strides=[N, 1], block_shape=[B * M, N])
    a = tl.broadcast_to(tl.reshape(xd.load([0, 0]), [1, 1, K]), [B, M, K])
    p = tl.dot(a, tl.reshape(wd.load([0, 0]), [B, K, N]), out_dtype=tl.float16)
    od.store([0, 0], tl.reshape(p, [B * M, N]))


@triton.jit
def row_scalars_inner(v, w, out, K: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    vd = tl.make_tensor_descriptor(v, shape=[K * G, N], strides=[N, 1], block_shape=[K * G, N])
    wd = tl.make_tensor_descriptor(w, shape=[1, K], strides=[K, 1], block_shape=[1, K])
    od = tl.make_tensor_descriptor(out, shape=[K * G, N], strides=[N, 1], block_shape=[K * G, N])
    scaled = tl.reshape(vd.load([0, 0]), [K, G, N]) * tl.reshape(wd.load([0, 0]), [K, 1])[:, :, None]
    od.store([0, 0], tl.reshape(scaled, [K * G, N]))


@triton.jit
def route_rows(x, r, out, T: tl.constexpr, E: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[T, N], strides=[N, 1], block_shape=[T, N])
    rd = tl.make_tensor_descriptor(r, shape=[E, T], strides=[T, 1], block_shape=[1, T])
    od = tl.make_tensor_descriptor(out, shape=[T, N], strides=[N, 1], block_shape=[T, N])
    xv = xd.load([0, 0])
    acc = tl.zeros([T, N], dtype=xv.dtype)
    for e in tl.static_range(E):
        acc = acc + xv * tl.reshape(rd.load([e, 0]), [T, 1])
    od.store([0, 0], acc)


@triton.jit
def shared_index(a, b, out, V: tl.constexpr, R: tl.constexpr, N: tl.constexpr):
    ad = tl.make_tensor_descriptor(a, shape=[V, N], strides=[N, 1], block_shape=[1, N])
    bd = tl.make_tensor_descriptor(b, shape=[V, N], strides=[N, 1], block_shape=[1, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    rows = tl.arange(0, R) + tl.arange(0, R)
    od.store([0, 0], ad.gather(rows, 0) + bd.gather(rows, 0))


@triton.jit
def fold_to_store(x, out, J: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[J, N], strides=[N, 1], block_shape=[J, N])
    od = tl.make_tensor_descriptor(out, shape=[1, N], strides=[N, 1], block_shape=[1, N])
    od.store([0, 0], tl.reshape(tl.max(xd.load([0, 0]), 0), [1, N]))


@triton.jit
def fold_to_store_per_trip(x, out, T: tl.constexpr, J: tl.constexpr, N: tl.constexpr):
    # `fold_to_store` one block per trip of an unrolled walk: trip `t` folds the `[J, N]` rows it
    # computes (its own rows squared) and stores the result at row `t` of the `[T, N]` output.
    xd = tl.make_tensor_descriptor(x, shape=[T * J, N], strides=[N, 1], block_shape=[J, N])
    od = tl.make_tensor_descriptor(out, shape=[T, N], strides=[N, 1], block_shape=[1, N])
    for t in tl.static_range(T):
        v = xd.load([t * J, 0])
        od.store([t, 0], tl.reshape(tl.max(v * v, 0), [1, N]))


@triton.jit
def widen_exp_narrow(x, out, R: tl.constexpr, N: tl.constexpr):
    # A stability-widening island the device cannot collapse (its `exp` is bound at fp32 alone):
    # the widen's output is staggered, the narrow back inverts it.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    xv = xd.load([0, 0])
    od.store([0, 0], tl.exp(xv.to(tl.float32)).to(tl.float16) * xv)


@triton.jit
def transpose_short_rows(x, out, R: tl.constexpr, N: tl.constexpr):
    # A transpose whose input rows are not a whole stick: the rows become the output's stick.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[N, R], strides=[R, 1], block_shape=[N, R])
    od.store([0, 0], tl.trans(xd.load([0, 0]) * 2.0))


@triton.jit
def row_max_vector(x, out, R: tl.constexpr, N: tl.constexpr):
    # A row reduction's result stored as the vector it is: one value per row, laid out as a row.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R], strides=[1], block_shape=[R])
    od.store([0], tl.max(xd.load([0, 0]).to(tl.float32), 1).to(tl.float16))


@triton.jit
def row_max_gather(x, t, out, R: tl.constexpr, N: tl.constexpr, V: tl.constexpr):
    # A row reduction's result cast to int32 and used as a gather's index — the reference's
    # `entries.amax(-1).to(torch.int32)` feeding `pool[slice_index]` (moe.py R:415-417).
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    td = tl.make_tensor_descriptor(t, shape=[V, N], strides=[N, 1], block_shape=[1, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    xv = xd.load([0, 0])
    ids = tl.max(xv.to(tl.float32), 1).to(tl.int32)
    od.store([0, 0], td.gather(ids, 0) + xv)


@triton.jit
def shared_ramp_two_types(x, out, R: tl.constexpr, N: tl.constexpr):
    # One ramp read at two types: its fp16 reading added to the row, its fp32 reading compared and
    # selected in fp32 and narrowed.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    half = tl.arange(0, N)[None, :].to(tl.float16)
    lane3 = tl.where(tl.arange(0, N)[None, :].to(tl.float32) == 3.0, 1.0, 0.0).to(tl.float16)
    od.store([0, 0], xd.load([0, 0]) + half + lane3)


@triton.jit
def ramp_mask_uniform(x, out, R: tl.constexpr, N: tl.constexpr):
    # A select on a lane-ramp compare that holds at every lane: the select is its true operand.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    xv = xd.load([0, 0])
    od.store([0, 0], tl.where(lanes < N, xv + xv, 0.0))


@triton.jit
def row_sum_column(x, w, out, R: tl.constexpr, N: tl.constexpr):
    # A row reduction, narrowed, then expanded to the `[R, 1]` column it is held as.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    wd = tl.make_tensor_descriptor(w, shape=[R, 1], strides=[1, 1], block_shape=[R, 1])
    od = tl.make_tensor_descriptor(out, shape=[R, 1], strides=[1, 1], block_shape=[R, 1])
    xv = xd.load([0, 0])
    od.store([0, 0], tl.sum(xv, 1).to(xv.dtype)[:, None] * wd.load([0, 0]))


@triton.jit
def column_read_twice(x, w, out, col, R: tl.constexpr, N: tl.constexpr):
    # A row reduction's column read through a broadcast AND directly: the broadcast reader
    # carries the spray, and the direct one reads the column's own buffer.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    wd = tl.make_tensor_descriptor(w, shape=[R, 1], strides=[1, 1], block_shape=[R, 1])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    cd = tl.make_tensor_descriptor(col, shape=[R, 1], strides=[1, 1], block_shape=[R, 1])
    xv = xd.load([0, 0])
    c = tl.sum(xv, 1).to(xv.dtype)[:, None]
    od.store([0, 0], xv * c)
    cd.store([0, 0], c * wd.load([0, 0]))


@triton.jit
def max_of_broadcast_column(x, c, out, R: tl.constexpr, N: tl.constexpr):
    # A max over the axis a column is broadcast along: each row's one value, so the column itself.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    cd = tl.make_tensor_descriptor(c, shape=[R, 1], strides=[1, 1], block_shape=[R, 1])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    m = tl.max(tl.broadcast_to(cd.load([0, 0]), [R, N]), 1)
    od.store([0, 0], xd.load([0, 0]) * m[:, None])


@triton.jit
def row_topk(x, vals, idxs, R: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Each row's K largest, descending, ties to the lower index (`torch.topk`'s order): K rounds
    # of the max over the lanes not yet taken, the lowest such lane holding it, that lane taken.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    vd = tl.make_tensor_descriptor(vals, shape=[R, K], strides=[K, 1], block_shape=[R, K])
    nd = tl.make_tensor_descriptor(idxs, shape=[R, K], strides=[K, 1], block_shape=[R, K])
    tl.static_assert(N <= 2048, "the lanes are fp16 values, exact below 2048")
    xv = xd.load([0, 0])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    slots = tl.arange(0, K)[None, :].to(tl.float16)
    taken = tl.zeros([R, N], dtype=tl.float16)
    top_v = tl.zeros([R, K], dtype=tl.float16)
    top_i = tl.zeros([R, K], dtype=tl.float16)
    for s in tl.static_range(K):
        free = taken == 0.0
        m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
        i = tl.min(tl.where(free, tl.where(xv == m[:, None], lanes, N), N), 1).to(xv.dtype)
        top_v = tl.where(slots == s, m[:, None], top_v)
        top_i = tl.where(slots == s, i[:, None], top_i)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    vd.store([0, 0], top_v)
    nd.store([0, 0], top_i)


@triton.jit
def row_topk_per_trip(x, vals, idxs, T: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # `row_topk` one row per trip of an unrolled walk: each trip's rounds over its own row, the
    # ramps and the slot compares the same in every trip.
    xd = tl.make_tensor_descriptor(x, shape=[T, N], strides=[N, 1], block_shape=[1, N])
    vd = tl.make_tensor_descriptor(vals, shape=[T, K], strides=[K, 1], block_shape=[1, K])
    nd = tl.make_tensor_descriptor(idxs, shape=[T, K], strides=[K, 1], block_shape=[1, K])
    tl.static_assert(N <= 2048, "the lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    slots = tl.arange(0, K)[None, :].to(tl.float16)
    for t in tl.static_range(T):
        xv = xd.load([t, 0])
        taken = tl.zeros([1, N], dtype=tl.float16)
        top_v = tl.zeros([1, K], dtype=tl.float16)
        top_i = tl.zeros([1, K], dtype=tl.float16)
        for s in tl.static_range(K):
            free = taken == 0.0
            m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
            i = tl.min(tl.where(free, tl.where(xv == m[:, None], lanes, N), N), 1).to(xv.dtype)
            top_v = tl.where(slots == s, m[:, None], top_v)
            top_i = tl.where(slots == s, i[:, None], top_i)
            taken = tl.where(lanes == i[:, None], 1.0, taken)
        vd.store([t, 0], top_v)
        nd.store([t, 0], top_i)


@triton.jit
def row_topk_highest_lane(x, vals, idxs, R: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # `row_topk` with the HIGHEST lane among equals: a different tie rule from the device pair's.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    vd = tl.make_tensor_descriptor(vals, shape=[R, K], strides=[K, 1], block_shape=[R, K])
    nd = tl.make_tensor_descriptor(idxs, shape=[R, K], strides=[K, 1], block_shape=[R, K])
    xv = xd.load([0, 0])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    slots = tl.arange(0, K)[None, :].to(tl.float16)
    taken = tl.zeros([R, N], dtype=tl.float16)
    top_v = tl.zeros([R, K], dtype=tl.float16)
    top_i = tl.zeros([R, K], dtype=tl.float16)
    for s in tl.static_range(K):
        free = taken == 0.0
        m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
        i = tl.max(tl.where(free, tl.where(xv == m[:, None], lanes, -1.0), -1.0), 1).to(xv.dtype)
        top_v = tl.where(slots == s, m[:, None], top_v)
        top_i = tl.where(slots == s, i[:, None], top_i)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    vd.store([0, 0], top_v)
    nd.store([0, 0], top_i)


@triton.jit
def row_topk_taken_read(x, vals, used, R: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # `row_topk` whose lanes taken are ALSO stored: an interior read outside the rounds.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    vd = tl.make_tensor_descriptor(vals, shape=[R, K], strides=[K, 1], block_shape=[R, K])
    ud = tl.make_tensor_descriptor(used, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    xv = xd.load([0, 0])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    slots = tl.arange(0, K)[None, :].to(tl.float16)
    taken = tl.zeros([R, N], dtype=tl.float16)
    top_v = tl.zeros([R, K], dtype=tl.float16)
    for s in tl.static_range(K):
        free = taken == 0.0
        m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
        i = tl.min(tl.where(free, tl.where(xv == m[:, None], lanes, N), N), 1).to(xv.dtype)
        top_v = tl.where(slots == s, m[:, None], top_v)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    vd.store([0, 0], top_v)
    ud.store([0, 0], taken)


@triton.jit
def row_topk_keep(x, out, R: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Each row's values at its K largest lanes, -inf elsewhere: the rounds' lanes taken, read once
    # by the keep at the marking's own constant (the device pair's indices, then `keepbyindex`).
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    tl.static_assert(N <= 2048, "the lanes are fp16 values, exact below 2048")
    xv = xd.load([0, 0])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    taken = tl.zeros([R, N], dtype=tl.float16)
    for s in tl.static_range(K):
        free = taken == 0.0
        m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
        i = tl.min(tl.where(free, tl.where(xv == m[:, None], lanes, N), N), 1).to(xv.dtype)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    od.store([0, 0], tl.where(taken == 1.0, xv, float("-inf")))


@triton.jit
def row_topk_keep_other_mark(x, out, R: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # `row_topk_keep` reading the lanes marked 2.0 where the rounds mark 1.0: no lane is kept, which
    # is not the device's keep of the lanes taken.
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    xv = xd.load([0, 0])
    lanes = tl.arange(0, N)[None, :].to(tl.float16)
    taken = tl.zeros([R, N], dtype=tl.float16)
    for s in tl.static_range(K):
        free = taken == 0.0
        m = tl.max(tl.where(free, xv, float("-inf")), 1).to(xv.dtype)
        i = tl.min(tl.where(free, tl.where(xv == m[:, None], lanes, N), N), 1).to(xv.dtype)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    od.store([0, 0], tl.where(taken == 2.0, xv, float("-inf")))
