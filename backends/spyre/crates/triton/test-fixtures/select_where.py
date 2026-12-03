# SPDX-License-Identifier: Apache-2.0
"""A SELECT ON AN EQUALITY: `out = where(x == y, a, b)`, and the masking form `where(x == y, -inf, b)`.

`tl.where` is `arith.select`, whose device op is `where3` (`broadcast_ops.ddl:36`, `:291-296`):
`NOTEQUAL(mask, 0)`, then `SELECT(state, a, b)` — the operand chosen whole, so a `-inf` the select
picks arrives as `-inf` (a mask-multiply blend would make it `NaN`). The condition is the
`equal` mask its compare folds to. Whole 64-element sticks, so the census names the construct.
"""

import triton
import triton.language as tl


@triton.jit
def select_where(x, y, a, b, out, R: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    yd = tl.make_tensor_descriptor(y, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    ad = tl.make_tensor_descriptor(a, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    bd = tl.make_tensor_descriptor(b, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od.store([0, 0], tl.where(xd.load([0, 0]) == yd.load([0, 0]), ad.load([0, 0]), bd.load([0, 0])))


@triton.jit
def select_where_masking(x, y, b, out, R: tl.constexpr, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    yd = tl.make_tensor_descriptor(y, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    bd = tl.make_tensor_descriptor(b, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od = tl.make_tensor_descriptor(out, shape=[R, N], strides=[N, 1], block_shape=[R, N])
    od.store([0, 0], tl.where(xd.load([0, 0]) == yd.load([0, 0]), float("-inf"), bd.load([0, 0])))
