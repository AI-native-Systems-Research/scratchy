# SPDX-License-Identifier: Apache-2.0
"""A ROW VECTOR RESHAPED INTO A COLUMN: `out[i, j] = y[i, j] * x[0, i]`.

`tl.reshape(x, [N, 1])` of a `[1, N]` row is a relayout on the card (stick-major, the row's elements
share a stick, the column's sit one to a stick); `make_ktir`'s `relayout_row_vectors` lowers it to
the identity contraction. This kernel states the reshape and nothing else around it but the
broadcast multiply that reads the column.
"""

import triton
import triton.language as tl


@triton.jit
def row_as_column(x, y, out, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[1, N], strides=[N, 1], block_shape=[1, N])
    yd = tl.make_tensor_descriptor(y, shape=[N, N], strides=[N, 1], block_shape=[N, N])
    od = tl.make_tensor_descriptor(out, shape=[N, N], strides=[N, 1], block_shape=[N, N])
    od.store([0, 0], yd.load([0, 0]) * tl.reshape(xd.load([0, 0]), [N, 1]))
