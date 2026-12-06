# SPDX-License-Identifier: Apache-2.0
"""A GATHER WHOSE ROW INDICES THE KERNEL COMPUTES: `out[t] = 2 * table[base[t] + step[t]]`
(the doubling is `g + g`: the walk lowers a gather as the input of a compute op).

The indices are not read from memory as they are gathered: the kernel loads `base` and `step`,
adds them, and gathers by the sum. The device's gather reads its indices from an HBM index tensor
(`ktir-superdsc`'s `IndirectAccess`), so a computed index has to reach HBM first.

* `gather_computed`: the kernel as a kernel states it — the gather takes the computed value.
* `gather_computed_spilled`: the same, with the spill written by hand (`idx_buf`): the computed
  indices stored, then loaded back through a descriptor, then gathered. It exists to ask one
  question of the lowering behind the front end — does a program that writes an index buffer and
  then gathers through it lower? — before the compiler is taught to place that spill itself.

`T = 8` (Triton's gather floor) int32 indices are one 32-byte row; `table` rows are `D` f16.
"""

import triton
import triton.language as tl


@triton.jit
def gather_computed(base, step, table, out,  #
                    T: tl.constexpr, E: tl.constexpr, D: tl.constexpr):
    b_desc = tl.make_tensor_descriptor(base, shape=[T], strides=[1], block_shape=[T])
    s_desc = tl.make_tensor_descriptor(step, shape=[T], strides=[1], block_shape=[T])
    t_desc = tl.make_tensor_descriptor(table, shape=[E, D], strides=[D, 1], block_shape=[1, D])
    o_desc = tl.make_tensor_descriptor(out, shape=[T, D], strides=[D, 1], block_shape=[T, D])
    rows = b_desc.load([0]) + s_desc.load([0])
    g = t_desc.gather(rows, 0)
    o_desc.store([0, 0], g + g)


@triton.jit
def gather_computed_spilled(base, step, table, out, idx_buf,  #
                            T: tl.constexpr, E: tl.constexpr, D: tl.constexpr):
    b_desc = tl.make_tensor_descriptor(base, shape=[T], strides=[1], block_shape=[T])
    s_desc = tl.make_tensor_descriptor(step, shape=[T], strides=[1], block_shape=[T])
    t_desc = tl.make_tensor_descriptor(table, shape=[E, D], strides=[D, 1], block_shape=[1, D])
    o_desc = tl.make_tensor_descriptor(out, shape=[T, D], strides=[D, 1], block_shape=[T, D])
    x_desc = tl.make_tensor_descriptor(idx_buf, shape=[T], strides=[1], block_shape=[T])
    x_desc.store([0], b_desc.load([0]) + s_desc.load([0]))
    rows = x_desc.load([0])
    g = t_desc.gather(rows, 0)
    o_desc.store([0, 0], g + g)
