// SPDX-License-Identifier: Apache-2.0
//
// Each row's column window: `out[t, OUT_AT + c] = in[t, OFFSET + c]` for `c < COLS`
// (`MetalStep::SliceCols`, a split's part; a `MetalStep::ConcatParts` part copied into its
// window of the concat's rows).
//
// Constants (compiled in; `SliceColsConstants`):
//   0 = IN_COLS   the input row's width
//   1 = OFFSET    the window's first column
//   2 = COLS      the window's width
//   3 = ELEMENTS  the bucket's output elements (rows * COLS)
//   4 = OUT_COLS  the output row's width (optional; unset: COLS)
//   5 = OUT_AT    the output window's first column (set with OUT_COLS)
//
// Bindings: buffer(0) = in [rows, IN_COLS], buffer(1) = out [rows, OUT_COLS].
// Dispatch: one thread per output element.

#include <metal_stdlib>
#include "baked.h"

using namespace metal;

SCRATCHY_CONSTANT(uint, SC_IN_COLS, 0);
SCRATCHY_CONSTANT(uint, SC_OFFSET, 1);
SCRATCHY_CONSTANT(uint, SC_COLS, 2);
SCRATCHY_CONSTANT(uint, SC_ELEMENTS, 3);
SCRATCHY_CONSTANT_OPTIONAL(uint, SC_OUT_COLS, 4);
SCRATCHY_CONSTANT_OPTIONAL(uint, SC_OUT_AT, 5);

static_assert(SC_OUT_COLS_SET == SC_OUT_AT_SET, "an output window names its row and its column");
static_assert(!SC_OUT_COLS_SET || SC_OUT_AT + SC_COLS <= SC_OUT_COLS,
              "the output window sits inside its row");
constant constexpr uint SC_OUT_ROW = SC_OUT_COLS_SET ? SC_OUT_COLS : SC_COLS;
constant constexpr uint SC_OUT_FROM = SC_OUT_AT_SET ? SC_OUT_AT : 0u;

template <typename T>
[[kernel]] void slice_cols(
    device const T* in  [[buffer(0)]],
    device       T* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= SC_ELEMENTS) {
        return;
    }
    const uint t = gid / SC_COLS;
    const uint c = gid % SC_COLS;
    out[t * SC_OUT_ROW + SC_OUT_FROM + c] = in[t * SC_IN_COLS + SC_OFFSET + c];
}

SCRATCHY_KERNEL(slice_cols_f16, slice_cols<half>)
SCRATCHY_KERNEL(slice_cols_bf16, slice_cols<bfloat>)
