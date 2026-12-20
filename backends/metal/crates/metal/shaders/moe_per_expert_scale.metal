// SPDX-License-Identifier: Apache-2.0
//
// Gemma-4 `gemma_moe` op: per-expert score scale gather-multiply.
//
// Oracle (mlx_lm/models/gemma4_text.py Router): after the softmax over the
// top-k gathered router scores, each weight is multiplied by the routed
// expert's `per_expert_scale`:
//
//     w[m, j] *= per_expert_scale[idx[m, j]]
//
// This is the one genuinely-new metal kernel of the gemma_moe lowering: an
// in-place [M, top_k] gather-multiply. The per_expert_scale tensor is the
// router bundle's bf16/f16 `[num_experts]` vector; `idx` is the [M, top_k]
// u32 top-k index buffer (the same `topk_inds` the affine_gather_qmv steps
// read). The softmax already wrote `topk_scores` in place; this scales it.
//
// Baked constants:
//   MPES_N — total element count = M * top_k.
//
// Dispatch: 1 thread per (m, j). Float intermediate so the bf16/f16
// multiply matches the host reference's single rounding.

#include <metal_stdlib>
#include "baked.h"

using namespace metal;

SCRATCHY_CONSTANT(uint, MPES_N, 0);

template <typename T>
[[kernel]] void moe_per_expert_scale(
    device       T*        topk_scores      [[buffer(0)]],
    const device uint*     topk_inds        [[buffer(1)]],
    const device T*        per_expert_scale [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= MPES_N) {
    return;
  }
  uint expert = topk_inds[gid];
  float s = float(per_expert_scale[expert]);
  float w = float(topk_scores[gid]);
  topk_scores[gid] = static_cast<T>(w * s);
}

#define INST_MPES(dtype_tag, mtl_type) \
  SCRATCHY_KERNEL(moe_per_expert_scale_##dtype_tag, moe_per_expert_scale<mtl_type>)

INST_MPES(float16,  half)
INST_MPES(bfloat16, bfloat)

// ── What each family of this library's kernels is (`build_declare.rs`) ──

// Scale each expert's output.
SCRATCHY_DECLARE(moe_per_expert_scale, kernel(MoePerExpertScale), work(Computes),
                 seq_scope(AllRows), symbol(moe_per_expert_scale_{act}),
                 act: MetalDtype[float16 = F16, bfloat16 = Bf16])
