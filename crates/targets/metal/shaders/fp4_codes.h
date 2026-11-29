// SPDX-License-Identifier: Apache-2.0
//
// The FP4 storage formats' decode, shared by every shader that reads their codes (the qmv, qmm_t
// and NAX qmm_t families): E2M1 codes — two a byte, low nibble = even element, MLX-affine int4's
// byte layout, so the tile machinery is shared and only the per-code dequant differs (no
// per-group bias) — under a per-group scale: NVFP4's (group 16, an FP8 scale the loader converts)
// or MXFP4's (`scratchy_tensors::CodesFormat::Mxfp4`: group 32, an E8M0 exponent byte as written).

#pragma once

#include <metal_stdlib>

// E2M1 decode (sign-magnitude: bit 3 = sign, bits 0-2 = magnitude), computed arithmetically — NO
// lookup table. A file-scope `constant float[]` LUT compiles to a static initializer / global
// constructor (`air.static_init`), which the MTL4 pipeline-compiler path does NOT run → an
// uninitialized table → garbage weights under MTL4 (MTL3 / offline runs the ctor, so it failed
// only in production). E2M1 = 1 sign · 2 exp · 1 mantissa: mag = (e==0) ? m·0.5 :
// (1+m·0.5)·2^(e-1) → {0,.5,1,1.5,2,3,4,6} for codes 0..7. Matches vLLM's `kE2M1ToFloat`
// (`nvfp4_emulation_utils.py`) and MLX's `fp4_e2m1`.
inline float nvfp4_decode(uint code) {
  uint e = (code >> 1u) & 0x3u;
  uint m = code & 0x1u;
  float mant = (e == 0u) ? (float(m) * 0.5f) : (1.0f + float(m) * 0.5f);
  float scale = (e == 0u) ? 1.0f : float(1u << (e - 1u));
  float mag = mant * scale;
  return (code & 0x8u) ? -mag : mag;
}

// An MXFP4 group's scale, `2^(e - 127)` — MLX `fp8_e8m0`'s float (`e == 0` reads 2^-127).
inline float e8m0_scale(uint8_t e) {
  return as_type<float>(e == 0 ? 0x400000u : uint(e) << 23);
}

// A group's scale as a kernel computes in `T`: a byte is MXFP4's E8M0 exponent, a float type the
// value as loaded.
template <typename T, typename T_scale>
inline T group_scale(T_scale s) {
  if constexpr (metal::is_same_v<T_scale, uint8_t>) {
    return T(e8m0_scale(s));
  } else {
    return static_cast<T>(s);
  }
}
