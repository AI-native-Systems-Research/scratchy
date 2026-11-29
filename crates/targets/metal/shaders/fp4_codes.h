// SPDX-License-Identifier: Apache-2.0
//
// The FP4 storage formats' decode, shared by every shader that reads their codes (the qmv, qmm_t
// and NAX qmm_t families): E2M1 codes — two a byte, low nibble = even element, MLX-affine int4's
// byte layout, so the tile machinery is shared and only the per-code dequant differs (no
// per-group bias) — under a per-group scale: NVFP4's (group 16, an FP8 scale the loader converts)
// or MXFP4's (`scratchy_tensors::CodesFormat::Mxfp4`: group 32, an E8M0 exponent byte as written).

#pragma once

#include <metal_stdlib>

// Two E2M1 codes as a half2 of 2^-14 their values, with no per-code arithmetic: the codes sit in
// bits 0-3 and 16-19 of `v`, and each one's magnitude bits (exponent, mantissa) become its half's
// exponent's low two bits and its mantissa's top bit, its sign the half's — an E2M1 normal
// (1 + m/2)·2^(e-1) is then the half (1 + m/2)·2^(e-15), its subnormal m/2 the half m·2^-15 —
// MLX `fp4_e2m1`'s half, before its ×2^14 ([`E2M1_HALF_SCALE`], which the caller applies once
// per group). The other bits of `v` are ignored. No lookup table: a file-scope `constant` array
// compiles to a static initializer (`air.static_init`), which the MTL4 pipeline compiler never
// runs.
inline half2 e2m1_halves(uint v) {
  return as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
}

// What [`e2m1_halves`]' halves are multiplied by to read as E2M1 values.
constant constexpr float E2M1_HALF_SCALE = 16384.0f;

// A byte's two E2M1 codes (low nibble first) as their values in `T`, each exact:
// {0, .5, 1, 1.5, 2, 3, 4, 6} and their negatives (vLLM's `kE2M1ToFloat`, MLX's `fp4_e2m1`).
template <typename T>
inline metal::vec<T, 2> e2m1_pair(uint8_t b) {
  const float2 v = float2(e2m1_halves(uint(b) | (uint(b) << 12))) * E2M1_HALF_SCALE;
  return metal::vec<T, 2>(T(v.x), T(v.y));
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
