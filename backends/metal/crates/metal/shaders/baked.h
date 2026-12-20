// SPDX-License-Identifier: Apache-2.0
//
// A shader whose constants are compiled in. Every value the model, the bucket or the tape fixes
// reaches its kernels as a `constexpr`: the bake (`scratchy_target_metal::aot::bake`) compiles the
// kernel a command names once per distinct constant set, defining `SCRATCHY_CONSTANT_<slot>` for
// every slot of the command's typed constants (`tape/kernel_constants.rs`) and
// `SCRATCHY_KERNEL_<symbol>` for the one kernel it compiles. A shader that includes this header
// is compiled by the bake only (`build.rs`), and declares no function constant: the pipeline built
// from a baked kernel sets none.
//
// One compile holds a batch of a shader's kernels: each includes the shader inside its own
// namespace `SCRATCHY_NS` with its own constants defined, so a kernel's name in the metallib is
// `<SCRATCHY_NS>::<symbol>`. The headers a shader includes are included once ahead of the batch
// (`#pragma once`), except a header that declares constants itself, which has no guard and is
// re-read by every kernel of the batch.

#pragma once

// `name`, the value of constant slot `slot`.
#define SCRATCHY_CONSTANT(type, name, slot) constant constexpr type name = SCRATCHY_CONSTANT_##slot

#define SCRATCHY_CAT_(a, b) a##b
#define SCRATCHY_CAT(a, b) SCRATCHY_CAT_(a, b)
#define SCRATCHY_SECOND_(a, b, ...) b
#define SCRATCHY_SECOND(...) SCRATCHY_SECOND_(__VA_ARGS__)
#define SCRATCHY_IF_0(...)
#define SCRATCHY_IF_1(...) __VA_ARGS__
#define SCRATCHY_PICK_0(set, unset) unset
#define SCRATCHY_PICK_1(set, unset) set

// `name`, the value of constant slot `slot` when the bake sets it (`name##_SET`), else zero: a
// slot only some of a shader's kernels carry, or one a kernel reads only when set.
#define SCRATCHY_CONSTANT_OPTIONAL(type, name, slot)                                       \
  constant constexpr bool name##_SET = SCRATCHY_SECOND(SCRATCHY_SET_##slot, 0, ~);        \
  constant constexpr type name = SCRATCHY_CAT(SCRATCHY_PICK_, SCRATCHY_SECOND(             \
      SCRATCHY_SET_##slot, 0, ~))(SCRATCHY_CONSTANT_##slot, type())

// `1` in the compile the bake made for kernel `sym`, else `0` — usable in `#if`.
#define SCRATCHY_COMPILES(sym) SCRATCHY_SECOND(SCRATCHY_KERNEL_##sym, 0, ~)

#define SCRATCHY_STR_(x) #x
#define SCRATCHY_STR(x) SCRATCHY_STR_(x)

// What a family of instantiations is (`build_declare.rs` reads it as text): nothing to the compiler.
#define SCRATCHY_DECLARE(...)

// What an axis of a family's symbols takes, each value's tag in a symbol beside its Rust value
// (`build_declare.rs` reads it as text): nothing to the compiler. `Name: u32` declares a numeric
// axis, its Rust enum emitted from this list; `Name = Type` another spelling of a Rust enum's.
#define SCRATCHY_AXIS(...)

SCRATCHY_AXIS(CastDtype, f16 = F16, bf16 = Bf16, f32 = F32)
SCRATCHY_AXIS(MetalDtype, f16 = F16, bf16 = Bf16)
SCRATCHY_AXIS(DequantDtype, f16 = F16, bf16 = Bf16)
SCRATCHY_AXIS(ScaleDtype, f16 = F16, bf16 = Bf16)
// The MSL spellings, where a symbol carries its type's.
SCRATCHY_AXIS(CastTypeName = CastDtype, float16 = F16, bfloat16 = Bf16, float32 = F32)
SCRATCHY_AXIS(MetalTypeName = MetalDtype, float16 = F16, bfloat16 = Bf16)

// MLX-affine bits per quantized weight: the code widths the affine kernels are instantiated at
// (the packing stride is `32 / bits` elements a word).
SCRATCHY_AXIS(PackedBits: u32, 2 = B2, 3 = B3, 4 = B4, 8 = B8)
// MLX-affine quantization group size: the groups the affine kernels are instantiated at.
SCRATCHY_AXIS(PackedGroupSize: u32, 32 = G32, 64 = G64, 128 = G128)
// The group size of an MLX-affine kernel on the matrix unit (the W4A8 GEMMs, the NAX GEMMs, a
// planes layout): its K tile is 64, so a group under it has no loader.
SCRATCHY_AXIS(NaxGroupSize: u32, 64 = G64, 128 = G128)
// The width of an MLX-affine kernel instantiated for int4 codes alone (the split-K GEMM, the
// mixed-compute GEMMs, the small-M tiles, `qvm`).
SCRATCHY_AXIS(Int4Bits: u32, 4 = B4)
// The widths whose codes divide a lane's 16-value chunk (`qmv_tiny`, `qmv_quad`): a power of two.
SCRATCHY_AXIS(Pow2Bits: u32, 2 = B2, 4 = B4, 8 = B8)
// The widths `qmm_n` reads a byte of codes at (`qmm_n_impl_inline`).
SCRATCHY_AXIS(QmmNBits: u32, 4 = B4, 8 = B8)
// The block a router's per-row sort runs at (`bn<bn>`, MLX's `arg_block_sort`): `bn * tn` covers
// the experts it ranks.
SCRATCHY_AXIS(SortBlock: u32, 32 = Bn32, 64 = Bn64)
// Whether a GEMM's N is whole tiles (`alN_true`): its stores need no column guard.
SCRATCHY_AXIS(AlignedN, false = Ragged, true = Whole)

// Every (activation, scale) dtype pair a dequantizing kernel is instantiated at:
// `M(args…, act_tag, act_type, scale_tag, scale_type)` each.
#define SCRATCHY_EACH_DEQUANT_PAIR(M, ...)                                              \
  M(__VA_ARGS__, f16, half, f16, half) M(__VA_ARGS__, f16, half, bf16, bfloat)          \
  M(__VA_ARGS__, bf16, bfloat, f16, half) M(__VA_ARGS__, bf16, bfloat, bf16, bfloat)
// Every affine format, `PackedGroupSize` × `PackedBits`: `M(args…, group, bits)` each.
#define SCRATCHY_EACH_AFFINE_FORMAT(M, ...)                                             \
  M(__VA_ARGS__, 32, 2) M(__VA_ARGS__, 32, 3) M(__VA_ARGS__, 32, 4) M(__VA_ARGS__, 32, 8)  \
  M(__VA_ARGS__, 64, 2) M(__VA_ARGS__, 64, 3) M(__VA_ARGS__, 64, 4) M(__VA_ARGS__, 64, 8)  \
  M(__VA_ARGS__, 128, 2) M(__VA_ARGS__, 128, 3) M(__VA_ARGS__, 128, 4) M(__VA_ARGS__, 128, 8)
// Every power-of-two affine format, `PackedGroupSize` × `Pow2Bits`: `M(args…, group, bits)`.
#define SCRATCHY_EACH_POW2_FORMAT(M, ...)                                               \
  M(__VA_ARGS__, 32, 2) M(__VA_ARGS__, 32, 4) M(__VA_ARGS__, 32, 8)                    \
  M(__VA_ARGS__, 64, 2) M(__VA_ARGS__, 64, 4) M(__VA_ARGS__, 64, 8)                    \
  M(__VA_ARGS__, 128, 2) M(__VA_ARGS__, 128, 4) M(__VA_ARGS__, 128, 8)
// Every matrix-unit affine format, `NaxGroupSize` × `PackedBits`: `M(args…, group, bits)`.
#define SCRATCHY_EACH_NAX_FORMAT(M, ...)                                                \
  M(__VA_ARGS__, 64, 2) M(__VA_ARGS__, 64, 3) M(__VA_ARGS__, 64, 4) M(__VA_ARGS__, 64, 8)  \
  M(__VA_ARGS__, 128, 2) M(__VA_ARGS__, 128, 3) M(__VA_ARGS__, 128, 4) M(__VA_ARGS__, 128, 8)
// Every `PackedGroupSize`: `M(args…, group)`.
#define SCRATCHY_EACH_AFFINE_GROUP(M, ...) M(__VA_ARGS__, 32) M(__VA_ARGS__, 64) M(__VA_ARGS__, 128)
// Every `NaxGroupSize`: `M(args…, group)`.
#define SCRATCHY_EACH_NAX_GROUP(M, ...) M(__VA_ARGS__, 64) M(__VA_ARGS__, 128)
// Both `AlignedN`s: `M(args…, tag, value)`.
#define SCRATCHY_EACH_ALIGNED_N(M, ...) M(__VA_ARGS__, true, true) M(__VA_ARGS__, false, false)

#ifdef SCRATCHY_LIST_KERNELS
// The listing `build_declare.rs` runs the preprocessor for: each instantiation as a marker, every
// kernel's compile-only code in.
#undef SCRATCHY_COMPILES
#define SCRATCHY_COMPILES(sym) 1
#define SCRATCHY_KERNEL(sym, ...) @@KERNEL sym @@
#else
// The explicit instantiation `fn` under host name `<SCRATCHY_NS>::sym` (the name a plain kernel
// has there), emitted only in the compile the bake made for `sym`: there `SCRATCHY_KERNEL_<sym>`
// expands to `~, 1` and the probe's second element is `1`; anywhere else the probe is the bare
// token and its second element is `0`.
#define SCRATCHY_KERNEL(sym, ...)                                                   \
  SCRATCHY_CAT(SCRATCHY_IF_, SCRATCHY_COMPILES(sym))(                               \
      template [[host_name(SCRATCHY_STR(SCRATCHY_NS) "::" #sym)]] [[kernel]]        \
      decltype(__VA_ARGS__) __VA_ARGS__;)
#endif
