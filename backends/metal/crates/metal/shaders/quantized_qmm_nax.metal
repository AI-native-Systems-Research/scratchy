// SPDX-License-Identifier: Apache-2.0
//
// NAX (Apple9 / M4+) port of MLX's `qmm_t_nax_tgp_impl` /
// `affine_qmm_t_nax` from `mlx/backend/metal/kernels/quantized_nax.h`.
//
// Tile shape: BM=BN=BK=64, WM=WN=2, SK=32, TGP=128 (4 simdgroups); the
// producer schedule adds a fifth that only dequantizes W.
//   BK=64 matches MLX's production instantiation in
//   `mlx/backend/metal/kernels/quantized_nax.metal`
//   (`instantiate_quantized_aligned_batched(affine_qmm_t_nax, ..., 64, 64, 64, 2, 2, ...)`).
//
// Why BK=64 (not 32):
//   - QuantizedBlockLoader requires `BCOLS_PACKED/n_reads == n_groups`
//     in its gs=32 specialization. With BK=32, gs=32 → BCOLS_PACKED=16,
//     n_reads=8, n_groups=1 → 16/8 != 1; MLX never instantiates this
//     combination. BK=64 with gs=32 → BCOLS_PACKED=32, n_reads=16,
//     n_groups=2 → 32/16 == 2 ✓ (matches MLX's `quantized_nax.metal`).
//   - For NAX we currently skip gs=32 entirely (the dispatcher gates
//     `group_size != 32` for the Nax pick); the general QuantizedBlockLoader
//     path is inlined here for gs=64 and gs=128. gs=32 would need the
//     specialized loader with per-thread `group_id` — straightforward
//     follow-up if production models start shipping gs=32 quants.
//
// MLX reference: `mlx/backend/metal/quantized.cpp:695` dispatches NAX
// when `K % 64 == 0`. Same gate is used Rust-side in
// `pick_qmm_t_kernel`.
//
// Scratchy adaptations relative to MLX's kernel:
//   - K, N, M come from file-scope baked constants (slots 0/1/2)
//     rather than `const constant int& [[buffer(5/6/7)]]` — required
//     so the pipeline is recordable into an MTLIndirectComputeCommand.
//   - W-loader is inlined (QuantizedBlockLoader struct not imported);
//     general-loader path only (gs ≥ 64).
//   - batched=0 only; no `adjust_matrix_offsets` (B=1).
//   - A producer schedule (`*qmm_t_nax_producer_*`, `NaxDequant`):
//     a fifth simdgroup dequantizes the next W tile into a second one
//     while the four multiply, from vector reads, in fp32 rounded once —
//     affine codes, and FP4's E2M1 codes under their groups' scales.
//
// Buffer layout matches the existing quantized_qmm.metal:
//   w[0], scales[1], biases[2], x[3], y[4]
//
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tpg = (128, 1, 1); the
// producer schedule (32, 5, 1) (`NaxDequant::threads`).
// Kernel selected only on M4+ (is_nax_capable check in pick_qmm_t_kernel).

#include "metal_nax.h"   // vendors NAXTile + tile_matmad_nax + MPP internals
#include <metal_stdlib>
#include "baked.h"
#include "affine_codes.h"
#include "fp4_codes.h"
AFFINE_CODES_PLANES_DECL;
#include "gated_act.h"

using namespace metal;
using namespace mlx::steel;

#define MLX_MTL_CONST static constant constexpr const

#ifndef MLX_MTL_PRAGMA_NO_UNROLL
#define MLX_MTL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
#endif

MLX_MTL_CONST int NAX_SIMD_SIZE = 32;

// ─────────────────────────────────────────────────────────────────
// Constants, compiled in — same slot indices as quantized_qmm.metal so
// the lowering pass shares the same ConstantValue::int slot map.
// ─────────────────────────────────────────────────────────────────

SCRATCHY_CONSTANT_OPTIONAL(int, QMM_K, 0);
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_N, 1);
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_M, 2);
// The second tensor's N of a paired split-K GEMM (`affine_qmm_w4a8_splitk_pair`).
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_N2, 9);
// MoE grouped GEMM only: number of valid experts. Padded tiles whose
// expert index == QMM_NUM_EXPERTS are trailing sentinels and skip.
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_NUM_EXPERTS, 4);
// 5: the 4-bit codes are stored XOR 0x88 (`CodesLayout::Offset8` — always
// the case on the matrix-unit tapes this library serves); the dequantizing
// loader XORs each byte back. The small-M and W4A8 kernels read the stored
// codes directly as signed int4 (q - 8) and fold the 8 into the bias.
// Kernel entries branch on it once, into a loader instantiated for it.
SCRATCHY_CONSTANT_OPTIONAL(bool, AFFINE_CODES_OFFSET8, 5);
// 6 / 8: a matmul per head (`affine_qmm_t_nax_kernel` only), as `quantized_qmm.metal`'s
// `affine_qmm_t_kernel` takes it: QMM_HEADS heads, grid z one each, head `h` the first QMM_K
// lanes of its QMM_IN_STRIDE-wide part of each input row times its QMM_N-row weight block, into
// its QMM_N lanes of the output row. A QMM_IN_STRIDE of 0 gives every head the whole input row
// (QMM_K lanes): MLA's un-absorbed prefill decompresses one latent row per token into each head's
// values.
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_HEADS, 6);
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_IN_STRIDE, 8);
static_assert(QMM_HEADS_SET == QMM_IN_STRIDE_SET, "a per-head matmul states its heads and stride");
static_assert(!QMM_HEADS_SET || QMM_IN_STRIDE == 0 || QMM_K <= QMM_IN_STRIDE,
              "a head's dot stays inside its part");
constant constexpr int QMM_LDX =
    QMM_HEADS_SET && QMM_IN_STRIDE != 0 ? QMM_HEADS * QMM_IN_STRIDE : QMM_K;
constant constexpr int QMM_LDY = QMM_HEADS_SET ? QMM_HEADS * QMM_N : QMM_N;
// The fused act+quant (`affine_gather_w4a8_quant_<act>_*`) only: gpt-oss's grouped
// bake — the pair's expert adds its gate and up LINEAR biases before the activation
// (each [E, K], buffers 4 and 5), the same switch `silu_mul.metal`'s `SILU_MUL_LINEAR_BIAS`
// makes. Unset: neither buffer, and the adds const-fold away.
SCRATCHY_CONSTANT_OPTIONAL(bool, W4A8GQ_LINEAR_BIAS, 7);

// ─────────────────────────────────────────────────────────────────
// qmm_t_nax_impl — port of qmm_t_nax_tgp_impl (quantized_nax.h)
//
// Template params:
//   T_act      activation/output type (half or bfloat)
//   T_scale    scale/bias type (half)
//   group_size affine-quant group size (64 or 128 — gs=32 not
//              supported here; the dispatcher falls back to Standard
//              qmm_t for gs=32)
//   bits       = 4 or 8
//   aligned_N  N % 64 == 0 → skip N-tail handling
//
// Tile shape (matches MLX BM=BN=BK=64, WM=WN=2):
//   SM = SN = BM/WM = BN/WN = 32   (per-simdgroup M/N extent)
//   SK = 32                          (inner K step; BK/SK = 2 iters)
//   TM = TN = TK = 2                 (NAXTile row/col counts)
//   TGP = 128 threads, 4 simdgroups
//   BK_padded = BK + 16/sizeof(T)  = 72 for half/bfloat (bank-conflict pad)
//
// W-loader (QuantizedBlockLoader equivalent, reduction_dim=1, general):
//   BROWS = BN = 64, BCOLS = BK = 64
//   BCOLS_PACKED = BK/pack_factor = 32
//   n_reads = (BCOLS_PACKED * BN) / TGP = (32*64)/128 = 16
//   bi_w = (n_reads * thread_idx) / BCOLS_PACKED = thread_idx/2 ∈ [0,63]
//   bj_w = (n_reads * thread_idx) % BCOLS_PACKED ∈ {0, 16}
//   scales start at s_block + bi_w * K_g (no bj offset — gs ≥ BK)
//   scale advance: group_steps = group_size/BK = group_size/64
//     gs=64 → advance every BK step (group_steps == 1)
//     gs=128 → advance every 2 BK steps (group_steps == 2)
// ─────────────────────────────────────────────────────────────────

// `tile_matmad_nax` (A as stored, B transposed) over C's first FRAGS fragment rows alone: a
// simdgroup whose rows past them are past M multiplies only the rows it stores.
template <short FRAGS, class CTile, class ATile, class BTile>
METAL_FUNC void tile_matmad_nax_leading_rows(thread CTile& C, thread ATile& A, thread BTile& B) {
    constexpr short TN = CTile::kTileCols;
    constexpr short TK = BTile::kTileCols;
    static_assert(FRAGS <= CTile::kTileRows && TN % 2 == 0, "leading rows of an even-N tile");
    constexpr auto ta = metal::bool_constant<false>{};
    constexpr auto tb = metal::bool_constant<true>{};
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < FRAGS; ++mm) {
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < TK; ++kk) {
                CTile::NAXFrag_t::mma(
                    C.frag_at(mm, nn), C.frag_at(mm, nn + 1), A.frag_at(mm, kk, ta), ta,
                    B.frag_at(kk, nn, tb), B.frag_at(kk, nn + 1, tb), tb);
            }
        }
    }
}

template <typename T_act, typename T_scale, int group_size, int bits, bool aligned_N,
          bool fp4 = false, bool offset8 = false, bool producer = false>
METAL_FUNC void qmm_t_nax_impl(
    const device uint32_t*  w,
    const device T_scale*   scales,
    const device T_scale*   biases,
    const device T_act*     x,
    device T_act*           y,
    threadgroup T_act*      Ws,
    const int K,
    const int N,
    const int M,
    // The row strides of `x` and `y`: K and N for a dense matrix, wider for a per-head matmul's
    // head (`affine_qmm_t_nax_kernel` under QMM_HEADS).
    const int ldx,
    const int ldy,
    uint  simd_gid,
    uint  simd_lid,
    uint3 tgid)
{
    static_assert(bits == 2 || bits == 3 || bits == 4 || bits == 8,
                  "qmm_t_nax_impl: bits in {2, 3, 4, 8} (the affine path rides "
                  "the MLX QuantizedBlockLoader, whose index math is "
                  "bits-exact for every one of these widths; K is a "
                  "multiple of group_size so the packed byte count "
                  "K*bytes_per_pack/pack_factor is exact; 8-bit = "
                  "byte-per-element dequant; the NAX MMA runs on dequantized "
                  "T_act values either way)");
    // `fp4`: MXFP4's E2M1 codes (`fp4_codes.h`), in groups of 32.
    static_assert(!fp4 || bits == 4, "FP4 is 4-bit by definition");
    // Affine NAX requires gs ∈ {64,128} (gs ≥ BK=64, one scale per
    // thread). FP4's group (MXFP4, 32) is smaller than BK, handled by the per-byte
    // general scale index in the W-loader below.
    static_assert((!fp4 && (group_size == 64 || group_size == 128)) ||
                      (fp4 && group_size == 32),
                  "qmm_t_nax_impl: affine gs in {64,128}, FP4 gs 32");

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;   // K-reduction tile; matches MLX production
    constexpr int WM = 2;
    constexpr int WN = 2;
    constexpr int TGP = WM * WN * NAX_SIMD_SIZE;  // 128

    // Per-simdgroup tile extents
    constexpr int SM = BM / WM;   // 32
    constexpr int SN = BN / WN;   // 32
    constexpr int SK = 32;
    constexpr int TM = SM / 16;   // 2
    constexpr int TN = SN / 16;   // 2
    constexpr int TK = SK / 16;   // 2

    // BK_padded: pad for bank-conflict avoidance (BK + 16/sizeof(T) = 64+8=72)
    constexpr int BK_padded = BK + 16 / int(sizeof(T_act));

    // Packing law (matches the vendored QuantizedBlockLoader's
    // get_pack_factor/get_bytes_per_pack): bits=4 → pack_factor=2,
    // bytes_per_pack=1 (2 nibbles per byte); bits=8 → pack_factor=1,
    // bytes_per_pack=1 (1 code per byte); bits=3 → pack_factor=8,
    // bytes_per_pack=3 (8 codes per 3 bytes, byte-anchored every
    // group since group_size is a multiple of 8); bits=2 →
    // pack_factor=4, bytes_per_pack=1 (4 codes per byte, none
    // straddling since 2 divides 8). K is a multiple of
    // group_size (≥64), so K*bytes_per_pack/pack_factor is exact.
    constexpr int pack_factor    = (bits == 3) ? 8 : ((bits == 4) ? 2 : ((bits == 2) ? 4 : 1));
    constexpr int bytes_per_pack = (bits == 3) ? 3 : 1;

    // W-loader tile layout
    //   bits=4: BCOLS_PACKED = 64/2 = 32, N_READS = (32×64)/128 = 16
    //   bits=8: BCOLS_PACKED = 64/1 = 64, N_READS = (64×64)/128 = 32
    //   bits=3: BCOLS_PACKED = 64*3/8 = 24, N_READS = (24×64)/128 = 12
    //   bits=2: BCOLS_PACKED = 64/4 = 16, N_READS = (16×64)/128 = 8
    // Per-thread dequant element count is N_READS × pack_factor = 32
    // (bits 4/8), 96 (bits=3, three 3-byte packs) or 32 (bits=2,
    // eight 1-byte packs); the byte count per thread scales with the
    // width.
    constexpr int BCOLS_PACKED = (BK * bytes_per_pack) / pack_factor;
    constexpr int N_READS      = (BCOLS_PACKED * BN) / TGP;

    // ── Per-simdgroup M/N offsets within the 64×64 tile ────────────
    //   simd_gid 0 → tm=0,  tn=0
    //   simd_gid 1 → tm=0,  tn=32
    //   simd_gid 2 → tm=32, tn=0
    //   simd_gid 3 → tm=32, tn=32
    const int tm = SM * int(simd_gid / WN);
    const int tn = SN * int(simd_gid % WN);
    // The producer schedule's fifth simdgroup only dequantizes W (see the K loop).
    const bool is_producer = producer && simd_gid == uint(WM * WN);

    // ── Tile origin (grid level) ────────────────────────────────────
    const int y_row = int(tgid.y) * BM;
    const int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;

    // ── Valid sub-tile extents for M/N tail handling ────────────────
    // The rows left are counted in int and only the clamped count narrows: a grouped bake's
    // padded rows pass 32,767 (512 experts), and a short of them wrapped negative (#1205).
    const short sgp_sm = is_producer ? short(SM) : short(min(int(SM), M - (y_row + tm)));
    const bool is_unaligned_sm = (sgp_sm != short(SM));
    // A simdgroup whose rows all lie past M multiplies nothing and stores nothing (it still
    // loads its share of W, which the others read); one whose rows end in its first fragment
    // row multiplies that row alone.
    const bool sg_rows = sgp_sm > 0;

    const short tgp_bn = aligned_N ? short(BN) : short(min(BN, N - y_col));
    const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != short(BN));
    const short sgp_sn = aligned_N ? short(SN)
                                   : short(min(int(SN), N - (y_col + tn)));

    // ── Flat thread index for the W-loader layout ───────────────────
    const uint thread_idx = simd_gid * NAX_SIMD_SIZE + simd_lid;

    // W-loader per-thread coords:
    //   bi_w: row in [0, BN) of the BN×BK tile
    //   bj_w: packed-column in [0, BCOLS_PACKED=32) → values {0, 16}
    const uint bi_w = (uint(N_READS) * thread_idx) / uint(BCOLS_PACKED);
    const uint bj_w = (uint(N_READS) * thread_idx) % uint(BCOLS_PACKED);

    // ── Block-level base pointers ───────────────────────────────────
    const int K_w = K * bytes_per_pack / pack_factor;  // K/2 packed bytes per W row
    const int K_g = K / group_size;                    // scale groups per W row

    const device uint8_t* wl_base = (const device uint8_t*)w;
    const device T_act* x_block   = x + int64_t(y_row) * ldx;
    const device uint8_t* w_block = wl_base + y_col * K_w;
    const device T_scale* s_block = scales  + y_col * K_g;
    const device T_scale* b_block = biases  + y_col * K_g;
    device T_act* y_block         = y + int64_t(y_row) * ldy + y_col;

    // ── Per-thread W destination in Ws, source in device W ─────────
    threadgroup T_act* Ws_dst = Ws + bi_w * BK_padded + bj_w * pack_factor;
    const device uint8_t* W_src =
        w_block + bi_w * K_w + bj_w * bytes_per_pack;

    // Per-simdgroup X pointer: x_block points to top of the M-tile;
    // shift by tm rows for this simdgroup.
    const device T_act* x_ptr = x_block + int64_t(tm) * ldx;

    // ── Float accumulator (NAX register tiles) ──────────────────────
    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    // For the affine path we run MLX's exact `QuantizedBlockLoader` over
    // the K-loop (the hand-inlined W-loader below was numerically
    // identical but ~1.33x slower at every M=4096 prefill shape — the
    // struct loader gives the MPP `matmul2d` scheduler the load pattern
    // it wants). FP4 (gs=32 < BK=64) can't use the loader (its
    // `BCOLS<=group_size` invariant) so it keeps the inlined path.
    using loader_w_t = mlx::steel::QuantizedBlockLoader<
        T_act, T_scale, BN, BK, BK_padded, /*reduction_dim=*/1,
        TGP, group_size, bits, offset8, /*planes=*/AFFINE_CODES_PLANES && bits == 4>;

    // ── Outer K loop + M/N alignment dispatch ───────────────────────
    dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
        dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {

          // This simdgroup's MMA over one BK step, against the W tile at `tile`.
          auto multiply = [&](threadgroup T_act* tile) {
              if (!sg_rows) {
                  return;
              }
              MLX_MTL_PRAGMA_NO_UNROLL
              for (int kk1 = 0; kk1 < BK; kk1 += SK) {
                  NAXTile<T_act, TM, TK> Atile;
                  NAXTile<T_act, TN, TK> Btile;
                  volatile int compiler_barrier;

                  if constexpr (kAlignedM.value) {
                      Atile.load(x_ptr + kk1, ldx);
                  } else {
                      Atile.load_safe(x_ptr + kk1, ldx, short2(SK, sgp_sm));
                  }
                  Btile.template load<T_act, BK_padded, 1>(
                      tile + tn * BK_padded + kk1);
                  if (kAlignedM.value || sgp_sm > SM / 2) {
                      tile_matmad_nax(
                          Dtile,
                          Atile, metal::bool_constant<false>{},
                          Btile, metal::bool_constant<true>{});
                  } else {
                      tile_matmad_nax_leading_rows<TM / 2>(Dtile, Atile, Btile);
                  }
                  (void)compiler_barrier;
              }
              x_ptr += BK;
          };

          if constexpr (producer) {
            // ── Producer schedule: a fifth simdgroup feeds the four ──
            // Ws holds two W tiles. While the MMA simdgroups multiply step k's,
            // the producer dequantizes step k+1's into the other, and one
            // barrier per step hands the tiles over. The second tile and the
            // fifth simdgroup fit fewer threadgroups on a core, which a narrow
            // or short matmul pays for: `NaxDequant` picks it per matmul.
            //
            // One W row's half of a BK step: SK codes are one LSB-first
            // bitstream of `bits` words read as one vector (8 codes per 3 bytes
            // at 3 bits, offset-8 codes are the plain codes XOR 8), each code
            // becomes fma(code, scale, bias) in fp32 — an E2M1 code its value
            // times its group's scale — rounded once, and leaves in 16-byte
            // stores.
            static_assert(BK == 2 * SK, "a W row's BK step is two SK halves");
            static_assert(!fp4 || SK % group_size == 0, "an FP4 half row is whole groups");
            // A half row as read: its `bits` words, and its groups' scales (an FP4 half row is
            // whole groups) or its group's scale and bias. A row past N reads as zeros, which
            // convert to zeros in every format.
            constexpr int HALF_GROUPS = fp4 ? SK / group_size : 1;
            struct HalfRow {
                uint words[bits];
                float scale[HALF_GROUPS];
                float bias;
            };
            auto read_half_row = [&](int k0, int row, int col) {
                constexpr int WVEC = bits < 4 ? bits : 4;
                using wvec_t = metal::conditional_t<bits == 3, packed_uint3, vec<uint, WVEC>>;
                constexpr uint flip = offset8 ? 0x88888888u : 0u;
                HalfRow h;
                if (!kAlignedN.value && row >= tgp_bn) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < bits; ++i) {
                        h.words[i] = 0u;
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int g = 0; g < HALF_GROUPS; ++g) {
                        h.scale[g] = 0.0f;
                    }
                    h.bias = 0.0f;
                    return h;
                }
                const device wvec_t* src = (const device wvec_t*)(
                    (AFFINE_CODES_PLANES && bits == 4 && !fp4)
                        ? affine_codes_at(wl_base, y_col + row, k0 + col, N, K)
                        : w_block + row * K_w + (k0 + col) * bits / 8);
                STEEL_PRAGMA_UNROLL
                for (int i = 0; i < bits / WVEC; ++i) {
                    const wvec_t v = src[i];
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < WVEC; ++j) {
                        h.words[i * WVEC + j] = v[j] ^ flip;
                    }
                }
                if constexpr (fp4) {
                    // Each group's scale carries E2M1_HALF_SCALE, so a code is one multiply.
                    STEEL_PRAGMA_UNROLL
                    for (int g = 0; g < HALF_GROUPS; ++g) {
                        h.scale[g] =
                            group_scale<float>(s_block[row * K_g + (k0 + col) / group_size + g]) *
                            E2M1_HALF_SCALE;
                    }
                    h.bias = 0.0f;
                } else {
                    h.scale[0] = float(s_block[row * K_g + k0 / group_size]);
                    h.bias = float(b_block[row * K_g + k0 / group_size]);
                }
                return h;
            };
            auto write_half_row = [&](thread const HalfRow& h, int row, int col,
                                      threadgroup T_act* tile) {
                constexpr uint mask = (1u << bits) - 1u;
                T_act vals[SK];
                if constexpr (fp4) {
                    // A word's eight codes, low nibble first: `e2m1_halves` of the word
                    // shifted by 4p reads codes p and p + 4.
                    constexpr int GROUP_WORDS = group_size / 8;
                    STEEL_PRAGMA_UNROLL
                    for (int g = 0; g < HALF_GROUPS; ++g) {
                        STEEL_PRAGMA_UNROLL
                        for (int i = g * GROUP_WORDS; i < (g + 1) * GROUP_WORDS; ++i) {
                            STEEL_PRAGMA_UNROLL
                            for (int p = 0; p < 4; ++p) {
                                const float2 f = float2(e2m1_halves(h.words[i] >> (4 * p))) * h.scale[g];
                                vals[i * 8 + p] = T_act(f.x);
                                vals[i * 8 + p + 4] = T_act(f.y);
                            }
                        }
                    }
                } else if constexpr (bits == 3) {
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < SK; ++e) {
                        const int bit = e * bits;
                        const int at = bit % 32;
                        const uint code = at + bits <= 32
                            ? extract_bits(h.words[bit / 32], at, bits)
                            : ((h.words[bit / 32] >> at) | (h.words[bit / 32 + 1] << (32 - at))) & mask;
                        vals[e] = T_act(fma(float(code), h.scale[0], h.bias));
                    }
                } else {
                    // Codes never straddle a byte: one shift and mask leaves code p
                    // of each of a word's four bytes in that byte, converted four at
                    // a time. Byte j's code p is the word's code j * (8/bits) + p.
                    constexpr int PER_BYTE = 8 / bits;
                    constexpr uint byte_mask = mask * 0x01010101u;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < bits; ++i) {
                        STEEL_PRAGMA_UNROLL
                        for (int p = 0; p < PER_BYTE; ++p) {
                            const uchar4 codes = as_type<uchar4>((h.words[i] >> (bits * p)) & byte_mask);
                            const float4 f = fma(float4(codes), h.scale[0], h.bias);
                            STEEL_PRAGMA_UNROLL
                            for (int j = 0; j < 4; ++j) {
                                vals[i * 4 * PER_BYTE + j * PER_BYTE + p] = T_act(f[j]);
                            }
                        }
                    }
                }
                threadgroup vec<T_act, 8>* dst =
                    (threadgroup vec<T_act, 8>*)(tile + row * BK_padded + col);
                STEEL_PRAGMA_UNROLL
                for (int c = 0; c < SK / 8; ++c) {
                    vec<T_act, 8> out;
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        out[e] = vals[8 * c + e];
                    }
                    dst[c] = out;
                }
            };
            constexpr int WS_TILE = BN * BK_padded;
            // The first tile has nothing to overlap: all five simdgroups
            // dequantize it together.
            for (int item = int(thread_idx); item < 2 * BN; item += (WM * WN + 1) * NAX_SIMD_SIZE) {
                write_half_row(read_half_row(0, item / 2, item % 2 * SK), item / 2, item % 2 * SK, Ws);
            }
            // The producer reads a step's half rows one step ahead of converting them, so a
            // step's reads are in flight while it converts the step before.
            constexpr int ITEMS = 2 * BN / NAX_SIMD_SIZE;
            HalfRow ahead[ITEMS];
            auto read_step = [&](int k0) {
                STEEL_PRAGMA_UNROLL
                for (int i = 0; i < ITEMS; ++i) {
                    const int item = int(simd_lid) + i * NAX_SIMD_SIZE;
                    ahead[i] = read_half_row(k0, item / 2, item % 2 * SK);
                }
            };
            if (is_producer && BK < K) {
                read_step(BK);
            }
            for (int k = 0; k < K; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_producer) {
                    if (k + BK < K) {
                        // Each half row converts, then its slot reads the step after's.
                        threadgroup T_act* tile = Ws + ((k / BK + 1) % 2) * WS_TILE;
                        STEEL_PRAGMA_UNROLL
                        for (int i = 0; i < ITEMS; ++i) {
                            const int item = int(simd_lid) + i * NAX_SIMD_SIZE;
                            write_half_row(ahead[i], item / 2, item % 2 * SK, tile);
                            if (k + 2 * BK < K) {
                                ahead[i] = read_half_row(k + 2 * BK, item / 2, item % 2 * SK);
                            }
                        }
                    }
                    continue;
                }
                multiply(Ws + (k / BK % 2) * WS_TILE);
            }
          } else if constexpr (!fp4) {
            // ── Affine: MLX QuantizedBlockLoader-driven K loop ───────
            loader_w_t loader_w(
                w_block, s_block, b_block, K, Ws, simd_gid, simd_lid, wl_base, N, y_col);

            for (int k = 0; k < K; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (kAlignedN.value) {
                    loader_w.load_unsafe();
                } else {
                    loader_w.load_safe(short2(BK, tgp_bn));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                multiply(Ws);
                loader_w.next();
            }
          } else {
            // ── FP4: gs (16 / 32) < BK, inlined per-byte scale index ──
            for (int k = 0; k < K; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if constexpr (kAlignedN.value) {
                    for (int i = 0; i < N_READS; ++i) {
                        uint8_t b = W_src[i * bytes_per_pack];
                        int g = (k + (int(bj_w) + i) * pack_factor) / group_size;
                        T_act scale = group_scale<T_act>(s_block[int(bi_w) * K_g + g]);
                        const vec<T_act, 2> e = e2m1_pair<T_act>(b);
                        Ws_dst[i * pack_factor + 0] = scale * e.x;
                        Ws_dst[i * pack_factor + 1] = scale * e.y;
                    }
                } else {
                    if (bi_w < uint(tgp_bn)) {
                        for (int i = 0; i < N_READS; ++i) {
                            uint8_t b = W_src[i * bytes_per_pack];
                            int g = (k + (int(bj_w) + i) * pack_factor) / group_size;
                            T_act scale = group_scale<T_act>(s_block[int(bi_w) * K_g + g]);
                            const vec<T_act, 2> e = e2m1_pair<T_act>(b);
                            Ws_dst[i * pack_factor + 0] = scale * e.x;
                            Ws_dst[i * pack_factor + 1] = scale * e.y;
                        }
                    } else {
                        for (int i = 0; i < N_READS * pack_factor; ++i) {
                            Ws_dst[i] = T_act(0);
                        }
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                multiply(Ws);
                W_src += BCOLS_PACKED * bytes_per_pack;  // 32 bytes
            }
          }

            // ── Epilogue: store float accumulator to device ──────────
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_producer || !sg_rows) {
                return;
            }

            if constexpr (kAlignedM.value && kAlignedN.value) {
                Dtile.store(y_block + tm * ldy + tn, ldy);
            } else if (kAlignedM.value && sgp_sn == short(SN)) {
                Dtile.store(y_block + tm * ldy + tn, ldy);
            } else {
                Dtile.store_safe(y_block + tm * ldy + tn, ldy, short2(sgp_sn, sgp_sm));
            }

        });
    });
}

// ─────────────────────────────────────────────────────────────────
// affine_qmm_t_nax kernel wrapper — batched=0 only
// ─────────────────────────────────────────────────────────────────

template <typename T_act, typename T_scale, int group_size, int bits, bool aligned_N,
          bool producer>
[[kernel]] void affine_qmm_t_nax_kernel(
    const device uint32_t*  w        [[buffer(0)]],
    const device T_scale*   scales   [[buffer(1)]],
    const device T_scale*   biases   [[buffer(2)]],
    const device T_act*     x        [[buffer(3)]],
    device T_act*           y        [[buffer(4)]],
    // K, N, M ride as file-scope baked constants QMM_K/N/M so this
    // kernel is recordable into an MTLIndirectComputeCommand.
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]],
    uint3 tgid     [[threadgroup_position_in_grid]])
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BK_padded = BK + 16 / int(sizeof(T_act));  // 72
    // 64 × 72 = 4608 elements; the producer schedule double-buffers it.
    threadgroup T_act Ws[(producer ? 2 : 1) * BN * BK_padded];
    // A per-head matmul's head (QMM_HEADS): its weight block, scales and biases, its part of the
    // input rows and of the output rows (`affine_qmm_t_kernel`'s). Planes regroup a whole
    // matrix's codes, never a head's block.
    static_assert(!QMM_HEADS_SET || !(AFFINE_CODES_PLANES && bits == 4),
                  "a per-head matmul's codes are row-major");
    constexpr int pack_factor = (bits == 3) ? 8 : ((bits == 4) ? 2 : ((bits == 2) ? 4 : 1));
    constexpr int bytes_per_pack = (bits == 3) ? 3 : 1;
    const uint head = QMM_HEADS_SET ? tgid.z : 0u;
    const size_t w_head =
        size_t(head) * size_t(QMM_N) * size_t(QMM_K * bytes_per_pack / pack_factor);
    const size_t s_head = size_t(head) * size_t(QMM_N) * size_t(QMM_K / group_size);
    const device uint32_t* w_h = (const device uint32_t*)((const device uint8_t*)w + w_head);
    const device T_act* x_h = x + size_t(head) * size_t(QMM_HEADS_SET ? QMM_IN_STRIDE : 0);
    device T_act* y_h = y + size_t(head) * size_t(QMM_N);
    dispatch_bool(bits == 4 && AFFINE_CODES_OFFSET8, [&](auto kOffset8) {
    qmm_t_nax_impl<T_act, T_scale, group_size, bits, aligned_N, false, kOffset8.value, producer>(
        w_h, scales + s_head, biases + s_head, x_h, y_h, Ws,
        QMM_K, QMM_N, QMM_M, QMM_LDX, QMM_LDY,
        simd_gid, simd_lid, tgid);
    });
}

// ─────────────────────────────────────────────────────────────────
// affine_qmm_n_nax kernel — `y = x @ W`, the weight read untransposed
// (`[K, N]` row-major, its groups along N: MLX's `qmm_n`), on the
// matrix unit: the 64×64×64 tile of `qmm_t_nax_impl`, its W tile
// dequantized K-major by MLX's QuantizedBlockLoader at reduction_dim 0
// and multiplied untransposed. N is whole tiles; K whole BK steps.
//
// A matmul per head (QMM_HEADS, grid z; `affine_qmm_n_kernel`'s): head
// `h` reads its `[QMM_K, QMM_N]` block of the weight (MLX's
// `MultiLinear` `[heads, K, N]`), its QMM_IN_STRIDE-wide part of each
// input row (0: the whole row) and writes its N lanes at
// `h * QMM_OUT_STRIDE` of each output row. MLA's un-absorbed prefill
// decompresses each head's keys with it.
// ─────────────────────────────────────────────────────────────────

// 7: a per-head matmul's output part (`affine_qmm_n_nax_kernel` only; slot 7 is the fused
// act+quant's W4A8GQ_LINEAR_BIAS in the kernels that read that, never both in one kernel).
SCRATCHY_CONSTANT_OPTIONAL(int, QMM_OUT_STRIDE, 7);

template <typename T_act, typename T_scale, int group_size, int bits, bool offset8>
METAL_FUNC void qmm_n_nax_impl(
    const device uint8_t*   w,
    const device T_scale*   scales,
    const device T_scale*   biases,
    const device T_act*     x,
    device T_act*           y,
    threadgroup T_act*      Ws,
    const int K,
    const int N,
    const int M,
    const int ldx,
    const int ldy,
    uint  simd_gid,
    uint  simd_lid,
    uint3 tgid)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WM = 2;
    constexpr int WN = 2;
    constexpr int TGP = WM * WN * NAX_SIMD_SIZE;
    constexpr int SM = BM / WM;
    constexpr int SN = BN / WN;
    constexpr int SK = 32;
    constexpr int TM = SM / 16;
    constexpr int TN = SN / 16;
    constexpr int TK = SK / 16;
    constexpr int BN_padded = BN + 16 / int(sizeof(T_act));
    constexpr int pack_factor = get_pack_factor<bits, 8>();
    constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
    static_assert(group_size % BN == 0, "a W tile's columns sit inside one group");

    const int tm = SM * int(simd_gid / WN);
    const int tn = SN * int(simd_gid % WN);
    const int y_row = int(tgid.y) * BM;
    const int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;
    const short sgp_sm = short(min(int(SM), M - (y_row + tm)));

    const device T_act* x_ptr = x + int64_t(y_row + tm) * ldx;
    device T_act* y_block = y + int64_t(y_row) * ldy + y_col;

    using loader_w_t = mlx::steel::QuantizedBlockLoader<
        T_act, T_scale, BK, BN, BN_padded, /*reduction_dim=*/0,
        TGP, group_size, bits, offset8>;
    loader_w_t loader_w(
        w + y_col * bytes_per_pack / pack_factor,
        scales + y_col / group_size,
        biases + y_col / group_size,
        N, Ws, simd_gid, simd_lid);

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    dispatch_bool(sgp_sm == short(SM), [&](auto kAlignedM) {
        for (int k = 0; k < K; k += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            loader_w.load_unsafe();
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_NO_UNROLL
            for (int kk1 = 0; kk1 < BK; kk1 += SK) {
                NAXTile<T_act, TM, TK> Atile;
                NAXTile<T_act, TK, TN> Btile;
                volatile int compiler_barrier;
                if constexpr (kAlignedM.value) {
                    Atile.load(x_ptr + kk1, ldx);
                } else {
                    Atile.load_safe(x_ptr + kk1, ldx, short2(SK, sgp_sm));
                }
                Btile.template load<T_act, BN_padded, 1>(Ws + kk1 * BN_padded + tn);
                tile_matmad_nax(
                    Dtile,
                    Atile, metal::bool_constant<false>{},
                    Btile, metal::bool_constant<false>{});
                (void)compiler_barrier;
            }
            x_ptr += BK;
            loader_w.next();
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedM.value) {
            Dtile.store(y_block + tm * ldy + tn, ldy);
        } else {
            Dtile.store_safe(y_block + tm * ldy + tn, ldy, short2(SN, sgp_sm));
        }
    });
}

template <typename T_act, typename T_scale, int group_size, int bits>
[[kernel]] void affine_qmm_n_nax_kernel(
    const device uint8_t*   w        [[buffer(0)]],
    const device T_scale*   scales   [[buffer(1)]],
    const device T_scale*   biases   [[buffer(2)]],
    const device T_act*     x        [[buffer(3)]],
    device T_act*           y        [[buffer(4)]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]],
    uint3 tgid     [[threadgroup_position_in_grid]])
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    threadgroup T_act Ws[BK * (BN + 16 / int(sizeof(T_act)))];
    // Checked where this kernel is instantiated alone (`bits` makes them dependent): another
    // kernel's bake sets slots 1 and 7 to its own facts.
    static_assert(bits == 0 || (QMM_N % BN == 0 && QMM_K % BK == 0), "whole tiles along N and K");
    static_assert(!QMM_HEADS_SET || !(AFFINE_CODES_PLANES && bits == 4),
                  "a per-head matmul's codes are row-major");
    static_assert(bits == 0 || !QMM_OUT_STRIDE_SET || QMM_N <= QMM_OUT_STRIDE,
                  "a head's lanes stay inside its part");
    constexpr int head_out = QMM_OUT_STRIDE_SET ? QMM_OUT_STRIDE : QMM_N;
    constexpr int ldy = QMM_HEADS_SET ? QMM_HEADS * head_out : QMM_N;
    constexpr int pack_factor = get_pack_factor<bits, 8>();
    constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
    const uint head = QMM_HEADS_SET ? tgid.z : 0u;
    const size_t w_head = size_t(head) * size_t(QMM_K) * size_t(QMM_N * bytes_per_pack / pack_factor);
    const size_t s_head = size_t(head) * size_t(QMM_K) * size_t(QMM_N / group_size);
    const device T_act* x_h = x + size_t(head) * size_t(QMM_HEADS_SET ? QMM_IN_STRIDE : 0);
    device T_act* y_h = y + size_t(head) * size_t(head_out);
    dispatch_bool(bits == 4 && AFFINE_CODES_OFFSET8, [&](auto kOffset8) {
    qmm_n_nax_impl<T_act, T_scale, group_size, bits, kOffset8.value>(
        w + w_head, scales + s_head, biases + s_head, x_h, y_h, Ws,
        QMM_K, QMM_N, QMM_M, QMM_LDX, ldy,
        simd_gid, simd_lid, tgid);
    });
}

// ─────────────────────────────────────────────────────────────────
// affine_gather_qmm_t_nax kernel — the MoE grouped expert GEMM on the
// M5 matrix accelerator. Identical to affine_qmm_t_nax_kernel except
// the per-expert weight slab is selected by `indices[tile_row]` (the
// host pads each expert's run to a multiple of BM=64 so every 64-row
// output tile maps to one expert; trailing sentinel tiles skip). This
// replaces the ~5-10x slower simdgroup steel grouped GEMM
// (affine_gather_qmm_t) for the MoE prefill on M5+/A19+.
// ─────────────────────────────────────────────────────────────────

template <typename T_act, typename T_scale, int group_size, int bits, bool aligned_N,
          bool producer, bool fp4 = false>
[[kernel]] void affine_gather_qmm_t_nax_kernel(
    const device uint32_t*  w        [[buffer(0)]],
    const device T_scale*   scales   [[buffer(1)]],
    const device T_scale*   biases   [[buffer(2)]],
    const device T_act*     x        [[buffer(3)]],
    device T_act*           y        [[buffer(4)]],
    const device uint32_t*  indices  [[buffer(5)]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]],
    uint3 tgid     [[threadgroup_position_in_grid]])
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BM = 64;  // NAX m-tile (qmm_t_nax grid = ceil(M/64))
    constexpr int BK_padded = BK + 16 / int(sizeof(T_act));

    // bits=4: 8 nibbles per uint32 → K_w (packed bytes/row) = K/2,
    // K_g (groups/row) = K/group_size. Per-expert weight slab =
    // [N rows × K_w bytes]; scales/biases = [N rows × K_g].
    const uint expert = indices[tgid.y * uint(BM)];
    if (expert >= uint(QMM_NUM_EXPERTS)) return;  // sentinel tile
    // The tile's rows end where its expert's run does, to a 16-row fragment (every run starts
    // on a BM-row boundary): a simdgroup multiplies only its fragments of the run's rows.
    constexpr int FRAG_ROWS = 16;
    int rows_end = QMM_M;
    for (int r = FRAG_ROWS; r < BM; r += FRAG_ROWS) {
        if (indices[tgid.y * uint(BM) + uint(r)] >= uint(QMM_NUM_EXPERTS)) {
            rows_end = int(tgid.y) * BM + r;
            break;
        }
    }
    const int K_w = (QMM_K * bits) / 8;       // bits=4 → K/2 bytes, bits=8 → K bytes
    const int K_g = QMM_K / group_size;
    const size_t w_stride = size_t(QMM_N) * size_t(K_w);
    const size_t s_stride = size_t(QMM_N) * size_t(K_g);
    const device uint32_t* w_e = (const device uint32_t*)(
        (const device uint8_t*)w + size_t(expert) * w_stride);
    const device T_scale* s_e = scales + size_t(expert) * s_stride;
    const device T_scale* b_e = biases + size_t(expert) * s_stride;

    threadgroup T_act Ws[(producer ? 2 : 1) * BN * BK_padded];
    if constexpr (fp4) {
    static_assert(!fp4 || !AFFINE_CODES_OFFSET8, "FP4 codes are read as written");
    qmm_t_nax_impl<T_act, T_scale, group_size, bits, aligned_N, true, false, producer>(
        w_e, s_e, b_e, x, y, Ws,
        QMM_K, QMM_N, rows_end, QMM_K, QMM_N,
        simd_gid, simd_lid, tgid);
    } else {
    dispatch_bool(bits == 4 && AFFINE_CODES_OFFSET8, [&](auto kOffset8) {
    qmm_t_nax_impl<T_act, T_scale, group_size, bits, aligned_N, false, kOffset8.value, producer>(
        w_e, s_e, b_e, x, y, Ws,
        QMM_K, QMM_N, rows_end, QMM_K, QMM_N,
        simd_gid, simd_lid, tgid);
    });
    }
}

// MXFP4 grouped expert GEMM on NAX (gpt-oss OptiQ's experts): the gather kernel at `fp4`, its
// scales E8M0 bytes as written (`s_e8m0`), group 32, b4, under the producer schedule
// (`NaxLoader::Producer`).
#define INST_MXFP4_GATHER_QMM_T_NAX(act_tag, act_type) \
  SCRATCHY_KERNEL(mxfp4_gather_qmm_t_nax_producer_##act_tag##_s_e8m0_gs_32_b_4_alN_true_batch_0, affine_gather_qmm_t_nax_kernel<act_type, uint8_t, 32, 4, true, true, true>)
INST_MXFP4_GATHER_QMM_T_NAX(f16, half)
INST_MXFP4_GATHER_QMM_T_NAX(bf16, bfloat)

#define INST_GATHER_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, aln_tag, aln_val) \
  SCRATCHY_KERNEL(affine_gather_qmm_t_nax_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_alN_##aln_tag##_batch_0, affine_gather_qmm_t_nax_kernel<act_type, scale_type, gs, bits, aln_val, false>) \
  SCRATCHY_KERNEL(affine_gather_qmm_t_nax_producer_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_alN_##aln_tag##_batch_0, affine_gather_qmm_t_nax_kernel<act_type, scale_type, gs, bits, aln_val, true>)

// ─────────────────────────────────────────────────────────────────
// Instantiations — one symbol per (dtype, group_size, aligned_N).
// Naming mirrors the non-NAX pattern with "nax" inserted after
// "qmm_t_":
//   affine_qmm_t_nax_<dtype>_s_<scale_dtype>_gs_<gs>_b_<bits>_alN_<bool>_batch_0
//
// gs=32 deliberately not instantiated — the dispatcher routes gs=32
// to Standard qmm_t (BK=64 violates QuantizedBlockLoader's
// `BCOLS<=group_size` for gs=32; the gs=32 specialized loader has
// different scale-indexing semantics and would need a separate path).
// ─────────────────────────────────────────────────────────────────

#define INST_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, aln_tag, aln_val) \
  SCRATCHY_KERNEL(affine_qmm_t_nax_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_alN_##aln_tag##_batch_0, affine_qmm_t_nax_kernel<act_type, scale_type, gs, bits, aln_val, false>) \
  SCRATCHY_KERNEL(affine_qmm_t_nax_producer_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_alN_##aln_tag##_batch_0, affine_qmm_t_nax_kernel<act_type, scale_type, gs, bits, aln_val, true>)

// `affine_qmm_n_nax_<dtype>_s_<scale_dtype>_gs_<gs>_b_<bits>_batch_0`: `qmm_n` on the matrix unit,
// whole N tiles, at build.rs's `QMM_N_NAX_FORMATS` (the generated header included below).
#define INST_QMM_N_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits) \
  SCRATCHY_KERNEL(affine_qmm_n_nax_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_batch_0, affine_qmm_n_nax_kernel<act_type, scale_type, gs, bits>)
#include "quantized_qmm_n_nax_instantiations.h"

#define INST_QMM_T_NAX_ALL(act_tag, act_type, scale_tag, scale_type, gs, bits) \
    INST_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, true,  true)  \
    INST_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, false, false)

// T_scale is purely the dequant-read type for the per-group scales /
// biases (`w = q*scale + bias`); it does not touch the NAX MMA, which
// runs on the dequantized T_act values. So every (T_act, T_scale, gs)
// combo is valid — instantiate both f16- and bf16-scale variants so
// bf16-scale models (e.g. Qwen3) get NAX too, not just f16-scale ones
// (e.g. Llama). The dispatcher picks the symbol by the model's scale
// dtype; a missing instantiation would abort with a nil computeFunction.
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 4)
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 4)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 4)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 4)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 4)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 4)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 4)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 4)

// MoE grouped expert GEMM (NAX) — 4-bit only (gemma4 experts). Same
// dtype/gs matrix as the b4 dense set above.
#define INST_GATHER_QMM_T_NAX_ALL(act_tag, act_type, scale_tag, scale_type, gs, bits) \
    INST_GATHER_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, true,  true)  \
    INST_GATHER_QMM_T_NAX(act_tag, act_type, scale_tag, scale_type, gs, bits, false, false)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 4)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 4)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 4)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 4)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 4)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 4)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 4)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 4)

// MoE grouped expert GEMM (NAX) — 8-bit rows for MLX-native mixed/dynamic
// quant (OptiQ) whose sensitive edge layers ship 8-bit switch_glu experts.
// Same dtype/gs matrix as the b4 gather set above so no (model-dtype, gs)
// combo hits a nil computeFunction.
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 8)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 8)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 8)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 8)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 8)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 8)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 8)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 8)

// 8-bit rows (Gemma4 mlp.{gate,up,down} at gs=64 bf16×bf16-scale in
// production; f16×f16 for the parity tests; gs=128 + cross-dtype rows
// for symmetry with the b4 set so no (model-dtype, gs) combo can hit
// a nil computeFunction).
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 8)
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 8)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 8)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 8)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 8)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 8)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 8)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 8)

// 3-bit rows (GLM-4.5-Air-3bit: bf16×bf16 gs=64 in production; f16×f16
// and gs=128 + cross-dtype rows for symmetry so no (model-dtype, gs)
// combo hits a nil computeFunction). The loader's index math is
// bits=3-exact (pack_factor 8, bytes_per_pack 3 — see the static_assert
// note in qmm_t_nax_impl); the dequantize bits==3 branch is MLX's own
// qdot shifts, vendored into metal_nax.h.
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 3)
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 3)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 3)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 3)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 3)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 3)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 3)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 3)

// 3-bit gather rows (GLM-4.5-Air-3bit routed experts).
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 3)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 3)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 3)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 3)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 3)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 3)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 3)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 3)

// 2-bit rows (gpt-oss-120b-mlx-2Bit: bf16×bf16 gs=64 in production;
// f16×f16 and gs=128 + cross-dtype rows for symmetry so no (model-dtype,
// gs) combo hits a nil computeFunction). The loader's index math is
// bits=2-exact (pack_factor 4, bytes_per_pack 1 — 4 codes per byte,
// none straddling); the dequantize bits==2 branch is MLX's own qdot
// law, vendored into metal_nax.h.
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 2)
INST_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 2)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 2)
INST_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 2)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 2)
INST_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 2)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 2)
INST_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 2)

// 2-bit gather rows (gpt-oss-120b-mlx-2Bit routed experts).
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,    64, 2)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   f16,  half,   128, 2)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,    64, 2)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, f16,  half,   128, 2)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat,  64, 2)
INST_GATHER_QMM_T_NAX_ALL(f16,  half,   bf16, bfloat, 128, 2)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat,  64, 2)
INST_GATHER_QMM_T_NAX_ALL(bf16, bfloat, bf16, bfloat, 128, 2)

// ─────────────────────────────────────────────────────────────────
// Buffer-dims variant: K/N/M as `const constant int&` buffer args
// (5/6/7) exactly like MLX — no baked dims, so one kernel serves every
// shape. It exists to A/B baked dims against runtime dims on MPP
// cooperative-tensor code.
// ─────────────────────────────────────────────────────────────────
template <typename T_act, typename T_scale, int group_size, int bits, bool aligned_N>
[[kernel]] void affine_qmm_t_nax_dims_kernel(
    const device uint32_t*  w        [[buffer(0)]],
    const device T_scale*   scales   [[buffer(1)]],
    const device T_scale*   biases   [[buffer(2)]],
    const device T_act*     x        [[buffer(3)]],
    device T_act*           y        [[buffer(4)]],
    const constant int&     K        [[buffer(5)]],
    const constant int&     N        [[buffer(6)]],
    const constant int&     M        [[buffer(7)]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]],
    uint3 tgid     [[threadgroup_position_in_grid]])
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BK_padded = BK + 16 / int(sizeof(T_act));
    threadgroup T_act Ws[BN * BK_padded];
    dispatch_bool(bits == 4 && AFFINE_CODES_OFFSET8, [&](auto kOffset8) {
    qmm_t_nax_impl<T_act, T_scale, group_size, bits, aligned_N, false, kOffset8.value>(
        w, scales, biases, x, y, Ws,
        K, N, M, K, N,
        simd_gid, simd_lid, tgid);
    });
}

#define INST_QMM_T_NAX_DIMS(act_tag, act_type, scale_tag, scale_type, gs, bits, aln_tag, aln_val) \
  SCRATCHY_KERNEL(affine_qmm_t_nax_dims_##act_tag##_s_##scale_tag##_gs_##gs##_b_##bits##_alN_##aln_tag##_batch_0, affine_qmm_t_nax_dims_kernel<act_type, scale_type, gs, bits, aln_val>)

INST_QMM_T_NAX_DIMS(bf16, bfloat, bf16, bfloat, 64, 8, true, true)
INST_QMM_T_NAX_DIMS(bf16, bfloat, bf16, bfloat, 64, 4, true, true)

// ─────────────────────────────────────────────────────────────────
// PLAIN bf16 NAX GEMM: y[M,N] = x[M,K] @ w[N,K]^T  (no quantization), the
// dense-linear GEMM's body (`gemm_nax_bf16_dense`). Identical
// to qmm_t_nax_impl except the int4 QuantizedBlockLoader (dequant W ->
// Ws) is replaced by a plain mlx::steel::BlockLoader (copy bf16 B ->
// Ws). Same NAXTile MXU matmul + store. K/N/M ride QMM_K/N/M consts so
// it records into an ICB exactly like affine_qmm_t_nax.
// ─────────────────────────────────────────────────────────────────
template <typename T>
METAL_FUNC void gemm_t_nax_impl(
    const device T* x,    // [M, K]
    const device T* w,    // [N, K]
    device T*       y,    // [M, N]
    threadgroup T*  Ws,   // [BN, BK_padded]
    const int K, const int N, const int M,
    const int w_ld,       // w (B) ROW stride
    uint simd_gid, uint simd_lid, uint3 tgid,
    // Contraction loop bounds [k_lo, k_hi), BK-aligned.
    int k_lo, int k_hi)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WM = 2;
    constexpr int WN = 2;
    constexpr int SM = BM / WM;   // 32
    constexpr int SN = BN / WN;   // 32
    constexpr int SK = 32;
    constexpr int TM = 2;
    constexpr int TN = 2;
    constexpr int TK = 2;
    constexpr int TGP_NAX_GEMM = WM * WN * 32;            // 128 (4 simdgroups)
    constexpr int BK_padded = BK + 16 / int(sizeof(T));  // 72 (bf16)

    const int tm = SM * int(simd_gid / WN);
    const int tn = SN * int(simd_gid % WN);

    const int y_row = int(tgid.y) * BM;
    const int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;

    const short sgp_sm = short(min(int(SM), M - (y_row + tm)));  // int first, as above (#1205)
    const bool  is_unaligned_sm = (sgp_sm != short(SM));
    const short tgp_bn = short(min(BN, N - y_col));
    const bool  is_unaligned_bn = (tgp_bn != short(BN));
    const short sgp_sn = short(min(int(SN), N - (y_col + tn)));

    const device T* x_block = x + int64_t(y_row) * K;
    const device T* w_block = w + int64_t(y_col) * w_ld;
    device T*       y_block = y + int64_t(y_row) * N + y_col;
    // Start the contraction at k_lo (BK-aligned): skip x rows + V rows before it.
    const device T* x_ptr   = x_block + int64_t(tm) * K + k_lo;

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    using loader_b_t = mlx::steel::BlockLoader<T, BN, BK, BK_padded, 1, TGP_NAX_GEMM>;
    loader_b_t loader_b(w_block + k_lo, w_ld, Ws, simd_gid, simd_lid);

    dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
        dispatch_bool(!is_unaligned_bn, [&](auto kAlignedN) {
            for (int k = k_lo; k < k_hi; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (kAlignedN.value) {
                    loader_b.load_unsafe();
                } else {
                    loader_b.load_safe(short2(BK, tgp_bn));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                MLX_MTL_PRAGMA_NO_UNROLL
                for (int kk1 = 0; kk1 < BK; kk1 += SK) {
                    NAXTile<T, TM, TK> Atile;
                    NAXTile<T, TN, TK> Btile;
                    if constexpr (kAlignedM.value) {
                        Atile.load(x_ptr + kk1, K);
                    } else {
                        Atile.load_safe(x_ptr + kk1, K, short2(SK, sgp_sm));
                    }
                    Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);
                    tile_matmad_nax(
                        Dtile,
                        Atile, metal::bool_constant<false>{},
                        Btile, metal::bool_constant<true>{});
                }
                x_ptr += BK;
                loader_b.next();
            }

            if (kAlignedM.value && sgp_sn == short(SN)) {
                Dtile.store(y_block + tm * N + tn, N);
            } else {
                Dtile.store_safe(y_block + tm * N + tn, N, short2(sgp_sn, sgp_sm));
            }
        });
    });
}

// The dense-linear GEMM (`KernelId::Gemm`) on the same body: behind the gemm
// slot's binding contract — output(0), input(1), weight(2) — so the worker's
// Gemm dispatch binds it like the simdgroup bodies. Picked from the rows the
// device calls for (`gemm_body`): the MoE routers and every dense bf16 linear
// above the measured crossover.
#if SCRATCHY_COMPILES(gemm_nax_bf16_dense)
[[kernel, max_total_threads_per_threadgroup(128)]] void gemm_nax_bf16_dense(
    device bfloat*       y   [[buffer(0)]],   // C [M, N] = x @ w^T
    const device bfloat* x   [[buffer(1)]],   // A [M, K]
    const device bfloat* w   [[buffer(2)]],   // B [N, K]
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]],
    uint3 tgid     [[threadgroup_position_in_grid]])
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BK_padded = BK + 16 / int(sizeof(bfloat));
    threadgroup bfloat Ws[BN * BK_padded];
    // dense: w row stride == contraction == QMM_K. Full contraction [0, QMM_K].
    gemm_t_nax_impl<bfloat>(x, w, y, Ws, QMM_K, QMM_N, QMM_M, QMM_K, simd_gid, simd_lid, tgid,
                            0, QMM_K);
}
#endif


// ─────────────────────────────────────────────────────────────────
// Small-M (decode-batch) MLX-affine 4-bit GEMM on the matrix unit:
// `y = x · Wᵀ`, W = s·q + b per group of G along K. The 4-bit codes are
// stored offset-8 (q' = q - 8, `CodesLayout::Offset8`), so they are the
// `int4b_format` matmul2d operand as stored — no dequant stage — and one
// threadgroup's TM rows cover the whole batch (up to TM), so each weight is
// read once per TM rows instead of once per row (qmv) or as a
// mostly-padding 64-row tile (qmm_t NAX).
//
//   y[m,n] = Σ_g s[n,g]·(x_g·q'_g[n]) + (b[n,g] + 8·s[n,g])·xs[m,g],  xs[m,g] = Σ_{k∈g} x[m,k]
//
// The group sums `xs` of the tile's rows are staged in threadgroup memory
// SMALL_M_XS_GROUPS groups at a time — a small footprint, so it doesn't cap
// how many threadgroups a core holds. The NSG simdgroups split K: each runs
// its own matmul over every NSG-th group, and their partial tiles are summed
// through threadgroup memory. Buffers as
// `affine_qmm_t_nax`: w[0], scales[1], biases[2], x[3], y[4]; K/N/M from
// baked constants 0/1/2. N % TN == 0 (static N slices skip bounds
// checks — the lowering checks it); M rows are bounds-checked. Grid:
// (N/TN, ceil(M/TM)), 32·NSG threads.
// ─────────────────────────────────────────────────────────────────

MLX_MTL_CONST int SMALL_M_XS_GROUPS = 32;

template <typename T, typename S, int G, int TM, int TN, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void affine_qmm_small_m_kernel(
    const device uint32_t* w      [[buffer(0)]],
    const device S*        scales [[buffer(1)]],
    const device S*        biases [[buffer(2)]],
    const device T*        x      [[buffer(3)]],
    device T*              y      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    const int K = QMM_K, N = QMM_N, M = QMM_M, KG = K / G;
    const int col0 = int(tgid.x) * TN;
    const int row0 = int(tgid.y) * TM;
    const int rows = min(TM, M - row0);

    using XA = tensor<device T, Ext, tensor_inline>;
    using XB = tensor<device int4b_format, Ext, tensor_inline>;
    XA A((device T*)x, Ext(K, M));
    XB B((typename XB::data_handle_type)w, Ext(K, N));
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, G, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto sA0 = A.template slice<G, dynamic_extent>(0, row0);
    auto sB0 = B.template slice<G, TN>(0, col0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    threadgroup float xs[TM * SMALL_M_XS_GROUPS];
    for (int g0 = 0; g0 < KG; g0 += SMALL_M_XS_GROUPS) {
        const int chunk = min(SMALL_M_XS_GROUPS, KG - g0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < rows * chunk; i += NSG * 32) {
            const int m = i / chunk, gg = i % chunk;
            const device T* xg = x + (row0 + m) * K + (g0 + gg) * G;
            float s = 0.0f;
            for (int k = 0; k < G; ++k) {
                s += float(xg[k]);
            }
            xs[m * SMALL_M_XS_GROUPS + gg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int gg = int(sg); gg < chunk; gg += NSG) {
            const int g = g0 + gg;
            auto sA = A.template slice<G, dynamic_extent>(g * G, row0);
            auto sB = B.template slice<G, TN>(g * G, col0);
            op.run(sA, sB, part);
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    const auto idx = part.get_multidimensional_index(i);
                    const int n = col0 + idx[0], m = idx[1];
                    if (m < rows) {
                        const float s = float(scales[n * KG + g]);
                        acc[i] = fma(part[i], s,
                                     fma(fma(8.0f, s, float(biases[n * KG + g])),
                                         xs[m * SMALL_M_XS_GROUPS + gg], acc[i]));
                    }
                }
            }
        }
    }
    threadgroup float red[NSG * TM * TN];
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            red[(int(sg) * TM + idx[1]) * TN + idx[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tid); e < rows * TN; e += NSG * 32) {
        const int m = e / TN, n = e % TN;
        float sum = 0.0f;
        for (int j = 0; j < NSG; ++j) {
            sum += red[(j * TM + m) * TN + n];
        }
        y[(row0 + m) * N + col0 + n] = T(sum);
    }
}

#define INST_QMM_SMALL_M(act_tag, act_type, scale_tag, scale_type, gs, tm, tn, nsg) \
  SCRATCHY_KERNEL(affine_qmm_small_m_##act_tag##_s_##scale_tag##_gs_##gs##_b_4_tm_##tm##_tn_##tn##_nsg_##nsg, affine_qmm_small_m_kernel<act_type, scale_type, gs, tm, tn, nsg>)

// 16 columns, 4 simdgroups (`quantized::SMALL_M_SIMDGROUPS`): the 16-column
// tile keeps enough threadgroups in flight on narrow layers, and splitting K
// four ways keeps enough loads in flight in each.
#define INST_QMM_SMALL_M_TILES(act_tag, act_type, scale_tag, scale_type, gs)             \
    INST_QMM_SMALL_M(act_tag, act_type, scale_tag, scale_type, gs, 8, 16, 4)             \
    INST_QMM_SMALL_M(act_tag, act_type, scale_tag, scale_type, gs, 16, 16, 4)

#define INST_QMM_SMALL_M_GS(act_tag, act_type, scale_tag, scale_type)                    \
    INST_QMM_SMALL_M_TILES(act_tag, act_type, scale_tag, scale_type, 32)                 \
    INST_QMM_SMALL_M_TILES(act_tag, act_type, scale_tag, scale_type, 64)                 \
    INST_QMM_SMALL_M_TILES(act_tag, act_type, scale_tag, scale_type, 128)

INST_QMM_SMALL_M_GS(f16,  half,   f16,  half)
INST_QMM_SMALL_M_GS(f16,  half,   bf16, bfloat)
INST_QMM_SMALL_M_GS(bf16, bfloat, f16,  half)
INST_QMM_SMALL_M_GS(bf16, bfloat, bf16, bfloat)

// ─────────────────────────────────────────────────────────────────
// W4A8 GEMM on the matrix unit: int8 activations × the offset-8 4-bit
// codes (int4b_format, q' = q - 8), int32 per 64-wide K chunk, the affine
// scale/bias and activation scale applied in float. Runs at the int8
// lane (~2x the f16 rate on M5).
//
// `affine_w4a8_quant_<act>` quantizes each (row, 64-chunk) of x to int8
// with its own scale a = amax/127 into the scratch buffer:
//   int8 xq[M][K], then float2 qa[M][K/64] = (a, a·Σ xq)
// `affine_qmm_w4a8_*` then computes, per chunk c (group g = c·64/G):
//   y[m,n] += a·s[n,g]·(xq_c · q'_c[n]) + (b[n,g] + 8·s[n,g])·a·Σ xq_c
// Buffers: quant x[0] scratch[1]; GEMM w[0] scales[1] biases[2]
// scratch[3] y[4]. K/N/M from baked constants 0/1/2. The lowering
// guarantees K % 64 == 0, N % TN == 0 and M (the bucket) % 32 == 0 —
// the tensor slices are static and unchecked. Grids: quant
// (ceil(K/64 / 16), M), 128 threads; GEMM (N/TN, M/32), 32·NSG threads.
//
// The `affine_gather_*` pair is the MoE grouped expert GEMM: M is the
// padded row bound, indices[5] (quant: [2]) holds each padded row's expert
// (QMM_NUM_EXPERTS = sentinel), every expert's run starts on a 64-row
// boundary, so each 32-row tile reads one expert's weight slab. Sentinel
// rows are not quantized, sentinel tiles do not run, and a tile whose last
// 16 rows are sentinel runs its first 16 alone.
// ─────────────────────────────────────────────────────────────────

template <typename T, bool gather>
METAL_FUNC void w4a8_quant_impl(
    const device T* x, device uchar* scratch, const device uint32_t* indices,
    uint2 tgid, uint sgid, uint lid) {
    const int K = QMM_K, M = QMM_M, KC = K / 64;
    // One lane octet (8 lanes x 8 elements) per 64-chunk, 16 per threadgroup.
    const int c = (int(tgid.x) * 4 + int(sgid)) * 4 + int(lid / 8);
    const int m = int(tgid.y);
    if (c >= KC) return;
    if (gather && indices[m] >= uint(QMM_NUM_EXPERTS)) return;
    const int l8 = int(lid % 8);
    const device vec<T, 4>* p = (const device vec<T, 4>*)(x + int64_t(m) * K + c * 64 + l8 * 8);
    const float4 v0 = float4(p[0]), v1 = float4(p[1]);
    float amax = max(max(max(abs(v0.x), abs(v0.y)), max(abs(v0.z), abs(v0.w))),
                     max(max(abs(v1.x), abs(v1.y)), max(abs(v1.z), abs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, a = amax / 127.0f;
    const float4 q0 = rint(v0 * inv), q1 = rint(v1 * inv);
    float sum = (q0.x + q0.y) + (q0.z + q0.w) + (q1.x + q1.y) + (q1.z + q1.w);
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    device uint2* xq = (device uint2*)(scratch + int64_t(m) * K + c * 64);
    xq[l8] = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    if (l8 == 0) {
        ((device float2*)(scratch + int64_t(M) * K))[int64_t(m) * KC + c] = float2(a, a * sum);
    }
}

template <typename T>
[[kernel]] void affine_w4a8_quant(
    const device T* x [[buffer(0)]], device uchar* scratch [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]) {
    w4a8_quant_impl<T, false>(x, scratch, nullptr, tgid, sgid, lid);
}

template <typename T>
[[kernel]] void affine_gather_w4a8_quant(
    const device T* x [[buffer(0)]], device uchar* scratch [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]) {
    w4a8_quant_impl<T, true>(x, scratch, indices, tgid, sgid, lid);
}

// ─────────────────────────────────────────────────────────────────
// The grouped act fused into the W4A8 pre-pass:
// `affine_gather_w4a8_quant_<act>_<dtype>` quantizes `act(gate) * up`
// (an ungated expert's `act(up)`, its gate binding the up's rows) straight
// to the int8 scratch, skipping the bf16 intermediate the separated pair
// (`silu_mul`-family then `affine_gather_w4a8_quant`) wrote and re-read —
// at a prefill bucket's padded rows that intermediate is DRAM traffic.
// The value quantized is the pair's own: the act in float, then rounded
// through T in-register — the store the elementwise kernel made and the
// pre-pass reloaded — so the scratch comes out byte-identical.
// Buffers: gate[0] up[1] scratch[2] indices[3], the gpt-oss gate and up LINEAR
// biases at [4] and [5] behind `W4A8GQ_LINEAR_BIAS` (slot 7). Grid and constants
// as the plain gather pre-pass: ((K/64)/16, M) x 128, QMM_K/QMM_M/
// QMM_NUM_EXPERTS at slots 0/2/4.
// ─────────────────────────────────────────────────────────────────

// `act(gate) * up` per the fused pre-pass's ACT tag: 0 SiLU, 1 GELU (tanh),
// 2 gpt-oss SwiGLU-OAI — `gated_act.h`, the elementwise kernels' own — and
// 3 an ungated ReLU² (`relu(x)²`, the gate binding holding the up's rows;
// the up binding is dead for it — never loaded).
template <int ACT>
METAL_FUNC float w4a8_act_mul(float g, float u) {
    if (ACT == 0) return silu_mul_f(g, u);
    if (ACT == 1) return gelu_mul_f(g, u);
    if (ACT == 2) return swiglu_oai_mul_f(g, u);
    const float r = metal::max(g, 0.0f);
    return r * r;
}

template <typename T, int ACT>
METAL_FUNC void w4a8_act_quant_impl(
    const device T* gate, const device T* up, device uchar* scratch,
    const device uint32_t* indices, const device T* gate_bias, const device T* up_bias,
    uint2 tgid, uint sgid, uint lid) {
    const int K = QMM_K, M = QMM_M, KC = K / 64;
    const int c = (int(tgid.x) * 4 + int(sgid)) * 4 + int(lid / 8);
    const int m = int(tgid.y);
    if (c >= KC) return;
    if (indices[m] >= uint(QMM_NUM_EXPERTS)) return;
    const int l8 = int(lid % 8);
    const int col = c * 64 + l8 * 8;
    const device vec<T, 4>* pg = (const device vec<T, 4>*)(gate + int64_t(m) * K + col);
    const device vec<T, 4>* pu = (const device vec<T, 4>*)(up + int64_t(m) * K + col);
    float4 g0 = float4(pg[0]), g1 = float4(pg[1]);
    // relu(x)² reads one operand — the up rows an ungated expert binds at the gate
    // slot — so it skips the up load (and its bias add) rather than read the rows
    // twice; the discarded zeroes const-fold away.
    float4 u0 = float4(0.0f), u1 = float4(0.0f);
    if (ACT != 3) {
        u0 = float4(pu[0]);
        u1 = float4(pu[1]);
    }
    if (W4A8GQ_LINEAR_BIAS) {
        // Each [E, K]: the row's expert's gate and up biases.
        const size_t at = size_t(indices[m]) * size_t(K) + col;
        const device vec<T, 4>* bg = (const device vec<T, 4>*)(gate_bias + at);
        g0 += float4(bg[0]);
        g1 += float4(bg[1]);
        if (ACT != 3) {
            const device vec<T, 4>* bu = (const device vec<T, 4>*)(up_bias + at);
            u0 += float4(bu[0]);
            u1 += float4(bu[1]);
        }
    }
    // The act in float, rounded through T — the elementwise kernel's store.
    const float4 y0 = float4(T(w4a8_act_mul<ACT>(g0.x, u0.x)), T(w4a8_act_mul<ACT>(g0.y, u0.y)),
                             T(w4a8_act_mul<ACT>(g0.z, u0.z)), T(w4a8_act_mul<ACT>(g0.w, u0.w)));
    const float4 y1 = float4(T(w4a8_act_mul<ACT>(g1.x, u1.x)), T(w4a8_act_mul<ACT>(g1.y, u1.y)),
                             T(w4a8_act_mul<ACT>(g1.z, u1.z)), T(w4a8_act_mul<ACT>(g1.w, u1.w)));
    float amax = max(max(max(abs(y0.x), abs(y0.y)), max(abs(y0.z), abs(y0.w))),
                     max(max(abs(y1.x), abs(y1.y)), max(abs(y1.z), abs(y1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, a = amax / 127.0f;
    const float4 q0 = rint(y0 * inv), q1 = rint(y1 * inv);
    float sum = (q0.x + q0.y) + (q0.z + q0.w) + (q1.x + q1.y) + (q1.z + q1.w);
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    device uint2* xq = (device uint2*)(scratch + int64_t(m) * K + c * 64);
    xq[l8] = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    if (l8 == 0) {
        ((device float2*)(scratch + int64_t(M) * K))[int64_t(m) * KC + c] = float2(a, a * sum);
    }
}

template <typename T, int ACT>
[[kernel]] void affine_gather_act_w4a8_quant(
    const device T* gate [[buffer(0)]], const device T* up [[buffer(1)]],
    device uchar* scratch [[buffer(2)]], const device uint32_t* indices [[buffer(3)]],
    const device T* gate_bias [[buffer(4)]], const device T* up_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]) {
    w4a8_act_quant_impl<T, ACT>(gate, up, scratch, indices, gate_bias, up_bias, tgid, sgid, lid);
}

#define INST_W4A8_ACT_QUANT(act_tag, act_val, dtype_tag, mtl_type)                            \
  SCRATCHY_KERNEL(affine_gather_w4a8_quant_##act_tag##_##dtype_tag,                           \
                  affine_gather_act_w4a8_quant<mtl_type, act_val>)

INST_W4A8_ACT_QUANT(silu, 0, f16, half)
INST_W4A8_ACT_QUANT(silu, 0, bf16, bfloat)
INST_W4A8_ACT_QUANT(gelu, 1, f16, half)
INST_W4A8_ACT_QUANT(gelu, 1, bf16, bfloat)
INST_W4A8_ACT_QUANT(swiglu_oai, 2, f16, half)
INST_W4A8_ACT_QUANT(swiglu_oai, 2, bf16, bfloat)
INST_W4A8_ACT_QUANT(relu2, 3, f16, half)
INST_W4A8_ACT_QUANT(relu2, 3, bf16, bfloat)


// The `int4b_format` view of 64-input chunk `c` of `N` rows' codes at `w`, `TN` columns from
// `col0`: under `AFFINE_CODES_PLANES` the chunk's own plane (`affine_codes.h`, `N` rows of 32
// bytes, contiguous), else the as-written rows' window at input `c * 64`.
template <int TN, typename XB, typename Ext>
inline auto affine_chunk_slice(const device uchar* w, int c, int col0, int N, int K) {
    if constexpr (AFFINE_CODES_PLANES) {
        XB P((typename XB::data_handle_type)(w + int64_t(c) * N * AFFINE_PLANE_ROW_BYTES), Ext(64, N));
        return P.template slice<64, TN>(0, col0);
    } else {
        XB B((typename XB::data_handle_type)w, Ext(K, N));
        return B.template slice<64, TN>(c * 64, col0);
    }
}

template <typename T, typename S, int G, int TM, int TN, int NSG>
METAL_FUNC void qmm_w4a8_impl(
    const device uchar* w, const device S* scales, const device S* biases,
    const device uchar* scratch, device T* y, uint2 tgid) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    const int K = QMM_K, N = QMM_N, M = QMM_M, KG = K / G, KC = K / 64;
    using XA = tensor<device int8_t, Ext, tensor_inline>;
    using XB = tensor<device int4b_format, Ext, tensor_inline>;
    XA A((device int8_t*)scratch, Ext(K, M));
    XB B((typename XB::data_handle_type)w, Ext(K, N));
    const device float2* qa = (const device float2*)(scratch + int64_t(M) * K);
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const int row0 = int(tgid.y) * TM, col0 = int(tgid.x) * TN;
    auto sA0 = A.template slice<64, TM>(0, row0);
    auto sB0 = B.template slice<64, TN>(0, col0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (int c = 0; c < KC; ++c) {
        auto sA = A.template slice<64, TM>(c * 64, row0);
        auto sB = affine_chunk_slice<TN, XB, Ext>(w, c, col0, N, K);
        op.run(sA, sB, part);
        const int g = c * 64 / G;
        _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto idx = part.get_multidimensional_index(i);
                const int n = col0 + idx[0], m = row0 + idx[1];
                const float s = float(scales[n * KG + g]);
                const float2 q = qa[int64_t(m) * KC + c];
                acc[i] = fma(float(part[i]) * q.x, s,
                             fma(fma(8.0f, s, float(biases[n * KG + g])), q.y, acc[i]));
            }
        }
    }
    auto out = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), T>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out[i] = T(acc[i]);
    }
    tensor<device T, Ext, tensor_inline> C(y, Ext(N, M));
    auto mC = C.template slice<TN, TM>(col0, row0);
    out.store(mC);
}

template <typename T, typename S, int G, int TN, int NSG>
[[kernel]] void affine_qmm_w4a8(
    const device uchar* w [[buffer(0)]], const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]], const device uchar* scratch [[buffer(3)]],
    device T* y [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    qmm_w4a8_impl<T, S, G, 32, TN, NSG>(w, scales, biases, scratch, y, tgid);
}

// The split-K W4A8 GEMM, for a GEMM whose (N/TN)·(M/TM) tiles leave a wide chip's
// cores short of simdgroups (a narrow N, a 32-row bucket): KS simdgroups a threadgroup,
// each the whole TM x TN tile over every KS-th 64-chunk (adjacent chunks in flight
// together), summed through threadgroup memory pairwise — (s0 + s_KS/2) first —
// into simdgroup 0, which stores the tile as `qmm_w4a8_impl` does. Same buffers,
// constants and per-chunk arithmetic; the chunk sums associate differently.
// TM = 32 is the bucket's tile; TM = 16 is the small-M step's (`W4a8Gemm::SmallM`): a
// 4-16-token step in a bucket of 32 or more rows multiplies half the padded rows the
// 32-row tile does. An element's sum is the same at either TM (each simdgroup's
// chunks, then the pairwise reduction), so the two tiles agree bit for bit on the
// rows both cover. Grid (N/TN, ⌈M/TM⌉), 32·KS threads. A bucket of fewer rows than the
// 16-row tile (the 8-row bucket's small-M step, `M < TM`) reads a scratch laid out for TM
// rows (`w4a8_scratch_rows`: its pre-pass baked at them), multiplies the whole static tile,
// and stores only the bucket's rows. A row's sum reads its own int8 row and chunk scales
// alone, so whatever the scratch holds past the step's rows changes none of the rows stored,
// and each is the bits of the 16-row tile's in a bucket of 16 or more.
template <typename T, typename S, int G, int TM, int TN, int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void affine_qmm_w4a8_splitk(
    const device uchar* w [[buffer(0)]], const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]], const device uchar* scratch [[buffer(3)]],
    device T* y [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    static_assert(TM == 16 || TM == 32, "TM: the bucket's 32-row tile or the small-M 16");
    static_assert(KS >= 2 && (KS & (KS - 1)) == 0, "KS: a power of two, at least 2");
    const int K = QMM_K, N = QMM_N, M = QMM_M, KG = K / G, KC = K / 64;
    // The scratch's rows: the bucket's, or the whole tile in a bucket short of it.
    constexpr bool short_rows = M < TM;
    const int MS = short_rows ? TM : M;
    using XA = tensor<device int8_t, Ext, tensor_inline>;
    using XB = tensor<device int4b_format, Ext, tensor_inline>;
    XA A((device int8_t*)scratch, Ext(K, MS));
    XB B((typename XB::data_handle_type)w, Ext(K, N));
    const device float2* qa = (const device float2*)(scratch + int64_t(MS) * K);
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int row0 = int(tgid.y) * TM, col0 = int(tgid.x) * TN;
    auto sA0 = A.template slice<64, TM>(0, row0);
    auto sB0 = B.template slice<64, TN>(0, col0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (int c = int(sg); c < KC; c += KS) {
        auto sA = A.template slice<64, TM>(c * 64, row0);
        auto sB = affine_chunk_slice<TN, XB, Ext>(w, c, col0, N, K);
        op.run(sA, sB, part);
        const int g = c * 64 / G;
        _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto idx = part.get_multidimensional_index(i);
                const int n = col0 + idx[0], m = row0 + idx[1];
                const float s = float(scales[n * KG + g]);
                const float2 q = qa[int64_t(m) * KC + c];
                acc[i] = fma(float(part[i]) * q.x, s,
                             fma(fma(8.0f, s, float(biases[n * KG + g])), q.y, acc[i]));
            }
        }
    }
    // Every simdgroup's tile has the one layout: element i of a lane is the same (n, m) in each.
    threadgroup float red[(KS / 2) * TM * TN];
    for (int h = KS / 2; h >= 1; h /= 2) {
        if (int(sg) >= h && int(sg) < 2 * h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    red[((int(sg) - h) * TM + idx[1]) * TN + idx[0]] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    acc[i] += red[(int(sg) * TM + idx[1]) * TN + idx[0]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    auto out = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), T>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out[i] = T(acc[i]);
    }
    tensor<device T, Ext, tensor_inline> C(y, Ext(N, M));
    if constexpr (short_rows) {
        // The bucket's rows of the tile: a bounds-checked slice.
        auto mC = C.template slice<TN, dynamic_extent>(col0, row0);
        out.store(mC);
    } else {
        auto mC = C.template slice<TN, TM>(col0, row0);
        out.store(mC);
    }
}

// The 8-bit MLX-affine GEMM on the matrix unit's int8 lane (W8A8), split over K: the W4A8
// pre-pass's int8 rows and chunk scales (`affine_w4a8_quant`: xq, then (a, a·Σxq) per 64-chunk)
// against the codes recentred to int8 as staged (q - 128: the top bit flipped), per chunk c of
// group g = c·64/G:
//   y[m,n] += a·s[n,g]·(xq_c · (q_c[n] - 128)) + (b[n,g] + 128·s[n,g])·a·Σ xq_c
// KS simdgroups a threadgroup, each over every KS-th 64-chunk of the whole 32 x TN tile, staging
// its chunk into its OWN threadgroup tile (a simdgroup barrier between the stage and the
// multiply) and its rows' scales beside it, and loading its next chunk's codes and scales into
// registers while the chunk multiplies (`qmm_w4a8_mxfp4_splitk_impl`'s walk); the partial tiles
// summed pairwise through the stages at the end into simdgroup 0, which stores the tile. Buffers
// as `affine_qmm_w4a8`: w[0] scales[1] biases[2] scratch[3] y[4]; K/N/M from baked constants
// 0/1/2 (K a multiple of 64, M of 32, N of TN). Grid (N/TN, M/32), 32·KS threads.
template <typename T, typename S, int G, int TN, int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void affine_qmm_w8a8_splitk(
    const device uint8_t* w [[buffer(0)]], const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]], const device uchar* scratch [[buffer(3)]],
    device T* y [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    constexpr int TM = 32;
    static_assert(KS >= 2 && (KS & (KS - 1)) == 0, "KS: a power of two, at least 2");
    static_assert(TN <= 32 && G % 64 == 0, "a lane a row's scales; whole chunks a group");
    const int K = QMM_K, N = QMM_N, M = QMM_M, KG = K / G, KC = K / 64;
    // The stages hold the partial tiles' reduction after the K loop: (KS / 2) of TM x TN floats.
    static_assert(KS * TN * 64 == (KS / 2) * TM * TN * 4, "the reduction fits the stages");
    threadgroup int8_t stages[KS * TN * 64];
    threadgroup float2 wrows[KS * TN];
    threadgroup float2 xrows[KS * TM];
    threadgroup int8_t* stage = stages + int(sg) * TN * 64;
    threadgroup float2* wrow = wrows + int(sg) * TN;
    threadgroup float2* xrow = xrows + int(sg) * TM;
    using XA = tensor<device int8_t, Ext, tensor_inline>;
    using XS = tensor<threadgroup int8_t, Ext, tensor_inline>;
    XA A((device int8_t*)scratch, Ext(K, M));
    XS B(stage, Ext(64, TN));
    const device float2* qa = (const device float2*)(scratch + int64_t(M) * K);
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int row0 = int(tgid.y) * TM, col0 = int(tgid.x) * TN;
    auto sA0 = A.template slice<64, TM>(0, row0);
    auto sB = B.template slice<64, TN>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    // Chunk c's loads: a lane's words of the TN rows of 64 bytes (sixteen words a row, the lanes
    // reading consecutive words), lane r's row's (s, b + 128·s) and its activation row's (a, a·Σxq).
    constexpr int WPL = TN * 16 / 32;
    uint words[WPL];
    float2 ws = float2(0.0f), xs = float2(0.0f);
    auto fetch = [&](int c) {
        _Pragma("clang loop unroll(full)") for (int j = 0; j < WPL; ++j) {
            const int wi = int(lane) + 32 * j, r = wi / 16, q = wi % 16;
            words[j] = ((const device uint*)(w + int64_t(col0 + r) * K + c * 64))[q];
        }
        if (int(lane) < TN) {
            const int at = (col0 + int(lane)) * KG + c * 64 / G;
            const float sc = float(scales[at]);
            ws = float2(sc, fma(128.0f, sc, float(biases[at])));
        }
        if (int(lane) < TM) xs = qa[int64_t(row0 + int(lane)) * KC + c];
    };
    if (int(sg) < KC) fetch(int(sg));
    for (int c = int(sg); c < KC; c += KS) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (int j = 0; j < WPL; ++j) {
            const int wi = int(lane) + 32 * j, r = wi / 16, q = wi % 16;
            ((threadgroup uint*)(stage + r * 64))[q] = words[j] ^ 0x80808080u;
        }
        if (int(lane) < TN) wrow[lane] = ws;
        if (int(lane) < TM) xrow[lane] = xs;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (c + KS < KC) fetch(c + KS);
        auto sA = A.template slice<64, TM>(c * 64, row0);
        op.run(sA, sB, part);
        _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto idx = part.get_multidimensional_index(i);
                const float2 wr = wrow[idx[0]], xr = xrow[idx[1]];
                acc[i] = fma(float(part[i]) * xr.x, wr.x, fma(wr.y, xr.y, acc[i]));
            }
        }
    }
    // The partial tiles sum through the stages, once every simdgroup is past its last chunk.
    // Every simdgroup's tile has the one layout: element i of a lane is the same (n, m) in each.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)stages;
    for (int h = KS / 2; h >= 1; h /= 2) {
        if (int(sg) >= h && int(sg) < 2 * h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    red[((int(sg) - h) * TM + idx[1]) * TN + idx[0]] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    acc[i] += red[(int(sg) * TM + idx[1]) * TN + idx[0]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    auto out = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB), T>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out[i] = T(acc[i]);
    }
    tensor<device T, Ext, tensor_inline> C(y, Ext(N, M));
    auto mC = C.template slice<TN, TM>(col0, row0);
    out.store(mC);
}

#define INST_QMM_W8A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, ks)                  \
  SCRATCHY_KERNEL(affine_qmm_w8a8_splitk_##act_tag##_s_##scale_tag##_gs_##gs##_tn_32_ks_##ks,  \
                  affine_qmm_w8a8_splitk<act_type, scale_type, gs, 32, ks>)
#define INST_QMM_W8A8_SPLITK_WAYS(act_tag, act_type, scale_tag, scale_type, gs)               \
    INST_QMM_W8A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 2)                    \
    INST_QMM_W8A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 4)                    \
    INST_QMM_W8A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 8)
#define INST_QMM_W8A8_SPLITK_GS(act_tag, act_type, scale_tag, scale_type)                     \
    INST_QMM_W8A8_SPLITK_WAYS(act_tag, act_type, scale_tag, scale_type, 64)                  \
    INST_QMM_W8A8_SPLITK_WAYS(act_tag, act_type, scale_tag, scale_type, 128)
INST_QMM_W8A8_SPLITK_GS(bf16, bfloat, bf16, bfloat)
INST_QMM_W8A8_SPLITK_GS(bf16, bfloat, f16, half)
INST_QMM_W8A8_SPLITK_GS(f16, half, f16, half)
INST_QMM_W8A8_SPLITK_GS(f16, half, bf16, bfloat)

// Two split-K W4A8 GEMMs of one activation in one dispatch (Splash's `gguf_decode_fused_m*`): a
// threadgroup per column tile of either tensor, the first QMM_N / TN tiles the first's, the rest the
// second's (its N at QMM_N2, its own buffers 5-7 and output 8). Each tile is exactly the
// `affine_qmm_w4a8_splitk` tile of its tensor (same walk, sums and store), so either output is the
// bits of its own dispatch; the pair only shares the grid, so neither tensor's narrow grid leaves
// cores idle. Grid (N/TN + N2/TN, ⌈M/TM⌉), 32·KS threads.
template <typename T, typename S, int G, int TM, int TN, int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void affine_qmm_w4a8_splitk_pair(
    const device uchar* w [[buffer(0)]], const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]], const device uchar* scratch [[buffer(3)]],
    device T* y [[buffer(4)]], const device uchar* w2 [[buffer(5)]],
    const device S* scales2 [[buffer(6)]], const device S* biases2 [[buffer(7)]],
    device T* y2 [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    static_assert(TM == 16 || TM == 32, "TM: the bucket's 32-row tile or the small-M 16");
    static_assert(KS >= 2 && (KS & (KS - 1)) == 0, "KS: a power of two, at least 2");
    const int tiles1 = QMM_N / TN;
    const bool second = int(tgid.x) >= tiles1;
    const int N = second ? QMM_N2 : QMM_N;
    const device uchar* wt = second ? w2 : w;
    const device S* st = second ? scales2 : scales;
    const device S* bt = second ? biases2 : biases;
    device T* yt = second ? y2 : y;
    const int K = QMM_K, M = QMM_M, KG = K / G, KC = K / 64;
    constexpr bool short_rows = M < TM;
    const int MS = short_rows ? TM : M;
    using XA = tensor<device int8_t, Ext, tensor_inline>;
    using XB = tensor<device int4b_format, Ext, tensor_inline>;
    XA A((device int8_t*)scratch, Ext(K, MS));
    XB B((typename XB::data_handle_type)wt, Ext(K, N));
    const device float2* qa = (const device float2*)(scratch + int64_t(MS) * K);
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int row0 = int(tgid.y) * TM, col0 = (int(tgid.x) - (second ? tiles1 : 0)) * TN;
    auto sA0 = A.template slice<64, TM>(0, row0);
    auto sB0 = B.template slice<64, TN>(0, col0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (int c = int(sg); c < KC; c += KS) {
        auto sA = A.template slice<64, TM>(c * 64, row0);
        auto sB = affine_chunk_slice<TN, XB, Ext>(wt, c, col0, N, K);
        op.run(sA, sB, part);
        const int g = c * 64 / G;
        _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto idx = part.get_multidimensional_index(i);
                const int n = col0 + idx[0], m = row0 + idx[1];
                const float s = float(st[n * KG + g]);
                const float2 q = qa[int64_t(m) * KC + c];
                acc[i] = fma(float(part[i]) * q.x, s,
                             fma(fma(8.0f, s, float(bt[n * KG + g])), q.y, acc[i]));
            }
        }
    }
    threadgroup float red[(KS / 2) * TM * TN];
    for (int h = KS / 2; h >= 1; h /= 2) {
        if (int(sg) >= h && int(sg) < 2 * h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    red[((int(sg) - h) * TM + idx[1]) * TN + idx[0]] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    acc[i] += red[(int(sg) * TM + idx[1]) * TN + idx[0]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    auto out = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), T>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out[i] = T(acc[i]);
    }
    tensor<device T, Ext, tensor_inline> C(yt, Ext(N, M));
    if constexpr (short_rows) {
        auto mC = C.template slice<TN, dynamic_extent>(col0, row0);
        out.store(mC);
    } else {
        auto mC = C.template slice<TN, TM>(col0, row0);
        out.store(mC);
    }
}

template <typename T, typename S, int G, int TN, int NSG>
[[kernel]] void affine_gather_qmm_w4a8(
    const device uchar* w [[buffer(0)]], const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]], const device uchar* scratch [[buffer(3)]],
    device T* y [[buffer(4)]], const device uint32_t* indices [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint expert = indices[tgid.y * 32];
    if (expert >= uint(QMM_NUM_EXPERTS)) return;  // sentinel tile
    const size_t K = size_t(QMM_K), N = size_t(QMM_N);
    w += size_t(expert) * N * K / 2;
    scales += size_t(expert) * N * (K / G);
    biases += size_t(expert) * N * (K / G);
    if (indices[tgid.y * 32 + 16] >= uint(QMM_NUM_EXPERTS)) {  // the run ends in the first half
        qmm_w4a8_impl<T, S, G, 16, TN, NSG>(w, scales, biases, scratch, y, tgid * uint2(1, 2));
    } else {
        qmm_w4a8_impl<T, S, G, 32, TN, NSG>(w, scales, biases, scratch, y, tgid);
    }
}

// ─────────────────────────────────────────────────────────────────
// The MXFP4 grouped expert GEMM on the int8 lane (`scratchy_tensors::CodesFormat::Mxfp4`): the
// W4A8 GEMM's int8 activation rows (`affine_gather_w4a8_quant*`, unchanged) × the experts' E2M1
// codes doubled, which are exact int8 values ({0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}, `e2m1_x2`) but
// past int4's range, so each 64-input chunk's codes are decoded into a threadgroup tile first
// (the affine kernel reads its offset-8 codes straight as `int4b_format`). Two 32-deep int8
// matmuls a chunk, one an E8M0 group, each scaled by half its group's exponent; no bias:
//   y[m,n] = Σ_c a[m,c] · Σ_{h∈0,1} (2^(e[n,2c+h]-127) / 2) · (xq_{c,h} · 2·e2m1_{c,h}[n])
// Buffers as `affine_gather_qmm_w4a8` (biases[2] unbound): w[0] scales[1] scratch[3] y[4]
// indices[5].
// ─────────────────────────────────────────────────────────────────

// E2M1 code `c` (its low 4 bits) doubled, as an integer: magnitude 2·{0, .5, 1, 1.5, 2, 3, 4, 6}
// = {0, 1, 2, 3, 4, 6, 8, 12} (a byte each of one 64-bit constant), sign bit 3's.
inline int e2m1_x2(uint c) {
    const int v = int((0x0C08060403020100ul >> (8u * (c & 7u))) & 0xFFul);
    return (c & 8u) ? -v : v;
}

// Four codes (bits 0-15 of `w`, low nibble first) doubled, as int8s.
inline char4 e2m1_x2_4(uint w) {
    return char4(e2m1_x2(w), e2m1_x2(w >> 4), e2m1_x2(w >> 8), e2m1_x2(w >> 12));
}

// Split over K (`affine_qmm_w4a8_splitk`'s shape): KS simdgroups a threadgroup, each over every
// KS-th 64-chunk of the whole TM x TN tile, decoding its chunk into its OWN threadgroup tile (a
// simdgroup barrier, never a threadgroup one, between the decode and the multiply), the partial
// tiles summed pairwise through threadgroup memory at the end. A simdgroup's decode overlaps the
// others' multiplies, so the decode the int4 kernel has no need of hides inside a threadgroup:
// the grouped grid's few rows an expert leave a wide chip's cores a few dozen threadgroups each,
// too few for other threadgroups to hide a decode two threadgroup barriers a chunk serialize.
// A simdgroup loads its next chunk's codes and scales into registers while the chunk before
// multiplies, and stages each chunk's row scales (the E8M0 pair, the activation's) beside its
// codes, so neither the decode nor the epilogue waits on device memory. Grid (N/TN, M/32),
// 32·KS threads.
template <typename T, int TM, int TN, int KS>
METAL_FUNC void qmm_w4a8_mxfp4_splitk_impl(
    const device uchar* w, const device uint8_t* scales, const device uchar* scratch,
    device T* y, uint2 tgid, uint sg, uint lane, threadgroup int8_t* stages,
    threadgroup float2* wscales, threadgroup float* xscales) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    constexpr int G = 32;
    const int K = QMM_K, N = QMM_N, M = QMM_M, KG = K / G, KC = K / 64;
    static_assert(TN <= 32 && TM <= 32, "a lane a row's scales");
    wscales += int(sg) * TN;
    xscales += int(sg) * TM;
    using XA = tensor<device int8_t, Ext, tensor_inline>;
    using XS = tensor<threadgroup int8_t, Ext, tensor_inline>;
    threadgroup int8_t* stage = stages + int(sg) * TN * 64;
    XA A((device int8_t*)scratch, Ext(K, M));
    XS B(stage, Ext(64, TN));
    const device float2* qa = (const device float2*)(scratch + int64_t(M) * K);
    constexpr auto desc =
        matmul2d_descriptor(TM, TN, G, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int row0 = int(tgid.y) * TM, col0 = int(tgid.x) * TN;
    auto sA0 = A.template slice<G, TM>(0, row0);
    auto sB0 = B.template slice<G, TN>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    // Chunk c's loads: a lane's words of the TN rows of 32 bytes (eight words a row, the lanes
    // reading consecutive words), lane r's row's E8M0 pair (groups 2c, 2c+1) and its activation
    // row's chunk scale.
    constexpr int WPL = TN * 8 / 32;
    uint words[WPL];
    ushort exps = 0;
    float xs = 0.0f;
    auto fetch = [&](int c) {
        _Pragma("clang loop unroll(full)") for (int j = 0; j < WPL; ++j) {
            const int wi = int(lane) + 32 * j, r = wi / 8, q = wi % 8;
            words[j] = ((const device uint*)(w + int64_t(col0 + r) * (K / 2) + c * 32))[q];
        }
        if (int(lane) < TN) {
            exps = ((const device ushort*)(scales + (col0 + int(lane)) * KG))[c];
        }
        if (int(lane) < TM) xs = qa[int64_t(row0 + int(lane)) * KC + c].x;
    };
    if (int(sg) < KC) fetch(int(sg));
    for (int c = int(sg); c < KC; c += KS) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (int j = 0; j < WPL; ++j) {
            const int wi = int(lane) + 32 * j, r = wi / 8, q = wi % 8;
            ((threadgroup uint2*)(stage + r * 64 + q * 8))[0] = uint2(
                as_type<uint>(e2m1_x2_4(words[j])), as_type<uint>(e2m1_x2_4(words[j] >> 16)));
        }
        if (int(lane) < TN) {
            wscales[lane] = 0.5f * float2(e8m0_scale(uint8_t(exps)), e8m0_scale(uint8_t(exps >> 8)));
        }
        if (int(lane) < TM) xscales[lane] = xs;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (c + KS < KC) fetch(c + KS);
        _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) {
            auto sA = A.template slice<G, TM>(c * 64 + h * G, row0);
            auto sB = B.template slice<G, TN>(h * G, 0);
            op.run(sA, sB, part);
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    const auto idx = part.get_multidimensional_index(i);
                    const float2 ws = wscales[idx[0]];
                    acc[i] = fma(float(part[i]) * xscales[idx[1]], h == 0 ? ws.x : ws.y, acc[i]);
                }
            }
        }
    }
    // The partial tiles sum through the stages, once every simdgroup is past its last chunk.
    // Every simdgroup's tile has the one layout: element i of a lane is the same (n, m) in each.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)stages;
    for (int h = KS / 2; h >= 1; h /= 2) {
        if (int(sg) >= h && int(sg) < 2 * h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    red[((int(sg) - h) * TM + idx[1]) * TN + idx[0]] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < h) {
            _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    acc[i] += red[(int(sg) * TM + idx[1]) * TN + idx[0]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    auto out = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), T>();
    _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out[i] = T(acc[i]);
    }
    tensor<device T, Ext, tensor_inline> C(y, Ext(N, M));
    auto mC = C.template slice<TN, TM>(col0, row0);
    out.store(mC);
}

template <typename T, int TN, int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void mxfp4_gather_qmm_w4a8_splitk(
    const device uchar* w [[buffer(0)]], const device uint8_t* scales [[buffer(1)]],
    const device uchar* scratch [[buffer(3)]], device T* y [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    static_assert(KS >= 2 && (KS & (KS - 1)) == 0, "KS: a power of two, at least 2");
    const uint expert = indices[tgid.y * 32];
    if (expert >= uint(QMM_NUM_EXPERTS)) return;  // sentinel tile
    const size_t K = size_t(QMM_K), N = size_t(QMM_N);
    w += size_t(expert) * N * K / 2;
    scales += size_t(expert) * N * (K / 32);
    // The stages hold the partial tiles' reduction after the K loop: (KS / 2) of 32 x TN floats.
    static_assert(KS * TN * 64 == (KS / 2) * 32 * TN * 4, "the reduction fits the stages");
    threadgroup int8_t stages[KS * TN * 64];
    threadgroup float2 wscales[KS * TN];
    threadgroup float xscales[KS * 32];
    if (indices[tgid.y * 32 + 16] >= uint(QMM_NUM_EXPERTS)) {  // the run ends in the first half
        qmm_w4a8_mxfp4_splitk_impl<T, 16, TN, KS>(
            w, scales, scratch, y, tgid * uint2(1, 2), sg, lane, stages, wscales, xscales);
    } else {
        qmm_w4a8_mxfp4_splitk_impl<T, 32, TN, KS>(
            w, scales, scratch, y, tgid, sg, lane, stages, wscales, xscales);
    }
}

#define INST_MXFP4_GATHER_QMM_W4A8_SPLITK(act_tag, act_type, tn, ks)                           \
  SCRATCHY_KERNEL(mxfp4_gather_qmm_w4a8_splitk_##act_tag##_s_e8m0_gs_32_tn_##tn##_ks_##ks,      \
                  mxfp4_gather_qmm_w4a8_splitk<act_type, tn, ks>)
INST_MXFP4_GATHER_QMM_W4A8_SPLITK(bf16, bfloat, 32, 4)
INST_MXFP4_GATHER_QMM_W4A8_SPLITK(bf16, bfloat, 32, 8)
INST_MXFP4_GATHER_QMM_W4A8_SPLITK(f16, half, 32, 4)
INST_MXFP4_GATHER_QMM_W4A8_SPLITK(f16, half, 32, 8)


SCRATCHY_KERNEL(affine_w4a8_quant_bf16, affine_w4a8_quant<bfloat>)
SCRATCHY_KERNEL(affine_w4a8_quant_f16, affine_w4a8_quant<half>)
SCRATCHY_KERNEL(affine_gather_w4a8_quant_bf16, affine_gather_w4a8_quant<bfloat>)
SCRATCHY_KERNEL(affine_gather_w4a8_quant_f16, affine_gather_w4a8_quant<half>)

#define INST_QMM_W4A8(act_tag, act_type, scale_tag, scale_type, gs, tn, nsg)                   \
  SCRATCHY_KERNEL(affine_qmm_w4a8_##act_tag##_s_##scale_tag##_gs_##gs##_tn_##tn##_nsg_##nsg,    \
                  affine_qmm_w4a8<act_type, scale_type, gs, tn, nsg>)                          \
  SCRATCHY_KERNEL(affine_gather_qmm_w4a8_##act_tag##_s_##scale_tag##_gs_##gs##_tn_##tn##_nsg_##nsg, \
                  affine_gather_qmm_w4a8<act_type, scale_type, gs, tn, nsg>)

// 128 columns x 4 simdgroups where N allows it; 64 x 2 otherwise.
#define INST_QMM_W4A8_TILES(act_tag, act_type, scale_tag, scale_type, gs)                      \
    INST_QMM_W4A8(act_tag, act_type, scale_tag, scale_type, gs, 128, 4)                        \
    INST_QMM_W4A8(act_tag, act_type, scale_tag, scale_type, gs, 64, 2)

#define INST_QMM_W4A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, tn, ks)            \
  SCRATCHY_KERNEL(affine_qmm_w4a8_splitk_##act_tag##_s_##scale_tag##_gs_##gs##_tn_##tn##_ks_##ks, \
                  affine_qmm_w4a8_splitk<act_type, scale_type, gs, 32, tn, ks>)                 \
  SCRATCHY_KERNEL(affine_qmm_w4a8_splitk_pair_##act_tag##_s_##scale_tag##_gs_##gs##_tn_##tn##_ks_##ks, \
                  affine_qmm_w4a8_splitk_pair<act_type, scale_type, gs, 32, tn, ks>)

// The small-M step's 16-row tile (`W4a8Gemm::SmallM`).
#define INST_QMM_W4A8_SPLITK_TM16(act_tag, act_type, scale_tag, scale_type, gs, tn, ks)       \
  SCRATCHY_KERNEL(affine_qmm_w4a8_splitk_##act_tag##_s_##scale_tag##_gs_##gs##_tm_16_tn_##tn##_ks_##ks, \
                  affine_qmm_w4a8_splitk<act_type, scale_type, gs, 16, tn, ks>)                 \
  SCRATCHY_KERNEL(affine_qmm_w4a8_splitk_pair_##act_tag##_s_##scale_tag##_gs_##gs##_tm_16_tn_##tn##_ks_##ks, \
                  affine_qmm_w4a8_splitk_pair<act_type, scale_type, gs, 16, tn, ks>)

#define INST_QMM_W4A8_SPLITK_TILES(act_tag, act_type, scale_tag, scale_type, gs)               \
    INST_QMM_W4A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 32, 2) \
    INST_QMM_W4A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 32, 4) \
    INST_QMM_W4A8_SPLITK(act_tag, act_type, scale_tag, scale_type, gs, 32, 8) \
    INST_QMM_W4A8_SPLITK_TM16(act_tag, act_type, scale_tag, scale_type, gs, 32, 2) \
    INST_QMM_W4A8_SPLITK_TM16(act_tag, act_type, scale_tag, scale_type, gs, 32, 4) \
    INST_QMM_W4A8_SPLITK_TM16(act_tag, act_type, scale_tag, scale_type, gs, 32, 8)

#define INST_QMM_W4A8_GS(act_tag, act_type, scale_tag, scale_type)                             \
    INST_QMM_W4A8_TILES(act_tag, act_type, scale_tag, scale_type, 64)                          \
    INST_QMM_W4A8_TILES(act_tag, act_type, scale_tag, scale_type, 128)                         \
    INST_QMM_W4A8_SPLITK_TILES(act_tag, act_type, scale_tag, scale_type, 64)                   \
    INST_QMM_W4A8_SPLITK_TILES(act_tag, act_type, scale_tag, scale_type, 128)

INST_QMM_W4A8_GS(f16,  half,   f16,  half)
INST_QMM_W4A8_GS(f16,  half,   bf16, bfloat)
INST_QMM_W4A8_GS(bf16, bfloat, f16,  half)
INST_QMM_W4A8_GS(bf16, bfloat, bf16, bfloat)

// ── What each family of this library's kernels is (`build_declare.rs`) ──

SCRATCHY_DECLARE(affine_qmm_t_nax, kernel(PackedQmmTNax), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_t_nax_{act}_s_{scale}_gs_{group}_b_{bits}_alN_{aligned}_batch_{batch}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32),
                 bits: PackedBits(u32), aligned: bool, batch: u32)

SCRATCHY_DECLARE(affine_qmm_t_nax_producer, kernel(PackedQmmTNax), work(Computes),
                 seq_scope(AllRows),
                 symbol(affine_qmm_t_nax_producer_{act}_s_{scale}_gs_{group}_b_{bits}_alN_{aligned}_batch_{batch}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32),
                 bits: PackedBits(u32), aligned: bool, batch: u32)

SCRATCHY_DECLARE(affine_qmm_t_nax_dims, kernel(PackedQmmTNax), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_t_nax_dims_{act}_s_{scale}_gs_{group}_b_{bits}_alN_{aligned}_batch_{batch}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32),
                 bits: PackedBits(u32), aligned: bool, batch: u32)

// `<mode>_gather_qmm_t_nax`: every packed-code family's gathered qmm on NAX.
SCRATCHY_DECLARE(gather_qmm_t_nax, kernel(PackedGatherQmmTNax), work(Computes), seq_scope(AllRows),
                 symbol({mode}_gather_qmm_t_nax_{act}_s_{scale}_gs_{group}_b_{bits}_alN_{aligned}_batch_{batch}),
                 mode: CodesFormat, act: DequantDtype, scale: KernelScale,
                 group: PackedGroupSize(u32), bits: PackedBits(u32), aligned: bool, batch: u32)

// `<mode>_gather_qmm_t_nax_producer`: every packed-code family's gathered qmm on NAX.
SCRATCHY_DECLARE(gather_qmm_t_nax_producer, kernel(PackedGatherQmmTNax), work(Computes),
                 seq_scope(AllRows),
                 symbol({mode}_gather_qmm_t_nax_producer_{act}_s_{scale}_gs_{group}_b_{bits}_alN_{aligned}_batch_{batch}),
                 mode: CodesFormat, act: DequantDtype, scale: KernelScale,
                 group: PackedGroupSize(u32), bits: PackedBits(u32), aligned: bool, batch: u32)

// Affine qmm, untransposed weights, NAX.
SCRATCHY_DECLARE(affine_qmm_n_nax, kernel(PackedQmmTNax), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_n_nax_{act}_s_{scale}_gs_{group}_b_{bits}_batch_{batch}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32),
                 bits: PackedBits(u32), batch: u32)

// Affine qmm for a few rows.
SCRATCHY_DECLARE(affine_qmm_small_m, kernel(PackedQmmSmallM), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_small_m_{act}_s_{scale}_gs_{group}_b_{bits}_tm_{tm}_tn_{tn}_nsg_{nsg}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32),
                 bits: PackedBits(u32), tm: u32, tn: u32, nsg: u32)

// W4A8 qmm.
SCRATCHY_DECLARE(affine_qmm_w4a8, kernel(PackedQmmW4a8), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_w4a8_{act}_s_{scale}_gs_{group}_tn_{tn}_nsg_{nsg}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tn: u32,
                 nsg: u32)

// Gathered W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_qmm_w4a8, kernel(PackedGatherQmmW4a8), work(Computes),
                 seq_scope(AllRows),
                 symbol(affine_gather_qmm_w4a8_{act}_s_{scale}_gs_{group}_tn_{tn}_nsg_{nsg}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tn: u32,
                 nsg: u32)

// W4A8 qmm split over K, at a row tile.
SCRATCHY_DECLARE(affine_qmm_w4a8_splitk_tm, kernel(PackedQmmW4a8), work(Computes),
                 seq_scope(AllRows),
                 symbol(affine_qmm_w4a8_splitk_{act}_s_{scale}_gs_{group}_tm_{tm}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tm: u32,
                 tn: u32, ks: u32)

// W4A8 qmm split over K.
SCRATCHY_DECLARE(affine_qmm_w4a8_splitk, kernel(PackedQmmW4a8), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_w4a8_splitk_{act}_s_{scale}_gs_{group}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tn: u32,
                 ks: u32)

// W8A8 qmm split over K.
SCRATCHY_DECLARE(affine_qmm_w8a8_splitk, kernel(PackedQmmW8a8), work(Computes), seq_scope(AllRows),
                 symbol(affine_qmm_w8a8_splitk_{act}_s_{scale}_gs_{group}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tn: u32,
                 ks: u32)

// A pair of W4A8 qmms split over K, at a row tile.
SCRATCHY_DECLARE(affine_qmm_w4a8_splitk_pair_tm, kernel(PackedQmmW4a8), work(Computes),
                 seq_scope(AllRows),
                 symbol(affine_qmm_w4a8_splitk_pair_{act}_s_{scale}_gs_{group}_tm_{tm}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tm: u32,
                 tn: u32, ks: u32)

// A pair of W4A8 qmms split over K.
SCRATCHY_DECLARE(affine_qmm_w4a8_splitk_pair, kernel(PackedQmmW4a8), work(Computes),
                 seq_scope(AllRows),
                 symbol(affine_qmm_w4a8_splitk_pair_{act}_s_{scale}_gs_{group}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, scale: ScaleDtype, group: PackedGroupSize(u32), tn: u32,
                 ks: u32)

// MXFP4 gathered W4A8 qmm split over K.
SCRATCHY_DECLARE(mxfp4_gather_qmm_w4a8_splitk, kernel(PackedGatherQmmW4a8), work(Computes),
                 seq_scope(AllRows),
                 symbol(mxfp4_gather_qmm_w4a8_splitk_{act}_s_e8m0_gs_{group}_tn_{tn}_ks_{ks}),
                 act: DequantDtype, group: PackedGroupSize(u32), tn: u32, ks: u32)

// Quantize activations for a W4A8 qmm.
SCRATCHY_DECLARE(affine_w4a8_quant, kernel(PackedW4a8Quant), work(Computes), seq_scope(AllRows),
                 symbol(affine_w4a8_quant_{act}), act: DequantDtype)

// Quantize gathered activations for a W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_w4a8_quant, kernel(PackedGatherW4a8Quant), work(Computes),
                 seq_scope(AllRows), symbol(affine_gather_w4a8_quant_{act}), act: DequantDtype)

// Quantize gathered activations through `gelu` for a W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_w4a8_quant_gelu, kernel(PackedGatherW4a8ActQuant), work(Computes),
                 seq_scope(AllRows), symbol(affine_gather_w4a8_quant_gelu_{act}), act: DequantDtype)

// Quantize gathered activations through `relu2` for a W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_w4a8_quant_relu2, kernel(PackedGatherW4a8ActQuant), work(Computes),
                 seq_scope(AllRows), symbol(affine_gather_w4a8_quant_relu2_{act}),
                 act: DequantDtype)

// Quantize gathered activations through `silu` for a W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_w4a8_quant_silu, kernel(PackedGatherW4a8ActQuant), work(Computes),
                 seq_scope(AllRows), symbol(affine_gather_w4a8_quant_silu_{act}), act: DequantDtype)

// Quantize gathered activations through `swiglu_oai` for a W4A8 qmm.
SCRATCHY_DECLARE(affine_gather_w4a8_quant_swiglu_oai, kernel(PackedGatherW4a8ActQuant),
                 work(Computes), seq_scope(AllRows),
                 symbol(affine_gather_w4a8_quant_swiglu_oai_{act}), act: DequantDtype)

// Dense GEMM on NAX.
SCRATCHY_DECLARE(gemm_nax_bf16_dense, symbol(gemm_nax_bf16_dense))
