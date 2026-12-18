// SPDX-License-Identifier: Apache-2.0
//
// The group-tiled attention on the simdgroup MMA: a prefill-shaped bucket's attention of a class
// whose values are narrower than its keys (`attention_group_tiles.h`), a kv head's group of query
// heads tiled at once, which then read each cached row once for the group.
//
// A kv head's: over a sequence's `rows x GROUP` queries of its group's heads (row-major, a row's
// heads consecutive, as in `q` and `out`), each ROW lanes against the kv head's cached rows, its
// output the softmax-weighted value lanes of the rows. This kernel is the steel wide
// paged attention's FA-2 (`attention_steel_paged_wide`) over those queries: a threadgroup takes
// BLOCKS blocks of BLOCK_ROWS of them, a block VALUES / WARP_LANES warps; warp `wn` of a block
// scores page group `wn` of a step (KEYS cached rows) over the whole query, the block's scores
// cross its warps through threadgroup memory once a step, and each warp applies the online
// softmax and accumulates its WARP_LANES-lane slice of the output. A query fragment loads from
// the threadgroup's queries, staged once in threadgroup memory where they fit (else from `q`); a
// cached key row's loads straight from the K store, whose rows are whole (ROW lanes); a value
// row's from the V store, or the key row's leading lanes (VALUES_IN_KEYS). The heads of a row
// share its keys and its causal limit; a query attends to the cached rows up to its row's
// position. It reads the rows as stored: a step reading a span block runs the decode attention
// (`attention_via_cache_v2`), which re-ropes it.
//
// Bindings: buffer(0) = out [rows, HEADS * VALUES], buffer(1) = q [rows, HEADS * ROW],
// buffer(2) = seq_used_k, buffer(3) = block_table, buffer(4) = the K store's chunk table,
// buffer(5) = cu_seqlens_q, buffer(6) = the V store's chunk table (unbound under VALUES_IN_KEYS),
// buffer(7) = the log-sum-exps [rows, HEADS] f32 (PREFIX only).
// Dispatch: threadgroups (ceil(rows * GROUP / (BLOCK_ROWS * BLOCKS)), KV_HEADS, seqs), threads
// (32 * BLOCKS * VALUES / WARP_LANES, 1, 1); threadgroups past a sequence's queries return.

#include <metal_stdlib>
#include "baked.h"
#include "attention_group_tiles.h"
#include "mlx_steel_attn/attn.h"
#include "mlx_steel_attn/attn_ops.h"

using namespace metal;

// The tile's shape is `GroupTiles::new`'s, its numbers these slots. Unset (another kernel's
// compile of this file): one fragment each, never dispatched.
constant constexpr uint GT_TILE_FRAG = GT_FRAGMENT_SET ? GT_FRAGMENT : 8u;
constant constexpr uint GT_TILE_ROWS = GT_BLOCK_ROWS_SET ? GT_BLOCK_ROWS : GT_TILE_FRAG;
constant constexpr uint GT_TILE_LANES = GT_WARP_LANES_SET ? GT_WARP_LANES : GT_TILE_FRAG;
constant constexpr uint GT_TILE_KEYS = GT_KEYS_SET ? GT_KEYS : GT_TILE_FRAG;

template <typename T>
[[kernel, max_total_threads_per_threadgroup(GT_TILE_THREADS)]]
void attention_group_tiles(
    device       T*        out          [[buffer(0)]],
    device const T*        q            [[buffer(1)]],
    device const uint*     seq_used_k   [[buffer(2)]],
    device const uint*     block_table  [[buffer(3)]],
    device const uint64_t* k_cache      [[buffer(4)]],
    device const uint*     cu_seqlens_q [[buffer(5)]],
    device const uint64_t* v_cache      [[buffer(6)]],
    device       float*    lse          [[buffer(7)]],
    uint  simd_lane_id  [[thread_index_in_simdgroup]],
    uint  simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid           [[threadgroup_position_in_grid]])
{
    using namespace mlx::steel;
    typedef float AccumType;
    constexpr short kU = short(GT_TILE_FRAG);
    constexpr short ROWS = short(GT_TILE_ROWS);
    constexpr int TQ = ROWS / kU;
    constexpr int WM = int(GT_TILE_BLOCKS);
    constexpr int BQ = WM * ROWS;
    constexpr int WN = int(GT_TILE_WN);
    constexpr int DW = int(GT_TILE_LANES);
    constexpr int TDW = DW / kU;
    constexpr int KQ = int(GT_TILE_KEYS);     // a step's page group a warp, and a K-tile
    constexpr short TK = KQ / kU;
    constexpr int QK_FRAGS = int(GT_ROW) / kU;
    constexpr int ld_out = int(GT_VALUES);
    constexpr int ld_row = int(GT_ROW);
    constexpr int ld_v = int(GT_VALUE_ROW);

    const uint seq = tid.z;
    const uint kv = tid.y;
    const uint seq_start = cu_seqlens_q[seq];
    const uint new_q = cu_seqlens_q[seq + 1u] - seq_start;
    const uint prefix = seq_used_k[seq] - new_q;
    // PREFIX: the cached rows before the step's own, all before every query's position.
    const uint kv_len = GT_PREFIX_ON ? prefix : seq_used_k[seq];
    const uint queries = new_q * GT_GROUP;
    const uint item0 = tid.x * uint(BQ);
    if (item0 >= queries) {
        return;
    }
    const uint tile_items = min(uint(BQ), queries - item0);
    // A prefix of no key weighs nothing: its log-sum-exp is -inf, and its lanes are left unwritten
    // — the own rows' attention seeds nothing from a row whose log-sum-exp is -inf.
    if (GT_PREFIX_ON && kv_len == 0u) {
        for (uint i = simd_group_id * 32u + simd_lane_id; i < tile_items; i += GT_TILE_THREADS) {
            lse[group_tiles_item(seq_start, kv, item0 + i)] = -INFINITY;
        }
        return;
    }

    using MMAFrag_acc_t = BaseMMAFrag<AccumType, kU, kU>;
    using otile_t = MMATile<AccumType, TQ, TDW, MMAFrag_acc_t>;
    using stile_t = MMATile<AccumType, TQ, TK, MMAFrag_acc_t>;

    const short rb = short(simd_group_id / uint(WN));
    const short wn = short(simd_group_id % uint(WN));
    const short tm = ROWS * rb;
    const short lim_rows = short(int(tile_items) - int(tm));
    // A block past the tile's queries still meets every step: it reads the tile's first queries
    // and stores nothing. A block's queries are consecutive rows of `q` (`GroupTiles::new`).
    const uint load_item = group_tiles_item(seq_start, kv, item0 + (lim_rows > 0 ? uint(tm) : 0u));
    device const T* qh = q + load_item * GT_ROW;

    const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;

    constexpr short kRowsPT = otile_t::kRowsPerThread;
    AccumType max_score[kRowsPT];
    AccumType sum_score[kRowsPT] = {0};
    for (short i = 0; i < kRowsPT; ++i) {
        max_score[i] = Limits<AccumType>::finite_min;
    }
    otile_t Otile;
    Otile.clear();

    // Positions: a query's is its row's, `prefix + item / GROUP`.
    const int pos_block = int(prefix + (item0 + uint(tm)) / GT_GROUP);
    const int pos_last = int(prefix + (item0 + tile_items - 1u) / GT_GROUP);
    const int kv_tiles = int((kv_len + uint(KQ) - 1u) / uint(KQ));
    const int kb_lim = min((pos_last + KQ) / KQ, kv_tiles);
    const int num_pages = int((kv_len + GT_BLOCK_SIZE - 1u) / GT_BLOCK_SIZE);
    device const uint* blocks = block_table + seq * GT_MAX_BLOCKS;
    const AccumType scale2 = AccumType(GT_SCALE) * AccumType(M_LOG2E_F);

    auto rows_at = [&](int key) -> device const T* {
        return group_tiles_rows_at<T, GT_ROW>(k_cache, blocks, num_pages, key, kv);
    };
    device const uint64_t* v_store = GT_KEY_VALUES ? k_cache : v_cache;
    auto values_at = [&](int key) -> device const T* {
        return group_tiles_rows_at<T, GT_VALUE_ROW>(v_store, blocks, num_pages, key, kv);
    };

    // A block's scores of a step, lane by lane (lane-preserving, as the wide kernel's), a buffer
    // a step parity where two fit beside the staged queries.
    constexpr int kSPerLane = stile_t::kElemsPerTile;
    constexpr int kPart = 32 * kSPerLane;
    constexpr int kSBytes = WM * WN * kPart * int(sizeof(AccumType));
    // The threadgroup's queries, staged in threadgroup memory once where they fit beside one
    // step's scores: every warp of a block reads the whole of its block's queries every step,
    // from there rather than from device memory. Else each warp reads them from `q`.
    constexpr int kQElems = WM * ROWS * int(GT_ROW);
    constexpr bool QS = kQElems * int(sizeof(T)) + kSBytes <= int(GT_TG_BYTES);
    constexpr int kQBytes = QS ? kQElems * int(sizeof(T)) : 0;
    threadgroup T qs[QS ? kQElems : 1];
    threadgroup T* qblk = qs + int(rb) * ROWS * int(GT_ROW);
    if (QS) {
        const int valid = lim_rows > 0 ? min(int(lim_rows), int(ROWS))
                                       : min(int(tile_items), int(ROWS));
        for (int idx = int(wn) * 32 + int(simd_lane_id); idx < ROWS * int(GT_ROW);
             idx += WN * 32) {
            const int r = min(idx / int(GT_ROW), valid - 1);
            const int e = idx % int(GT_ROW);
            qblk[idx] = qh[r * ld_row + e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // S = Q K^T of page group `g` over the whole query, against the rows' whole width.
    auto do_qk_group = [&](int g, thread stile_t& Sg) {
        const short klim = short(clamp(int(kv_len) - g * KQ, 0, KQ));
        const short rows = max(min(lim_rows, ROWS), short(1));
        device const T* kg = rows_at(g * KQ);
        STEEL_PRAGMA_UNROLL
        for (short dd = 0; dd < QK_FRAGS; dd++) {
            MMATile<AccumType, TQ, 1> Qt;
            MMATile<AccumType, 1, TK> Kt;
            device const T* qsrc = qh + dd * kU + int(sm) * ld_row + int(sn);
            if (QS) {
                Qt.template load<T, 1, 1, int(GT_ROW), 1>(
                    qblk + dd * kU + int(sm) * int(GT_ROW) + int(sn));
            } else if (rows == ROWS) {
                Qt.template load<T, 1, 1>(qsrc, ld_row);
            } else {
                Qt.template load_safe<T, 1, 1>(qsrc, ld_row, short2(kU, short(rows - sm)));
            }
            device const T* ksrc = kg + dd * kU + int(sm);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TK; j++) {
                const short k0 = j * kU;
                device const T* src = ksrc + int(k0 + sn) * ld_row;
                if (k0 + kU <= klim) {
                    MMAFrag_acc_t::load(Kt.frag_at(0, j), src, Int<1>{}, ld_row);
                } else {
                    MMAFrag_acc_t::load_safe(
                        Kt.frag_at(0, j), src, Int<1>{}, ld_row, short(kU),
                        short(klim - k0 - sn), 0, 0);
                }
            }
            tile_matmad(Sg, Qt, Kt, Sg);
        }
    };

    auto scale_and_mask = [&](int kb, thread stile_t& S) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < stile_t::kElemsPerTile; i++) {
            S.elems()[i] *= scale2;
        }
        const int key0 = kb * KQ;
        if (key0 + KQ > int(kv_len) || key0 + KQ - 1 > pos_block) {
            constexpr auto neg_inf = Limits<AccumType>::finite_min;
            STEEL_PRAGMA_UNROLL
            for (short iq = 0; iq < TQ; iq++) {
                const int pos = int(prefix + (item0 + uint(tm + sm + iq * kU)) / GT_GROUP);
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < TK; ik++) {
                    thread auto& fg = S.frag_at(iq, ik);
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
                        const int c = key0 + ik * kU + sn + jj;
                        fg[jj] = (c >= int(kv_len) || c > pos) ? neg_inf : fg[jj];
                    }
                }
            }
        }
    };

    auto softmax_update = [&](thread stile_t& S) {
        AccumType new_max[kRowsPT];
        AccumType factor[kRowsPT];
        for (short i = 0; i < kRowsPT; ++i) {
            new_max[i] = max_score[i];
        }
        S.template row_reduce<MaxOp>(new_max);
        S.template row_bin_op<ExpSubOp>(new_max);
        for (short i = 0; i < kRowsPT; ++i) {
            factor[i] = fast::exp2(max_score[i] - new_max[i]);
            max_score[i] = new_max[i];
            sum_score[i] = sum_score[i] * factor[i];
        }
        S.template row_reduce<SumOp>(sum_score);
        Otile.template row_bin_op<MulOp>(factor);
    };

    // O += P V over K-tile `kb`: this warp's value lanes of its rows.
    auto do_pv = [&](int kb, thread stile_t& S) {
        const int key0 = kb * KQ;
        device const T* kg = values_at(key0);
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TDW; id++) {
            const int lane = int(wn) * DW + id * kU;
            device const T* vp = kg + lane + int(sn);
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++) {
                const int k_abs = key0 + ik * kU;
                typename MMAFrag_acc_t::frag_type Vf;
                device const T* vsrc = vp + int(ik * kU + sm) * ld_v;
                if (k_abs + kU <= int(kv_len)) {
                    MMAFrag_acc_t::load(Vf, vsrc, ld_v, Int<1>{});
                } else {
                    MMAFrag_acc_t::load_safe(
                        Vf, vsrc, ld_v, Int<1>{},
                        short(clamp(int(kv_len) - k_abs - sm, 0, int(kU))), short(kU), 0, 0);
                }
                STEEL_PRAGMA_UNROLL
                for (short iq = 0; iq < TQ; iq++) {
                    MMAFrag_acc_t::mma(
                        Otile.frag_at(iq, id), S.frag_at(iq, ik), Vf, Otile.frag_at(iq, id));
                }
            }
        }
    };

    constexpr int kBufs = 2 * kSBytes + kQBytes <= int(GT_TG_BYTES) ? 2 : 1;
    threadgroup AccumType sx[kBufs * WM * WN * kPart];

    for (int kb0 = 0; kb0 < kb_lim; kb0 += WN) {
        const int g = kb0 + wn;
        stile_t Sg;
        Sg.clear();
        if (g < kb_lim) {
            do_qk_group(g, Sg);
        }
        threadgroup AccumType* part = sx + (kb0 / WN % kBufs) * (WM * WN * kPart);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kSPerLane; i++) {
            part[(simd_group_id * kSPerLane + i) * 32 + simd_lane_id] = Sg.elems()[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < WN; t++) {
            const int kb = kb0 + t;
            if (kb >= kb_lim) {
                break;
            }
            stile_t S;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kSPerLane; i++) {
                S.elems()[i] = part[((rb * WN + t) * kSPerLane + i) * 32 + simd_lane_id];
            }
            scale_and_mask(kb, S);
            softmax_update(S);
            do_pv(kb, S);
        }
        if (kBufs == 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Every row has a key here: the prefix's rows all precede it, else its own row does.
    AccumType rcp[kRowsPT];
    for (short i = 0; i < kRowsPT; ++i) {
        rcp[i] = 1.f / sum_score[i];
    }
    Otile.template row_bin_op<MulOp>(rcp);
    if (lim_rows <= 0) {
        return;
    }
    if (GT_PREFIX_ON && wn == 0 && sn == 0) {
        for (short i = 0; i < kRowsPT; ++i) {
            const int r = int(sm) + i * kU;
            if (r < lim_rows) {
                lse[load_item + uint(r)] = (max_score[i] + log2(sum_score[i])) * M_LN2_F;
            }
        }
    }
    device T* o = out + load_item * GT_VALUES
        + uint(wn) * uint(DW) + uint(sm) * GT_VALUES + uint(sn);
    if (lim_rows < ROWS) {
        const short2 dims = short2(short(DW) - sn, lim_rows - sm);
        if (dims.x <= 0 || dims.y <= 0) {
            return;
        }
        Otile.template store_safe<T, 1, 1>(o, ld_out, dims);
    } else {
        Otile.template store<T, 1, 1>(o, ld_out);
    }
}

SCRATCHY_KERNEL(attention_group_tiles_f16, attention_group_tiles<half>)
SCRATCHY_KERNEL(attention_group_tiles_bf16, attention_group_tiles<bfloat>)
