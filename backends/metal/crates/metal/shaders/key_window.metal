// SPDX-License-Identifier: Apache-2.0
//
// A key-window attention: the attention whose values are each key row's leading lanes
// (`Values::KeyLeading`), a kv head's key row its group of query heads share. The score of a head
// over a cached row is its query · the whole row (ROW lanes), its value the row's leading VALUES
// lanes. Its kernels: the
// row-parallel attention (`key_window_attend`, partitioned with its merge where a sequence's
// cached rows split), the tiled one of a prefill-shaped bucket (`key_window_attend_tiles`;
// the matrix unit's in `key_window_nax.metal`), and the prologue of the step's own rows' attention
// through their decompressions (`key_window_own_rows`).
//
// The paged pool's K store holds a row at its token's slot of its kv head; there is no V store. A
// block is KV_HEADS heads' `BLOCK_SIZE` rows each; the K store binding is the layer's chunk
// table (a physical block derefs `table[block / BLOCKS_PER_CHUNK]`, then block
// `block % BLOCKS_PER_CHUNK` of it; BLOCKS_PER_CHUNK 0: one base).
//
// Constants (compiled in; `KeyWindowConstants`), every kernel's the same slots:
//   0 = HEADS       query heads
//   1 = VALUES      a key row's leading lanes that are its values
//   2 = ROW         a key row's lanes, and a query head's
//   3 = UNROTATED   the own-rows kernel's: a decompressed key head's lanes before its rot window
//   4 = BLOCK_SIZE  rows per paged block (with 5, 6 and 23: the cache's)
//   5 = MAX_BLOCKS  the block table's row stride
//   6 = BLOCKS_PER_CHUNK
//   7 = SCALE       the softmax scale
//   8 = HEADS_PER_TG  query heads an attention threadgroup serves
//   9 = SIMDGROUPS  an attention threadgroup's simdgroups
//  10 = PARTS       the partitions an attention splits each sequence's cached
//                   rows into (unset: one, no merge pass)
//  11 = PARTIAL     a partial's elements: its max, its sum, then its VALUES lanes
//  12 = MERGE_THREADS  a merge threadgroup's threads
//  13 = ROW_THREADS the own-rows kernel's threads
//  14 = ROT_DIM     the row kernel's rope on read: its rot window's width (with 15, 25 and 26,
//                   the pairing `rope_pairs.h` takes); unset, the rows are read as stored. The
//                   own-rows kernel's rot window, which it rotates in a row stored unrotated
//  15 = PAIR_OFF
//  16 = WARP_LANES  the tiled attention's: the value lanes of a warp's output
//  17 = KEYS        the tiled attention's: the cached rows a warp scores a step
//  18 = BLOCKS      the tiled attention's: the query blocks of a threadgroup
//  19 = FRAGMENT    the tiled attention's: the edge of its unit's fragment
//  20 = BLOCK_ROWS  the tiled attention's: the queries of a block
//  21 = SLICE       the matrix unit's tiled attention's: the lanes of one P @ V op
//  22 = TG_BYTES    the tiled attention's: a threadgroup's memory
//  23 = BLOCK_MASK  a block-table entry's block index bits (a slot-mapping entry's slot bits)
//  24 = PREFIX      the attentions attend to each sequence's cached prefix alone
//                   (its rows before the step's own) and write each (row, head)'s
//                   log-sum-exp of its scaled scores (natural log; -inf over no
//                   key, whose output lanes are 0). Unset: every row up to the
//                   query's own, no log-sum-exp.
//  25 = ROT_AT      the rot window's first lane (unset: 0)
//  26 = PAIR_STEP   the pairing's step (unset: 1, the halves)
//  27 = KV_HEADS    kv heads, each serving HEADS / KV_HEADS consecutive query heads

#include <metal_stdlib>
#include "baked.h"
#include "key_window.h"
#include "rope_pairs.h"
#include "mlx_steel_attn/attn.h"
#include "mlx_steel_attn/attn_ops.h"

using namespace metal;

// ── Row-parallel attention ──────────────────────────────────────────────────
// buffer(0) = out [rows, HEADS * VALUES], buffer(1) = q [rows, HEADS * ROW] (rotated),
// buffer(2) = seq_used_k [seqs], buffer(3) = block_table [seqs, MAX_BLOCKS], buffer(4) = the
// layer's K chunk table, buffer(5) = cu_seqlens_q [seqs + 1], buffer(6) = the partials
// (PARTS > 1): per row, head and partition, its softmax max, its sum, then its VALUES weighted
// lanes, all f32. buffer(7) = the log-sum-exps [rows, HEADS] f32 (PREFIX, one partition).
// buffer(8) = cos_sin [positions, ROT_DIM] (ROT_DIM set): a span block's rows are re-roped at
// their own positions as they are read.
//
// Row `t` of sequence `s` attends to the first `seq_used_k[s] - (cu[s + 1] - 1 - t)` cached rows
// of `s`: its own position and every one before it; under PREFIX, the first
// `seq_used_k[s] - (cu[s + 1] - cu[s])`. A head's score over a cached row is its query · the
// row, scaled by SCALE.
//
// Dispatch: threadgroups (rows, HEADS / HEADS_PER_TG, PARTS), threads (32 * SIMDGROUPS, 1, 1).
// Partition `p` takes a contiguous `1 / PARTS` of the row's cached rows, its simdgroups every
// SIMDGROUPS-th of them; lane `l` holds lanes `l + 32 j` of a cached row and of each served
// head's query. Its simdgroups' online softmaxes merge in threadgroup memory, a head at a time:
// into `out` when there is one partition, else into the partials `key_window_attend_merge`
// combines. Fewer simdgroups leave each thread more registers for its heads.
constant constexpr uint KW_SG = KW_SIMDGROUPS_SET ? KW_SIMDGROUPS : 1u;
constant constexpr uint KW_ELEMS = (KW_ROW + 31u) / 32u;
constant constexpr uint KW_HPT = KW_HEADS_PER_TG_SET ? KW_HEADS_PER_TG : 1u;
constant constexpr uint KW_NPARTS = KW_PARTS_SET ? KW_PARTS : 1u;
// A partial: its max, its sum, then its value lanes.
constant constexpr uint KW_PARTIAL = KW_PARTIAL_STRIDE;
static_assert(!KW_PARTS_SET || KW_PARTIAL >= KW_VALUES + 2u,
              "a key-window partial holds its max, its sum and its value lanes");
static_assert(KW_GROUP % KW_HPT == 0, "a threadgroup's heads lie in one kv head's group");

template <typename T>
[[kernel]] void key_window_attend(
    device       T*        out          [[buffer(0)]],
    device const T*        q            [[buffer(1)]],
    device const uint*     seq_used_k   [[buffer(2)]],
    device const uint*     block_table  [[buffer(3)]],
    device const uint64_t* k_cache      [[buffer(4)]],
    device const uint*     cu_seqlens_q [[buffer(5)]],
    device       float*    partials     [[buffer(6)]],
    device       float*    lse          [[buffer(7)]],
    device const T*        cos_sin      [[buffer(8)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    const uint head0 = tg.y * KW_HPT;
    // Its heads' kv head: a threadgroup's heads lie in one group.
    const uint kv = head0 / KW_GROUP;
    const uint part = tg.z;
    uint seq = 0;
    while (cu_seqlens_q[seq + 1u] <= row) {
        ++seq;
    }
    const uint kv_len = KW_PREFIX_ON
        ? seq_used_k[seq] - (cu_seqlens_q[seq + 1u] - cu_seqlens_q[seq])
        : seq_used_k[seq] - (cu_seqlens_q[seq + 1u] - 1u - row);
    const uint span = (kv_len + KW_NPARTS - 1u) / KW_NPARTS;
    const uint first = part * span;
    const uint last = min(first + span, kv_len);
    device const uint* blocks = block_table + seq * KW_MAX_BLOCKS;

    float qr[KW_HPT * KW_ELEMS];
    float o[KW_HPT * KW_ELEMS];
    float m[KW_HPT];
    float l[KW_HPT];
    for (uint h = 0; h < KW_HPT; ++h) {
        const uint head = head0 + h;
        for (uint j = 0; j < KW_ELEMS; ++j) {
            const uint e = lane + 32u * j;
            const float v = e < KW_ROW ? float(q[(row * KW_HEADS + head) * KW_ROW + e]) : 0.0f;
            qr[h * KW_ELEMS + j] = KW_SCALE * v;
            o[h * KW_ELEMS + j] = 0.0f;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
    }

    float k[KW_ELEMS];
    for (uint pos = first + sg; pos < last; pos += KW_SG) {
        const uint entry = blocks[pos / KW_BLOCK_SIZE];
        device const T* k_row =
            key_window_block_rows<T>(k_cache, entry, kv) + (pos % KW_BLOCK_SIZE) * KW_ROW;
        // A span block holds its rows unrotated: each lane of the rot window is its pair rotated
        // at the row's own position, as its writer would have stored it. The flag is the
        // simdgroup's (one cached row), so the plain read is its own loop.
        if (KW_ROPE_ON_READ && (entry & ~KW_BLOCK_MASK) != 0u) {
            device const T* cs = cos_sin + pos * KW_ROT_DIM;
            for (uint j = 0; j < KW_ELEMS; ++j) {
                const uint e = lane + 32u * j;
                k[j] = e < KW_ROW ? rope_lane<T>(k_row, e, KW_ROT_AT, KW_ROT_DIM / 2u,
                                                 KW_PAIR_STEP, KW_PAIR_OFF, cs)
                                  : 0.0f;
            }
        } else {
            for (uint j = 0; j < KW_ELEMS; ++j) {
                const uint e = lane + 32u * j;
                k[j] = e < KW_ROW ? float(k_row[e]) : 0.0f;
            }
        }
        for (uint h = 0; h < KW_HPT; ++h) {
            float s = 0.0f;
            for (uint j = 0; j < KW_ELEMS; ++j) {
                s += qr[h * KW_ELEMS + j] * k[j];
            }
            s = simd_sum(s);
            const float m_new = max(m[h], s);
            const float factor = exp(m[h] - m_new);
            const float p = exp(s - m_new);
            l[h] = l[h] * factor + p;
            for (uint j = 0; j < KW_ELEMS; ++j) {
                const bool value_lane = lane + 32u * j < KW_VALUES;
                o[h * KW_ELEMS + j] = o[h * KW_ELEMS + j] * factor + (value_lane ? p * k[j] : 0.0f);
            }
            m[h] = m_new;
        }
    }

    // Merge the simdgroups' softmaxes, a head at a time: each simdgroup's max, sum and value
    // lanes into threadgroup memory, then each output lane summed over them, rescaled to the
    // head's max.
    threadgroup float tg_m[KW_HPT * KW_SG];
    threadgroup float tg_l[KW_HPT * KW_SG];
    threadgroup float tg_o[KW_SG * KW_VALUES];
    if (lane == 0) {
        for (uint h = 0; h < KW_HPT; ++h) {
            tg_m[h * KW_SG + sg] = m[h];
            tg_l[h * KW_SG + sg] = l[h];
        }
    }
    const uint tid = sg * 32u + lane;
    for (uint h = 0; h < KW_HPT; ++h) {
        for (uint j = 0; j < KW_ELEMS; ++j) {
            const uint e = lane + 32u * j;
            if (e < KW_VALUES) {
                tg_o[sg * KW_VALUES + e] = o[h * KW_ELEMS + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_all = -INFINITY;
        for (uint s = 0; s < KW_SG; ++s) {
            m_all = max(m_all, tg_m[h * KW_SG + s]);
        }
        float l_all = 0.0f;
        for (uint s = 0; s < KW_SG; ++s) {
            const float ms = tg_m[h * KW_SG + s];
            l_all += ms == -INFINITY ? 0.0f : tg_l[h * KW_SG + s] * exp(ms - m_all);
        }
        const uint head = head0 + h;
        device float* partial = partials + ((row * KW_HEADS + head) * KW_NPARTS + part) * KW_PARTIAL;
        if (KW_NPARTS > 1u && tid == 0) {
            partial[0] = m_all;
            partial[1] = l_all;
        }
        if (KW_PREFIX_ON && KW_NPARTS == 1u && tid == 0) {
            lse[row * KW_HEADS + head] = l_all > 0.0f ? m_all + log(l_all) : -INFINITY;
        }
        // A prefix of no key weighs nothing: its lanes are 0.
        const float rcp = KW_PREFIX_ON && l_all == 0.0f ? 0.0f : 1.0f / l_all;
        for (uint e = tid; e < KW_VALUES; e += 32u * KW_SG) {
            float acc = 0.0f;
            for (uint s = 0; s < KW_SG; ++s) {
                const float ms = tg_m[h * KW_SG + s];
                acc += ms == -INFINITY ? 0.0f : tg_o[s * KW_VALUES + e] * exp(ms - m_all);
            }
            if (KW_NPARTS > 1u) {
                partial[2u + e] = acc;
            } else {
                out[(row * KW_HEADS + head) * KW_VALUES + e] = T(acc * rcp);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ── Tiled attention (a matmul-band bucket) ──────────────────────────────────
// A kv head's: over a sequence's `rows x GROUP` queries of its group's heads (row-major, a row's
// heads consecutive, as in `q` and `out`), each ROW lanes against the kv head's cached rows, its
// output the softmax-weighted value lanes of the rows. This kernel is the steel wide
// paged attention's FA-2 (`attention_steel_paged_wide`) over those queries: a threadgroup takes
// BLOCKS blocks of BLOCK_ROWS of them, a block VALUES / WARP_LANES warps; warp `wn` of a block
// scores page group `wn` of a step (KEYS cached rows) over the whole query, the block's scores
// cross its warps through threadgroup memory once a step, and each warp applies the online
// softmax and accumulates its WARP_LANES-lane slice of the output. A query fragment loads from
// the threadgroup's queries, staged once in threadgroup memory where they fit (else from `q`); a
// cached row's loads straight from the K store, whose rows are whole (ROW lanes); the values are
// those rows' leading lanes. The heads of a row share its keys and its causal limit; a query
// attends to the cached rows up to its row's position. It reads the rows as stored: a step
// reading a span block runs the row-parallel attention, which re-ropes it.
//
// Bindings as `key_window_attend`'s, less the partials (buffer(6)) and the rotary table
// (buffer(8)); PREFIX as `key_window_attend`'s, its log-sum-exps at buffer(7).
// Dispatch: threadgroups (ceil(rows * GROUP / (BLOCK_ROWS * BLOCKS)), KV_HEADS, seqs), threads
// (32 * BLOCKS * VALUES / WARP_LANES, 1, 1); threadgroups past a sequence's queries return.
// The tile's shape is `KeyWindowTiles::new`'s, its numbers these slots. Unset (another kernel's
// compile of this file): one fragment each, never dispatched.
constant constexpr uint KW_TILE_FRAG = KW_FRAGMENT_SET ? KW_FRAGMENT : 8u;
constant constexpr uint KW_TILE_ROWS = KW_BLOCK_ROWS_SET ? KW_BLOCK_ROWS : KW_TILE_FRAG;
constant constexpr uint KW_TILE_LANES = KW_WARP_LANES_SET ? KW_WARP_LANES : KW_TILE_FRAG;
constant constexpr uint KW_TILE_KEYS = KW_KEYS_SET ? KW_KEYS : KW_TILE_FRAG;

template <typename T>
[[kernel, max_total_threads_per_threadgroup(KW_TILE_THREADS)]]
void key_window_attend_tiles(
    device       T*        out          [[buffer(0)]],
    device const T*        q            [[buffer(1)]],
    device const uint*     seq_used_k   [[buffer(2)]],
    device const uint*     block_table  [[buffer(3)]],
    device const uint64_t* k_cache      [[buffer(4)]],
    device const uint*     cu_seqlens_q [[buffer(5)]],
    device       float*    lse          [[buffer(7)]],
    uint  simd_lane_id  [[thread_index_in_simdgroup]],
    uint  simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid           [[threadgroup_position_in_grid]])
{
    using namespace mlx::steel;
    typedef float AccumType;
    constexpr short kU = short(KW_TILE_FRAG);
    constexpr short ROWS = short(KW_TILE_ROWS);
    constexpr int TQ = ROWS / kU;
    constexpr int WM = int(KW_TILE_BLOCKS);
    constexpr int BQ = WM * ROWS;
    constexpr int WN = int(KW_TILE_WN);
    constexpr int DW = int(KW_TILE_LANES);
    constexpr int TDW = DW / kU;
    constexpr int KQ = int(KW_TILE_KEYS);     // a step's page group a warp, and a K-tile
    constexpr short TK = KQ / kU;
    constexpr int QK_FRAGS = int(KW_ROW) / kU;
    constexpr int ld_out = int(KW_VALUES);
    constexpr int ld_row = int(KW_ROW);

    const uint seq = tid.z;
    const uint kv = tid.y;
    const uint seq_start = cu_seqlens_q[seq];
    const uint new_q = cu_seqlens_q[seq + 1u] - seq_start;
    const uint prefix = seq_used_k[seq] - new_q;
    // PREFIX: the cached rows before the step's own, all before every query's position.
    const uint kv_len = KW_PREFIX_ON ? prefix : seq_used_k[seq];
    const uint queries = new_q * KW_GROUP;
    const uint item0 = tid.x * uint(BQ);
    if (item0 >= queries) {
        return;
    }
    const uint tile_items = min(uint(BQ), queries - item0);

    using MMAFrag_acc_t = BaseMMAFrag<AccumType, kU, kU>;
    using otile_t = MMATile<AccumType, TQ, TDW, MMAFrag_acc_t>;
    using stile_t = MMATile<AccumType, TQ, TK, MMAFrag_acc_t>;

    const short rb = short(simd_group_id / uint(WN));
    const short wn = short(simd_group_id % uint(WN));
    const short tm = ROWS * rb;
    const short lim_rows = short(int(tile_items) - int(tm));
    // A block past the tile's queries still meets every step: it reads the tile's first queries
    // and stores nothing. A block's queries are consecutive rows of `q` (`KeyWindowTiles::new`).
    const uint load_item = key_window_item(seq_start, kv, item0 + (lim_rows > 0 ? uint(tm) : 0u));
    device const T* qh = q + load_item * KW_ROW;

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
    const int pos_block = int(prefix + (item0 + uint(tm)) / KW_GROUP);
    const int pos_last = int(prefix + (item0 + tile_items - 1u) / KW_GROUP);
    const int kv_tiles = int((kv_len + uint(KQ) - 1u) / uint(KQ));
    const int kb_lim = min((pos_last + KQ) / KQ, kv_tiles);
    const int num_pages = int((kv_len + KW_BLOCK_SIZE - 1u) / KW_BLOCK_SIZE);
    device const uint* blocks = block_table + seq * KW_MAX_BLOCKS;
    const AccumType scale2 = AccumType(KW_SCALE) * AccumType(M_LOG2E_F);

    auto rows_at = [&](int key) -> device const T* {
        return key_window_rows_at<T>(k_cache, blocks, num_pages, key, kv);
    };

    // A block's scores of a step, lane by lane (lane-preserving, as the wide kernel's), a buffer
    // a step parity where two fit beside the staged queries.
    constexpr int kSPerLane = stile_t::kElemsPerTile;
    constexpr int kPart = 32 * kSPerLane;
    constexpr int kSBytes = WM * WN * kPart * int(sizeof(AccumType));
    // The threadgroup's queries, staged in threadgroup memory once where they fit beside one
    // step's scores: every warp of a block reads the whole of its block's queries every step,
    // from there rather than from device memory. Else each warp reads them from `q`.
    constexpr int kQElems = WM * ROWS * int(KW_ROW);
    constexpr bool QS = kQElems * int(sizeof(T)) + kSBytes <= int(KW_TG_BYTES);
    constexpr int kQBytes = QS ? kQElems * int(sizeof(T)) : 0;
    threadgroup T qs[QS ? kQElems : 1];
    threadgroup T* qblk = qs + int(rb) * ROWS * int(KW_ROW);
    if (QS) {
        const int valid = lim_rows > 0 ? min(int(lim_rows), int(ROWS))
                                       : min(int(tile_items), int(ROWS));
        for (int idx = int(wn) * 32 + int(simd_lane_id); idx < ROWS * int(KW_ROW);
             idx += WN * 32) {
            const int r = min(idx / int(KW_ROW), valid - 1);
            const int e = idx % int(KW_ROW);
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
                Qt.template load<T, 1, 1, int(KW_ROW), 1>(
                    qblk + dd * kU + int(sm) * int(KW_ROW) + int(sn));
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
                const int pos = int(prefix + (item0 + uint(tm + sm + iq * kU)) / KW_GROUP);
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
        device const T* kg = rows_at(key0);
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TDW; id++) {
            const int lane = int(wn) * DW + id * kU;
            device const T* vp = kg + lane + int(sn);
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++) {
                const int k_abs = key0 + ik * kU;
                typename MMAFrag_acc_t::frag_type Vf;
                device const T* vsrc = vp + int(ik * kU + sm) * ld_row;
                if (k_abs + kU <= int(kv_len)) {
                    MMAFrag_acc_t::load(Vf, vsrc, ld_row, Int<1>{});
                } else {
                    MMAFrag_acc_t::load_safe(
                        Vf, vsrc, ld_row, Int<1>{},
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

    constexpr int kBufs = 2 * kSBytes + kQBytes <= int(KW_TG_BYTES) ? 2 : 1;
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

    // A prefix of no key weighs nothing: its lanes are 0, its log-sum-exp -inf.
    AccumType rcp[kRowsPT];
    for (short i = 0; i < kRowsPT; ++i) {
        rcp[i] = KW_PREFIX_ON && sum_score[i] == 0.f ? 0.f : 1.f / sum_score[i];
    }
    Otile.template row_bin_op<MulOp>(rcp);
    if (lim_rows <= 0) {
        return;
    }
    if (KW_PREFIX_ON && wn == 0 && sn == 0) {
        for (short i = 0; i < kRowsPT; ++i) {
            const int r = int(sm) + i * kU;
            if (r < lim_rows) {
                lse[load_item + uint(r)] = sum_score[i] > 0.f
                    ? (max_score[i] + log2(sum_score[i])) * M_LN2_F
                    : -INFINITY;
            }
        }
    }
    device T* o = out + load_item * KW_VALUES
        + uint(wn) * uint(DW) + uint(sm) * KW_VALUES + uint(sn);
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

// ── The partitions' merge ───────────────────────────────────────────────────
// buffer(0) = out [rows, HEADS * VALUES], buffer(1) = the partials
// `key_window_attend` wrote, buffer(2) = the log-sum-exps (PREFIX). Each head's lanes:
// the PARTS partials' weighted lanes, each rescaled to the head's max over them,
// over their sums.
// Dispatch: threadgroups (rows, HEADS, 1), threads (MERGE_THREADS, 1, 1).
template <typename T>
[[kernel]] void key_window_attend_merge(
    device       T*     out      [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device       float* lse      [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 at [[thread_position_in_threadgroup]])
{
    const uint tid = at.x;
    const uint row = tg.x;
    const uint head = tg.y;
    device const float* p = partials + (row * KW_HEADS + head) * KW_NPARTS * KW_PARTIAL;
    float m_all = -INFINITY;
    for (uint i = 0; i < KW_NPARTS; ++i) {
        m_all = max(m_all, p[i * KW_PARTIAL]);
    }
    float l_all = 0.0f;
    for (uint i = 0; i < KW_NPARTS; ++i) {
        const float mi = p[i * KW_PARTIAL];
        l_all += mi == -INFINITY ? 0.0f : p[i * KW_PARTIAL + 1u] * exp(mi - m_all);
    }
    if (KW_PREFIX_ON && tid == 0) {
        lse[row * KW_HEADS + head] = l_all > 0.0f ? m_all + log(l_all) : -INFINITY;
    }
    // A prefix of no key weighs nothing: its lanes are 0.
    const float rcp = KW_PREFIX_ON && l_all == 0.0f ? 0.0f : 1.0f / l_all;
    for (uint e = tid; e < KW_VALUES; e += KW_MERGE_THREADS) {
        float acc = 0.0f;
        for (uint i = 0; i < KW_NPARTS; ++i) {
            const float mi = p[i * KW_PARTIAL];
            acc += mi == -INFINITY ? 0.0f : p[i * KW_PARTIAL + 2u + e] * exp(mi - m_all);
        }
        out[(row * KW_HEADS + head) * KW_VALUES + e] = T(acc * rcp);
    }
}

// ── The own rows' queries and keys' rot windows ─────────────────────────────
// The prologue of the step's own rows' attention through their decompressions: buffer(0) = q
// [rows, HEADS * ROW] (rotated), buffer(1) = query [rows, HEADS * HEAD] (each head's rot window
// written, its leading UNROTATED lanes left), buffer(2) = key_rows [rows, KV_HEADS * ROW] (each
// row as its writer left it), buffer(3) = the own keys [rows, HEADS * HEAD], buffer(4) = positions [rows],
// buffer(5) = slot_mapping [rows], buffer(6) = cos_sin [positions, ROT_DIM].
// HEAD = UNROTATED + ROT_DIM.
//
// Row `t`'s head `h` query: `query`'s un-rotated lanes of the head, then `q`'s rot window of it,
// written over the head's own. Its key's rot window: its kv head's key row's, rotated at the row's position
// where its writer left it unrotated (its slot-mapping entry's bits past BLOCK_MASK set), as the
// writer rotates the rest; the per-head matmuls decompress the row's value lanes into the key's
// un-rotated lanes.
// Dispatch: threadgroups (rows, 1, 1), threads (ROW_THREADS, 1, 1).
constant constexpr uint KW_OWN_HEAD = KW_UNROTATED + KW_ROT_DIM;

template <typename T>
[[kernel]] void key_window_own_rows(
    device const T*    q            [[buffer(0)]],
    device       T*    query        [[buffer(1)]],
    device const T*    key_rows     [[buffer(2)]],
    device       T*    own_k        [[buffer(3)]],
    device const uint* positions    [[buffer(4)]],
    device const uint* slot_mapping [[buffer(5)]],
    device const T*    cos_sin      [[buffer(6)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint t = tg.x;
    const bool unrotated = (slot_mapping[t] & ~KW_BLOCK_MASK) != 0u;
    device const T* cs = cos_sin + positions[t] * KW_ROT_DIM;
    for (uint e = tid; e < KW_HEADS * KW_ROT_DIM; e += KW_ROW_THREADS) {
        const uint h = e / KW_ROT_DIM;
        const uint d = e % KW_ROT_DIM;
        device const T* row = key_rows + (t * KW_KV_HEADS + h / KW_GROUP) * KW_ROW;
        const uint own = (t * KW_HEADS + h) * KW_OWN_HEAD + KW_UNROTATED + d;
        query[own] = q[(t * KW_HEADS + h) * KW_ROW + KW_ROT_AT + d];
        const uint lane = KW_ROT_AT + d;
        const float k = unrotated
            ? rope_lane<T>(row, lane, KW_ROT_AT, KW_ROT_DIM / 2u, KW_PAIR_STEP, KW_PAIR_OFF, cs)
            : float(row[lane]);
        own_k[own] = T(k);
    }
}

SCRATCHY_KERNEL(key_window_attend_f16, key_window_attend<half>)
SCRATCHY_KERNEL(key_window_attend_bf16, key_window_attend<bfloat>)
SCRATCHY_KERNEL(key_window_attend_tiles_f16, key_window_attend_tiles<half>)
SCRATCHY_KERNEL(key_window_attend_tiles_bf16, key_window_attend_tiles<bfloat>)
SCRATCHY_KERNEL(key_window_attend_merge_f16, key_window_attend_merge<half>)
SCRATCHY_KERNEL(key_window_attend_merge_bf16, key_window_attend_merge<bfloat>)
SCRATCHY_KERNEL(key_window_own_rows_f16, key_window_own_rows<half>)
SCRATCHY_KERNEL(key_window_own_rows_bf16, key_window_own_rows<bfloat>)
