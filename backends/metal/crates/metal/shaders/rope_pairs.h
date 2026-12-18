// SPDX-License-Identifier: Apache-2.0
//
// A rope's lane pairs, ONE definition: every kernel that rotates a head's lanes (the KV writers,
// the decode attention running its writer, every rope-on-read and rope-once kernel) pairs and
// rotates them through these, so they compute the same bits.
//
// A rope's lane pairing: pair `i` (frequency `i`, below half the rotary width `half_rot`) is
// lanes `at + i · step` and `at + i · step + off`, `at` the lane its rot window starts at (0 where
// the window leads the head). The halves (NeoX): step 1, `off` half the rotary width, or a
// proportional rope's half the head. Adjacent lanes (interleaved): step 2, `off` 1.

#pragma once
#include <metal_stdlib>

using namespace metal;

// One pair `(x0, x1)` rotated by its position's `(c, s)`: `(x0·c − x1·s, x1·c + x0·s)`.
inline float2 rope_rotate(float x0, float x1, float c, float s) {
    return float2(x0 * c - x1 * s, x1 * c + x0 * s);
}

// Lane `e` is the first lane of a pair (the pair `(e - at) / step`).
inline bool rope_first(uint e, uint at, uint half_rot, uint step) {
    return e >= at && e < at + half_rot * step && (e - at) % step == 0u;
}

// Lane `e` is the second lane of a pair (the pair `(e - at - off) / step`).
inline bool rope_second(uint e, uint at, uint half_rot, uint step, uint off) {
    return e >= at + off && e < at + off + half_rot * step && (e - at - off) % step == 0u;
}

// Pair `i` of `row` rotated in place by its frequency's cosine and sine (`cos[i]`, `sin[i]`), each
// lane rounded to `T`.
template <typename T, typename Row, typename Cs>
inline void rope_pair_rotate(Row row, uint i, uint at, uint step, uint off, Cs cos, Cs sin) {
    const float c = float(cos[i]);
    const float s = float(sin[i]);
    const uint a = at + i * step;
    const float2 r = rope_rotate(float(row[a]), float(row[a + off]), c, s);
    row[a] = T(r.x);
    row[a + off] = T(r.y);
}

// Pair `i` copied into `row` from `src`, a rot window's lanes from its first, rotated by its
// frequency's cosine and sine when `rotate` (each lane rounded to `T`), else as stored: what
// `rope_pair_rotate` leaves in `row` had `row`'s window held `src`.
template <typename T, typename Row, typename Src, typename Cs>
inline void rope_pair_rotate_from(Row row, Src src, uint i, uint at, uint step, uint off, Cs cos,
                                  Cs sin, bool rotate) {
    const uint a = i * step;
    if (!rotate) {
        row[at + a] = src[a];
        row[at + a + off] = src[a + off];
        return;
    }
    const float2 r = rope_rotate(float(src[a]), float(src[a + off]), float(cos[i]), float(sin[i]));
    row[at + a] = T(r.x);
    row[at + a + off] = T(r.y);
}

// Lane `e` of `row` as `rope_pair_rotate` leaves it, read alone: its pair rotated by the pair's
// cosine and sine (`cs`: `half_rot` cosines, then the sines), its own side rounded to `T`. A
// lane in no pair as stored.
template <typename T, typename Row, typename Cs>
inline float rope_lane(Row row, uint e, uint at, uint half_rot, uint step, uint off, Cs cs) {
    if (rope_first(e, at, half_rot, step)) {
        const uint i = (e - at) / step;
        return float(T(rope_rotate(float(row[e]), float(row[e + off]), float(cs[i]),
                                   float(cs[half_rot + i])).x));
    }
    if (rope_second(e, at, half_rot, step, off)) {
        const uint i = (e - at - off) / step;
        return float(T(rope_rotate(float(row[e - off]), float(row[e]), float(cs[i]),
                                   float(cs[half_rot + i])).y));
    }
    return float(row[e]);
}

// A rope-once kernel's thread for pair `i` of one key row: the pair of `src` into `dst`, rotated
// by `cs` (`half_rot` cosines, then the sines) and rounded to `T` when `rotate`, else copied.
// Pair 0's thread also copies every lane of the `width`-lane row that is in no pair.
template <typename T, typename Dst, typename Src, typename Cs>
inline void rope_once_pair(Dst dst, Src src, uint width, uint i, uint at, uint half_rot,
                           uint step, uint off, Cs cs, bool rotate) {
    if (i == 0u) {
        for (uint e = 0u; e < width; e++) {
            if (!rope_first(e, at, half_rot, step) && !rope_second(e, at, half_rot, step, off)) {
                dst[e] = src[e];
            }
        }
    }
    const uint a = at + i * step;
    if (!rotate) {
        dst[a] = src[a];
        dst[a + off] = src[a + off];
        return;
    }
    const float2 r = rope_rotate(float(src[a]), float(src[a + off]), float(cs[i]),
                                 float(cs[half_rot + i]));
    dst[a] = T(r.x);
    dst[a + off] = T(r.y);
}
