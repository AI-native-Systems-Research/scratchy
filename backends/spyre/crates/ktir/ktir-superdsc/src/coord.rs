// SPDX-License-Identifier: Apache-2.0
//! ⭐ ONE DIM OF A TENSOR'S COORDINATE, AS A TYPED VALUE — the folds an allocate node's `coordInfo`
//! entry states for a dim, each a `const fn` of the dim's per-core extent, its core split, the
//! operand's stick width and its stick-group stride. The emitter builds them ([`crate::wire::
//! build_coordinates`]) and dxp reads them, both off this value; the JSON dxp's C++ read is only its
//! written form ([`crate::wire::Coordinates`]).
//!
//! Every coordinate scratchy emits has the same frame, so the frame is not data: three SPATIAL folds
//! (over cores — the dim's per-core extent a step, its core split the count — then over corelets and
//! over rows, both a single step of 0), no temporal fold, no padding (`nopad`), and every fold's
//! offset (`beta_`) 0. What varies is the core fold's step and count and the ELEMENT ARRANGEMENT —
//! up to [`MAX_ELEM_ARR`] levels, outermost first, the innermost `elem_arr_0`.

/// The most element-arrangement levels a coordinate has: the fp8 activation's contraction dim
/// ([`DimCoord::fp8_input_in`]).
pub const MAX_ELEM_ARR: usize = 4;

/// What a fold is (`label_`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CoordLabel {
    CoreFold,
    CoreletFold,
    RowFold,
    /// `elem_arr_<n>`, `n < MAX_ELEM_ARR`.
    ElemArr(u8),
}

impl CoordLabel {
    /// Its label on the wire.
    pub const fn name(self) -> &'static str {
        const ELEM_ARR: [&str; MAX_ELEM_ARR] =
            ["elem_arr_0", "elem_arr_1", "elem_arr_2", "elem_arr_3"];
        match self {
            CoordLabel::CoreFold => "core_fold",
            CoordLabel::CoreletFold => "corelet_fold",
            CoordLabel::RowFold => "row_fold",
            CoordLabel::ElemArr(n) => ELEM_ARR[n as usize],
        }
    }
}

/// One fold of a dim's coordinate: the step `alpha` it advances the dim's index by per position
/// (`alpha_`; its offset `beta_` is 0), its count of positions `card` (`factor_`), and its label.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct CoordFold {
    pub alpha: i64,
    pub card: i64,
    pub label: CoordLabel,
}

/// A dim's coordinate (`coordInfo[dim]`): its core fold's step and count, and its element
/// arrangement, outermost level first (the module doc gives the frame around them).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct DimCoord {
    core_alpha: i64,
    cores: i64,
    /// `(alpha, card)` per element-arrangement level, outermost first; `elem[..elem_len]`.
    elem: [(i64, i64); MAX_ELEM_ARR],
    elem_len: usize,
}

impl DimCoord {
    /// Its spatial folds: core, corelet, row.
    pub const SPATIAL: usize = 3;
    /// Its temporal folds: none.
    pub const TEMPORAL: usize = 0;

    /// A coordinate stepping `core_alpha` per core over `cores` cores, its element arrangement
    /// `elem` (outermost first).
    const fn of(core_alpha: i64, cores: i64, elem: &[(i64, i64)]) -> DimCoord {
        assert!(
            !elem.is_empty() && elem.len() <= MAX_ELEM_ARR,
            "a coordinate has one to four element-arrangement levels"
        );
        let mut levels = [(0, 0); MAX_ELEM_ARR];
        let mut i = 0;
        while i < elem.len() {
            levels[i] = elem[i];
            i += 1;
        }
        DimCoord {
            core_alpha,
            cores,
            elem: levels,
            elem_len: elem.len(),
        }
    }

    /// `gen_coord_info_value` (torch-spyre `compute_ops.py`): the coordinate of a dim `size`
    /// elements a core (1 for a reduced dim) over `nsplits` cores (1 for a reduced dim). A non-stick
    /// dim is one level of `size` unit steps. The STICK dim is its stick groups (`group_stride`
    /// apart — `elems_per_stick` for a natural layout, `rows·elems_per_stick` for a RowBlocked one,
    /// whose groups interleave every row) of `elems_per_stick` lanes; a stick REDUCTION
    /// (`is_stick_reduction`) is one group whose lanes all fold onto one (step 0), each core one
    /// stick of the dim.
    pub const fn natural(
        size: i64,
        nsplits: i64,
        elems_per_stick: i64,
        is_stick_dim: bool,
        is_stick_reduction: bool,
        group_stride: i64,
    ) -> DimCoord {
        if !is_stick_dim {
            DimCoord::of(size, nsplits, &[(1, size)])
        } else if is_stick_reduction {
            DimCoord::of(
                elems_per_stick,
                nsplits,
                &[(group_stride, 1), (0, elems_per_stick)],
            )
        } else {
            // ⛔ CEILING, NOT FLOOR — the vendor's compute_ops.py emits `-(-size // elems_per_stick)`
            // here, never 0: a stick-dim extent SMALLER than one stick (the gather's U32 index
            // tensor: mb=4 against elems_per_stick=32) folds to 1, not 0. The dev stack's SDSC-JSON
            // validator rejects factor_ < 1 ("Must be >= 1"), which is how a floored port surfaced on
            // the gemma-4 bake. Python's `//` floors, so its double negation is a ceiling.
            DimCoord::of(
                size,
                nsplits,
                &[
                    (group_stride, (size + elems_per_stick - 1) / elems_per_stick),
                    (1, elems_per_stick),
                ],
            )
        }
    }

    /// The fp8 WEIGHT's `out` (N): the 64-element N-stick sub-tiled 8×8 (`elem_arr_1`×`elem_arr_0`),
    /// `per_core/64` such sticks (`elem_arr_2`), over `nsplits` cores. The steps chain contiguously
    /// (1, 8, 64, per_core), so dsc2's `alpha[curr] == alpha[next]·card[next]` holds (IBM's
    /// l0_tethering fp8 fixture).
    pub const fn fp8_kernel_out(per_core: i64, nsplits: i64) -> DimCoord {
        let sticks = if per_core / 64 > 1 { per_core / 64 } else { 1 };
        DimCoord::of(per_core, nsplits, &[(64, sticks), (8, 8), (1, 8)])
    }

    /// The fp8 WEIGHT's `in` (K): 2-PACKED (2 fp8 per fp16-width slot) — `elem_arr_0` = 2 (step 1),
    /// `k/2` such packs (`elem_arr_1`, step 2). `k` is the PER-CORE extent and `nsplits` the `in`
    /// split, so the extent the folds reconstruct is `nsplits · (k/2) · 2`, the whole K: the core
    /// fold carries the real split, as the fp16 coordinate always has (it was once fixed at 1, and
    /// the descriptor then claimed a 1/nsplits of K its split and addressing did not).
    pub const fn fp8_kernel_in(k: i64, nsplits: i64) -> DimCoord {
        let packs = if k / 2 > 1 { k / 2 } else { 1 };
        DimCoord::of(k, nsplits, &[(2, packs), (1, 2)])
    }

    /// The fp8 ACTIVATION's `in` (K): the 128-element fp8 K-stick sub-tiled 8×2×8 (`elem_arr_0` = 8
    /// step 1, `elem_arr_1` = 2 step 64, `elem_arr_2` = 8 step 8), `k/128` sticks (`elem_arr_3`, step
    /// 128) — the fp8 activation's physical interleave (IBM's fixture), so the steps are not
    /// monotonic. As [`Self::fp8_kernel_in`], the folds reconstruct the whole K.
    pub const fn fp8_input_in(k: i64, nsplits: i64) -> DimCoord {
        let sticks = if k / 128 > 1 { k / 128 } else { 1 };
        DimCoord::of(k, nsplits, &[(128, sticks), (8, 8), (64, 2), (1, 8)])
    }

    /// Its core fold's count: the core split it was built with.
    pub const fn cores(&self) -> i64 {
        self.cores
    }

    /// Its element-arrangement levels.
    pub const fn elem_arr(&self) -> usize {
        self.elem_len
    }

    /// Fold `at` of its folds, spatial first, then its element arrangement outermost first.
    pub const fn fold(&self, at: usize) -> CoordFold {
        match at {
            0 => CoordFold {
                alpha: self.core_alpha,
                card: self.cores,
                label: CoordLabel::CoreFold,
            },
            1 => CoordFold {
                alpha: 0,
                card: 1,
                label: CoordLabel::CoreletFold,
            },
            2 => CoordFold {
                alpha: 0,
                card: 1,
                label: CoordLabel::RowFold,
            },
            _ => {
                let level = at - Self::SPATIAL;
                assert!(level < self.elem_len, "a fold of the coordinate");
                CoordFold {
                    alpha: self.elem[level].0,
                    card: self.elem[level].1,
                    label: CoordLabel::ElemArr((self.elem_len - 1 - level) as u8),
                }
            }
        }
    }

    /// Its folds, in order ([`Self::fold`]).
    pub fn folds(&self) -> impl ExactSizeIterator<Item = CoordFold> + '_ {
        (0..Self::SPATIAL + self.elem_len).map(|at| self.fold(at))
    }

    /// The extent its folds reconstruct along the dim: the cores times every element level's count.
    pub const fn extent(&self) -> i64 {
        let mut e = self.cores;
        let mut i = 0;
        while i < self.elem_len {
            e *= self.elem[i].1;
            i += 1;
        }
        e
    }
}

// The laws, evaluated by rustc.
// A non-stick dim: one level of unit steps, its per-core extent long.
const ROW: DimCoord = DimCoord::natural(24, 16, 64, false, false, 64);
const _: () = assert!(ROW.elem_arr() == 1 && ROW.extent() == 24 * 16);
const _: () = assert!(ROW.fold(3).alpha == 1 && ROW.fold(3).card == 24);
// A stick dim: its stick groups, then the lanes; the innermost level is `elem_arr_0`.
const STICK: DimCoord = DimCoord::natural(192, 2, 64, true, false, 64);
const _: () = assert!(STICK.fold(3).card == 3 && STICK.fold(4).card == 64 && STICK.extent() == 384);
const _: () = assert!(matches!(STICK.fold(3).label, CoordLabel::ElemArr(1)));
const _: () = assert!(matches!(STICK.fold(4).label, CoordLabel::ElemArr(0)));
// Shorter than a stick: one group, never zero (the ceiling).
const _: () = assert!(DimCoord::natural(4, 1, 32, true, false, 32).fold(3).card == 1);
// A RowBlocked stick dim steps its groups by the rows they interleave.
const _: () = assert!(
    DimCoord::natural(128, 1, 32, true, false, 31 * 32)
        .fold(3)
        .alpha
        == 992
);
// A stick reduction: one group, every lane onto one, one stick a core.
const RED: DimCoord = DimCoord::natural(1, 1, 64, true, true, 64);
const _: () = assert!(RED.fold(0).alpha == 64 && RED.fold(3).card == 1 && RED.fold(4).alpha == 0);
// The fp8 folds reconstruct the whole per-core extent times the split.
const _: () = assert!(DimCoord::fp8_kernel_out(256, 4).extent() == 256 * 4);
const _: () = assert!(DimCoord::fp8_kernel_in(2048, 2).extent() == 2048 * 2);
const _: () = assert!(DimCoord::fp8_input_in(4096, 2).extent() == 4096 * 2);
const _: () = assert!(DimCoord::fp8_input_in(4096, 2).elem_arr() == MAX_ELEM_ARR);

impl DimCoord {
    /// The coordinate a bake minted, re-stated as the constant it is.
    pub const fn baked(
        core_alpha: i64,
        cores: i64,
        elem: [(i64, i64); MAX_ELEM_ARR],
        elem_len: usize,
    ) -> DimCoord {
        assert!(
            elem_len >= 1 && elem_len <= MAX_ELEM_ARR,
            "one to four levels"
        );
        DimCoord {
            core_alpha,
            cores,
            elem,
            elem_len,
        }
    }
}

impl crate::tape::Tokens for DimCoord {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("DimCoord", out, |w, e| {
            crate::tape::put!(e, "DimCoord::baked({}, {}, ", self.core_alpha, self.cores);
            self.elem.tokens(w, e);
            crate::tape::put!(e, ", {})", self.elem_len);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fold's label, in order: the three spatial folds, then `elem_arr_<n-1>` down to `_0`.
    #[test]
    fn the_folds_are_labelled_outermost_first() {
        let labels: Vec<&str> = DimCoord::fp8_input_in(4096, 2)
            .folds()
            .map(|f| f.label.name())
            .collect();
        assert_eq!(
            labels,
            [
                "core_fold",
                "corelet_fold",
                "row_fold",
                "elem_arr_3",
                "elem_arr_2",
                "elem_arr_1",
                "elem_arr_0"
            ]
        );
        let steps: Vec<(i64, i64)> = DimCoord::fp8_input_in(4096, 2)
            .folds()
            .map(|f| (f.alpha, f.card))
            .collect();
        assert_eq!(
            steps,
            [
                (4096, 2),
                (0, 1),
                (0, 1),
                (128, 32),
                (8, 8),
                (64, 2),
                (1, 8)
            ]
        );
    }
}
