// SPDX-License-Identifier: Apache-2.0
//! ⭐ AN OP'S ITERATION SPACE, AS ONE TYPED VALUE — its dims and the few per-dim facts its split does
//! not decide, and the two spaces a descriptor states of it as `const fn`s of that value and its
//! [`WorkSplit`]: the whole space (`N_`) and one core's space (`dataStageParam_["0"]`'s `ss_`/`el_`).
//!
//! The descriptor carries this value, never the two spaces: the emitter writes them from it, and dxp
//! reads them from it, through the one derivation. What the value holds beyond the op's [`OpDims`] is
//! exactly what the dims and the split cannot give:
//! - a TIME TILE (`time`): the dim the op walks in trips and their count. It divides the tiled dim of
//!   both spaces; it is the op's own decision (`TimeTile`), not a fact of its dims.
//! - a ONE-SLOT STREAM (`stream_one`): the top-k pair's `out` dim, whose per-core space states one
//!   slot, not the core's slice (the vendor DDC's minimum-datastage check; see the emitter).
//! - a RESIDENT EXTENT per dim (`resident`): the extent of the TENSOR the op walks a window of, which
//!   `N_` carries in place of the op's own (a gather leg's rows, a matmul's physical contraction).
//!   It names a tensor the op's dims do not describe, so it cannot be derived from them.

use crate::superdsc_opspec::{Df, ItDim, OpDims};
use crate::wire::Dim;
use crate::work_split::{Splits, WorkSplit};

/// An extent per dim, `None` for a dim the space does not have.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Extents([Option<u32>; Dim::COUNT]);

impl Extents {
    /// No dim.
    pub const NONE: Extents = Extents([None; Dim::COUNT]);

    /// The extent along `dim`, if the space has it.
    pub const fn get(self, dim: Dim) -> Option<u32> {
        self.0[dim as usize]
    }

    /// This, with `dim`'s extent `extent`.
    pub const fn with(self, dim: Dim, extent: u32) -> Extents {
        let mut e = self.0;
        e[dim as usize] = Some(extent);
        Extents(e)
    }

    /// The dims it has with their extents, in dim order.
    pub fn iter(self) -> impl Iterator<Item = (Dim, u32)> {
        Dim::ALL
            .into_iter()
            .filter_map(move |d| self.get(d).map(|e| (d, e)))
    }
}

/// An op's iteration, as its descriptor carries it: its dims, and what of its two spaces the dims and
/// its split do not decide (the module doc says which, and why).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct OpSpace {
    dims: OpDims,
    time: Option<(Dim, u32)>,
    stream_one: Option<Dim>,
    resident: Extents,
}

impl OpSpace {
    /// The space `dims` span, untiled.
    pub const fn of(dims: OpDims) -> OpSpace {
        OpSpace {
            dims,
            time: None,
            stream_one: None,
            resident: Extents::NONE,
        }
    }

    /// This, walked in `trips` trips along `dim`.
    pub const fn time_tiled(self, dim: Dim, trips: u32) -> OpSpace {
        assert!(trips >= 1, "a time tile takes at least one trip");
        OpSpace {
            time: Some((dim, trips)),
            ..self
        }
    }

    /// This, streaming one slot of `dim` per core datastage.
    pub const fn streaming_one(self, dim: Dim) -> OpSpace {
        OpSpace {
            stream_one: Some(dim),
            ..self
        }
    }

    /// This, over a tensor `extent` elements long along `dim` (its `N_` states the tensor's).
    pub const fn resident(self, dim: Dim, extent: u32) -> OpSpace {
        OpSpace {
            resident: self.resident.with(dim, extent),
            ..self
        }
    }

    /// The op's dims.
    pub const fn dims(&self) -> &OpDims {
        &self.dims
    }

    /// The trips along `dim` (1 for a dim the op does not time-tile).
    const fn trips(&self, dim: Dim) -> u32 {
        match self.time {
            Some((d, t)) if d as usize == dim as usize => t,
            _ => 1,
        }
    }

    /// `N_`: each dim's extent (at least one), divided by its trips, or the resident tensor's.
    pub const fn n(&self) -> Extents {
        let mut out = Extents::NONE;
        let ds = self.dims.as_slice();
        let mut i = 0;
        while i < ds.len() {
            let d = ds[i].dim;
            let e = match self.resident.get(d) {
                Some(r) => r,
                None => {
                    let full = if ds[i].size.get() == 0 {
                        1
                    } else {
                        ds[i].size.get()
                    };
                    full / self.trips(d)
                }
            };
            out = out.with(d, e);
            i += 1;
        }
        out
    }

    /// One core's space under `work` (`ss_`, and `el_`, which equals it): each dim's per-core extent
    /// ([`WorkSplit::per_core_extent`]), divided by its trips; one slot along a streamed dim.
    pub const fn per_core(&self, work: WorkSplit) -> Extents {
        let mut out = Extents::NONE;
        let ds = self.dims.as_slice();
        let mut i = 0;
        while i < ds.len() {
            let d = ds[i].dim;
            let slices = match work.slices(d) {
                Some(s) => s,
                None => 1,
            };
            let per_core = WorkSplit::per_core_extent(ds[i].size.get(), slices);
            let trips = self.trips(d);
            let e = if trips > 1 {
                per_core / trips
            } else if matches!(self.stream_one, Some(s) if s as usize == d as usize) {
                1
            } else {
                per_core
            };
            out = out.with(d, e);
            i += 1;
        }
        out
    }
}

const fn it(dim: Dim, size: u32, is_reduction: bool, is_stick: bool) -> ItDim {
    ItDim {
        dim,
        size: crate::extent::Extent::lit(size),
        is_reduction,
        is_stick,
        df: Df::Fp16,
    }
}

const fn ext(e: Extents, dim: Dim) -> u32 {
    match e.get(dim) {
        Some(v) => v,
        None => u32::MAX,
    }
}

// The laws, evaluated by rustc.
// A decode row: `mb = 1` on every core of an `out` split, the row whole.
const DECODE: OpSpace = OpSpace::of(OpDims::of(&[
    it(Dim::Mb, 1, false, false),
    it(Dim::Out, 2048, false, true),
]));
const DECODE_WORK: WorkSplit = WorkSplit::of(DECODE.dims(), Splits::of(&[(Dim::Out, 32)]), 32);
const _: () = assert!(ext(DECODE.n(), Dim::Mb) == 1 && ext(DECODE.n(), Dim::Out) == 2048);
const _: () = assert!(ext(DECODE.per_core(DECODE_WORK), Dim::Out) == 64);
const _: () = assert!(ext(DECODE.per_core(DECODE_WORK), Dim::Mb) == 1);
const _: () = assert!(DECODE.n().get(Dim::In).is_none() && DECODE.n().get(Dim::Y).is_none());
// A prefill matmul: `mb` and `out` split, the reduction `in` whole on every core.
const PREFILL: OpSpace = OpSpace::of(OpDims::of(&[
    it(Dim::Mb, 384, false, false),
    it(Dim::Out, 384, false, true),
    it(Dim::In, 64, true, false),
]));
const PREFILL_WORK: WorkSplit = WorkSplit::of(
    PREFILL.dims(),
    Splits::of(&[(Dim::Mb, 16), (Dim::Out, 2)]),
    32,
);
const _: () = assert!(ext(PREFILL.per_core(PREFILL_WORK), Dim::Mb) == 24);
const _: () = assert!(ext(PREFILL.per_core(PREFILL_WORK), Dim::Out) == 192);
const _: () = assert!(ext(PREFILL.per_core(PREFILL_WORK), Dim::In) == 64);
// An uneven split floors; a split past the extent leaves a core one element.
const UNEVEN: OpSpace = OpSpace::of(OpDims::of(&[it(Dim::Mb, 21, false, false)]));
const _: () = assert!(
    ext(
        UNEVEN.per_core(WorkSplit::of(UNEVEN.dims(), Splits::of(&[(Dim::Mb, 2)]), 2)),
        Dim::Mb
    ) == 10
);
const _: () = assert!(
    ext(
        UNEVEN.per_core(WorkSplit::of(
            UNEVEN.dims(),
            Splits::of(&[(Dim::Mb, 32)]),
            32
        )),
        Dim::Mb
    ) == 1
);
// A time tile divides the tiled dim of both spaces, and no other.
const TILED: OpSpace = PREFILL.time_tiled(Dim::Out, 3);
const _: () = assert!(ext(TILED.n(), Dim::Out) == 128 && ext(TILED.n(), Dim::Mb) == 384);
const _: () = assert!(ext(TILED.per_core(PREFILL_WORK), Dim::Out) == 64);
const _: () = assert!(ext(TILED.per_core(PREFILL_WORK), Dim::Mb) == 24);
// The top-k pair streams one `out` slot a core; its `N_` keeps the whole `out`.
const TOPK: OpSpace = OpSpace::of(OpDims::of(&[
    it(Dim::In, 64, false, false),
    it(Dim::Out, 8, false, true),
    it(Dim::Y, 64, false, false),
]))
.streaming_one(Dim::Out);
const TOPK_WORK: WorkSplit = WorkSplit::of(TOPK.dims(), Splits::of(&[(Dim::Out, 8)]), 8);
const _: () = assert!(ext(TOPK.per_core(TOPK_WORK), Dim::Out) == 1 && ext(TOPK.n(), Dim::Out) == 8);
const _: () = assert!(ext(TOPK.per_core(TOPK_WORK), Dim::Y) == 64);
// A resident extent replaces `N_`'s and leaves the per-core space the op's own.
const LEG: OpSpace = OpSpace::of(OpDims::of(&[
    it(Dim::Mb, 32, false, false),
    it(Dim::Out, 4096, false, true),
]))
.resident(Dim::Mb, 256);
const LEG_WORK: WorkSplit = WorkSplit::of(LEG.dims(), Splits::of(&[(Dim::Mb, 32)]), 32);
const _: () = assert!(ext(LEG.n(), Dim::Mb) == 256 && ext(LEG.per_core(LEG_WORK), Dim::Mb) == 1);
// A replicated op runs its whole space on every core.
const REPLICATED: WorkSplit = WorkSplit::of(DECODE.dims(), Splits::NONE, 32);
const _: () = assert!(ext(DECODE.per_core(REPLICATED), Dim::Out) == 2048);

impl OpSpace {
    /// The space a bake minted, re-stated as the constant it is.
    pub const fn baked(
        dims: OpDims,
        time: Option<(Dim, u32)>,
        stream_one: Option<Dim>,
        resident: Extents,
    ) -> OpSpace {
        OpSpace {
            dims,
            time,
            stream_one,
            resident,
        }
    }
}

impl crate::tape::Tokens for Extents {
    fn tokens(&self, _: &mut crate::tape::TapeWriter, out: &mut String) {
        out.push_str("Extents::NONE");
        for (d, n) in self.iter() {
            crate::tape::put!(out, ".with(Dim::{d:?}, {n})");
        }
    }
}

impl crate::tape::Tokens for OpSpace {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("OpSpace", out, |w, e| {
            e.push_str("OpSpace::baked(");
            self.dims.tokens(w, e);
            e.push_str(", ");
            self.time.tokens(w, e);
            e.push_str(", ");
            self.stream_one.tokens(w, e);
            e.push_str(", ");
            self.resident.tokens(w, e);
            e.push(')');
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::superdsc_opspec::{CoreBudget, WorkPlan};

    /// The per-core space is the plan's per-core extent, dim by dim, on every split a plan can make.
    #[test]
    fn the_per_core_space_is_the_plans() {
        let dims = [
            it(Dim::Mb, 384, false, false),
            it(Dim::Out, 384, false, true),
            it(Dim::In, 64, true, false),
        ];
        for cuts in [
            &[][..],
            &[(Dim::Mb, 16), (Dim::Out, 2)],
            &[(Dim::Mb, 4), (Dim::Out, 3)],
            &[(Dim::In, 2), (Dim::Out, 6)],
        ] {
            let splits = Splits::of(cuts);
            let plan = WorkPlan::divide(&dims, CoreBudget::whole(), |_, _| splits)
                .expect("a lawful split");
            let space = OpSpace::of(OpDims::of(plan.dims()));
            let per_core = space.per_core(WorkSplit::of_plan(&plan));
            for d in plan.dims() {
                assert_eq!(
                    per_core.get(d.dim),
                    Some(plan.per_core_extent(d.dim)),
                    "{cuts:?}"
                );
                assert_eq!(space.n().get(d.dim), Some(plan.extent(d.dim)), "{cuts:?}");
            }
        }
    }

    /// Only the dims the op iterates are in either space.
    #[test]
    fn the_spaces_have_the_ops_dims_only() {
        let work = WorkSplit::of(DECODE.dims(), Splits::NONE, 1);
        let dims: Vec<Dim> = DECODE.n().iter().map(|(d, _)| d).collect();
        assert_eq!(dims, [Dim::Mb, Dim::Out]);
        let dims: Vec<Dim> = DECODE.per_core(work).iter().map(|(d, _)| d).collect();
        assert_eq!(dims, [Dim::Mb, Dim::Out]);
    }
}
