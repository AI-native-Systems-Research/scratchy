// SPDX-License-Identifier: Apache-2.0
//! ⭐ AN OP'S CORE SPLIT, AS ONE TYPED VALUE — how many cores it runs on and how many slices each of
//! its dims is cut into, and every fact that follows from those: each core's slice of each dim, the
//! cores' ids, each core's extent of a dim.
//!
//! The split is DECIDED once, by the op's [`WorkPlan`] (the division in [`crate::work`]); this is
//! what the descriptor carries of it, and what dxp reads. Everything past the two numbers per dim is
//! a `const fn` of them: the per-core slice index is the mixed-radix digit of the core's id, never a
//! stored table, so the emitter and dxp read the one derivation and no `(core, dim)` map can
//! disagree with the split it came from. The wire's `numCoresUsed_`, `coreIdToDsc_`,
//! `numWkSlicesPerDim_` and `coreIdToWkSlice_` are WRITTEN from it ([`crate::wire`]); nothing holds
//! them as data.

use crate::device_gen::BUILD_CORES;
use crate::superdsc_opspec::{OpDims, SliceIndex, WorkPlan};

pub mod addr;
pub mod tape;
use crate::wire::Dim;

/// Core ids `0..BUILD_CORES`, the backing of every split's [`WorkSplit::core_ids`].
static CORE_IDS: [u32; BUILD_CORES as usize] = {
    let mut ids = [0u32; BUILD_CORES as usize];
    let mut c = 0;
    while c < ids.len() {
        ids[c] = c as u32;
        c += 1;
    }
    ids
};

/// Whether core `a`'s decimal name orders before core `b`'s (`"10" < "2"`): the order dxp's
/// core-keyed JSON maps take.
const fn name_lt(a: u32, b: u32) -> bool {
    let (da, db) = (digits(a), digits(b));
    let mut i = 0;
    while i < da.1 && i < db.1 {
        if da.0[i] != db.0[i] {
            return da.0[i] < db.0[i];
        }
        i += 1;
    }
    da.1 < db.1
}

/// `n`'s decimal digits, most significant first, and how many there are.
const fn digits(n: u32) -> ([u8; 10], usize) {
    let mut rev = [0u8; 10];
    let mut len = 0;
    let mut v = n;
    loop {
        rev[len] = (v % 10) as u8;
        len += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let mut out = [0u8; 10];
    let mut i = 0;
    while i < len {
        out[i] = rev[len - 1 - i];
        i += 1;
    }
    (out, len)
}

/// Core ids `0..BUILD_CORES` in the order of their decimal names. The first `n` ids of `0..n` in
/// that order are this list with every id `≥ n` left out.
static CORE_IDS_BY_NAME: [u32; BUILD_CORES as usize] = {
    let mut ids = CORE_IDS;
    let mut i = 1;
    while i < ids.len() {
        let mut j = i;
        while j > 0 && name_lt(ids[j], ids[j - 1]) {
            ids.swap(j, j - 1);
            j -= 1;
        }
        i += 1;
    }
    ids
};

/// How many slices each dim is cut into, 1 for a dim left whole: what a splitter decides for an op,
/// before it is a [`WorkSplit`] over the op's dims.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Splits([u32; Dim::COUNT]);

impl Default for Splits {
    fn default() -> Self {
        Splits::NONE
    }
}

impl Splits {
    /// Every dim whole.
    pub const NONE: Splits = Splits([1; Dim::COUNT]);

    /// Each `(dim, slices)` of `cuts` (a later cut of a dim replacing an earlier one), every other dim
    /// whole; a cut into one slice or none is no cut.
    pub const fn of(cuts: &[(Dim, u32)]) -> Splits {
        let mut s = Splits::NONE;
        let mut i = 0;
        while i < cuts.len() {
            s = s.with(cuts[i].0, cuts[i].1);
            i += 1;
        }
        s
    }

    /// This, with `dim` cut into `slices` (a cut into one slice or none is no cut).
    pub const fn with(self, dim: Dim, slices: u32) -> Splits {
        let mut s = self.0;
        s[dim as usize] = if slices == 0 { 1 } else { slices };
        Splits(s)
    }

    /// The slices `dim` is cut into.
    pub const fn of_dim(self, dim: Dim) -> u32 {
        self.0[dim as usize]
    }

    /// Whether `dim` is cut.
    pub const fn cuts(self, dim: Dim) -> bool {
        self.0[dim as usize] > 1
    }

    /// The cores the cuts take: their product.
    pub const fn product(self) -> u32 {
        let mut p = 1;
        let mut i = 0;
        while i < Dim::COUNT {
            p *= self.0[i];
            i += 1;
        }
        p
    }

    /// Whether no dim is cut.
    pub const fn is_none(self) -> bool {
        self.product() == 1
    }

    /// The cut dims with their slice counts, in dim order.
    pub fn iter(self) -> impl Iterator<Item = (Dim, u32)> {
        Dim::ALL
            .into_iter()
            .map(move |d| (d, self.of_dim(d)))
            .filter(|&(_, s)| s > 1)
    }
}

/// An op's division over cores: the cores it runs on, and per dim it has, the slices it is cut
/// into (1 = whole on every core) and whether the op reduces over it. A core's slice of each dim is
/// the mixed-radix digit of its id over the split dims, the dim of the smallest slice count the
/// lowest digit (ties: the later dim lower) — so `{out: 2, mb: 16}` gives core `c` slice `c % 2` of
/// `out` and `c / 2` of `mb`.
///
/// Where a dim the op reduces is cut, the op is a CROSS-CORE REDUCTION
/// ([`Self::reduces_across_cores`]): each core holds a partial of the reduction, and the cores of
/// one chain combine them. That is decided here, with the split, once: the emitter's shared-output
/// law, dxp's L3 schedule (`CrossCoreReductionAnalysis`) and DDC's `prepDsc` read it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct WorkSplit {
    cores: u32,
    slices: [Option<u32>; Dim::COUNT],
    reduced: [bool; Dim::COUNT],
}

impl WorkSplit {
    /// The fewest cores a split runs on: every constructor holds to it (a product of slice counts of
    /// at least one, a count of zero made one, a baked count checked).
    pub const LEAST_CORES: u32 = 1;

    /// Each dim of `slices` cut so, one combination of slices a core: the cores are their product.
    pub const fn divided(slices: [Option<u32>; Dim::COUNT]) -> WorkSplit {
        let mut cores = 1;
        let mut i = 0;
        while i < Dim::COUNT {
            if let Some(s) = slices[i] {
                assert!(s >= 1, "a dim is cut into at least one slice");
                cores *= s;
            }
            i += 1;
        }
        assert!(
            cores <= BUILD_CORES,
            "a split uses at most the generation's cores"
        );
        WorkSplit {
            cores,
            slices,
            reduced: [false; Dim::COUNT],
        }
    }

    /// The op's whole space on one core.
    pub const fn one_core(dims: [bool; Dim::COUNT]) -> WorkSplit {
        let mut slices = [None; Dim::COUNT];
        let mut i = 0;
        while i < Dim::COUNT {
            if dims[i] {
                slices[i] = Some(1);
            }
            i += 1;
        }
        WorkSplit::divided(slices)
    }

    /// The split `plan` divides its op by: its dims, each cut as the plan splits it, on the cores
    /// the plan uses — its slices' product ([`WorkPlan::divide`]), or every core for a replicated
    /// plan ([`WorkPlan::replicate`]), whose every core runs the whole space.
    pub fn of_plan(plan: &WorkPlan) -> WorkSplit {
        tape::TapeOp::of_plan(plan).work()
    }

    /// The split of `dims`, each cut as `splits` says, on `cores` cores (at least one); the op
    /// reduces over the dims `dims` mark as reductions.
    pub const fn of(dims: &OpDims, splits: Splits, cores: u32) -> WorkSplit {
        let mut slices = [None; Dim::COUNT];
        let mut reduced = [false; Dim::COUNT];
        let ds = dims.as_slice();
        let mut i = 0;
        while i < ds.len() {
            slices[ds[i].dim as usize] = Some(splits.of_dim(ds[i].dim));
            reduced[ds[i].dim as usize] = ds[i].is_reduction;
            i += 1;
        }
        WorkSplit {
            cores: if cores < Self::LEAST_CORES {
                Self::LEAST_CORES
            } else {
                cores
            },
            slices,
            reduced,
        }
    }

    /// `numCoresUsed_`.
    pub const fn cores(self) -> u32 {
        self.cores
    }

    /// The ids of the cores it runs on, `0..cores` (`coreIdsUsed_`, `coreIdToDsc_`'s keys).
    pub const fn core_ids(self) -> &'static [u32] {
        CORE_IDS.split_at(self.cores as usize).0
    }

    /// [`Self::core_ids`] in the order of their decimal names, the order of dxp's core-keyed maps.
    pub fn core_ids_by_name(self) -> impl Iterator<Item = u32> {
        CORE_IDS_BY_NAME
            .into_iter()
            .filter(move |&c| c < self.cores)
    }

    /// The slices `dim` is cut into (`numWkSlicesPerDim_[dim]`); `None` for a dim the op has not.
    pub const fn slices(self, dim: Dim) -> Option<u32> {
        self.slices[dim as usize]
    }

    /// Whether the op reduces over `dim`.
    pub const fn reduces(self, dim: Dim) -> bool {
        self.reduced[dim as usize]
    }

    /// Whether `dim` is a dim the op reduces, cut across cores: each core holds a partial of the
    /// reduction along it.
    pub const fn reduces_across_cores_along(self, dim: Dim) -> bool {
        self.reduced[dim as usize] && matches!(self.slices[dim as usize], Some(s) if s > 1)
    }

    /// Whether the op is a cross-core reduction: some dim it reduces is cut across cores
    /// (`CrossCoreReductionAnalysis::isOpCrossCoreReduction`, `prepDsc`'s core-to-core reduction).
    pub const fn reduces_across_cores(self) -> bool {
        let mut i = 0;
        while i < Dim::COUNT {
            if self.reduces_across_cores_along(Dim::ALL[i]) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The op's dims with their slice counts, in dim order.
    pub fn dims(self) -> impl Iterator<Item = (Dim, u32)> {
        Dim::ALL
            .into_iter()
            .filter_map(move |d| self.slices(d).map(|s| (d, s)))
    }

    /// Core `core`'s slice of `dim` (`coreIdToWkSlice_[core][dim]`); `None` for a dim the op has
    /// not or a core it does not run on. Its digit's place value is the product of the slice counts
    /// of the dims below it in the order of [`WorkSplit`].
    pub const fn slice_of(self, core: u32, dim: Dim) -> Option<SliceIndex> {
        let Some(own) = self.slices[dim as usize] else {
            return None;
        };
        if core >= self.cores {
            return None;
        }
        let mut place = 1;
        let mut i = 0;
        while i < Dim::COUNT {
            if let Some(s) = self.slices[i]
                && (s < own || (s == own && i > dim as usize))
            {
                place *= s;
            }
            i += 1;
        }
        Some(SliceIndex::of_core_decomposition((core / place) % own))
    }

    /// The core running each dim's slice `at` (`None` for a dim the op has not): the inverse of
    /// [`Self::slice_of`] over a divided split.
    pub const fn core_at(self, at: [Option<SliceIndex>; Dim::COUNT]) -> Option<u32> {
        let mut c = 0;
        while c < self.cores {
            let mut i = 0;
            let mut all = true;
            while i < Dim::COUNT {
                let want = match at[i] {
                    Some(s) => s.get(),
                    None => 0,
                };
                if let Some(s) = self.slice_of(c, Dim::ALL[i])
                    && s.get() != want
                {
                    all = false;
                }
                i += 1;
            }
            if all {
                return Some(c);
            }
            c += 1;
        }
        None
    }

    /// A core's extent of a dim of `extent` elements cut into `slices` (at least one).
    pub const fn per_core_extent(extent: u32, slices: u32) -> u32 {
        let s = if slices == 0 { 1 } else { slices };
        let e = extent / s;
        if e == 0 { 1 } else { e }
    }
}

const fn dims(set: &[Dim]) -> [bool; Dim::COUNT] {
    let mut out = [false; Dim::COUNT];
    let mut i = 0;
    while i < set.len() {
        out[set[i] as usize] = true;
        i += 1;
    }
    out
}

const fn slices(set: &[(Dim, u32)]) -> [Option<u32>; Dim::COUNT] {
    let mut out = [None; Dim::COUNT];
    let mut i = 0;
    while i < set.len() {
        out[set[i].0 as usize] = Some(set[i].1);
        i += 1;
    }
    out
}

const fn slice(split: WorkSplit, core: u32, dim: Dim) -> u32 {
    match split.slice_of(core, dim) {
        Some(s) => s.get(),
        None => u32::MAX,
    }
}

// The laws, evaluated by rustc.
// The vendor's `sdsc_bmm_autoBuffer` split: `out`, the fewer slices, the low digit, `mb` the high.
const BMM: WorkSplit = WorkSplit::divided(slices(&[(Dim::Mb, 16), (Dim::Out, 2), (Dim::In, 1)]));
const _: () = assert!(BMM.cores() == 32 && BMM.core_ids().len() == 32);
const _: () = assert!(slice(BMM, 15, Dim::Out) == 1 && slice(BMM, 15, Dim::Mb) == 7);
const _: () = assert!(slice(BMM, 16, Dim::Out) == 0 && slice(BMM, 16, Dim::Mb) == 8);
const _: () = assert!(slice(BMM, 31, Dim::In) == 0);
// Equal slice counts: the later dim is the lower digit.
const TIE: WorkSplit = WorkSplit::divided(slices(&[(Dim::Mb, 2), (Dim::Out, 2)]));
const _: () = assert!(slice(TIE, 1, Dim::Out) == 1 && slice(TIE, 1, Dim::Mb) == 0);
const _: () = assert!(slice(TIE, 2, Dim::Out) == 0 && slice(TIE, 2, Dim::Mb) == 1);
// One core holds every dim's slice 0, and no core past it runs.
const ONE: WorkSplit = WorkSplit::one_core(dims(&[Dim::Mb, Dim::Out, Dim::Y]));
const _: () = assert!(ONE.cores() == 1 && slice(ONE, 0, Dim::Y) == 0);
const _: () = assert!(ONE.slice_of(1, Dim::Mb).is_none() && ONE.slice_of(0, Dim::X).is_none());
// The inverse.
const _: () = assert!(matches!(
    BMM.core_at([
        Some(SliceIndex::UNSPLIT),
        Some(SliceIndex::of_core_decomposition(3)),
        Some(SliceIndex::of_core_decomposition(1)),
        None,
        None
    ]),
    Some(7)
));
// A matmul cut along the `in` it reduces is a cross-core reduction; cut along `mb`/`out` alone it
// is not, nor is a split that reduces nothing.
const fn matmul(cuts: &[(Dim, u32)]) -> WorkSplit {
    const MATMUL: OpDims = OpDims::of(&[
        crate::superdsc_opspec::ItDim {
            dim: Dim::Mb,
            size: crate::extent::Extent::lit(64),
            is_reduction: false,
            is_stick: false,
            df: crate::superdsc_opspec::Df::Fp16,
        },
        crate::superdsc_opspec::ItDim {
            dim: Dim::In,
            size: crate::extent::Extent::lit(256),
            is_reduction: true,
            is_stick: false,
            df: crate::superdsc_opspec::Df::Fp16,
        },
        crate::superdsc_opspec::ItDim {
            dim: Dim::Out,
            size: crate::extent::Extent::lit(256),
            is_reduction: false,
            is_stick: true,
            df: crate::superdsc_opspec::Df::Fp16,
        },
    ]);
    let splits = Splits::of(cuts);
    WorkSplit::of(&MATMUL, splits, splits.product())
}
const _: () = assert!(matmul(&[(Dim::In, 4), (Dim::Out, 8)]).reduces_across_cores());
const _: () = assert!(matmul(&[(Dim::In, 4)]).reduces_across_cores_along(Dim::In));
const _: () = assert!(!matmul(&[(Dim::Mb, 4), (Dim::Out, 8)]).reduces_across_cores());
const _: () = assert!(matmul(&[(Dim::Mb, 4)]).reduces(Dim::In));
const _: () = assert!(!BMM.reduces_across_cores() && !ONE.reduces_across_cores());
// Core names order as strings.
const _: () = assert!(name_lt(10, 2) && name_lt(1, 10) && !name_lt(2, 2) && name_lt(19, 2));

impl WorkSplit {
    /// The split a bake minted, re-stated as the constant it is: `slices` per dim, on `cores`, the
    /// op reducing over the dims of `reduced`.
    pub const fn baked(
        cores: u32,
        slices: [Option<u32>; Dim::COUNT],
        reduced: [bool; Dim::COUNT],
    ) -> WorkSplit {
        assert!(
            cores >= Self::LEAST_CORES && cores <= BUILD_CORES,
            "a split runs on one to the generation's cores"
        );
        let mut i = 0;
        while i < Dim::COUNT {
            assert!(
                !reduced[i] || slices[i].is_some(),
                "an op reduces over a dim it has"
            );
            i += 1;
        }
        WorkSplit {
            cores,
            slices,
            reduced,
        }
    }
}

impl crate::tape::Tokens for WorkSplit {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("WorkSplit", out, |w, e| {
            crate::tape::put!(e, "WorkSplit::baked({}, ", self.cores);
            self.slices.tokens(w, e);
            e.push_str(", ");
            self.reduced.tokens(w, e);
            e.push(')');
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::superdsc_opspec::{CoreBudget, Df, ItDim};
    use std::collections::BTreeMap;

    fn dim(dim: Dim, size: u32, is_stick: bool) -> ItDim {
        ItDim {
            dim,
            size: crate::extent::Extent::lit(size),
            is_reduction: false,
            is_stick,
            df: Df::Fp16,
        }
    }

    /// The decomposition the descriptor carried as `coreIdToWkSlice_` before it was derived: split
    /// dims by descending count then ascending name, the last of them varying fastest.
    fn tabled(plan: &WorkPlan) -> BTreeMap<u32, BTreeMap<&'static str, u32>> {
        let mut split_dims: Vec<(&'static str, u32)> =
            plan.splits().iter().map(|(d, s)| (d.name(), s)).collect();
        split_dims.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        (0..plan.cores_used().get().max(1))
            .map(|c| {
                let mut idx = c;
                let mut slice = BTreeMap::new();
                for (name, split) in split_dims.iter().rev() {
                    slice.insert(*name, idx % split);
                    idx /= split;
                }
                for d in plan.dims() {
                    slice.entry(d.name()).or_insert(0);
                }
                (c, slice)
            })
            .collect()
    }

    fn agrees(plan: &WorkPlan) {
        let split = WorkSplit::of_plan(plan);
        assert_eq!(split.cores(), plan.cores_used().get().max(1));
        for d in plan.dims() {
            let dim = Dim::of_name(d.name()).expect("a dim");
            assert_eq!(split.slices(dim), Some(plan.split_of(d.dim)));
            assert_eq!(
                WorkSplit::per_core_extent(d.size.get(), plan.split_of(d.dim)),
                plan.per_core_extent(d.dim)
            );
        }
        let table = tabled(plan);
        assert_eq!(table.len(), split.core_ids().len());
        for (core, slices) in &table {
            for (name, s) in slices {
                let dim = Dim::of_name(name).expect("a dim");
                assert_eq!(
                    split.slice_of(*core, dim).map(SliceIndex::get),
                    Some(*s),
                    "core {core} along {name}"
                );
            }
        }
        if !plan.splits().is_none() {
            for core in split.core_ids() {
                let at = Dim::ALL.map(|d| split.slice_of(*core, d));
                assert_eq!(split.core_at(at), Some(*core));
            }
        }
    }

    fn plan(dims: &[ItDim], splits: &[(Dim, u32)]) -> WorkPlan {
        let splits = Splits::of(splits);
        WorkPlan::divide(dims, CoreBudget::whole(), |_, _| splits).expect("a lawful split")
    }

    #[test]
    fn the_derivation_is_the_table_it_replaced() {
        let mb_out = [
            dim(Dim::Mb, 384, false),
            dim(Dim::Out, 384, true),
            dim(Dim::In, 64, false),
        ];
        agrees(&plan(&mb_out, &[(Dim::Mb, 16), (Dim::Out, 2)]));
        agrees(&plan(&mb_out, &[(Dim::Mb, 2), (Dim::Out, 2)]));
        agrees(&plan(&mb_out, &[(Dim::Mb, 4), (Dim::Out, 3)]));
        agrees(&plan(&mb_out, &[(Dim::In, 2), (Dim::Out, 6)]));
        agrees(&plan(&mb_out, &[(Dim::Mb, 2), (Dim::Out, 2), (Dim::In, 8)]));
    }

    /// One core: a split of nothing, and a dim whose extent is not a multiple of the cores
    /// (`mb = 21` on 7, the rest whole).
    #[test]
    fn one_core_and_uneven_extents() {
        let d = [
            dim(Dim::Mb, 21, false),
            dim(Dim::Out, 64, true),
            dim(Dim::Y, 32, false),
        ];
        agrees(&plan(&d, &[]));
        agrees(&plan(&d, &[(Dim::Mb, 7)]));
        agrees(&plan(&d, &[(Dim::Y, 32)]));
        assert_eq!(WorkSplit::per_core_extent(21, 2), 10);
        assert_eq!(WorkSplit::per_core_extent(1, 32), 1);
    }

    /// A replicated plan runs the whole space on every core: each core's slice of each dim is 0.
    #[test]
    fn a_replicated_plan_is_every_core_unsplit() {
        let d = [dim(Dim::Mb, 32, false), dim(Dim::Out, 64, true)];
        let p = WorkPlan::replicate(&d);
        agrees(&p);
        let split = WorkSplit::of_plan(&p);
        assert_eq!(split.cores(), BUILD_CORES);
        assert!(
            split
                .core_ids()
                .iter()
                .all(|&c| split.slice_of(c, Dim::Mb) == Some(SliceIndex::UNSPLIT))
        );
    }

    /// Core-keyed maps order their keys as strings.
    #[test]
    fn core_names_order_as_strings() {
        let split = WorkSplit::divided(slices(&[(Dim::Mb, 12)]));
        let by_name: Vec<u32> = split.core_ids_by_name().collect();
        let mut want: Vec<u32> = (0..12).collect();
        want.sort_by_key(|c| c.to_string());
        assert_eq!(by_name, want);
    }
}
