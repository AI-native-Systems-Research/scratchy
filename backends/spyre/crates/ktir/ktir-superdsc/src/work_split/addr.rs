// SPDX-License-Identifier: Apache-2.0
//! ⭐ A CORE'S START ADDRESS, AS A `const fn` — of the allocation's one base, the op's
//! [`WorkSplit`] and the operand's device frame. The descriptor carries the base and this law,
//! never a per-core list: the emitter's collision guard, the descriptor's writer and dxp all read
//! each core's start through [`CoreAddrLaw::offset`], so no stored address can disagree with the
//! split it came from.
//!
//! Core `c`'s start is `base + offset(c)`: its work-slice CORNER — along each split, ranged layout
//! dim, its slice index ([`WorkSplit::slice_of`]) times the dim's per-core extent — folded into an
//! element offset by the operand's frame (`CornerFrame`), in bytes of its word, plus, for a
//! gather's index past one stick, the stick holding the core's own entries (`IndexStick`).
//!
//! Core 0 holds every dim's slice 0, so its corner is zero and its offset is zero: the base IS core
//! 0's start, and — offsets being unsigned — the lowest start over the cores.

use super::WorkSplit;
use crate::ir::bridge::tiled_op_sdsc_op::matmul::walk;
pub use crate::ir::bridge::tiled_op_sdsc_op::matmul::walk::Fp8KernelPack;
use crate::sdsc_abstract::StickLayout;
use crate::superdsc_opspec::PageLanding;
use crate::wire::Dim;

/// The most layout places an operand has: its dims are distinct [`Dim`]s.
pub const MAX_RANK: usize = Dim::COUNT;

/// How a core's corner (an element index per layout place) becomes an element offset.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CornerFrame {
    /// Every core at the base: a core-local LX operand, whose every core's scratchpad holds only
    /// that core's own slice at its pin.
    Pinned,
    /// The view's own [`StickLayout`] over its device extents ([`StickLayout::off_dims`]).
    Layout {
        layout: StickLayout,
        ext: [usize; MAX_RANK],
    },
    /// The non-stick places folded, outermost first, into one row of the flat `[rows, stick]`
    /// tensor, and that row's stick-blocked address
    /// ([`crate::superdsc_opspec::ViewFrame::FoldedRows`]).
    FoldedRows {
        ext: [usize; MAX_RANK],
        stick: Option<usize>,
        lanes: usize,
    },
    /// A page landing's `[mb, y, x, out]`: block `mb·Y + y`, row `x`, column `out`
    /// ([`PageLanding::off`]).
    Landing { landing: PageLanding, y_ext: usize },
    /// The packed fp8 W8A8 kernel: packs of whole sticks over its named `in` and `out` places,
    /// one after another along every other place ([`walk::Fp8KernelPack::stage_off`]).
    Fp8Kernel { pack: walk::Fp8KernelPack },
}

impl CornerFrame {
    /// What a law whose steps [`Self::steps_whole`] refuses breaks.
    const WHOLE_STICKS: &str = "a packed fp8 kernel's cores start at whole sticks: its `out` step a \
                                whole packed stick of columns, its `in` step a whole pair of rows";

    /// Whether a law of `steps` over this frame starts every core at a frame's whole unit: for the
    /// packed fp8 kernel, a whole stick ([`walk::Fp8KernelPack::steps_whole_sticks`]); every
    /// other frame addresses any corner.
    const fn steps_whole(&self, steps: &[Option<(Dim, u32)>]) -> bool {
        match self {
            CornerFrame::Fp8Kernel { pack } => pack.steps_whole_sticks(steps),
            _ => true,
        }
    }
}

/// A gather's index past one stick: each core starts at the stick holding its own entries — the
/// entries before its slice along `dim` (`slice · entries a core / page`), rounded down to a whole
/// stick of `stick` entries, `stick_bytes` a stick.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct IndexStick {
    pub dim: Dim,
    /// The op's per-core extent along `dim`, in positions.
    pub per_core: u32,
    /// Positions an entry.
    pub page: u32,
    /// Entries a stick.
    pub stick: u64,
    /// Bytes a stick.
    pub stick_bytes: u64,
}

/// One operand's per-core start law: each layout place's dim and the elements a slice moves its
/// corner (none for a place no core's slice moves: unsplit, or a dim the view does not range
/// over), the frame folding the corner, the word bytes, and an index's stick term.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct CoreAddrLaw {
    rank: usize,
    steps: [Option<(Dim, u32)>; MAX_RANK],
    frame: CornerFrame,
    word: u64,
    index: Option<IndexStick>,
}

impl CoreAddrLaw {
    /// Every core at the base.
    pub(crate) const PINNED: CoreAddrLaw = CoreAddrLaw {
        rank: 0,
        steps: [None; MAX_RANK],
        frame: CornerFrame::Pinned,
        word: 0,
        index: None,
    };

    /// A view of `rank` places, `steps[li]` the dim at place `li` and its corner step when a core's
    /// slice moves it, folded by `frame` at `word` bytes an element.
    pub(crate) const fn of(
        rank: usize,
        steps: [Option<(Dim, u32)>; MAX_RANK],
        frame: CornerFrame,
        word: u64,
    ) -> CoreAddrLaw {
        assert!(rank <= MAX_RANK, "a layout of distinct dims");
        assert!(frame.steps_whole(&steps), "{}", CornerFrame::WHOLE_STICKS);
        CoreAddrLaw {
            rank,
            steps,
            frame,
            word,
            index: None,
        }
    }

    /// This law, each core also starting at its index entries' stick.
    pub(crate) const fn with_index(self, index: IndexStick) -> CoreAddrLaw {
        CoreAddrLaw {
            index: Some(index),
            ..self
        }
    }

    /// Core `core`'s start, in bytes past the allocation's base, under `work`.
    pub const fn offset(&self, work: WorkSplit, core: u32) -> u64 {
        let mut corner = [0usize; MAX_RANK];
        let mut li = 0;
        while li < self.rank {
            if let Some((dim, step)) = self.steps[li] {
                corner[li] = (slice(work, core, dim) * step) as usize;
            }
            li += 1;
        }
        let mut bytes = self.frame_off(corner.split_at(self.rank).0) * self.word;
        if let Some(ix) = self.index {
            let first = (slice(work, core, ix.dim) * ix.per_core / ix.page) as u64;
            bytes += first / ix.stick * ix.stick_bytes;
        }
        bytes
    }

    /// The element offset the law moves a corner by `n` along `dim` alone: what a view's stated
    /// blocks ([`crate::wire::Blocks`]) are proven against by the tape, one block being `n = 1`.
    /// `None` where no place of the law steps `dim` (no core's slice moves along it).
    pub const fn along(&self, dim: Dim, n: usize) -> Option<u64> {
        let mut corner = [0usize; MAX_RANK];
        let (mut li, mut stepped) = (0, false);
        while li < self.rank {
            if let Some((d, _)) = self.steps[li]
                && d.is(dim)
            {
                corner[li] = n;
                stepped = true;
            }
            li += 1;
        }
        if stepped {
            Some(self.frame_off(corner.split_at(self.rank).0))
        } else {
            None
        }
    }

    /// `corner`'s element offset, folded by the law's frame.
    const fn frame_off(&self, corner: &[usize]) -> u64 {
        match self.frame {
            CornerFrame::Pinned => 0,
            CornerFrame::Layout { layout, ext } => {
                layout.off_dims(ext.split_at(self.rank).0, corner) as u64
            }
            CornerFrame::FoldedRows { ext, stick, lanes } => {
                folded_rows_off(ext.split_at(self.rank).0, stick, corner, lanes) as u64
            }
            CornerFrame::Landing { landing, y_ext } => {
                landing.off(corner[0] * y_ext + corner[1], corner[2], corner[3]) as u64
            }
            CornerFrame::Fp8Kernel { pack } => pack.stage_off(corner),
        }
    }
}

/// Core `core`'s slice of `dim` under `work` (0 for a dim the op has not, or a core it does not run
/// on: the whole dim).
const fn slice(work: WorkSplit, core: u32, dim: Dim) -> u32 {
    match work.slice_of(core, dim) {
        Some(s) => s.get(),
        None => 0,
    }
}

/// The element offset of `corner` over `dims` folded to the flat `[rows, stick]`: the non-stick
/// places, outermost first, one row; that row's stick-blocked address.
const fn folded_rows_off(
    dims: &[usize],
    stick: Option<usize>,
    corner: &[usize],
    lanes: usize,
) -> usize {
    let (mut row, mut rows) = (0usize, 1usize);
    let mut i = 0;
    while i < dims.len() {
        let is_stick = matches!(stick, Some(s) if s == i);
        if !is_stick {
            row = row * dims[i] + corner[i];
            rows *= dims[i];
        }
        i += 1;
    }
    let (stick_ext, stick_corner) = match stick {
        Some(s) => (dims[s], corner[s]),
        None => (lanes, 0),
    };
    crate::sdsc_abstract::dev_off_stk(&[rows, stick_ext], 1, &[row, stick_corner], lanes)
}

/// The start address of an allocation on each core: its one base and its [`CoreAddrLaw`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct CoreStarts {
    base: u64,
    law: CoreAddrLaw,
}

impl CoreStarts {
    /// The allocation at `base`, each core's start under `law`.
    pub const fn new(base: u64, law: CoreAddrLaw) -> CoreStarts {
        CoreStarts { base, law }
    }

    /// The allocation's base: core 0's start, the lowest of every core's.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Its per-core law.
    pub const fn law(&self) -> CoreAddrLaw {
        self.law
    }

    /// This allocation, each core also starting at its index entries' stick.
    pub(crate) const fn with_index(self, index: IndexStick) -> CoreStarts {
        CoreStarts {
            base: self.base,
            law: self.law.with_index(index),
        }
    }

    /// Core `core`'s start under `work`.
    pub const fn at(&self, work: WorkSplit, core: u32) -> u64 {
        self.base + self.law.offset(work, core)
    }
}

// The laws, evaluated by rustc.
const fn ext(dims: &[usize]) -> [usize; MAX_RANK] {
    let mut out = [0; MAX_RANK];
    let mut i = 0;
    while i < dims.len() {
        out[i] = dims[i];
        i += 1;
    }
    out
}

const fn steps(set: &[Option<(Dim, u32)>]) -> [Option<(Dim, u32)>; MAX_RANK] {
    let mut out = [None; MAX_RANK];
    let mut i = 0;
    while i < set.len() {
        out[i] = set[i];
        i += 1;
    }
    out
}

const fn cuts(set: &[(Dim, u32)]) -> WorkSplit {
    let mut s = [None; Dim::COUNT];
    let mut i = 0;
    while i < set.len() {
        s[set[i].0 as usize] = Some(set[i].1);
        i += 1;
    }
    WorkSplit::divided(s)
}

/// A `[mb = 32, out = 256]` fp16 activation, stick-blocked, split `{mb: 2, out: 4}`: `mb`, the
/// fewer slices, is the low digit of a core's id, `out` the high.
const SPLIT: WorkSplit = cuts(&[(Dim::Mb, 2), (Dim::Out, 4)]);
const ROW_BLOCKED: CoreAddrLaw = CoreAddrLaw::of(
    2,
    steps(&[Some((Dim::Mb, 16)), Some((Dim::Out, 64))]),
    CornerFrame::Layout {
        layout: StickLayout::row_blocked_df(32, 256, crate::superdsc_opspec::Df::Fp16),
        ext: ext(&[32, 256]),
    },
    2,
);
// Core 0 is the base.
const _: () = assert!(ROW_BLOCKED.offset(SPLIT, 0) == 0);
// Core 1: mb slice 1 → row 16 of the first stick column: 16·64 elements.
const _: () = assert!(ROW_BLOCKED.offset(SPLIT, 1) == 16 * 64 * 2);
// Core 2: out slice 1 → the second stick column, 32 rows of 64 lanes past the first.
const _: () = assert!(ROW_BLOCKED.offset(SPLIT, 2) == 32 * 64 * 2);
const _: () = assert!(ROW_BLOCKED.offset(SPLIT, 7) == (3 * 32 * 64 + 16 * 64) * 2);
// A core-local operand: every core at the base.
const _: () = assert!(CoreAddrLaw::PINNED.offset(SPLIT, 5) == 0);

impl CoreAddrLaw {
    /// The law a bake minted, re-stated as the constant it is.
    ///
    /// A packed fp8 kernel's cores start at whole sticks, so a law stepping its `out` by half a
    /// packed stick is no constant:
    ///
    /// ```compile_fail,E0080
    /// use ktir_superdsc::wire::Dim;
    /// use ktir_superdsc::work_split::addr::{CoreAddrLaw, CornerFrame, Fp8KernelPack, MAX_RANK};
    /// const PACK: Fp8KernelPack = Fp8KernelPack::baked(2, { let mut e = [0; MAX_RANK]; e[0] = 2048; e[1] = 4096; e }, 0, 1);
    /// const HALF: CoreAddrLaw = CoreAddrLaw::baked(
    ///     2,
    ///     { let mut s = [None; MAX_RANK]; s[1] = Some((Dim::Out, 32)); s },
    ///     CornerFrame::Fp8Kernel { pack: PACK },
    ///     1,
    ///     None,
    /// );
    /// ```
    ///
    /// and the same law at a whole stick is:
    ///
    /// ```
    /// use ktir_superdsc::wire::Dim;
    /// use ktir_superdsc::work_split::addr::{CoreAddrLaw, CornerFrame, Fp8KernelPack, MAX_RANK};
    /// const PACK: Fp8KernelPack = Fp8KernelPack::baked(2, { let mut e = [0; MAX_RANK]; e[0] = 2048; e[1] = 4096; e }, 0, 1);
    /// const WHOLE: CoreAddrLaw = CoreAddrLaw::baked(
    ///     2,
    ///     { let mut s = [None; MAX_RANK]; s[1] = Some((Dim::Out, 64)); s },
    ///     CornerFrame::Fp8Kernel { pack: PACK },
    ///     1,
    ///     None,
    /// );
    /// ```
    pub const fn baked(
        rank: usize,
        steps: [Option<(Dim, u32)>; MAX_RANK],
        frame: CornerFrame,
        word: u64,
        index: Option<IndexStick>,
    ) -> CoreAddrLaw {
        assert!(rank <= MAX_RANK, "at most one layout place per dim");
        assert!(frame.steps_whole(&steps), "{}", CornerFrame::WHOLE_STICKS);
        CoreAddrLaw {
            rank,
            steps,
            frame,
            word,
            index,
        }
    }
}

impl crate::tape::Tokens for IndexStick {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        out.push_str("IndexStick { dim: ");
        self.dim.tokens(w, out);
        crate::tape::put!(
            out,
            ", per_core: {}, page: {}, stick: {}, stick_bytes: {} }}",
            self.per_core,
            self.page,
            self.stick,
            self.stick_bytes
        );
    }
}

impl crate::tape::Tokens for CornerFrame {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        match self {
            CornerFrame::Pinned => out.push_str("CornerFrame::Pinned"),
            CornerFrame::Layout { layout, ext } => {
                out.push_str("CornerFrame::Layout { layout: ");
                layout.tokens(w, out);
                out.push_str(", ext: ");
                ext.tokens(w, out);
                out.push_str(" }");
            }
            CornerFrame::FoldedRows { ext, stick, lanes } => {
                out.push_str("CornerFrame::FoldedRows { ext: ");
                ext.tokens(w, out);
                out.push_str(", stick: ");
                stick.tokens(w, out);
                crate::tape::put!(out, ", lanes: {lanes} }}");
            }
            CornerFrame::Landing { landing, y_ext } => {
                out.push_str("CornerFrame::Landing { landing: ");
                landing.tokens(w, out);
                crate::tape::put!(out, ", y_ext: {y_ext} }}");
            }
            CornerFrame::Fp8Kernel { pack } => {
                out.push_str("CornerFrame::Fp8Kernel { pack: ");
                pack.tokens(w, out);
                out.push_str(" }");
            }
        }
    }
}

impl crate::tape::Tokens for CoreAddrLaw {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("CoreAddrLaw", out, |w, e| {
            crate::tape::put!(e, "CoreAddrLaw::baked({}, ", self.rank);
            self.steps.tokens(w, e);
            e.push_str(", ");
            self.frame.tokens(w, e);
            crate::tape::put!(e, ", {}, ", self.word);
            self.index.tokens(w, e);
            e.push(')');
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdsc_abstract::{DeviceExtents, Span};
    use crate::superdsc_opspec::{Df, SliceIndex};

    /// The per-core start the emitter enumerated before this law: each core's corner, one by one,
    /// through the view's layout (`per_core_addr`'s loop).
    fn enumerated(
        sl: StickLayout,
        dims: &[usize],
        steps: &[Option<(Dim, u32)>],
        work: WorkSplit,
        word: u64,
    ) -> Vec<u64> {
        let ext = DeviceExtents::of_view(dims, &[], usize::MAX, &[], Span::Swept);
        (0..work.cores())
            .map(|c| {
                let corner: Vec<usize> = steps
                    .iter()
                    .map(|s| {
                        s.map_or(0, |(d, step)| {
                            (work.slice_of(c, d).unwrap_or(SliceIndex::UNSPLIT).get() * step)
                                as usize
                        })
                    })
                    .collect();
                sl.off_view(&ext, &corner) as u64 * word
            })
            .collect()
    }

    fn law(sl: StickLayout, dims: &[usize], s: &[Option<(Dim, u32)>], word: u64) -> CoreAddrLaw {
        CoreAddrLaw::of(
            dims.len(),
            steps(s),
            CornerFrame::Layout {
                layout: sl,
                ext: ext(dims),
            },
            word,
        )
    }

    fn agrees(sl: StickLayout, dims: &[usize], s: &[Option<(Dim, u32)>], work: WorkSplit, w: u64) {
        let l = law(sl, dims, s, w);
        let starts = CoreStarts::new(0x4000_0000, l);
        let want = enumerated(sl, dims, s, work, w);
        for (c, off) in (0u32..).zip(&want) {
            assert_eq!(starts.at(work, c), 0x4000_0000 + off, "core {c}");
        }
        assert_eq!(starts.at(work, 0), starts.base(), "core 0 is the base");
        assert_eq!(
            want.iter().min().copied(),
            Some(0),
            "the base is the lowest"
        );
    }

    /// Sticks first (`out` the many slices) and layout first (`mb` the many), on a stick-blocked
    /// `[mb, out]` and a row-major `[y, mb, out]`.
    #[test]
    fn the_law_is_the_enumeration_it_replaced() {
        let rb = StickLayout::row_blocked_df(64, 512, Df::Fp16);
        let s = [Some((Dim::Mb, 32)), Some((Dim::Out, 64))];
        agrees(rb, &[64, 512], &s, cuts(&[(Dim::Mb, 2), (Dim::Out, 8)]), 2);
        let s = [Some((Dim::Mb, 4)), Some((Dim::Out, 256))];
        agrees(rb, &[64, 512], &s, cuts(&[(Dim::Mb, 16), (Dim::Out, 2)]), 2);
        let flat = StickLayout::for_view_df(&[4, 32, 128], 2, Df::Fp16);
        let s = [Some((Dim::Y, 1)), Some((Dim::Mb, 8)), None];
        agrees(
            flat,
            &[4, 32, 128],
            &s,
            cuts(&[(Dim::Y, 4), (Dim::Mb, 4)]),
            2,
        );
    }

    /// One core, and an uneven split (`mb = 21` on 2 cores: 10 rows a core, the last row on none).
    #[test]
    fn one_core_and_uneven_splits() {
        let rb = StickLayout::row_blocked_df(21, 64, Df::Fp16);
        let one = WorkSplit::one_core([false, true, true, false, false]);
        agrees(rb, &[21, 64], &[None, None], one, 2);
        let s = [Some((Dim::Mb, WorkSplit::per_core_extent(21, 2))), None];
        let two = cuts(&[(Dim::Mb, 2)]);
        agrees(rb, &[21, 64], &s, two, 2);
        assert_eq!(law(rb, &[21, 64], &s, 2).offset(two, 1), 10 * 64 * 2);
    }

    /// The packed fp8 kernel's out-split, and an index's per-core stick (sticks shared by several
    /// cores, and one a core).
    #[test]
    fn fp8_and_index_terms() {
        let fp8 = CoreAddrLaw::of(
            2,
            steps(&[None, Some((Dim::Out, 128))]),
            CornerFrame::Fp8Kernel {
                pack: walk::Fp8KernelPack::of("w", &["in", "out"], &[2048, 4096]).unwrap(),
            },
            1,
        );
        let split = cuts(&[(Dim::Out, 32)]);
        // `(n/64)·(K·64)`: core c's 128 columns start 2·c stick columns in.
        assert_eq!(fp8.offset(split, 3), 3 * 2 * 2048 * 64);
        // A batched contraction's `[x, in, out]` bank of 4 packs, one a core group of 8 cores (`x`
        // the high digit): batch `x`'s cores start at its own pack, `x·K·N` — never at K row `x`.
        let bank = CoreAddrLaw::of(
            3,
            steps(&[Some((Dim::X, 1)), None, None]),
            CornerFrame::Fp8Kernel {
                pack: walk::Fp8KernelPack::of("w", &["x", "in", "out"], &[4, 2816, 768]).unwrap(),
            },
            1,
        );
        let split = cuts(&[(Dim::X, 4), (Dim::Mb, 8)]);
        for core in 0..32 {
            let x = u64::from(split.slice_of(core, Dim::X).map_or(0, |s| s.get()));
            assert_eq!(bank.offset(split, core), x * 2816 * 768);
        }
        // An index of 512 entries split 16 ways, 32 a core, 32 entries in a 128-byte stick: core
        // c starts at stick c.
        let ix = CoreAddrLaw::PINNED.with_index(IndexStick {
            dim: Dim::Mb,
            per_core: 32,
            page: 1,
            stick: 32,
            stick_bytes: 128,
        });
        let split = cuts(&[(Dim::Mb, 16)]);
        assert_eq!(ix.offset(split, 5), 5 * 128);
        // 8 entries a core: four cores share a stick.
        let ix = CoreAddrLaw::PINNED.with_index(IndexStick {
            dim: Dim::Mb,
            per_core: 8,
            page: 1,
            stick: 32,
            stick_bytes: 128,
        });
        assert_eq!(ix.offset(split, 3), 0);
        assert_eq!(ix.offset(split, 4), 128);
    }
}
