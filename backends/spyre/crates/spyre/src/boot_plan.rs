// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE BOOT'S READ PLAN — every rank's walk of every weight, its source cut into windows that
//! are each read once and walked by every rank that needs them.
//!
//! Every card stages its weights in one order (their placement order). For each weight the plan
//! takes every rank's [`BootWalk`], its device-row groups (a device tile, a share row:
//! [`BootWalk::group_rows`]) and each group's source span ([`BootWalk::group_span`]), and cuts
//! the weight's source between spans into windows of about [`READ_WINDOW_BYTES`], and at every
//! seam where the next span is a rank's the window does not already serve. No group straddles
//! a cut, so every group reads exactly one window, and a source element no rank reads lies in
//! no window; no window holds one rank's late rows beside another's early ones, so its first
//! device row is where each of its readers meets it. The windows are ordered by that row,
//! and every rank meets its windows in that order ([`PlanRefusal::OutOfOrder`] otherwise). So a
//! reader that reads the windows in order into a bounded pool, and returns a window once every
//! rank that reads it is past it, only ever waits for a window it is already reading.

//!
//! The bake plays the plan ([`BootPlan::new`]) over the walks it composes and states the result
//! as a static ([`BootPlan::baked`]): a boot reads it, never re-derives it.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::ops::Range;

use crate::boot_walk::BootWalk;
use crate::bundle_code::collective::{PerRank, Rank, World};

/// The device bytes one read window's elements make, at most — a hand-tuned constant: a few whole
/// network-filesystem reads, several in flight inside the boot's memory budget. Stated in the
/// device's element, which the bake knows, so an fp8 or 16-bit float window reads this many
/// source bytes and an f32 one twice as many. A window is larger only where the walks leave no
/// cut inside it (one group whose own span is larger).
pub const READ_WINDOW_BYTES: usize = 8 << 20;

/// One window: the weight it reads, the source elements it holds, and how many ranks read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanWindow {
    weight: usize,
    elems: Range<usize>,
    readers: u32,
}

impl PlanWindow {
    /// Re-mint a window the bake's plan states ([`BootPlan::baked`]).
    pub const fn baked(weight: usize, elems: Range<usize>, readers: u32) -> Self {
        Self {
            weight,
            elems,
            readers,
        }
    }

    /// The weight, by its position in the boot order.
    pub const fn weight(&self) -> usize {
        self.weight
    }

    /// The source elements the window holds.
    pub fn elems(&self) -> Range<usize> {
        self.elems.clone()
    }

    /// The ranks that walk the window: it returns to the pool once this many are past it.
    pub const fn readers(&self) -> u32 {
        self.readers
    }
}

/// One run of a rank's device rows of one weight, and the window it reads — none when every
/// element of the run is pad.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    rows: Range<usize>,
    window: Option<usize>,
}

impl Piece {
    /// Re-mint a piece the bake's plan states ([`BootPlan::baked`]).
    pub const fn baked(rows: Range<usize>, window: Option<usize>) -> Self {
        Self { rows, window }
    }

    /// The device rows, in the rank's walk of the weight.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The window the rows read, by its position in the read order.
    pub const fn window(&self) -> Option<usize> {
        self.window
    }
}

/// A plan the reader could not play, by name. The walks come from the bake, so a refusal is a
/// build failure of the model that bakes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanRefusal {
    /// Rank `rank` meets weight `weight`'s windows out of the order the reader reads them in.
    OutOfOrder { weight: usize, rank: u32 },
}

impl std::fmt::Display for PlanRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::OutOfOrder { weight, rank } => write!(
                f,
                "rank {rank} walks weight {weight}'s read windows out of the order they are read in"
            ),
        }
    }
}

impl std::error::Error for PlanRefusal {}

/// ⭐ THE PLAN: every window in read order, and every rank's pieces of every weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootPlan<T: World> {
    windows: Cow<'static, [PlanWindow]>,
    /// Every rank's pieces of every weight, rank after rank, each rank's weights in boot order,
    /// each weight's pieces in device order.
    pieces: Cow<'static, [Piece]>,
    /// Where each rank's weight's pieces begin in `pieces` (rank-major), and their end last:
    /// `weights · RANKS + 1` entries.
    starts: Cow<'static, [usize]>,
    world: PhantomData<T>,
}

/// ⭐ ONE WEIGHT OF THE BOOT — the source it binds, the elements its whole checkpoint tensor
/// holds, and every rank's walk of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootWeight<T: World> {
    id: u32,
    elems: usize,
    /// One per rank of `T`, in rank order.
    walks: Cow<'static, [BootWalk]>,
    world: PhantomData<T>,
}

impl<T: World> BootWeight<T> {
    /// Source `id`, `elems` checkpoint elements, walked by `walks`.
    pub fn new(id: u32, elems: usize, walks: PerRank<T, BootWalk>) -> Self {
        Self {
            id,
            elems,
            walks: Cow::Owned(walks.into_values().collect()),
            world: PhantomData,
        }
    }

    /// Re-mint a weight the bake states in a `static`: a `const fn`, so walks that are not one
    /// per rank of world `T` fail the build of the crate that bakes them.
    pub const fn baked(id: u32, elems: usize, walks: &'static [BootWalk]) -> Self {
        assert!(
            walks.len() == T::RANKS as usize,
            "a baked boot weight states one walk per rank of its world"
        );
        Self {
            id,
            elems,
            walks: Cow::Borrowed(walks),
            world: PhantomData,
        }
    }

    /// The source the weight binds.
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// The elements the whole checkpoint tensor holds.
    pub const fn elems(&self) -> usize {
        self.elems
    }

    /// Rank `r`'s walk.
    pub fn walk(&self, r: Rank<T>) -> &BootWalk {
        // `r < T::RANKS == self.walks.len()` by both constructors.
        &self.walks[r.get() as usize]
    }

    /// Every rank with its walk, in rank order.
    pub fn walks(&self) -> impl Iterator<Item = (Rank<T>, &BootWalk)> {
        crate::bundle_code::collective::ranks::<T>().zip(self.walks.iter())
    }
}

/// ⭐ THE WORLD'S BOOT, AS THE BAKE STATES IT — every weight the session stages, in boot order,
/// and the read plan over their walks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootTraversal<T: World> {
    weights: Cow<'static, [BootWeight<T>]>,
    plan: BootPlan<T>,
}

impl<T: World> BootTraversal<T> {
    /// `weights`, in boot order, and the plan over them ([`BootPlan::new`]).
    ///
    /// # Errors
    /// [`PlanRefusal`], by name.
    pub fn new(weights: Vec<BootWeight<T>>) -> Result<Self, PlanRefusal> {
        let plan = BootPlan::new(&weights)?;
        Ok(Self {
            weights: Cow::Owned(weights),
            plan,
        })
    }

    /// Re-mint the traversal the bake states in a `static`: its weights and its plan's parts
    /// ([`BootPlan::baked`]). A `const fn`, so a plan that does not state every weight on every
    /// rank fails the build of the crate that bakes it.
    pub const fn baked(
        weights: &'static [BootWeight<T>],
        windows: &'static [PlanWindow],
        pieces: &'static [Piece],
        starts: &'static [usize],
    ) -> Self {
        assert!(
            starts.len() == weights.len() * T::RANKS as usize + 1,
            "a baked boot plan states every weight on every rank of its world"
        );
        Self {
            weights: Cow::Borrowed(weights),
            plan: BootPlan::baked(windows, pieces, starts),
        }
    }

    /// Every weight, in boot order.
    pub fn weights(&self) -> &[BootWeight<T>] {
        &self.weights
    }

    /// The read plan.
    pub const fn plan(&self) -> &BootPlan<T> {
        &self.plan
    }
}

/// One group of one rank's walk: its rank, its device rows and the source elements they read.
struct Group {
    rank: usize,
    rows: Range<usize>,
    span: Range<usize>,
}

impl<T: World> BootPlan<T> {
    /// The plan for `weights`, in boot order.
    ///
    /// # Errors
    /// [`PlanRefusal`], by name.
    pub fn new(weights: &[BootWeight<T>]) -> Result<Self, PlanRefusal> {
        let mut windows = Vec::new();
        let mut pieces =
            PerRank::<T, Vec<Vec<Piece>>>::from_fn(|_| Vec::with_capacity(weights.len()));
        for (w, weight) in weights.iter().enumerate() {
            let db = weight
                .walks()
                .map(|(_, k)| k.step().device_bytes())
                .max()
                .unwrap_or(1);
            let target = (READ_WINDOW_BYTES / db).max(1);
            // Every rank's groups that read anything, and where they read.
            let mut groups: Vec<Group> = Vec::new();
            for (rank, walk) in weight.walks() {
                let (rows, per) = (walk.device_rows(), walk.group_rows().get());
                for (g, first) in (0..rows).step_by(per).enumerate() {
                    let rows = first..(first + per).min(rows);
                    if let Some(span) = walk.group_span(g) {
                        groups.push(Group {
                            rank: rank.get() as usize,
                            rows,
                            span,
                        });
                    }
                }
            }
            // Cut between spans: a span that overlaps the open window joins it (a cut lies only
            // where no span crosses it); one past it joins only while the window stays inside
            // the target AND the span's rank already reads the window. So a window never holds
            // one rank's late rows beside another rank's early ones — the seam between two
            // ranks' contiguous shares is a cut — and every window's first device row is where
            // each of its readers meets it.
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&g| (groups[g].span.start, groups[g].span.end));
            let mut cuts: Vec<Range<usize>> = Vec::new();
            let mut open_ranks: Vec<usize> = Vec::new();
            for &g in &order {
                let (s, rank) = (&groups[g].span, groups[g].rank);
                match cuts.last_mut() {
                    Some(open)
                        if s.start < open.end
                            || (s.end - open.start <= target && open_ranks.contains(&rank)) =>
                    {
                        open.end = open.end.max(s.end);
                        if !open_ranks.contains(&rank) {
                            open_ranks.push(rank);
                        }
                    }
                    _ => {
                        cuts.push(s.clone());
                        open_ranks.clear();
                        open_ranks.push(rank);
                    }
                }
            }
            // Each group's window, and each window's first device row and readers.
            let window_of =
                |span: &Range<usize>| cuts.partition_point(|c| c.start <= span.start) - 1;
            let mut first_row = vec![usize::MAX; cuts.len()];
            let mut readers = vec![Vec::<usize>::new(); cuts.len()];
            for g in &groups {
                let k = window_of(&g.span);
                first_row[k] = first_row[k].min(g.rows.start);
                if !readers[k].contains(&g.rank) {
                    readers[k].push(g.rank);
                }
            }
            // The read order: by first device row, then by source.
            let mut read: Vec<usize> = (0..cuts.len()).collect();
            read.sort_by_key(|&k| (first_row[k], cuts[k].start));
            let mut position = vec![0usize; cuts.len()];
            for (at, &k) in read.iter().enumerate() {
                position[k] = windows.len() + at;
            }
            for &k in &read {
                windows.push(PlanWindow {
                    weight: w,
                    elems: cuts[k].clone(),
                    readers: readers[k].len() as u32,
                });
            }
            // Each rank's pieces: its groups in device order, a run of groups on one window one
            // piece, every window met in read order.
            for (rank, walk) in weight.walks() {
                let r = rank.get() as usize;
                let mut mine: Vec<Piece> = Vec::new();
                let mut by_row = groups.iter().filter(|g| g.rank == r).peekable();
                let (rows, per) = (walk.device_rows(), walk.group_rows().get());
                let mut last = None;
                for first in (0..rows).step_by(per) {
                    let rows = first..(first + per).min(rows);
                    let window = match by_row.peek() {
                        Some(g) if g.rows == rows => {
                            by_row.next().map(|g| position[window_of(&g.span)])
                        }
                        _ => None,
                    };
                    if let Some(k) = window {
                        if last.is_some_and(|l| k < l) {
                            return Err(PlanRefusal::OutOfOrder {
                                weight: w,
                                rank: rank.get(),
                            });
                        }
                        last = Some(k);
                    }
                    match mine.last_mut() {
                        Some(p) if p.window == window && p.rows.end == rows.start => {
                            p.rows.end = rows.end;
                        }
                        _ => mine.push(Piece { rows, window }),
                    }
                }
                pieces.get_mut(rank).push(mine);
            }
        }
        let mut flat = Vec::new();
        let mut starts = Vec::with_capacity(T::RANKS as usize * weights.len() + 1);
        for mine in pieces.into_values().flatten() {
            starts.push(flat.len());
            flat.extend(mine);
        }
        starts.push(flat.len());
        Ok(Self {
            windows: Cow::Owned(windows),
            pieces: Cow::Owned(flat),
            starts: Cow::Owned(starts),
            world: PhantomData,
        })
    }

    /// ⭐ RE-MINT THE PLAN THE BAKE PLAYED ([`Self::new`]) and states in a `static`: its windows,
    /// its pieces and where each rank's weight's begin, as [`Self::windows`], [`Self::pieces`] and
    /// the starts the bake read off them. A `const fn`, so starts that are not one per rank of
    /// world `T` per weight, plus their end, fail the build of the crate that bakes them.
    pub const fn baked(
        windows: &'static [PlanWindow],
        pieces: &'static [Piece],
        starts: &'static [usize],
    ) -> Self {
        assert!(
            !starts.is_empty() && (starts.len() - 1).is_multiple_of(T::RANKS as usize),
            "a baked boot plan states one start per rank of its world per weight, and their end"
        );
        Self {
            windows: Cow::Borrowed(windows),
            pieces: Cow::Borrowed(pieces),
            starts: Cow::Borrowed(starts),
            world: PhantomData,
        }
    }

    /// Every window, in the order the reader reads them.
    pub fn windows(&self) -> &[PlanWindow] {
        &self.windows
    }

    /// Every rank's pieces of every weight, rank after rank, each weight's in boot order.
    pub fn all_pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// Where each rank's weight's pieces begin in [`Self::all_pieces`], rank-major, and their
    /// end last.
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// The weights the plan reads, in boot order.
    pub fn weights(&self) -> usize {
        (self.starts.len() - 1) / T::RANKS as usize
    }

    /// Rank `r`'s pieces of weight `w` (boot order).
    pub fn pieces(&self, r: Rank<T>, w: usize) -> &[Piece] {
        let at = r.get() as usize * self.weights() + w;
        &self.pieces[self.starts[at]..self.starts[at + 1]]
    }

    /// The source elements the plan reads, every window once.
    pub fn read_elems(&self) -> usize {
        self.windows.iter().map(|w| w.elems.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boot_walk::{DeviceStep, PaddedShare, SourceElement, Window};
    use crate::bundle_code::collective::{TpWorld, ranks};
    use crate::stage_weight::RetileWalk;
    use scratchy_subtile::subtile_ir::SourceShape;
    use scratchy_subtile::tensor_parallel::SourceShard;
    use std::num::NonZeroUsize;

    type W = TpWorld<4>;
    const STK: usize = 4;

    /// Every rank's disk-order gemm walk of an `[n, k]` fp8 source under `shard` (its disk law).
    fn gemm(n: usize, k: usize, shard: SourceShard) -> BootWeight<W> {
        let shape = SourceShape::lit(n as u32, k as u32);
        let (lr, lc) = shard.local_extents::<W>(shape);
        let axes = [
            ((lr / STK) as u64, (STK * lc) as u64),
            (lc as u64, 1),
            (STK as u64, lc as u64),
        ];
        let walks = PerRank::from_fn(|r: Rank<W>| {
            BootWalk::compose(
                shard.share_box(shape, r),
                PaddedShare::new(lr, NonZeroUsize::new(lc).unwrap()),
                RetileWalk { axes: &axes },
                DeviceStep::Fp8,
            )
            .unwrap()
        });
        BootWeight::new(0, n * k, walks)
    }

    /// Plays the plan: every rank's pieces walked from only their windows' bytes equal the walk
    /// over the whole source.
    fn plays(plan: &BootPlan<W>, weights: &[BootWeight<W>], src: &[Vec<u8>]) {
        assert_eq!(plan.weights(), weights.len());
        for r in ranks::<W>() {
            for (w, weight) in weights.iter().enumerate() {
                let pieces = plan.pieces(r, w);
                let walk = weight.walk(r).play(SourceElement::Fp8).unwrap();
                let mut want = vec![0u8; walk.walk().device_bytes()];
                walk.fill(Window::new(0, &src[w]), 0, &mut want);
                let mut got = vec![0u8; walk.walk().device_bytes()];
                let rb = walk.walk().row_bytes();
                for p in pieces {
                    let rows = p.rows();
                    let out = &mut got[rows.start * rb..rows.end * rb];
                    match p.window() {
                        Some(k) => {
                            let win = &plan.windows()[k];
                            assert_eq!(win.weight(), w);
                            let e = win.elems();
                            walk.fill(Window::new(e.start, &src[w][e]), rows.start, out);
                        }
                        None => walk.fill(Window::new(0, &[]), rows.start, out),
                    }
                }
                assert_eq!(got, want, "rank {} weight {w}", r.get());
            }
        }
    }

    /// A K-split weight (every rank reads every disk row), an N-split one (each rank its own
    /// rows) and a replicated one, each larger than a window: each source element is read once,
    /// and every rank's pieces play.
    #[test]
    fn every_element_is_read_once_and_every_rank_plays() {
        let (n, k) = (3072usize, 4096usize);
        assert!(
            n * k > READ_WINDOW_BYTES,
            "the weights span several windows"
        );
        let weights = [
            gemm(n, k, SourceShard::Cols),
            gemm(n, k, SourceShard::Rows),
            gemm(n, k, SourceShard::Whole),
        ];
        let src: Vec<Vec<u8>> = (0..weights.len())
            .map(|w| (0..n * k).map(|i| (i * 31 + w * 7) as u8).collect())
            .collect();
        let plan = BootPlan::<W>::new(&weights).unwrap();
        assert_eq!(plan.read_elems(), weights.len() * n * k);
        assert!(plan.windows().len() > weights.len(), "{:?}", plan.windows());
        assert!(
            plan.windows()
                .iter()
                .all(|w| w.elems().len() <= READ_WINDOW_BYTES),
            "{:?}",
            plan.windows()
        );
        // The K-split's and the replicated weight's windows are read by all four ranks; an
        // N-split's ranks' blocks sit side by side on disk, so a window holds a few of them.
        let readers = |w: usize| -> Vec<u32> {
            plan.windows()
                .iter()
                .filter(|x| x.weight() == w)
                .map(|x| x.readers())
                .collect()
        };
        assert!(readers(0).iter().all(|&r| r == 4), "{:?}", readers(0));
        assert!(readers(1).iter().all(|&r| r < 4), "{:?}", readers(1));
        assert!(readers(2).iter().all(|&r| r == 4), "{:?}", readers(2));
        plays(&plan, &weights, &src);
    }

    /// An N-split whose every rank's contiguous share spans several windows, even and padded
    /// (the last rank's block four rows short): the seam between two ranks' rows is a cut, so
    /// every rank meets its windows in read order and the pieces play.
    #[test]
    fn a_rank_share_past_a_window_is_cut_at_its_seam() {
        let (n, k) = (8192usize, 12288usize);
        assert!(
            n / 4 * k > READ_WINDOW_BYTES,
            "a rank's share spans several windows"
        );
        let padded = n - 4;
        let weights = [
            (n, gemm(n, k, SourceShard::Rows)),
            (
                padded,
                gemm(
                    padded,
                    k,
                    SourceShard::RowBlocks {
                        block: std::num::NonZeroU32::new(2048).unwrap(),
                    },
                ),
            ),
        ];
        let src: Vec<Vec<u8>> = weights
            .iter()
            .enumerate()
            .map(|(w, &(n, _))| (0..n * k).map(|i| (i * 13 + w * 5) as u8).collect())
            .collect();
        let weights = weights.map(|(_, walks)| walks);
        let plan = BootPlan::<W>::new(&weights).unwrap();
        assert_eq!(plan.read_elems(), (n + padded) * k);
        assert!(plan.windows().iter().all(|w| w.readers() == 1));
        plays(&plan, &weights, &src);
    }

    /// A Partial source past rank 0 reads nothing: those ranks' pieces are pad.
    #[test]
    fn a_partial_source_is_read_by_rank_zero_alone() {
        let (n, k) = (16usize, 64usize);
        let weights = [gemm(n, k, SourceShard::Partial)];
        let src = vec![(0..n * k).map(|i| i as u8).collect::<Vec<u8>>()];
        let plan = BootPlan::<W>::new(&weights).unwrap();
        assert!(plan.windows().iter().all(|w| w.readers() == 1));
        for r in ranks::<W>().skip(1) {
            assert!(plan.pieces(r, 0).iter().all(|p| p.window().is_none()));
        }
        plays(&plan, &weights, &src);
    }

    /// The traversal the bake states re-mints as the one it played: its weights, its windows,
    /// its pieces and their starts.
    #[test]
    fn a_baked_traversal_is_the_played_one() {
        let weights = vec![
            gemm(16, 64, SourceShard::Cols),
            gemm(16, 64, SourceShard::Partial),
        ];
        let played = BootTraversal::<W>::new(weights.clone()).unwrap();
        let p = played.plan();
        let baked = BootTraversal::<W>::baked(
            Vec::leak(weights),
            Vec::leak(p.windows().to_vec()),
            Vec::leak(p.all_pieces().to_vec()),
            Vec::leak(p.starts().to_vec()),
        );
        assert_eq!(baked, played);
        assert_eq!(baked.plan().weights(), 2);
    }
}
