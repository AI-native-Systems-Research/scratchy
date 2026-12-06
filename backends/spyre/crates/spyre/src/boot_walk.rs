// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE COMPOSED BOOT WALK — one rank's device bytes of one weight, read straight from the
//! checkpoint's own bytes.
//!
//! A weight reaches its card through laws each stated once elsewhere: the rank's share of the
//! source ([`ShareBox`], the slice law), the device-width N-pad and the fp8 K-pad (the
//! [`PaddedShare`] the share sits in), the narrowing of a float payload to f16 and its ScalarMul
//! fold ([`ElementStep`]), and the retile into the device tile layout ([`RetileWalk`]). A
//! [`BootWalk`] composes them into one map: the device element that lays out padded-share element
//! `(row, col)` reads source element `box.row_offset(row) + col` when `(row, col)` lies in the box,
//! and is the step of a zero otherwise. No share, padded copy or narrowed copy is ever made: the
//! walk reads whichever source bytes are in hand ([`Window`]) and writes the device's.
//!
//! The composition is exact. The retile's host strides address the padded share, `rows × width`
//! elements row-major, and every stride the composition accepts is a whole number of share rows
//! ([`Step::Row`]) or a step inside one row ([`Step::Col`]), the column steps together never
//! reaching past a row ([`WalkRefusal::ColSpan`]). So each device element's padded-share index
//! `Σ coord·stride` IS `row·width + col` for the row and column sums, and the walk reads the
//! element the retile of the padded share would read.

use std::num::NonZeroUsize;
use std::ops::Range;

use scratchy_subtile::tensor_parallel::ShareBox;

use crate::sen_convert::{IeeeF16, ieee_to_sen};
use crate::stage_weight::{RetileWalk, WALK_PIECE_BYTES};

/// A float checkpoint element, which the walk narrows to IEEE f16.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatSource {
    F16,
    Bf16,
    F32,
}

impl FloatSource {
    /// The bytes one element occupies in the checkpoint.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// The element at the head of `b`, narrowed to f16 by `half`'s round-to-nearest-even.
    fn narrow(self, b: &[u8]) -> half::f16 {
        match self {
            Self::F16 => half::f16::from_le_bytes([b[0], b[1]]),
            Self::Bf16 => half::f16::from_f32(half::bf16::from_le_bytes([b[0], b[1]]).to_f32()),
            Self::F32 => half::f16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        }
    }
}

/// A ScalarMul weight fold's multiplier: the compile-time scale that commuted into its matmul's
/// weight, applied once to each narrowed f16 element (one rounding). Equal by its bits.
#[derive(Clone, Copy, Debug)]
pub struct FoldScale(f32);

impl FoldScale {
    pub const fn new(scale: f32) -> Self {
        Self(scale)
    }

    pub const fn get(self) -> f32 {
        self.0
    }
}

impl PartialEq for FoldScale {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FoldScale {}

impl std::hash::Hash for FoldScale {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.0.to_bits().hash(h);
    }
}

/// ⭐ HOW ONE DEVICE ELEMENT IS MADE OF ONE SOURCE ELEMENT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementStep {
    /// The checkpoint's fp8 E4M3 code IS the device's SEN143_FP8 code: the byte, verbatim. An fp8
    /// weight takes no fold (the fold's recognition refuses one at build).
    Fp8,
    /// A float payload: narrowed to IEEE f16, scaled by the weight's fold when it has one, then
    /// converted to the device's SEN169.
    Sen16 {
        src: FloatSource,
        fold: Option<FoldScale>,
    },
}

impl ElementStep {
    /// The bytes one source element occupies in the checkpoint.
    pub const fn source_bytes(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Sen16 { src, .. } => src.bytes(),
        }
    }

    /// The bytes one device element occupies.
    pub const fn device_bytes(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Sen16 { .. } => 2,
        }
    }

    /// The device element of the source element at the head of `src`, into the head of `dst`.
    #[inline]
    fn put(self, src: &[u8], dst: &mut [u8]) {
        match self {
            Self::Fp8 => dst[0] = src[0],
            Self::Sen16 { src: from, fold } => {
                let x = from.narrow(src);
                let x = match fold {
                    Some(f) => half::f16::from_f32(x.to_f32() * f.get()),
                    None => x,
                };
                dst[..2].copy_from_slice(&ieee_to_sen(IeeeF16(x.to_bits())).0.to_le_bytes());
            }
        }
    }

    /// A device element outside the share's box: the step of a source zero, which is what a
    /// share born zeros stages there (a negative fold makes it `-0`).
    fn pad(self) -> [u8; 2] {
        let mut d = [0u8; 2];
        self.put(&[0u8; 4], &mut d);
        d
    }
}

/// The share as the device lays it out: `rows` rows of `width` elements, the share's own extents
/// widened by the N-pad (rows) and the K-pad (width). Its box ([`ShareBox`]) reads the source;
/// the rest is pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PaddedShare {
    rows: usize,
    width: NonZeroUsize,
}

impl PaddedShare {
    pub const fn new(rows: usize, width: NonZeroUsize) -> Self {
        Self { rows, width }
    }

    /// The elements the padded share holds — the device elements of its walk.
    pub const fn elems(self) -> usize {
        self.rows * self.width.get()
    }
}

/// A retile the composition cannot state as share rows and columns, by name. The walks come
/// from the bake's layouts, so a refusal is a build failure of the model that bakes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkRefusal {
    /// The share's box is taller or wider than the padded share it sits in.
    BoxOutside {
        box_rows: usize,
        box_cols: usize,
        rows: usize,
        width: usize,
    },
    /// The retile lays out a different element count than the padded share holds.
    Extent { device: usize, share: usize },
    /// Axis `axis`'s host stride is neither whole share rows nor a step inside one.
    Mixed {
        axis: usize,
        stride: u64,
        width: usize,
    },
    /// The column steps together reach past a share row.
    ColSpan { reach: usize, width: usize },
    /// The row steps together reach past the padded share.
    RowSpan { reach: usize, rows: usize },
}

impl std::fmt::Display for WalkRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::BoxOutside {
                box_rows,
                box_cols,
                rows,
                width,
            } => write!(
                f,
                "the share's {box_rows}×{box_cols} box sits outside its {rows}×{width} padded share"
            ),
            Self::Extent { device, share } => write!(
                f,
                "the retile lays out {device} elements, the padded share holds {share}"
            ),
            Self::Mixed {
                axis,
                stride,
                width,
            } => write!(
                f,
                "retile axis {axis}'s stride {stride} is neither whole {width}-element share rows \
                 nor a step inside one"
            ),
            Self::ColSpan { reach, width } => write!(
                f,
                "the retile's column steps reach element {reach} of a {width}-element share row"
            ),
            Self::RowSpan { reach, rows } => write!(
                f,
                "the retile's row steps reach row {reach} of a {rows}-row padded share"
            ),
        }
    }
}

impl std::error::Error for WalkRefusal {}

/// One device axis's step through the padded share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Step {
    /// Whole share rows.
    Row(usize),
    /// Elements inside one share row.
    Col(usize),
}

/// One device axis: its extent and its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Axis {
    extent: usize,
    step: Step,
}

impl Axis {
    /// `at` moved `n` of this axis's steps on.
    fn add(self, at: &mut (usize, usize), n: usize) {
        match self.step {
            Step::Row(r) => at.0 += n * r,
            Step::Col(k) => at.1 += n * k,
        }
    }

    /// `at` moved `n` of this axis's steps back.
    fn sub(self, at: &mut (usize, usize), n: usize) {
        match self.step {
            Step::Row(r) => at.0 -= n * r,
            Step::Col(k) => at.1 -= n * k,
        }
    }
}

/// Source bytes in hand: the checkpoint's elements from element `first` on, as it stores them.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    first: usize,
    bytes: &'a [u8],
}

impl<'a> Window<'a> {
    pub const fn new(first: usize, bytes: &'a [u8]) -> Self {
        Self { first, bytes }
    }
}

/// ⭐ ONE RANK'S WALK OF ONE WEIGHT — its share's box over the source, the device axes as share
/// row and column steps (the innermost apart: a device ROW is one run of it), and the element step.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BootWalk {
    share: ShareBox,
    outer: Vec<Axis>,
    inner: Axis,
    step: ElementStep,
}

/// The walk at one device row: the outer axes' coordinate and the padded-share element its first
/// device element lays out.
struct Cursor {
    coord: Vec<usize>,
    at: (usize, usize),
}

impl BootWalk {
    /// ⭐ THE COMPOSITION: the retile `walk` of the `padded` share whose box over the source is
    /// `share`, each device element made by `step`. An axis whose stride is whole share rows steps
    /// rows; one that steps inside a row steps columns; one that runs through whole rows a stride
    /// at a time (a flat walk over a 2-D share) is its rows and its run of one row.
    ///
    /// # Errors
    /// [`WalkRefusal`], by name.
    pub fn compose(
        share: ShareBox,
        padded: PaddedShare,
        walk: RetileWalk<'_>,
        step: ElementStep,
    ) -> Result<Self, WalkRefusal> {
        let (rows, width) = (padded.rows, padded.width.get());
        if share.rows() > rows || share.cols() > width {
            return Err(WalkRefusal::BoxOutside {
                box_rows: share.rows(),
                box_cols: share.cols(),
                rows,
                width,
            });
        }
        let device = walk.total_elems();
        if device != padded.elems() {
            return Err(WalkRefusal::Extent {
                device,
                share: padded.elems(),
            });
        }
        let mut axes = Vec::with_capacity(walk.axes.len() + 1);
        for (axis, &(e, s)) in walk.axes.iter().enumerate() {
            let (e, s) = (e as usize, s as usize);
            if s.is_multiple_of(width) {
                axes.push(Axis {
                    extent: e,
                    step: Step::Row(s / width),
                });
            } else if s < width && e * s <= width {
                axes.push(Axis {
                    extent: e,
                    step: Step::Col(s),
                });
            } else if s < width && width.is_multiple_of(s) && (e * s).is_multiple_of(width) {
                axes.push(Axis {
                    extent: e * s / width,
                    step: Step::Row(1),
                });
                axes.push(Axis {
                    extent: width / s,
                    step: Step::Col(s),
                });
            } else {
                return Err(WalkRefusal::Mixed {
                    axis,
                    stride: s as u64,
                    width,
                });
            }
        }
        let reach = |rows_or_cols: fn(Step) -> usize| -> usize {
            axes.iter()
                .map(|a| a.extent.saturating_sub(1) * rows_or_cols(a.step))
                .sum()
        };
        let row_reach = reach(|s| match s {
            Step::Row(r) => r,
            Step::Col(_) => 0,
        });
        let col_reach = reach(|s| match s {
            Step::Row(_) => 0,
            Step::Col(k) => k,
        });
        if col_reach >= width {
            return Err(WalkRefusal::ColSpan {
                reach: col_reach,
                width,
            });
        }
        if device > 0 && row_reach >= rows {
            return Err(WalkRefusal::RowSpan {
                reach: row_reach,
                rows,
            });
        }
        let inner = axes.pop().unwrap_or(Axis {
            extent: 1,
            step: Step::Row(0),
        });
        Ok(Self {
            share,
            outer: axes,
            inner,
            step,
        })
    }

    /// How each device element is made.
    pub const fn step(&self) -> ElementStep {
        self.step
    }

    /// The device rows the walk writes (a row is one run of its innermost axis).
    pub fn device_rows(&self) -> usize {
        self.outer.iter().map(|a| a.extent).product()
    }

    /// The device bytes of one device row.
    pub fn row_bytes(&self) -> usize {
        self.inner.extent * self.step.device_bytes()
    }

    /// The device bytes the walk writes.
    pub fn device_bytes(&self) -> usize {
        self.device_rows() * self.row_bytes()
    }

    /// The cursor at device row `row`: its outer coordinate in their mixed radix.
    fn cursor(&self, row: usize) -> Cursor {
        let mut coord = vec![0; self.outer.len()];
        let mut at = (0, 0);
        let mut rest = row;
        for (c, a) in coord.iter_mut().zip(&self.outer).rev() {
            let extent = a.extent.max(1);
            *c = rest % extent;
            rest /= extent;
            a.add(&mut at, *c);
        }
        Cursor { coord, at }
    }

    /// The cursor moved to the next device row, the outer axes carried.
    fn advance(&self, cur: &mut Cursor) {
        for (c, a) in cur.coord.iter_mut().zip(&self.outer).rev() {
            *c += 1;
            a.add(&mut cur.at, 1);
            if *c < a.extent {
                return;
            }
            a.sub(&mut cur.at, *c);
            *c = 0;
        }
    }

    /// How many of the device row's leading elements lie in the box. The rest of the row is pad:
    /// along one row the walk moves one way through the share, so the box ends a row once.
    fn real(&self, at: (usize, usize)) -> usize {
        let b = &self.share;
        let (row, col) = at;
        if row >= b.rows() || col >= b.cols() {
            return 0;
        }
        let run = self.inner.extent;
        let left = |have: usize, step: usize| {
            if step == 0 {
                run
            } else {
                run.min(have.div_ceil(step))
            }
        };
        match self.inner.step {
            Step::Row(r) => left(b.rows() - row, r),
            Step::Col(k) => left(b.cols() - col, k),
        }
    }

    /// The source elements of the device row's `n` leading (real) elements, in order: `f(j, src)`.
    fn sources(&self, at: (usize, usize), n: usize, mut f: impl FnMut(usize, usize)) {
        let b = &self.share;
        let (row, col) = at;
        match self.inner.step {
            Step::Col(k) => {
                let first = b.row_offset(row) + col;
                for j in 0..n {
                    f(j, first + j * k);
                }
            }
            Step::Row(r) => {
                // Share row `i` reads from `base + (i / g)·group_stride + (i % g)·row_stride`:
                // the row carried a step at a time, a group crossed when the row passes its end.
                let g = b.group_rows().get();
                let (mut q, mut off) = (row % g, b.row_offset(row) + col);
                for j in 0..n {
                    f(j, off);
                    q += r;
                    off += r * b.row_stride();
                    while q >= g {
                        q -= g;
                        off = off + b.group_stride() - g * b.row_stride();
                    }
                }
            }
        }
    }

    /// The source elements the device row at `at` reads: its first real element's through its
    /// last's, or none. A share's rows ascend through the source ([`ShareBox`]), so the first
    /// and last real elements bound the row's reads.
    fn row_span(&self, at: (usize, usize)) -> Option<Range<usize>> {
        let n = self.real(at);
        if n == 0 {
            return None;
        }
        let b = &self.share;
        let (row, col) = at;
        let last = match self.inner.step {
            Step::Col(k) => b.row_offset(row) + col + (n - 1) * k,
            Step::Row(r) => b.row_offset(row + (n - 1) * r) + col,
        };
        Some(b.row_offset(row) + col..last + 1)
    }

    /// ⭐ THE SOURCE ELEMENTS DEVICE ROWS `rows` READ — the window that must be in hand to walk
    /// them ([`Self::fill`]), or none when every element of them is pad.
    pub fn source_span(&self, rows: Range<usize>) -> Option<Range<usize>> {
        let mut cur = self.cursor(rows.start);
        let mut span: Option<Range<usize>> = None;
        for _ in rows {
            if let Some(r) = self.row_span(cur.at) {
                span = Some(match span {
                    Some(s) => s.start.min(r.start)..s.end.max(r.end),
                    None => r,
                });
            }
            self.advance(&mut cur);
        }
        span
    }

    /// ⭐ THE WALK: device rows from `first_row` on into `out` (exactly the rows it holds), their
    /// source elements read from `win`, which holds every element [`Self::source_span`] names for
    /// them. The rows are cut into pieces that run in parallel; each piece is a contiguous run of
    /// `out`, so their writes are disjoint by construction.
    pub fn fill(&self, win: Window<'_>, first_row: usize, out: &mut [u8]) {
        use rayon::prelude::*;
        let row = self.row_bytes();
        if row == 0 {
            return;
        }
        let piece = (WALK_PIECE_BYTES / row).max(1);
        out.par_chunks_mut(piece * row)
            .enumerate()
            .for_each(|(i, o)| self.fill_rows(win, first_row + i * piece, o));
    }

    /// [`Self::fill`]'s rows, walked in order with the cursor carried.
    fn fill_rows(&self, win: Window<'_>, first_row: usize, out: &mut [u8]) {
        let (sb, db) = (self.step.source_bytes(), self.step.device_bytes());
        let pad = self.step.pad();
        let pad = &pad[..db];
        let at = |src: usize| (src - win.first) * sb;
        let mut cur = self.cursor(first_row);
        for dst in out.chunks_exact_mut(self.row_bytes()) {
            let n = self.real(cur.at);
            match (self.step, self.inner.step) {
                // A run of consecutive fp8 source elements is the device row's bytes as they are.
                (ElementStep::Fp8, Step::Col(1)) if n > 0 => {
                    let s = at(self.share.row_offset(cur.at.0) + cur.at.1);
                    dst[..n].copy_from_slice(&win.bytes[s..s + n]);
                }
                _ => self.sources(cur.at, n, |j, src| {
                    let s = at(src);
                    self.step
                        .put(&win.bytes[s..s + sb], &mut dst[j * db..(j + 1) * db]);
                }),
            }
            for p in dst[n * db..].chunks_exact_mut(db) {
                p.copy_from_slice(pad);
            }
            self.advance(&mut cur);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle_code::collective::{Rank, TpWorld, World, ranks};
    use crate::stage_weight::{Element, stage_weight};
    use scratchy_subtile::subtile_ir::SourceShape;
    use scratchy_subtile::tensor_parallel::{SourceShard, slice_source};
    use std::num::NonZeroU32;

    /// The stick the tests' tile walks run at — small, so every shape stays small.
    const STK: usize = 4;

    /// Distinct, deterministic source bytes (every bit pattern, NaNs included, is fair game:
    /// both sides apply the same arithmetic to it).
    fn source(bytes: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..bytes)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// The rank's share, cut by the slice law itself: `LR × LC` elements of the step's source.
    fn cut<T: World>(
        src: &[u8],
        step: ElementStep,
        shape: SourceShape,
        shard: SourceShard,
        rank: Rank<T>,
    ) -> Vec<u8> {
        fn of<const N: usize, T: World>(
            src: &[u8],
            shape: SourceShape,
            shard: SourceShard,
            rank: Rank<T>,
        ) -> Vec<u8> {
            slice_source(src.as_chunks::<N>().0, shape, shard, rank).into_flattened()
        }
        match step {
            ElementStep::Fp8 => of::<1, T>(src, shape, shard, rank),
            ElementStep::Sen16 {
                src: FloatSource::F16 | FloatSource::Bf16,
                ..
            } => of::<2, T>(src, shape, shard, rank),
            ElementStep::Sen16 {
                src: FloatSource::F32,
                ..
            } => of::<4, T>(src, shape, shard, rank),
        }
    }

    /// ⭐ THE STAGED PIPELINE THE WALK REPLACES, as the worker runs it: the share N-padded with
    /// zero rows and K-padded with zero row tails, every element of it narrowed to f16 and
    /// scaled by the fold, then the retile ([`stage_weight`]).
    fn staged(
        share: &[u8],
        local: (usize, usize),
        padded: (usize, usize),
        axes: &[(u64, u64)],
        step: ElementStep,
    ) -> Vec<u8> {
        let sb = step.source_bytes();
        let ((lr, lc), (rows, width)) = (local, padded);
        let mut p = vec![0u8; rows * width * sb];
        for i in 0..lr {
            p[i * width * sb..(i * width + lc) * sb]
                .copy_from_slice(&share[i * lc * sb..(i + 1) * lc * sb]);
        }
        let walk = RetileWalk { axes };
        let (host, elem) = match step {
            ElementStep::Fp8 => (p, Element::Fp8),
            ElementStep::Sen16 { src, fold } => {
                let f16: Vec<u8> = p
                    .chunks_exact(sb)
                    .flat_map(|c| {
                        let x = match src {
                            FloatSource::F16 => half::f16::from_le_bytes([c[0], c[1]]),
                            FloatSource::Bf16 => half::f16::from_f32(
                                half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
                            ),
                            FloatSource::F32 => {
                                half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            }
                        };
                        let x = match fold {
                            Some(s) => half::f16::from_f32(x.to_f32() * s.get()),
                            None => x,
                        };
                        x.to_le_bytes()
                    })
                    .collect();
                (f16, Element::F16)
            }
        };
        let mut dev = vec![0u8; walk.total_elems() * step.device_bytes()];
        stage_weight(&host, &mut dev, walk, elem);
        dev
    }

    /// The retiles the tests compose, over a padded share of `rows × width`, each where its
    /// layout applies: the gemm's disk-order tile map (`[rows/STK, width, STK]`), the logical
    /// kernel map (`[width/STK, rows, STK]`), a flat `[n/STK, STK]` map and the plain row-major
    /// walk of a weight staged untiled.
    fn walks(rows: usize, width: usize) -> Vec<Vec<(u64, u64)>> {
        let (r, w, s) = (rows as u64, width as u64, STK as u64);
        let mut out = vec![vec![(r * w, 1)]];
        if rows.is_multiple_of(STK) {
            out.push(vec![(r / s, s * w), (w, 1), (s, w)]);
        }
        if width.is_multiple_of(STK) {
            out.push(vec![(w / s, s), (r, w), (s, 1)]);
            out.push(vec![(r * w / s, s), (s, 1)]);
        }
        out
    }

    const STEPS: [ElementStep; 5] = [
        ElementStep::Fp8,
        ElementStep::Sen16 {
            src: FloatSource::F16,
            fold: None,
        },
        ElementStep::Sen16 {
            src: FloatSource::Bf16,
            fold: None,
        },
        ElementStep::Sen16 {
            src: FloatSource::Bf16,
            fold: Some(FoldScale::new(-0.5)),
        },
        ElementStep::Sen16 {
            src: FloatSource::F32,
            fold: Some(FoldScale::new(3.0)),
        },
    ];

    /// Every law over a `rows × cols` source in world `T`, every rank, every pad, every walk,
    /// every step: the composed walk's device bytes are the staged pipeline's, whole and a few
    /// device rows at a time from just the window each names.
    fn every_law<T: World>(rows: usize, cols: usize, heads: u32) -> usize {
        let w = T::RANKS as usize;
        let shape = SourceShape::lit(rows as u32, cols as u32);
        let block = |n: usize| NonZeroU32::new(n.div_ceil(w) as u32 + 1).unwrap();
        // The laws the cut admits over this shape: a plain split only where the world divides it.
        let mut shards = vec![
            SourceShard::Whole,
            SourceShard::Partial,
            SourceShard::HeadRows {
                heads: NonZeroU32::new(heads).unwrap(),
            },
            SourceShard::ColBlocks { block: block(cols) },
            SourceShard::RowBlocks { block: block(rows) },
        ];
        if rows.is_multiple_of(w) {
            shards.push(SourceShard::Rows);
        }
        if cols.is_multiple_of(w) {
            shards.push(SourceShard::Cols);
        }
        let mut checked = 0;
        for (s, step) in STEPS.into_iter().enumerate() {
            let sb = step.source_bytes();
            let src = source(rows * cols * sb, s as u64 + 7);
            for &shard in &shards {
                let (lr, lc) = shard.local_extents::<T>(shape);
                for rank in ranks::<T>() {
                    let share = cut(&src, step, shape, shard, rank);
                    let b = shard.share_box(shape, rank);
                    for rows_p in [lr, lr.next_multiple_of(STK), lr.next_multiple_of(STK) + STK] {
                        for width in [lc, lc.next_multiple_of(STK) + STK] {
                            for axes in walks(rows_p, width) {
                                let want = staged(&share, (lr, lc), (rows_p, width), &axes, step);
                                let walk = BootWalk::compose(
                                    b,
                                    PaddedShare::new(rows_p, NonZeroUsize::new(width).unwrap()),
                                    RetileWalk { axes: &axes },
                                    step,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("{shard:?} rank {} {axes:?}: {e}", rank.get())
                                });
                                assert_eq!(walk.device_bytes(), want.len());
                                let mut got = vec![0xA5u8; want.len()];
                                walk.fill(Window::new(0, &src), 0, &mut got);
                                assert_eq!(
                                    got,
                                    want,
                                    "{shard:?} rank {} of {w}, padded {rows_p}×{width}, {axes:?}, \
                                     {step:?}",
                                    rank.get()
                                );
                                // A few device rows at a time, from only their window.
                                let per = STK - 1;
                                let rb = walk.row_bytes();
                                let mut part = vec![0x5Au8; want.len()];
                                for first in (0..walk.device_rows()).step_by(per) {
                                    let last = (first + per).min(walk.device_rows());
                                    let win = match walk.source_span(first..last) {
                                        Some(span) => Window::new(
                                            span.start,
                                            &src[span.start * sb..span.end * sb],
                                        ),
                                        None => Window::new(0, &[]),
                                    };
                                    walk.fill(win, first, &mut part[first * rb..last * rb]);
                                }
                                assert_eq!(part, want, "{shard:?} windowed, {axes:?}, {step:?}");
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        checked
    }

    #[test]
    fn the_composed_walk_is_the_staged_pipeline_for_every_law() {
        let mut checked = 0;
        checked += every_law::<TpWorld<1>>(12, 10, 2);
        checked += every_law::<TpWorld<2>>(12, 10, 2);
        checked += every_law::<TpWorld<4>>(16, 12, 4);
        // A source whose width the world does not divide: the block laws' zero tails.
        checked += every_law::<TpWorld<4>>(16, 9, 4);
        assert!(checked > 1000, "{checked} cases");
    }

    /// The row-parallel weight the boot reads most: every rank's tile of a K-split gemm weight
    /// reads the SAME source rows, so one window serves the world.
    #[test]
    fn a_k_split_tile_reads_the_same_rows_on_every_rank() {
        type W = TpWorld<4>;
        let (n, k) = (8usize, 16usize);
        // Disk `[n, k]`, the K-split (logical `Rows`) a column block of it.
        let shape = SourceShape::lit(n as u32, k as u32);
        let shard = SourceShard::Cols;
        let (lr, lc) = shard.local_extents::<W>(shape);
        let axes = [
            ((lr / STK) as u64, (STK * lc) as u64),
            (lc as u64, 1),
            (STK as u64, lc as u64),
        ];
        let spans: Vec<_> = ranks::<W>()
            .map(|r| {
                let walk = BootWalk::compose(
                    shard.share_box(shape, r),
                    PaddedShare::new(lr, NonZeroUsize::new(lc).unwrap()),
                    RetileWalk { axes: &axes },
                    ElementStep::Fp8,
                )
                .unwrap();
                // Device tile 0 is its first `lc` device rows.
                walk.source_span(0..lc).unwrap()
            })
            .collect();
        for (r, s) in spans.iter().enumerate() {
            assert_eq!(s.start, r * lc, "rank {r} starts at its column block");
            assert_eq!(
                s.end,
                (STK - 1) * k + (r + 1) * lc,
                "rank {r} ends in tile row 3"
            );
        }
    }

    /// A stride that is neither whole share rows nor inside one is refused by name.
    #[test]
    fn a_stride_across_rows_is_refused() {
        let b = SourceShard::Whole.share_box::<TpWorld<1>>(SourceShape::lit(4, 6), Rank::of::<0>());
        let got = BootWalk::compose(
            b,
            PaddedShare::new(4, NonZeroUsize::new(6).unwrap()),
            RetileWalk {
                axes: &[(3, 8), (8, 1)],
            },
            ElementStep::Fp8,
        );
        assert_eq!(
            got,
            Err(WalkRefusal::Mixed {
                axis: 0,
                stride: 8,
                width: 6
            })
        );
    }
}
