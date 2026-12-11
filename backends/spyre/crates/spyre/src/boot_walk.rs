// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE COMPOSED BOOT WALK — one rank's device bytes of one weight, read straight from the
//! checkpoint's own bytes.
//!
//! A weight reaches its card through laws each stated once elsewhere: the rank's share of the
//! source ([`ShareBox`], the slice law), the device-width N-pad and the fp8 K-pad (the
//! [`PaddedShare`] the share sits in), the narrowing of a float payload to f16 and its ScalarMul
//! fold ([`ElementStep`]), and the retile into the device tile layout ([`RetileWalk`]). A
//! [`BootWalk`] composes them into one map: the device element that lays out padded-share element
//! `(row, col)` reads source element `box.row_offset(row) + col` when `row` is one of the box's
//! real rows ([`ShareBox::rows_from`]) and `col` lies inside its columns, and is the step of a zero
//! otherwise. No share, padded copy or narrowed copy is ever made: the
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

use scratchy_subtile::tensor_parallel::{ShareBox, ShareRows};

use crate::sen_convert::{IeeeF16, ieee_to_sen};
use crate::stage_weight::RetileWalk;

/// The device bytes one parallel piece of a fill writes, at most — a hand-tuned constant: a boot
/// stream fills one ring window (1 MiB) at a time, so a window spreads over sixteen pieces and
/// every card's fill over the cores. A piece is whole device rows; a row wider than this is a
/// piece of its own.
const FILL_PIECE_BYTES: usize = 64 << 10;

/// The source bytes one transpose block reads from each share row, at most — a hand-tuned
/// constant: one cache line, so a block reads each line it touches once
/// ([`BootWalk::fill_rows`]).
const TRANSPOSE_LINE: usize = 64;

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

/// ⭐ THE BAKE'S HALF OF AN ELEMENT STEP — the device element a weight is made of, and its fold.
/// The checkpoint's half, the element the bytes on disk are, is its header's ([`SourceElement`]);
/// the two pair into the whole step at the door ([`Self::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceStep {
    /// The device's SEN143_FP8 code, made of an fp8 checkpoint code.
    Fp8,
    /// The device's SEN169, made of a float payload scaled by the weight's fold when it has one.
    Sen16 { fold: Option<FoldScale> },
}

impl DeviceStep {
    /// The bytes one device element occupies.
    pub const fn device_bytes(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Sen16 { .. } => 2,
        }
    }

    /// ⭐ THE PAIRING: the whole step that makes this device element of checkpoint element `src`
    /// — an fp8 code of an fp8 code, a SEN169 of a float — or none, when no step makes one of
    /// the other.
    pub const fn of(self, src: SourceElement) -> Option<ElementStep> {
        match (self, src) {
            (Self::Fp8, SourceElement::Fp8) => Some(ElementStep::Fp8),
            (Self::Sen16 { fold }, SourceElement::Float(src)) => {
                Some(ElementStep::Sen16 { src, fold })
            }
            (Self::Fp8, SourceElement::Float(_)) | (Self::Sen16 { .. }, SourceElement::Fp8) => None,
        }
    }
}

/// The element a checkpoint tensor's bytes are, as its header states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceElement {
    /// An fp8 E4M3 code.
    Fp8,
    /// A float payload.
    Float(FloatSource),
}

impl SourceElement {
    /// The bytes one element occupies in the checkpoint.
    pub const fn bytes(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Float(f) => f.bytes(),
        }
    }
}

/// ⭐ HOW ONE DEVICE ELEMENT IS MADE OF ONE SOURCE ELEMENT — both halves, paired
/// ([`DeviceStep::of`]).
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
    /// The bake's half of the step.
    pub const fn device(self) -> DeviceStep {
        match self {
            Self::Fp8 => DeviceStep::Fp8,
            Self::Sen16 { fold, .. } => DeviceStep::Sen16 { fold },
        }
    }

    /// The checkpoint's half of the step.
    pub const fn source(self) -> SourceElement {
        match self {
            Self::Fp8 => SourceElement::Fp8,
            Self::Sen16 { src, .. } => SourceElement::Float(src),
        }
    }

    /// The bytes one source element occupies in the checkpoint.
    pub const fn source_bytes(self) -> usize {
        self.source().bytes()
    }

    /// The bytes one device element occupies.
    pub const fn device_bytes(self) -> usize {
        self.device().device_bytes()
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
                dst[..2]
                    .copy_from_slice(&ieee_to_sen(IeeeF16::new(x.to_bits())).get().to_le_bytes());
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

/// `out` laid with the device element `pad`, element after element, as one run.
fn pad_run(out: &mut [u8], pad: &[u8]) {
    match *pad {
        [b] => out.fill(b),
        [a, b] => out.as_chunks_mut::<2>().0.fill([a, b]),
        _ => {
            for p in out.chunks_exact_mut(pad.len()) {
                p.copy_from_slice(pad);
            }
        }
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
    /// The retile's axes compose into more share axes than a walk holds ([`MAX_AXES`]).
    TooManyAxes { axes: usize },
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
            Self::TooManyAxes { axes } => write!(
                f,
                "the retile's {axes} axes compose into more than the {MAX_AXES} share axes a walk \
                 holds"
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

/// The share axes a walk holds, at most — a capacity, not a law of any layout: each retile axis
/// composes into one share axis or two ([`BootWalk::compose`]), so every retile of up to four
/// axes fits, and one that composes into more is refused by name ([`WalkRefusal::TooManyAxes`]).
pub const MAX_AXES: usize = 8;

/// A walk's share axes, outermost first, held inline so a walk is a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Axes {
    items: [Axis; MAX_AXES],
    len: usize,
}

impl Axes {
    /// The axis an unused slot holds: every slot past `len` is this one, so two lists of the same
    /// axes are equal.
    const UNUSED: Axis = Axis {
        extent: 1,
        step: Step::Row(0),
    };

    const EMPTY: Self = Self {
        items: [Self::UNUSED; MAX_AXES],
        len: 0,
    };

    /// `a` after the last axis, or `false` when every slot is taken.
    const fn push(&mut self, a: Axis) -> bool {
        if self.len == MAX_AXES {
            return false;
        }
        self.items[self.len] = a;
        self.len += 1;
        true
    }

    /// The last axis, taken off.
    const fn pop(&mut self) -> Option<Axis> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let a = self.items[self.len];
        self.items[self.len] = Self::UNUSED;
        Some(a)
    }

    const fn as_slice(&self) -> &[Axis] {
        self.items.split_at(self.len).0
    }
}

/// ⭐ ONE RANK'S WALK OF ONE WEIGHT — its share's box over the source, the device axes as share
/// row and column steps (the innermost apart: a device ROW is one run of it), and the bake's half
/// of the element step. A constant: the bake states its inputs, and its composition
/// ([`Self::compose`]) runs in the crate that bakes it. It is played with the checkpoint's half
/// of the step ([`Self::play`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BootWalk {
    share: ShareBox,
    outer: Axes,
    inner: Axis,
    step: DeviceStep,
    /// The innermost axes as a transpose, when they are one ([`Transpose::of`]).
    transpose: Option<Transpose>,
}

/// ⭐ A WALK AND ITS WHOLE ELEMENT STEP — minted only by [`BootWalk::play`], so the step's
/// device half is the walk's own.
#[derive(Clone, Copy, Debug)]
pub struct PlayedWalk<'a> {
    walk: &'a BootWalk,
    step: ElementStep,
}

/// ⭐ THE WALK'S INNERMOST AXES AS A TRANSPOSE — `runs` runs of `run` consecutive share elements,
/// one `rows`-row step apart down the share (a SUPER-ROW, `per` device rows), the axis `col`
/// outside them one run's width on along the share row. Consecutive super-rows then read the
/// same share rows a run further on each, so a block of them reads each share row's columns
/// once, as the run of bytes they are ([`BootWalk::fill_rows`]). Derived once, from the axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Transpose {
    col: usize,
    runs: usize,
    rows: usize,
    run: usize,
    per: usize,
}

impl Transpose {
    /// The transpose `outer` and `inner` make, if any: a device row down the share's rows with
    /// the axis outside it one column on (a run of one element), or a device row of one run
    /// along a share row, the axis outside it down the share's rows and the one outside that a
    /// run on. The column axis is never the outermost, so a block stays inside one group.
    const fn of(outer: &[Axis], inner: Axis) -> Option<Self> {
        let n = outer.len();
        match (outer, inner.step) {
            ([_, .., c], Step::Row(rows)) if rows > 0 && matches!(c.step, Step::Col(1)) => {
                Some(Self {
                    col: n - 1,
                    runs: inner.extent,
                    rows,
                    run: 1,
                    per: 1,
                })
            }
            ([_, .., c, x], Step::Col(1)) => match (x.step, c.step) {
                (Step::Row(rows), Step::Col(run)) if rows > 0 && run == inner.extent => {
                    Some(Self {
                        col: n - 2,
                        runs: x.extent,
                        rows,
                        run: inner.extent,
                        per: x.extent,
                    })
                }
                _ => None,
            },
            _ => None,
        }
    }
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
    /// at a time (a flat walk over a 2-D share) is its rows and its run of one row. A `const fn`:
    /// the bake states the share, the pads, the retile and the step, and a walk the law refuses
    /// fails the build of the crate that bakes it.
    ///
    /// # Errors
    /// [`WalkRefusal`], by name.
    pub const fn compose(
        share: ShareBox,
        padded: PaddedShare,
        walk: RetileWalk<'_>,
        step: DeviceStep,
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
        let mut axes = Axes::EMPTY;
        let mut axis = 0;
        while axis < walk.axes.len() {
            let (e, s) = (walk.axes[axis].0 as usize, walk.axes[axis].1 as usize);
            let fits = if s.is_multiple_of(width) {
                axes.push(Axis {
                    extent: e,
                    step: Step::Row(s / width),
                })
            } else if s < width && e * s <= width {
                axes.push(Axis {
                    extent: e,
                    step: Step::Col(s),
                })
            } else if s < width && width.is_multiple_of(s) && (e * s).is_multiple_of(width) {
                axes.push(Axis {
                    extent: e * s / width,
                    step: Step::Row(1),
                }) && axes.push(Axis {
                    extent: width / s,
                    step: Step::Col(s),
                })
            } else {
                return Err(WalkRefusal::Mixed {
                    axis,
                    stride: s as u64,
                    width,
                });
            };
            if !fits {
                return Err(WalkRefusal::TooManyAxes {
                    axes: walk.axes.len(),
                });
            }
            axis += 1;
        }
        let (mut row_reach, mut col_reach, mut i) = (0, 0, 0);
        while i < axes.len {
            let a = axes.items[i];
            match a.step {
                Step::Row(r) => row_reach += a.extent.saturating_sub(1) * r,
                Step::Col(k) => col_reach += a.extent.saturating_sub(1) * k,
            }
            i += 1;
        }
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
        let inner = match axes.pop() {
            Some(a) => a,
            None => Axis {
                extent: 1,
                step: Step::Row(0),
            },
        };
        Ok(Self {
            transpose: Transpose::of(axes.as_slice(), inner),
            share,
            outer: axes,
            inner,
            step,
        })
    }

    /// The bake's half of the element step.
    pub const fn step(&self) -> DeviceStep {
        self.step
    }

    /// ⭐ THE WALK PLAYED OVER A CHECKPOINT ELEMENT `src` — the walk with its whole step
    /// ([`DeviceStep::of`]), or none when no step makes the walk's device element of `src`.
    pub const fn play(&self, src: SourceElement) -> Option<PlayedWalk<'_>> {
        match self.step.of(src) {
            Some(step) => Some(PlayedWalk { walk: self, step }),
            None => None,
        }
    }

    /// The outer axes, outermost first.
    const fn outer(&self) -> &[Axis] {
        self.outer.as_slice()
    }

    /// The device rows the walk writes (a row is one run of its innermost axis).
    pub fn device_rows(&self) -> usize {
        self.outer().iter().map(|a| a.extent).product()
    }

    /// The device bytes of one device row.
    pub fn row_bytes(&self) -> usize {
        self.inner.extent * self.step.device_bytes()
    }

    /// The device bytes the walk writes.
    pub fn device_bytes(&self) -> usize {
        self.device_rows() * self.row_bytes()
    }

    /// ⭐ THE DEVICE ROWS OF ONE GROUP — the rows one coordinate of the outermost axis lays out
    /// (a gemm weight's device tile, a plain weight's share row): the unit the boot's read plan
    /// cuts the source between ([`crate::boot_plan`]). Every row is its own group in a walk of
    /// one axis.
    pub fn group_rows(&self) -> NonZeroUsize {
        let rows = self
            .outer()
            .get(1..)
            .map_or(1, |inner| inner.iter().map(|a| a.extent).product());
        NonZeroUsize::new(rows).unwrap_or(NonZeroUsize::MIN)
    }

    /// The cursor at device row `row`: its outer coordinate in their mixed radix.
    fn cursor(&self, row: usize) -> Cursor {
        let mut coord = vec![0; self.outer().len()];
        let mut at = (0, 0);
        let mut rest = row;
        for (c, a) in coord.iter_mut().zip(self.outer()).rev() {
            let extent = a.extent.max(1);
            *c = rest % extent;
            rest /= extent;
            a.add(&mut at, *c);
        }
        Cursor { coord, at }
    }

    /// The cursor moved to the next device row, the outer axes carried.
    fn advance(&self, cur: &mut Cursor) {
        self.skip(cur, 1);
    }

    /// The cursor moved `rows` device rows on: each outer axis, innermost first, takes the rows
    /// its mixed radix holds and carries the rest outward.
    fn skip(&self, cur: &mut Cursor, rows: usize) {
        let mut carry = rows;
        for (c, a) in cur.coord.iter_mut().zip(self.outer()).rev() {
            if carry == 0 {
                return;
            }
            let extent = a.extent.max(1);
            let to = *c + carry;
            let (now, out) = (to % extent, to / extent);
            if now >= *c {
                a.add(&mut cur.at, now - *c);
            } else {
                a.sub(&mut cur.at, *c - now);
            }
            *c = now;
            carry = out;
        }
    }

    /// A run of a device row's elements from share element `at` on, at most `left` of them, that
    /// read alike: `(true, n)` real elements, read from the box's real rows ([`ShareBox::rows_from`])
    /// inside its columns, or `(false, n)` pad. Along a step down the share's rows the run ends
    /// where its share rows do (a group's last real row, or its zero tail); along a share row the
    /// box's columns end the row's real elements once.
    fn run(&self, at: (usize, usize), left: usize) -> (bool, usize) {
        let b = &self.share;
        let (row, col) = at;
        let steps = |have: usize, step: usize| {
            if step == 0 {
                left
            } else {
                left.min(have.div_ceil(step))
            }
        };
        if col >= b.cols() {
            return (false, left);
        }
        match (b.rows_from(row), self.inner.step) {
            (ShareRows::Real(_), Step::Col(k)) => (true, steps(b.cols() - col, k)),
            (ShareRows::Real(n), Step::Row(r)) => (true, steps(n, r)),
            (ShareRows::Zeros(Some(n)), Step::Row(r)) => (false, steps(n, r)),
            (ShareRows::Zeros(_), _) => (false, left),
        }
    }

    /// The source elements of a real run's `n` elements from share element `at` ([`Self::run`]),
    /// in order: `f(j, src)`. The run's share rows lie in one group, one `row_stride` apart.
    fn sources(&self, at: (usize, usize), n: usize, mut f: impl FnMut(usize, usize)) {
        let b = &self.share;
        let (row, col) = at;
        let first = b.row_offset(row) + col;
        let step = match self.inner.step {
            Step::Col(k) => k,
            Step::Row(r) => r * b.row_stride(),
        };
        for j in 0..n {
            f(j, first + j * step);
        }
    }

    /// The walk's groups ([`Self::group_rows`] device rows each): the outermost axis's coordinates,
    /// or one for a walk of a single row.
    pub fn groups(&self) -> usize {
        self.outer().first().map_or(1, |a| a.extent)
    }

    /// ⭐ THE SOURCE ELEMENTS GROUP `g` READS — the window that must be in hand to walk its rows
    /// ([`Self::fill`]), or none when every element of them is pad. A share's offsets rise with
    /// its row and its column ([`ShareBox`]) and every axis steps one of them up, so the group's
    /// first element is its lowest — pad when the group holds no real element — and no real
    /// element lies past the box's row and column the group's axes reach. The span runs from the
    /// one to the other, stated in the walk's axes, never in its rows.
    pub fn group_span(&self, g: usize) -> Option<Range<usize>> {
        let lo = self.cursor(g * self.group_rows().get()).at;
        let b = &self.share;
        if lo.1 >= b.cols() {
            return None;
        }
        let mut hi = lo;
        for &a in self.outer().iter().skip(1).chain([&self.inner]) {
            a.add(&mut hi, a.extent.saturating_sub(1));
        }
        // The first and last real share rows the group's rows reach ([`ShareBox::rows_from`]).
        let (mut row, mut real) = (lo.0, None::<(usize, usize)>);
        while row <= hi.0 {
            match b.rows_from(row) {
                ShareRows::Real(n) => {
                    let last = (row + n - 1).min(hi.0);
                    real = Some((real.map_or(row, |(first, _)| first), last));
                    row += n;
                }
                ShareRows::Zeros(Some(n)) => row += n,
                ShareRows::Zeros(None) => break,
            }
        }
        let (first, last) = real?;
        let col = hi.1.min(b.cols() - 1);
        Some(b.row_offset(first) + lo.1..b.row_offset(last) + col + 1)
    }

    /// The source elements the device row at `at` reads: its first real element's through its
    /// last's, or none. A share's rows ascend through the source ([`ShareBox`]), so the first
    /// and last real elements bound the row's reads.
    #[cfg(test)]
    fn row_span(&self, at: (usize, usize)) -> Option<Range<usize>> {
        let (mut at, mut j, mut span) = (at, 0, None::<Range<usize>>);
        while j < self.inner.extent {
            let (real, n) = self.run(at, self.inner.extent - j);
            if real {
                let mut lo_hi = None::<(usize, usize)>;
                self.sources(at, n, |_, src| {
                    lo_hi = Some(lo_hi.map_or((src, src), |(lo, _)| (lo, src)));
                });
                if let Some((lo, hi)) = lo_hi {
                    span = Some(span.map_or(lo..hi + 1, |s| s.start..hi + 1));
                }
            }
            self.inner.add(&mut at, n);
            j += n;
        }
        span
    }

    /// The source elements device rows `rows` read, their every real element visited: the
    /// oracle [`Self::group_span`] is held to.
    #[cfg(test)]
    fn source_span(&self, rows: Range<usize>) -> Option<Range<usize>> {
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

    /// ⭐ THE FP8 TRANSPOSE BLOCK — the super-rows from `cur` on, of at most `rows` device rows,
    /// that one block transpose walks ([`Self::fill_rows`]): `cur` at a super-row's first device
    /// row, and every element of the block real — its share rows inside one of the share's
    /// groups (one source stride apart), its columns inside the box. The transpose and the
    /// block's super-rows, or none.
    fn transpose_block(&self, cur: &Cursor, rows: usize) -> Option<(Transpose, usize)> {
        let t = self.transpose.filter(|_| self.step == DeviceStep::Fp8)?;
        let ((row, col), b) = (cur.at, &self.share);
        let last = (t.runs - 1) * t.rows;
        let real = match b.rows_from(row) {
            ShareRows::Real(n) => n,
            ShareRows::Zeros(_) => 0,
        };
        if cur.coord[t.col + 1..].iter().any(|&c| c != 0) || last >= real {
            return None;
        }
        let block = (TRANSPOSE_LINE / t.run)
            .max(1)
            .min(rows / t.per)
            .min(self.outer()[t.col].extent - cur.coord[t.col])
            .min(b.cols().saturating_sub(col) / t.run);
        (block > 0).then_some((t, block))
    }

    /// [`PlayedWalk::fill`]'s rows, walked in order with the cursor carried, each element made by
    /// `step` — the walk's own step played over the checkpoint's element.
    fn fill_rows(&self, step: ElementStep, win: Window<'_>, first_row: usize, out: &mut [u8]) {
        let (sb, db) = (step.source_bytes(), step.device_bytes());
        let pad = step.pad();
        let pad = &pad[..db];
        let at = |src: usize| (src - win.first) * sb;
        let rb = self.row_bytes();
        let mut cur = self.cursor(first_row);
        let mut out = out;
        // A transpose block's source bytes, one share row's columns a line.
        let mut tile: Vec<u8> = Vec::new();
        while !out.is_empty() {
            if let Some((t, block)) = self.transpose_block(&cur, out.len() / rb) {
                // ⭐ The block transpose: each share row's columns for the block's `block`
                // super-rows read once, as the run of bytes they are, into a tile in hand; each
                // super-row then written as its runs, one from each of the tile's lines. Share
                // rows one source stride apart share their cache sets; the tile's lines do not.
                let line = block * t.run;
                let (dst, rest) = std::mem::take(&mut out).split_at_mut(block * t.per * rb);
                let s = at(self.share.row_offset(cur.at.0) + cur.at.1);
                let stride = t.rows * self.share.row_stride() * sb;
                tile.resize(t.runs * line, 0);
                for (k, l) in tile.chunks_exact_mut(line).enumerate() {
                    l.copy_from_slice(&win.bytes[s + k * stride..][..line]);
                }
                for (j, sup) in dst.chunks_exact_mut(t.runs * t.run).enumerate() {
                    for (o, l) in sup.chunks_exact_mut(t.run).zip(tile.chunks_exact(line)) {
                        for (d, b) in o.iter_mut().zip(&l[j * t.run..]) {
                            *d = *b;
                        }
                    }
                }
                self.skip(&mut cur, block * t.per);
                out = rest;
                continue;
            }
            let (dst, rest) = std::mem::take(&mut out).split_at_mut(rb);
            out = rest;
            // The device row as its runs ([`Self::run`]): each real run's elements read from the
            // source, each pad run written as pad.
            let (mut e, mut j) = (cur.at, 0);
            while j < self.inner.extent {
                let (real, n) = self.run(e, self.inner.extent - j);
                let run = &mut dst[j * db..(j + n) * db];
                match (real, step, self.inner.step) {
                    (false, ..) => pad_run(run, pad),
                    // A run of consecutive fp8 source elements is the device row's bytes as they
                    // are.
                    (true, ElementStep::Fp8, Step::Col(1)) => {
                        let s = at(self.share.row_offset(e.0) + e.1);
                        run.copy_from_slice(&win.bytes[s..s + n]);
                    }
                    (true, ..) => self.sources(e, n, |i, src| {
                        let s = at(src);
                        step.put(&win.bytes[s..s + sb], &mut run[i * db..(i + 1) * db]);
                    }),
                }
                self.inner.add(&mut e, n);
                j += n;
            }
            self.advance(&mut cur);
        }
    }
}

impl PlayedWalk<'_> {
    /// The walk played.
    pub const fn walk(&self) -> &BootWalk {
        self.walk
    }

    /// The bytes one source element occupies in the checkpoint.
    pub const fn source_bytes(&self) -> usize {
        self.step.source_bytes()
    }

    /// ⭐ THE WALK: device rows from `first_row` on into `out` (exactly the rows it holds), their
    /// source elements read from `win`, which holds every element they read (each group's
    /// [`BootWalk::group_span`]). The rows are cut into pieces that run in parallel; each piece
    /// is a contiguous run of `out`, so their writes are disjoint by construction.
    pub fn fill(&self, win: Window<'_>, first_row: usize, out: &mut [u8]) {
        use rayon::prelude::*;
        let row = self.walk.row_bytes();
        if row == 0 {
            return;
        }
        let piece = (FILL_PIECE_BYTES / row).max(1);
        out.par_chunks_mut(piece * row)
            .enumerate()
            .for_each(|(i, o)| {
                self.walk
                    .fill_rows(self.step, win, first_row + i * piece, o)
            });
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
    /// layout applies: the gemm's disk-order tile map (`[rows/STK, width, STK]`), its pair map
    /// (`[rows/STK, width/2, STK, 2]`: two consecutive elements of each of a stick's rows), the
    /// logical kernel map (`[width/STK, rows, STK]`), a flat `[n/STK, STK]` map and the plain
    /// row-major walk of a weight staged untiled.
    fn walks(rows: usize, width: usize) -> Vec<Vec<(u64, u64)>> {
        let (r, w, s) = (rows as u64, width as u64, STK as u64);
        let mut out = vec![vec![(r * w, 1)]];
        if rows.is_multiple_of(STK) {
            out.push(vec![(r / s, s * w), (w, 1), (s, w)]);
            if width.is_multiple_of(2) {
                out.push(vec![(r / s, s * w), (w / 2, 2), (s, w), (2, 1)]);
            }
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
        // A padded row-group block: rank `r`'s rows `[r·b, (r+1)·b)` of each half of the rows,
        // a block past `half / W` so the last real rank's is short and, at four ranks, the last
        // rank's has no real row.
        if w > 1 && rows.is_multiple_of(2) {
            let half = rows / 2;
            shards.push(SourceShard::GroupRows {
                group: NonZeroU32::new(half as u32).unwrap(),
                block: block(half),
            });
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
                                let composed = BootWalk::compose(
                                    b,
                                    PaddedShare::new(rows_p, NonZeroUsize::new(width).unwrap()),
                                    RetileWalk { axes: &axes },
                                    step.device(),
                                )
                                .unwrap_or_else(|e| {
                                    panic!("{shard:?} rank {} {axes:?}: {e}", rank.get())
                                });
                                let played = composed.play(step.source()).unwrap();
                                let walk = played.walk();
                                assert_eq!(walk.device_bytes(), want.len());
                                let mut got = vec![0xA5u8; want.len()];
                                played.fill(Window::new(0, &src), 0, &mut got);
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
                                    played.fill(win, first, &mut part[first * rb..last * rb]);
                                }
                                assert_eq!(part, want, "{shard:?} windowed, {axes:?}, {step:?}");
                                // Group by group, from only the span each states: the span is
                                // the one every element of the group's rows reads.
                                let (dev, per) = (walk.device_rows(), walk.group_rows().get());
                                let mut part = vec![0x5Au8; want.len()];
                                for (g, first) in (0..dev).step_by(per).enumerate() {
                                    let last = (first + per).min(dev);
                                    let span = walk.group_span(g);
                                    assert_eq!(
                                        span,
                                        walk.source_span(first..last),
                                        "{shard:?} rank {} group {g}, {axes:?}",
                                        rank.get()
                                    );
                                    let win = match span {
                                        Some(span) => Window::new(
                                            span.start,
                                            &src[span.start * sb..span.end * sb],
                                        ),
                                        None => Window::new(0, &[]),
                                    };
                                    played.fill(win, first, &mut part[first * rb..last * rb]);
                                }
                                assert_eq!(part, want, "{shard:?} by group, {axes:?}, {step:?}");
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

    /// The gemm tile maps walk as transposes: the disk-order map one element down a stick's rows
    /// a device row, the pair map two consecutive elements of each of them — a block of either
    /// reads each share row's columns once. A plain row-major walk is no transpose.
    #[test]
    fn a_gemm_tile_map_walks_as_a_transpose() {
        let (rows, width) = (4 * STK, 6);
        let share = SourceShard::Whole.share_box::<TpWorld<1>>(
            SourceShape::lit(rows as u32, width as u32),
            ranks::<TpWorld<1>>().next().unwrap(),
        );
        let padded = PaddedShare::new(rows, NonZeroUsize::new(width).unwrap());
        let of = |axes: &[(u64, u64)]| {
            BootWalk::compose(share, padded, RetileWalk { axes }, DeviceStep::Fp8)
                .unwrap()
                .transpose
        };
        let all = walks(rows, width);
        let [plain, tile, pair, ..] = &all[..] else {
            panic!("the tests' walks over a {rows}×{width} share")
        };
        assert_eq!(of(plain), None);
        let (r, s) = (1, STK);
        assert_eq!(
            of(tile),
            Some(Transpose {
                col: 1,
                runs: s,
                rows: r,
                run: 1,
                per: 1
            })
        );
        assert_eq!(
            of(pair),
            Some(Transpose {
                col: 1,
                runs: s,
                rows: r,
                run: 2,
                per: s
            })
        );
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
                    DeviceStep::Fp8,
                )
                .unwrap();
                // Device tile 0 is its first group, `lc` device rows.
                assert_eq!(walk.group_rows().get(), lc);
                walk.group_span(0).unwrap()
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

    /// ⭐ A WALK THE BAKE STATES IS A CONSTANT: its share minted by the slice law and its
    /// composition run in const evaluation, so a walk the law refuses fails this build.
    const BAKED: BootWalk = match BootWalk::compose(
        SourceShard::Rows.share_box(SourceShape::lit(8, 4), Rank::<TpWorld<2>>::baked(1)),
        PaddedShare::new(4, NonZeroUsize::new(4).unwrap()),
        RetileWalk {
            axes: &[(1, 16), (4, 4), (4, 1)],
        },
        DeviceStep::Fp8,
    ) {
        Ok(w) => w,
        Err(_) => panic!("the baked walk composes"),
    };

    #[test]
    fn a_baked_walk_is_the_composed_one() {
        let walk = BootWalk::compose(
            SourceShard::Rows.share_box(SourceShape::lit(8, 4), Rank::<TpWorld<2>>::of::<1>()),
            PaddedShare::new(4, NonZeroUsize::new(4).unwrap()),
            RetileWalk {
                axes: &[(1, 16), (4, 4), (4, 1)],
            },
            DeviceStep::Fp8,
        )
        .unwrap();
        assert_eq!(BAKED, walk);
        let mut dev = [0u8; 16];
        let src: Vec<u8> = (0..32).collect();
        BAKED
            .play(SourceElement::Fp8)
            .unwrap()
            .fill(Window::new(0, &src), 0, &mut dev);
        assert_eq!(dev.to_vec(), (16..32).collect::<Vec<u8>>());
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
            DeviceStep::Fp8,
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
