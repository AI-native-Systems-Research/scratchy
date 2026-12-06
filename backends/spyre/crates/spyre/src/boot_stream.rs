// SPDX-License-Identifier: Apache-2.0
//! The world boot stream's HOST HALF — the laws that turn one weight's checkpoint bytes into
//! the device bytes of one slot window, a window at a time, so a boot never materializes a
//! rank's whole staged shadow.
//!
//! What lives here is everything below the card: the stream's geometry constants, the source
//! read door ([`SourceRead`]), one weight's source-side laws ([`WeightSource`]) with the
//! pad/narrow/fold recipe restated as a row-by-row read, and the per-slot window walk
//! ([`WeightSlot`]) that fills a window by running the bake's own arm walkers
//! ([`crate::stage_weight::stage_weight_box`]) over the boxes the walk itself splits. The card
//! half — the pinned ring that lends window buffers and the `H2D` door that ships them — is
//! the card crate's `BootRing`, and consumes these laws unchanged.
//!
//! The byte-identity contract, proven cardlessly over a real bundle by the models crate's
//! `boot_stream_identity` test: a slot's streamed windows equal the monolithic staging — a
//! materialized share, padded, narrowed, folded, walked by [`crate::stage_weight::stage_weight_tiled`]
//! — byte for byte, at every rank of the eight-rank world at the card's own window (8192
//! flits, 1 MiB) with a 1 Mi-element box span, and at one middle rank through a 512-flit
//! (64 KiB) window with a 4096-element box span — window boundaries mid-weight, boxes split
//! mid-run, the ragged block tails.

use std::io;
use std::ops::Range;

use crate::bundle_code::collective::{Rank, World};
use crate::bundle_code::{FLIT_BYTES, page_cover};
use crate::stage_weight::{Element, RetileWalk, stage_weight_box};
use crate::wiring::RowPad;
use scratchy_subtile::subtile_ir::SourceShape;
use scratchy_subtile::tensor_parallel::{DiskOrder, HeadSplitGemm, SourceShard};

// ── THE STREAM'S GEOMETRY ────────────────────────────────────────────────────────────────
//
// The card half consumes these as its own constants: the ring lends `BOOT_WINDOW`-flit
// buffers, `RING_WINDOWS` of them filling while `STREAM_DEPTH` world windows are cut ahead.

/// W — the bytes one H2D window carries, in whole flits (8192 flits = 1 MiB). The flit grid is
/// the one every placement base sits on ([`crate::bundle_code::FlitOffset`]), so a window
/// boundary never splits a staged word: a window's coverage of a weight is always whole
/// elements.
pub const BOOT_WINDOW: u32 = (1 << 20) / FLIT_BYTES as u32;

/// N — one window filling while another lands: the ring's double buffer per rank.
pub const RING_WINDOWS: usize = 2;

/// P — world windows cut ahead into source buffers while the previous one retiles.
pub const STREAM_DEPTH: usize = 2;

// ── THE SOURCE READ DOOR ─────────────────────────────────────────────────────────────────

/// One weight's whole tensor, as bytes on demand: read `buf.len()` bytes of it starting at
/// byte `at` (element 0 = the tensor's first element), or fail operationally — an `EIO`, never
/// a decision about the bytes. The card's implementation is the checkpoint `Shard`'s file
/// range (`pread` — the page cache never enters RSS); a synthesized source owns its one
/// buffer. A run reader reads each row's span of a run with one call.
pub trait SourceRead {
    /// Fill `buf` from the source's byte `at`; short reads are the implementation's defect.
    fn read_exact_at(&self, buf: &mut [u8], at: usize) -> io::Result<()>;
}

// ── THE src → dst ELEMENT LAW ────────────────────────────────────────────────────────────

/// The src → dst dtype law of one weight's staging, with the fold that rides it — the
/// narrowing every non-fp8 source takes and the scale a folded `ScalarMul` applies, in the
/// load recipe's own order: narrow first, then fold (one rounding each), then the walk's
/// IEEE → SEN convert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    /// The fp8 code on disk IS the device format: one byte, staged verbatim — no narrow, and
    /// a fold never rides it (the fold's runtime half multiplies f16 bytes).
    Fp8,
    /// A 2-byte IEEE source narrowed to f16, then the fold's scale if one rides the weight.
    F16 {
        /// The source's own 2-byte dtype: bf16 narrows through `f16::from_f32(bf16::to_f32())`,
        /// f16 is its own narrowing.
        src: F16Src,
        /// The weight's scale, applied to the narrowed f16 — one rounding.
        fold: Option<FoldScale>,
    },
}

/// The 2-byte IEEE source of an [`Stage::F16`] weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F16Src {
    /// bf16 on disk.
    Bf16,
    /// f16 on disk — its own narrowing.
    F16,
}

/// The scale a folded weight's staging rides — a `ScalarMul`'s own value, carried as the
/// type that owns its one law: applied to a narrowed f16 as ONE rounding
/// (`f16::from_f32(v · s)`), in the load recipe's own order (narrow first, then fold). Every
/// apply site consumes [`FoldScale::apply`]; none restates the rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoldScale(f32);

impl FoldScale {
    /// The one mint — every f32 is a legal scale; the type exists to own the apply law.
    pub const fn new(scale: f32) -> Self {
        Self(scale)
    }

    /// The scale's one application — one rounding.
    pub fn apply(self, v: half::f16) -> half::f16 {
        half::f16::from_f32(v.to_f32() * self.0)
    }
}

impl Stage {
    /// The device element this stage produces — the walk's own width.
    pub const fn element(self) -> Element {
        match self {
            Stage::Fp8 => Element::Fp8,
            Stage::F16 { .. } => Element::F16,
        }
    }

    /// The source element's width in bytes.
    pub const fn src_bytes(self) -> usize {
        match self {
            Stage::Fp8 => 1,
            Stage::F16 { .. } => 2,
        }
    }
}

// ── ONE WEIGHT'S SOURCE LAWS ─────────────────────────────────────────────────────────────

/// One weight's source-side laws: where its whole tensor's bytes come from
/// ([`SourceRead`]), which run of each row this rank reads ([`SourceShard::row_run`] over the
/// source's own byte order), how wide the staged slab's rows are (the pad recipe's K-pad,
/// [`RowPad`]) and how many of them are real (its N-pad), and the src → dst element law
/// ([`Stage`]).
///
/// ⭐ THE SLAB LAW — the load recipe's cut, pad, narrowing and fold passes restated as ONE
/// row-by-row read: element `(row, col)` of the padded slab — `[pad rows, inner width]`
/// row-major, the layout every tile walk's host strides address — is zero past the share's
/// real rows (the N-pad) or past the row's run (the K-pad, a ragged block's tail), and
/// otherwise the run's own element, narrowed then folded. The same bytes the materialized
/// path builds by cutting the share, padding it and converting it in bulk; a window never
/// holds more of it than the boxes it is filling read.
pub struct WeightSource<R, T: World> {
    src: R,
    /// The whole tensor's byte order: its shape and the slice law over it.
    disk: SourceShape,
    shard: SourceShard,
    rank: Rank<T>,
    /// The share's real rows — the slab's rows at and past this are zero (the N-pad).
    outer_local: usize,
    /// The slab's row width — the K-pad's value, at least the share's own ([`RowPad`]'s
    /// mint law).
    inner_pad: RowPad,
    stage: Stage,
}

impl<R: SourceRead, T: World> WeightSource<R, T> {
    /// The one constructor: the source, the slice law as the wiring states it (over the
    /// weight's LOGICAL shape, `whole` — the one-rank wiring's `tensor_shapes` entry), the
    /// disk order its bytes sit in ([`DiskOrder`] — a gemm weight's bytes are the transpose
    /// of its logical shape, so its row and column laws trade places on the bytes), the
    /// weight's baked row width ([`RowPad`] — minted where the wiring row is baked, taken
    /// here as the type; nothing at runtime mints one), the rank, and the src → dst
    /// element law.
    ///
    /// # Errors
    /// [`HeadSplitGemm`] — a head-block split of a gemm weight, the same law the cut names.
    pub fn new(
        src: R,
        shard: SourceShard,
        whole: (u32, u32),
        order: DiskOrder,
        pad: RowPad,
        rank: Rank<T>,
        stage: Stage,
    ) -> Result<Self, HeadSplitGemm> {
        let (disk, shard) = shard.disk_order(whole.0, whole.1, order)?;
        let (outer_local, _) = shard.local_extents::<T>(disk);
        Ok(Self {
            src,
            disk,
            shard,
            rank,
            outer_local,
            inner_pad: pad,
            stage,
        })
    }

    /// The device element this source stages — the walk's own width.
    pub fn element(&self) -> Element {
        self.stage.element()
    }

    /// ⭐ THE SLAB WRITER — `host`, a range of the walk's own host buffer (the padded slab),
    /// as staged bytes in `out`, which this writer itself sizes to the range at the element's
    /// width — the buffer's length is the law, never a caller's to hold. Row spans of the
    /// range are read from the source through their runs and converted element-wise; the pad
    /// and ragged tails are zeros. `tmp` is the caller's scratch for the 2-byte sources'
    /// reads.
    fn slab_into(
        &self,
        host: Range<usize>,
        out: &mut Vec<u8>,
        tmp: &mut Vec<u8>,
    ) -> io::Result<()> {
        let word = self.stage.element().bytes();
        out.clear();
        out.resize(host.len() * word, 0);
        let inner_pad = self.inner_pad.get();
        let src_w = self.stage.src_bytes();
        let mut h = host.start;
        while h < host.end {
            let row = h / inner_pad;
            let col0 = h - row * inner_pad;
            let col1 = (host.end - row * inner_pad).min(inner_pad);
            // The row's own run on disk — `None` is a row this rank reads nothing of (an
            // off-rank block's row), so its whole span is zeros. The real prefix of the
            // span: nothing past the share's rows (the N-pad) or the run's own width
            // (the K-pad's columns past the share); the rest of the span is zeros.
            let mut at = 0;
            let real = match self.shard.row_run::<T>(self.disk, self.rank, row) {
                Some(run) => {
                    at = (run.range().start + col0) * src_w;
                    if row >= self.outer_local || run.width() <= col0 {
                        0
                    } else {
                        run.width().min(col1) - col0
                    }
                }
                None => 0,
            };
            let dst = &mut out[(h - host.start) * word..][..(col1 - col0) * word];
            dst[real * word..].fill(0);
            if real > 0 {
                match self.stage {
                    Stage::Fp8 => self.src.read_exact_at(&mut dst[..real], at)?,
                    Stage::F16 { src, fold } => {
                        tmp.clear();
                        tmp.resize(real * 2, 0);
                        self.src.read_exact_at(tmp, at)?;
                        for k in 0..real {
                            let bits = u16::from_le_bytes([tmp[k * 2], tmp[k * 2 + 1]]);
                            let v = match src {
                                F16Src::Bf16 => {
                                    half::f16::from_f32(half::bf16::from_bits(bits).to_f32())
                                }
                                F16Src::F16 => half::f16::from_bits(bits),
                            };
                            let v = fold.map_or(v, |s| s.apply(v));
                            dst[k * 2..k * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            h = row * inner_pad + col1;
        }
        Ok(())
    }
}

// ── THE WINDOW WALK ──────────────────────────────────────────────────────────────────────

/// The CONVERT arm's walk — a weight with no tile layout stages LINEARLY (its staged bytes
/// are its share's narrowed bytes in order), which is the identity walk: one axis, every
/// element, stride 1. Its bytes are the linear IEEE → SEN convert the arm runs, because the
/// permutation walk over these axes is a contiguous scan of the host in order.
pub fn convert_axes(elems: u64) -> Vec<(u64, u64)> {
    vec![(elems, 1)]
}

/// One weight of one slot, as the stream walks it: where its staged bytes land in the slot's
/// byte space (a [`crate::bundle_code::FlitOffset`], on the flit grid by its own mint), the
/// walk that lays them, and the source laws that feed the walk's host side. The staged bytes
/// are the WALK's own element count at the element's width — the recipe's length, never the
/// placement's (a placement may be larger; its tail stays zero, the over-bind law).
pub struct SlotWeight<'a, R, T: World> {
    offset: crate::bundle_code::FlitOffset,
    walk: RetileWalk<'a>,
    source: WeightSource<R, T>,
}

impl<'a, R: SourceRead, T: World> SlotWeight<'a, R, T> {
    /// The one constructor: the placement's base, the bake's walk for this weight (its
    /// `kernel_weights` axes, or [`convert_axes`] for a weight without one), and the source.
    pub fn new(
        offset: crate::bundle_code::FlitOffset,
        walk: RetileWalk<'a>,
        source: WeightSource<R, T>,
    ) -> Self {
        Self {
            offset,
            walk,
            source,
        }
    }

    /// The staged bytes this weight writes: the walk's element count at its element width.
    pub fn staged_bytes(&self) -> u64 {
        self.walk.total_elems() as u64 * self.source.element().bytes() as u64
    }
}

/// ⭐ ONE SLOT'S WEIGHT STREAM — the weight placements of one host-owned slot (the weight
/// segment, its banks, the spill slot), ordered by their bases, with the window walk over
/// their page-covered staged extent. A window is born zero on every fill (the ring reuses
/// its buffers), each weight intersecting it is staged into it through the boxes its own walk
/// splits, and the gaps and the page-cover tail stay zero — the cursor law: the device
/// receives the staged prefix, and its fill door states the rest.
pub struct WeightSlot<'a, R, T: World> {
    weights: Vec<SlotWeight<'a, R, T>>,
    /// The staged extent: the furthest `base + staged bytes` of the slot's weights.
    extent: u64,
    /// The most host elements one box's fetch may span — the stream's source-buffer bound.
    max_span: usize,
    /// The slab scratch, grown to the largest box fetch this slot has filled.
    scratch: Vec<u8>,
    /// The 2-byte sources' read scratch.
    tmp: Vec<u8>,
}

/// One window of a slot's staged extent — the slot bytes it carries, minted only by
/// [`WeightSlot::windows`], so it is never larger than the window size that walk was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowSpan {
    bytes: Range<u64>,
}

/// One weight's coverage of one window: the window-relative byte its staged bytes begin at
/// (`at`) and the element range of its own staged bytes it carries (`elems`) — minted only
/// by [`WindowSpan::coverage`], whose max/min bounds order every difference it takes, so
/// `at` is an offset that cannot be negative and the element range is whole elements by
/// the flit law (the window's bounds and every placement base sit on the flit grid, which
/// the element width divides).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    at: usize,
    elems: Range<usize>,
}

impl WindowSpan {
    /// The slot bytes this window carries.
    pub fn bytes(&self) -> Range<u64> {
        self.bytes.clone()
    }

    /// How many bytes it carries.
    pub fn len(&self) -> usize {
        (self.bytes.end - self.bytes.start) as usize
    }

    /// Whether it carries no bytes — none does: a slot with no staged extent mints no
    /// windows at all, and every window it does mint carries at least one byte.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The weight's intersection with this window — `None` when the window holds none of
    /// its bytes. `base` is the weight's placement base, `staged` its staged bytes
    /// ([`SlotWeight::staged_bytes`]), `word` its element width.
    pub fn coverage(&self, base: u64, staged: u64, word: u64) -> Option<Coverage> {
        let lo = self.bytes.start.max(base);
        let hi = self.bytes.end.min(base + staged);
        if lo >= hi {
            return None;
        }
        Some(Coverage {
            at: (lo - self.bytes.start) as usize,
            elems: ((lo - base) / word) as usize..((hi - base) / word) as usize,
        })
    }
}

impl<'a, R: SourceRead, T: World> WeightSlot<'a, R, T> {
    /// The one constructor: the slot's weights (any order) and the box span bound — the most
    /// host elements one box's fetch may span, the stream's source-buffer sizing.
    pub fn new(weights: Vec<SlotWeight<'a, R, T>>, max_span: usize) -> Self {
        let mut weights = weights;
        weights.sort_by_key(|w| w.offset.get());
        let extent = weights
            .iter()
            .map(|w| w.offset.get() + w.staged_bytes())
            .max()
            .unwrap_or(0);
        Self {
            weights,
            extent,
            max_span,
            scratch: Vec::new(),
            tmp: Vec::new(),
        }
    }

    /// The staged extent — the furthest `base + staged bytes` of the slot's weights. This is
    /// the old boot cursor, computed from recipe lengths; the stream's windows cover its page
    /// cover and the device's fill door states the rest of the region.
    pub fn staged_extent(&self) -> u64 {
        self.extent
    }

    /// ⭐ THE SLOT'S WINDOWS — its page-covered staged extent in steps of whole flits
    /// (`flits` of them per window): every placement base and every staged length is whole
    /// words on that grid, so a window's coverage of a weight is always whole elements and
    /// the last window carries the zero tail to the page cover. `BOOT_WINDOW` is the card's
    /// own step. The spans come owned — the driver fills them through `&mut self` as it
    /// walks them.
    pub fn windows(&self, flits: u32) -> Vec<WindowSpan> {
        let step = flits as u64 * FLIT_BYTES;
        let covered = page_cover(self.extent);
        (0..covered.div_ceil(step))
            .map(|i| {
                let start = i * step;
                WindowSpan {
                    bytes: start..(start + step).min(covered),
                }
            })
            .collect()
    }

    /// Fill one window: zero it (the ring's buffers are reused), then stage every weight that
    /// intersects it — the weight's coverage of the window ([`WindowSpan::coverage`]) split
    /// by its own walk into boxes, each box's host span fetched through the source's slab
    /// and run by the bake's own arm walker. `out` is the window's buffer, which this walk
    /// itself sizes to the span — the buffer's length is the law, never the caller's to
    /// hold.
    ///
    /// ⭐ THE WINDOW ADDRESS — one offset per weight, the coverage's own `at`, minted from
    /// bounds the coverage's max/min ordered: every box writes at `at` plus its own
    /// non-negative positions within the coverage ([`crate::stage_weight::WalkBox`]'s write
    /// base is the asked range's first element). No address on this path is a difference
    /// that could order the other way.
    ///
    /// # Errors
    /// Operationally — the source read door's own I/O, never a decision about the bytes.
    pub fn stage_window(&mut self, span: WindowSpan, out: &mut Vec<u8>) -> io::Result<()> {
        // Born zero: the clear empties the buffer, so the resize writes every byte it
        // lends (the ring's buffers are reused).
        out.clear();
        out.resize(span.len(), 0);
        let Self {
            weights,
            extent: _,
            max_span,
            scratch,
            tmp,
        } = self;
        for w in weights {
            let elem = w.source.element();
            let staged = w.staged_bytes();
            let Some(coverage) = span.coverage(w.offset.get(), staged, elem.bytes() as u64) else {
                continue;
            };
            for b in w.walk.boxes(coverage.elems.clone(), *max_span) {
                w.source.slab_into(b.host.clone(), scratch, tmp)?;
                stage_weight_box(scratch, &mut out[coverage.at..], w.walk, elem, &b);
            }
        }
        Ok(())
    }
}
