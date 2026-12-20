// SPDX-License-Identifier: Apache-2.0
//! TENSOR PARALLELISM BY ANALYSIS — where a forward's collectives go, derived from its dataflow.
//!
//! A front end states the single-rank forward. [`shard`] rewrites it into the forward EVERY rank
//! of a `W`-rank group runs (one program, SPMD: ranks differ only in the bytes their sources
//! hold), plus the slice law each source is loaded by. It reads two things and nothing else:
//! the dataflow (`InputRef` edges) and each op's sharding rule ([`TpRule`], one registry column
//! in [`crate::ops`]). There is no weight-name matching and no per-arch table, and no collective
//! is placed by hand.
//!
//! # The lattice
//!
//! Every value is in one [`Placement`]:
//! - [`Placement::Whole`] — every rank holds all of it, bit-identical;
//! - [`Placement::Split`] — rank `r` holds block `r` of `W` equal blocks of one axis (or, of fewer
//!   blocks than ranks, its copy of one: see "Copied kv heads");
//! - [`Placement::Partial`] — every rank holds a same-shaped addend; the value is their sum.
//!
//! Each op's rule maps its operands' placements to its output's, and DEMANDS a placement where
//! it cannot take what it was given. A demand that is not met is exactly where a collective
//! goes: a partial value is settled to its whole form by the target's [`PartialSettle`] — a
//! reduce-scatter and its all-gather when the settle says so and the operand's width splits,
//! else an [`SubOp::AllReduce`] — woven only on the way to `Whole`. `Split(cols) → Whole` alone is
//! the [`SubOp::AllGather`]. A `Whole → Split` move needs no collective, so it never appears.
//!
//! # Why this produces Megatron without being told
//!
//! A contraction over a whole activation splits its weight on N (each rank computes its block
//! of output channels); over a column-split activation it splits its weight on K (each rank
//! contracts its block of the reduced axis, so the result is partial). Channel-local ops carry a
//! split through; head-local ops carry it when it falls on head boundaries. So q/k/v and
//! gate/up come out N-split, attention and the MLP activation run on local heads and channels,
//! o/down come out K-split, and the first consumer that needs the whole value — the residual add
//! — gets the settle. The vocabulary projection N-splits and the forward's result demands a
//! whole value, so the lm head gets the all-gather.
//!
//! # The padded block
//!
//! A split is even — `W` equal blocks of whole granules — everywhere but one place: the
//! vocabulary projection that computes the forward's result (through its logit epilogues), whose
//! width need not divide (granite's 49155). There each rank holds `ceil(N / W)` columns rounded up
//! to whole granules ([`split_block`]), the last rank's block zero-padded
//! ([`SourceShard::ColBlocks`]). Padding is taken only there because the result's one reader is
//! the all-gather that crops it off ([`SubOp::AllGather`]'s `cols` is the real width): no op ever
//! reads a padded column as a value.
//!
//! # Copied kv heads
//!
//! An attention's query heads split `W` ways. Its kv heads split with them when they divide by the
//! world. When there are FEWER kv heads than ranks (and they divide the world), no rank's share is
//! a block of them: rank `r`'s query heads all read ONE kv head, `r · kv / W` ([`copy_block`]). So
//! the K and V projections of such an attention — found from its KV writer back through the
//! dataflow ([`kv_copy_projections`]) — compute that one head on each rank ([`Axis::ColCopies`],
//! their weights loaded by [`SourceShard::ColCopies`]), the cache holds it, and the attention runs
//! on the rank's query heads against it: no gather of Q, K or V, and one settle after the output
//! projection, as for any other attention. One kv head is the plain case of it: every rank
//! computes and holds that head whole. A copy is not a split — several ranks hold the same block —
//! so no collective makes it whole; a forward in which anything reads a copied K or V whole is
//! analysed with NO copy at all ([`shard`], [`KvCopies::Withdrawn`]): every attention with a
//! copied class is replicated, so every attention of the rank's forward states one set of facts.
//!
//! # Gathered rows
//!
//! A front end may state a source as ROWS GATHERED FROM ANOTHER SOURCE's columns ([`RowGather`]):
//! an embedding lookup whose indices the forward does not carry (a decode step's input row, read
//! out of the tied embedding table at the token the previous step drew). A gather is a contraction
//! with a one-hot vector over the table's columns, so the contraction rule applies to it: when the
//! table splits by columns, each rank can gather only the columns it holds — zero for an index
//! outside its block — and the row is a [`Placement::Partial`] sum. Its first consumer that needs
//! the whole row gets the all-reduce, exactly as a K-split projection's does.
//!
//! # Invariants the output carries
//!
//! - At `W = 1` [`shard`] is the identity: same ops, same sources, no collective.
//! - The forward is SPMD: every rank runs `ShardedForward::local` verbatim.
//! - Every [`Placement::Whole`] value is bit-identical on every rank: an all-reduce sums as ONE
//!   pairwise tree on every rank ([`eval_collective`]; [`eval_ranks`] is the reference every
//!   target's lowering answers to).
//! - What the analysis cannot shard is replicated, never refused. The two refusals
//!   ([`ShardRefusal`]) are inputs no forward should contain.

use std::num::{NonZeroU32, NonZeroUsize};

use crate::extent::{Dims, Extent};
use crate::lower::ColsDim;
use crate::lower::{InputRef, LoweringInput, OpDesc};
use crate::subtile_ir::{RopeForm, RowScale, SourceShape, SubOp, SubtileIR, TensorShape};

/// ⭐ THE WORLD IS A TYPE — the one `tp/N` the build names ([`TpWorld<N>`]). Every function here
/// that a world shapes is generic over it: [`shard`]'s per-rank forward, [`slice_source`]'s slice
/// law, [`eval_ranks`]' lockstep reference. Nothing stores a world size, and no op carries one.
pub use scratchy_tp_world::{Build, PerRank, Rank, TpWorld, World, ranks};

/// The smallest column block a target can split a tensor at — a TARGET FACT the shared pass takes
/// as input (a stick-laid-out target: one 64-element stick; a target with no layout granule: 1). A
/// split whose per-rank extent is not a whole number of granules is not taken: the op is
/// replicated instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitGranule(NonZeroU32);

impl SplitGranule {
    pub const fn of<const G: u32>() -> Self {
        const { assert!(G >= 1, "a split granule is at least one element") };
        match NonZeroU32::new(G) {
            Some(g) => Self(g),
            None => unreachable!(),
        }
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// ⭐ HOW A FORWARD MAKES A PARTIAL VALUE WHOLE — a target's input to the analysis, like
/// [`SplitGranule`]: the all-reduce moves the fewest messages, the scatter and its gather the
/// fewest bytes, and which one wins is the target's economics at the forward's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialSettle {
    /// One all-reduce: log2(W) pairwise rounds of the whole value.
    AllReduce,
    /// A reduce-scatter and its all-gather when the width splits into W column blocks
    /// ([`ColBlock::split`]); the all-reduce when it doesn't.
    ScatterGather,
}

/// An op's sharding rule — one registry column ([`SubOp::tp_rule`]). See [`crate::ops`] for the
/// class each variant is spelled as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpRule {
    /// Operand 0 contracted against the gemm weight's K rows.
    Contract,
    /// Channel-local and linear in every activation operand.
    Linear,
    /// Channel-local, not linear.
    Pointwise,
    /// Channel-local, its output an ENCODING (a cache format) no collective moves: split like
    /// [`Self::Pointwise`], and made whole by encoding its whole operand — the collective moves
    /// the activation it encodes, never the encoded value.
    Encode,
    /// Reduces over each row's whole column extent.
    Rowwise,
    /// Operand 0, a group of rows per pair, contracted against a bank of `group`-row blocks — an
    /// expert projection ([`SubOp::ExpertMatmul`]): N-split per group over a whole operand, K-split
    /// over a group-split one.
    GroupContract,
    /// Linear in operand 0; every other operand is an index or a multiplier read whole.
    LinearInFirst,
    /// Local to an attention head.
    Heads,
    /// Re-lays rows against columns (the per-head view).
    View,
    /// Inserted by [`shard`]; never stated by a front end.
    Collective,
    /// No rule: whole operands, whole output, replicated weights.
    Whole,
}

/// Which axis of a `[rows, cols]` value a [`Placement::Split`] cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// `W` contiguous column blocks.
    Cols,
    /// A per-head view's rows, `heads` per token: rank `r` holds head block `r` of EVERY token.
    /// The head count rides along because only a view back over the same `heads` turns this
    /// into a column split again.
    HeadRows { heads: NonZeroU32 },
    /// Columns in `group`-wide groups (an expert projection's pair rows: each pair's `group`
    /// output channels side by side): rank `r` holds columns `[r·block, (r+1)·block)` of EVERY
    /// group, zeros past the group when `W·block` exceeds it ([`split_block`]'s padded block).
    Groups {
        group: NonZeroU32,
        block: NonZeroU32,
    },
    /// `blocks` contiguous column blocks, FEWER than the world and dividing it: rank `r` holds
    /// block `r · blocks / W` whole ([`copy_block`]), so every block is held, bit-identical, by
    /// `W / blocks` ranks. The K and V of an attention with fewer kv heads than ranks: each rank
    /// holds the one kv head its query heads read. Two blocks at the least — one block held by
    /// every rank is [`Placement::Whole`].
    ColCopies { blocks: NonZeroU32 },
    /// [`Self::ColCopies`] through the per-head view: rank `r` holds head `r · heads / W` of EVERY
    /// token, one row per token. Only a view back over the same `heads` turns it into
    /// [`Self::ColCopies`] again.
    HeadRowCopies { heads: NonZeroU32 },
}

/// Where a value lives across the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement {
    Whole,
    Split(Axis),
    Partial,
}

/// How a SOURCE (a weight, a cache, a staged input) is loaded on each rank — the slice law
/// [`slice_source`] applies, decided by the analysis from the source's consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceShard {
    /// Every rank loads all of it.
    Whole,
    /// Rank `r` loads row block `r` — a K-split gemm weight, a per-channel scale of an N-split one.
    Rows,
    /// Rank `r` loads column block `r` — an N-split gemm weight, a head-split KV cache.
    Cols,
    /// Rank `r` loads head block `r` of every token's `heads` rows.
    HeadRows { heads: NonZeroU32 },
    /// Every rank holds a same-shaped addend and the value is their sum — a [`RowGather`]'s rows
    /// over a column-split table. Loaded from a whole value, rank 0 holds it and every other rank
    /// zeros, so the sum is the value.
    Partial,
    /// Rank `r` loads columns `[r·block, (r+1)·block)` — zeros past the source's width: the
    /// padded block of an N-split whose width does not divide ([`split_block`]).
    ColBlocks { block: NonZeroU32 },
    /// Rank `r` loads rows `[r·block, (r+1)·block)` — zeros past the source's height: a padded
    /// split's per-channel scale, and its gemm weight's transposed (on-disk) form.
    RowBlocks { block: NonZeroU32 },
    /// Rank `r` loads rows `[r·block, (r+1)·block)` of EVERY `group`-row group, zeros past the
    /// group — an expert bank `[E·group, k]` split on each expert's `group` output channels
    /// ([`Axis::Groups`]). [`Self::HeadRows`] is this law at an even block.
    GroupRows {
        group: NonZeroU32,
        block: NonZeroU32,
    },
    /// Rank `r` loads column block `r · blocks / W` of `blocks` equal blocks ([`copy_block`]) — a
    /// kv projection's weight and a KV cache under [`Axis::ColCopies`].
    ColCopies { blocks: NonZeroU32 },
    /// Rank `r` loads row block `r · blocks / W` of `blocks` equal blocks — a copied projection's
    /// per-channel scale, and its gemm weight's transposed (on-disk) form.
    RowCopies { blocks: NonZeroU32 },
}

/// A gemm weight whose slice law is a row-group split — a head block ([`SourceShard::HeadRows`])
/// or an expert block ([`SourceShard::GroupRows`]). A gemm weight's bytes are its stated shape's
/// transpose ([`DiskOrder::GemmTransposed`]), where a row-group law cuts a block of every column
/// group of each row: a share no [`ShareBox`] states. The analysis gives these laws caches and
/// expert banks, which sit as their stated rows. The cut names it; the bake never states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GroupSplitGemm {
    Heads {
        heads: NonZeroU32,
    },
    Groups {
        group: NonZeroU32,
        block: NonZeroU32,
    },
}

/// Where a weight's bytes sit on disk, stated once for every reader that walks them
/// ([`SourceShard::disk_order`], a boot stream's source): a gemm weight's bytes are the
/// transpose of its logical shape — `[n, k]` for a logical `[k, n]` — and every other
/// weight's bytes are its logical `[rows, cols]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskOrder {
    /// The bytes sit as the weight's logical `[rows, cols]`.
    Logical,
    /// A gemm weight: the bytes sit as `[n, k]`, the transpose of the logical `[k, n]`.
    GemmTransposed,
}

/// ⭐ THE SLICE LAW'S ONE STATEMENT — one rank's share as a box of the source. Local row `i`
/// of the share reads the source's elements from
/// `base + (i / group_rows)·group_stride + (i % group_rows)·row_stride`, `cols` of them, when
/// it is REAL: `i < rows` and `i % group_rows < group_real` ([`Self::rows_from`], the one
/// statement of which rows are). Every other row, and the share's columns past `cols`, are
/// zeros (a block law's tail, a row group's block past its group, the ranks of a `Partial` past
/// rank 0, which hold an empty box) — never a read past the source. The real rows ascend
/// through the source: [`Self::row_offset`] grows with `i` (a group's real rows end before the
/// next group's begin, `group_real · row_stride ≤ group_stride`). Minted only by
/// [`SourceShard::share_box`], and staged as a kernel binds it only by [`Self::staged`], the one
/// step over a minted box; the cut ([`cut_box`]) reads it a run of rows at a time, and a reader
/// that walks the source directly composes it into its own stride map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShareBox {
    base: usize,
    row_stride: usize,
    group_rows: NonZeroUsize,
    /// The real rows at the head of every group, at most `group_rows`.
    group_real: usize,
    group_stride: usize,
    rows: usize,
    cols: usize,
}

/// A box [`ShareBox::staged`] cannot stage, with its numbers: its rows are not `experts` groups
/// of `stated` rows, or `staged` holds fewer rows than `stated`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnstagedRows {
    pub box_rows: usize,
    pub group_rows: usize,
    pub experts: usize,
    pub stated: usize,
    pub staged: usize,
}

/// A run of a share's rows from one row on, all read alike ([`ShareBox::rows_from`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareRows {
    /// `n` real rows, at least one, inside one group: one `row_stride` apart in the source.
    Real(usize),
    /// Zero rows up to the next real row, `n` of them (at least one) — `None` when no row from
    /// here on is real.
    Zeros(Option<usize>),
}

impl ShareBox {
    /// ⭐ THE BOX'S REAL ROWS — the run of share rows from row `i` that read alike: the real rows
    /// left in `i`'s group (a group ends at its zero tail, or at its last row), or the zero rows
    /// up to the next group's first real row. The one statement of which rows are real; every
    /// reader of the box takes real-ness from here.
    pub const fn rows_from(&self, i: usize) -> ShareRows {
        if i >= self.rows {
            return ShareRows::Zeros(None);
        }
        let (g, q) = (self.group_rows.get(), i % self.group_rows.get());
        if q < self.group_real {
            let left = self.rows - i;
            let real = self.group_real - q;
            return ShareRows::Real(if real < left { real } else { left });
        }
        let next = i - q + g;
        if self.group_real == 0 || next >= self.rows {
            ShareRows::Zeros(None)
        } else {
            ShareRows::Zeros(Some(next - i))
        }
    }

    /// ⭐ THE SHARE AS ITS KERNEL BINDS IT — the one step over a box [`SourceShard::share_box`]
    /// minted: a bank of `experts` groups of `stated` rows, each group staged at `staged` rows,
    /// the rows past a group's stated ones zeros. The box's rows are those groups already (a
    /// row-group law, `group_rows = stated`, its real rows kept) or one group of all of them (a
    /// plain box, regrouped one `stated` rows apart). The pad and a padded block are one fact at
    /// different widths: a group's rows staged at the width the kernel binds, some of them real.
    /// An empty box stays empty: no row of it is real at any width.
    ///
    /// # Errors
    /// [`UnstagedRows`], naming the box's rows and the staging's numbers, when the box is not
    /// `experts` groups of `stated` rows or `staged` holds fewer rows than `stated`.
    pub const fn staged(
        self,
        experts: NonZeroU32,
        stated: NonZeroU32,
        staged: NonZeroU32,
    ) -> Result<Self, UnstagedRows> {
        let (e, s, t) = (
            experts.get() as usize,
            stated.get() as usize,
            staged.get() as usize,
        );
        let refusal = UnstagedRows {
            box_rows: self.rows,
            group_rows: self.group_rows.get(),
            experts: e,
            stated: s,
            staged: t,
        };
        if self.rows == 0 {
            return Ok(self);
        }
        if t < s || self.rows != e * s {
            return Err(refusal);
        }
        let g = self.group_rows.get();
        let (group_real, group_stride) = if g == s {
            (self.group_real, self.group_stride)
        } else if g == self.rows && self.group_real == g {
            (s, s * self.row_stride)
        } else {
            return Err(refusal);
        };
        let group_rows = match NonZeroUsize::new(t) {
            Some(t) => t,
            None => return Err(refusal),
        };
        Ok(Self {
            base: self.base,
            row_stride: self.row_stride,
            group_rows,
            group_real,
            group_stride,
            rows: e * t,
            cols: self.cols,
        })
    }

    /// The source element offset of the share's local row `i`'s first element, inside the box.
    pub const fn row_offset(&self, i: usize) -> usize {
        let g = self.group_rows.get();
        self.base + (i / g) * self.group_stride + (i % g) * self.row_stride
    }

    /// The source element offset of the share's first element.
    pub const fn base(&self) -> usize {
        self.base
    }

    /// The source elements between consecutive share rows inside a group.
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// The share rows per group: every row when the law has no groups.
    pub const fn group_rows(&self) -> NonZeroUsize {
        self.group_rows
    }

    /// The source elements between consecutive groups' first rows.
    pub const fn group_stride(&self) -> usize {
        self.group_stride
    }

    /// The share rows the box spans; every row past them is zeros, and which of them are real is
    /// [`Self::rows_from`]'s.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The source elements each real share row reads; the rest of the row is zeros.
    pub const fn cols(&self) -> usize {
        self.cols
    }
}

impl SourceShard {
    /// The source's per-rank shape: a split axis the quotient of the whole one by the world,
    /// interned into `dims`, and a padded block the block law's own number.
    pub fn local_shape<T: World>(self, s: SourceShape, dims: &mut Dims) -> SourceShape {
        let w = T::RANKS;
        match self {
            Self::Whole | Self::Partial => s,
            Self::Rows | Self::HeadRows { .. } => SourceShape {
                rows: dims.quotient(s.rows, w),
                cols: s.cols,
            },
            Self::Cols => SourceShape {
                rows: s.rows,
                cols: dims.quotient(s.cols, w),
            },
            Self::ColBlocks { block } => SourceShape {
                rows: s.rows,
                cols: Extent::lit(block.get()),
            },
            Self::RowBlocks { block } => SourceShape {
                rows: Extent::lit(block.get()),
                cols: s.cols,
            },
            Self::GroupRows { group, block } => SourceShape {
                rows: Extent::lit(s.rows.len() / group * block.get()),
                cols: s.cols,
            },
            Self::ColCopies { blocks } => SourceShape {
                rows: s.rows,
                cols: dims.quotient(s.cols, blocks.get()),
            },
            Self::RowCopies { blocks } => SourceShape {
                rows: dims.quotient(s.rows, blocks.get()),
                cols: s.cols,
            },
        }
    }

    /// The share's own extents, the plain-number form of the per-rank shape
    /// [`SourceShard::local_shape`] interns: `(local rows, local cols)`, the numbers a
    /// loader cuts by. ONE statement of the plain law — every consumer of the numbers
    /// (the slice law below) takes them from here.
    pub fn local_extents<T: World>(self, s: SourceShape) -> (usize, usize) {
        let (rows, cols) = (s.rows.len() as usize, s.cols.len() as usize);
        let w = T::RANKS as usize;
        match self {
            Self::Whole | Self::Partial => (rows, cols),
            Self::Rows => (rows / w, cols),
            Self::HeadRows { heads } => (
                rows / heads.get() as usize * (heads.get() as usize / w),
                cols,
            ),
            Self::Cols => (rows, cols / w),
            Self::ColBlocks { block } => (rows, block.get() as usize),
            Self::RowBlocks { block } => (block.get() as usize, cols),
            Self::GroupRows { group, block } => {
                (rows / group.get() as usize * block.get() as usize, cols)
            }
            Self::ColCopies { blocks } => (rows, cols / blocks.get() as usize),
            Self::RowCopies { blocks } => (rows / blocks.get() as usize, cols),
        }
    }

    /// ⭐ THE SOURCE'S OWN BYTE ORDER — the shape its bytes sit in on disk and the slice law
    /// restated over THAT shape, so a reader that walks the bytes (a cut, a boot stream's
    /// run reader) works in the order the bytes are in. A gemm weight sits on disk as
    /// `[n, k]`, the transpose of its logical `[k, n]`, so its row and column laws trade
    /// places on the bytes; every other source sits as its logical `[rows, cols]`.
    ///
    /// # Errors
    /// [`GroupSplitGemm`] for a row-group split of a gemm weight — a law the analysis gives
    /// caches and expert banks, not gemm weights.
    pub fn disk_order(
        self,
        rows: u32,
        cols: u32,
        order: DiskOrder,
    ) -> Result<(SourceShape, Self), GroupSplitGemm> {
        if order == DiskOrder::Logical {
            return Ok((SourceShape::lit(rows, cols), self));
        }
        let disk = SourceShape::lit(cols, rows);
        let shard = match self {
            Self::Rows => Self::Cols,
            Self::Cols => Self::Rows,
            // Rank r holds a padded block of rows/cols in either byte order.
            Self::ColBlocks { block } => Self::RowBlocks { block },
            Self::RowBlocks { block } => Self::ColBlocks { block },
            // Rank r holds the same block of rows/cols in either byte order.
            Self::ColCopies { blocks } => Self::RowCopies { blocks },
            Self::RowCopies { blocks } => Self::ColCopies { blocks },
            // Rank 0 holds the value and every other rank zeros, in either byte order.
            Self::Whole | Self::Partial => self,
            Self::HeadRows { heads } => return Err(GroupSplitGemm::Heads { heads }),
            Self::GroupRows { group, block } => {
                return Err(GroupSplitGemm::Groups { group, block });
            }
        };
        Ok((disk, shard))
    }

    /// ⭐ THE SLICE LAW, STATED ONCE: rank `rank`'s share of a source of shape `s` as a box of
    /// the source ([`ShareBox`]). Every cut, share and stream form of the law reads it — a row
    /// at a time ([`slice_source`]) or composed into a walk over the source itself. A `const fn`,
    /// so a share the bake states is minted by this law in the crate that bakes it.
    pub const fn share_box<T: World>(self, s: SourceShape, rank: Rank<T>) -> ShareBox {
        let (rows, cols) = (s.rows.len() as usize, s.cols.len() as usize);
        let (w, r) = (T::RANKS as usize, rank.get() as usize);
        match self {
            Self::Whole => ShareBox::plain(0, rows, cols, cols),
            Self::Partial if r > 0 => ShareBox::plain(0, 0, cols, 0),
            Self::Partial => ShareBox::plain(0, rows, cols, cols),
            Self::Rows => ShareBox::plain(r * (rows / w) * cols, rows / w, cols, cols),
            Self::Cols => ShareBox::plain(r * (cols / w), rows, cols, cols / w),
            // A head group cut at its even share: the row-group law at an even block.
            Self::HeadRows { heads } => {
                let h = heads.get() as usize;
                ShareBox::groups(h, h / w, r, rows, cols)
            }
            Self::GroupRows { group, block } => {
                ShareBox::groups(group.get() as usize, block.get() as usize, r, rows, cols)
            }
            Self::ColBlocks { block } => {
                let start = r * block.get() as usize;
                let real = block_real(cols, start, block.get() as usize);
                ShareBox::plain(start, if real == 0 { 0 } else { rows }, cols, real)
            }
            Self::RowBlocks { block } => {
                let first = r * block.get() as usize;
                let real = block_real(rows, first, block.get() as usize);
                ShareBox::plain(first * cols, real, cols, cols)
            }
            Self::ColCopies { blocks } => {
                let block = cols / blocks.get() as usize;
                ShareBox::plain(copy_block(blocks, rank) * block, rows, cols, block)
            }
            Self::RowCopies { blocks } => {
                let block = rows / blocks.get() as usize;
                ShareBox::plain(copy_block(blocks, rank) * block * cols, block, cols, cols)
            }
        }
    }
}

/// ⭐ THE COPY LAW'S ONE STATEMENT — the block rank `rank` holds of `blocks` blocks, fewer than the
/// world and dividing it: block `r · blocks / W`, so ranks `[b · W / blocks, (b + 1) · W / blocks)`
/// hold block `b`. It is the kv head rank `r`'s query heads read
/// ([`scratchy_ir::model_facts::HeadGeometry::kv_copies`]): the query heads split `W` ways in
/// order, and each kv head serves `q / kv` of them in order.
pub const fn copy_block<T: World>(blocks: NonZeroU32, rank: Rank<T>) -> usize {
    rank.get() as usize * blocks.get() as usize / T::RANKS as usize
}

/// The elements of a `block`-element block from `start` that lie inside `extent`.
const fn block_real(extent: usize, start: usize, block: usize) -> usize {
    let left = extent.saturating_sub(start);
    if left < block { left } else { block }
}

impl ShareBox {
    /// A box of `rows` share rows, `cols` elements each, one `stride`-element source row apart.
    const fn plain(base: usize, rows: usize, stride: usize, cols: usize) -> Self {
        let group_rows = match NonZeroUsize::new(rows) {
            Some(g) => g,
            None => NonZeroUsize::MIN,
        };
        Self {
            base,
            row_stride: stride,
            group_rows,
            group_real: group_rows.get(),
            group_stride: 0,
            rows,
            cols,
        }
    }

    /// ⭐ THE ROW-GROUP LAW — rank `r`'s rows `[r·b, (r+1)·b)` of every `g`-row group of a
    /// `rows`-row, `cols`-wide source: one `b`-row group of the share per group of the source,
    /// `g·cols` elements apart, its rows past the source's group zeros (a padded block's tail,
    /// [`split_block`]: the last real rank's short block, and every row of a rank past the
    /// group). An even block (`W·b = g`) has no zero rows. The one statement
    /// [`SourceShard::HeadRows`] and [`SourceShard::GroupRows`] cut by.
    const fn groups(g: usize, b: usize, r: usize, rows: usize, cols: usize) -> Self {
        let start = r * b;
        let group_rows = match NonZeroUsize::new(b) {
            Some(b) => b,
            None => NonZeroUsize::MIN,
        };
        Self {
            base: start * cols,
            row_stride: cols,
            group_rows,
            group_real: block_real(g, start, group_rows.get()),
            group_stride: g * cols,
            rows: rows / g * b,
            cols,
        }
    }
}

/// ⭐ THE PADDED BLOCK LAW — each rank's share of an `extent` split `W` ways when `extent` does not
/// divide into `W` blocks of whole granules: `ceil(extent / W)` rounded up to whole granules, so
/// every rank's block is a layout the target addresses and the blocks cover the extent, the last
/// one zero-padded. `None` when the law leaves nothing to split (one block covers the extent).
pub fn split_block<T: World>(extent: u32, granule: SplitGranule) -> Option<NonZeroU32> {
    let block = extent.div_ceil(T::RANKS).next_multiple_of(granule.get());
    NonZeroU32::new(block).filter(|b| b.get() < extent)
}

/// ⭐ ONE RANK'S EVEN COLUMN BLOCK — `W` equal blocks of whole granules covering a width. Minted
/// only by [`ColBlock::split`], the even-split law stated once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColBlock(NonZeroU32);

impl ColBlock {
    /// The even-split law: `extent` splits into `T::RANKS` blocks of `granule` whole granules
    /// each, and this is one rank's block of them. `None` when it does not split.
    pub fn split<T: World>(extent: u32, granule: SplitGranule) -> Option<Self> {
        if !extent.is_multiple_of(T::RANKS * granule.get()) {
            return None;
        }
        NonZeroU32::new(extent / T::RANKS).map(Self)
    }

    /// One rank's block, in columns.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Which collective a [`CollectiveSite`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveKind {
    AllReduce,
    AllGather,
    /// The sum over every rank of a PARTIAL value, scattered by columns: rank `r` holds column
    /// block `r` of the sum. The first half of an all-reduce whose operand's width splits.
    ReduceScatter,
}

/// One collective the analysis wove in: the local op it is, and the value it reads — a local op's
/// output, or a partial source ([`SourceShard::Partial`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveSite {
    pub op: usize,
    pub reads: InputRef,
    pub kind: CollectiveKind,
}

/// ⭐ A SOURCE THAT IS ANOTHER SOURCE'S COLUMNS, GATHERED — stated by the front end, because the
/// indices are not in the forward: row `i` of `row` (`[m, k]`) is column `idx_i` of `table`
/// (`[k, n]`), for indices something outside the forward chose (the host's prompt tokens, or the
/// previous step's device pick). See the module docs: over a column-split table it is a partial
/// sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGather {
    pub row: usize,
    pub table: usize,
}

/// The inputs [`shard`] refuses. All are defects of the INPUT, not shapes the analysis could not
/// shard (those are replicated).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardRefusal {
    /// The front end stated a collective. Only the analysis places them; a stated one would be a
    /// second, unchecked authority on where they go.
    StatedCollective { op: usize },
    /// A head-row split reaches a consumer that needs the whole value without passing back
    /// through its view. Gathering it would need a strided all-gather no target lowers, and no
    /// arch states this shape.
    HeadRowsEscape { op: usize },
    /// A group split ([`Axis::Groups`]) reaches a consumer that needs the whole value: no
    /// collective gathers every group's blocks, and an expert projection's split is closed by the
    /// contraction that reads it.
    GroupsEscape { op: usize },
    /// A copied head ([`Axis::ColCopies`], [`Axis::HeadRowCopies`]) reaches a consumer that needs
    /// the whole value. [`shard`] answers it by analysing the forward again with the copies
    /// withdrawn ([`KvCopies::Withdrawn`]), where no value is placed as a copy, so a forward a front
    /// end states never ends here.
    HeadCopyEscape { op: usize },
    /// A [`RowGather`] whose sources are not a `[m, k]` row over a `[k, n]` table, or whose row
    /// is gathered twice.
    MalformedGather { gather: RowGather },
}

/// The forward every rank runs, and how each rank loads its sources.
#[derive(Clone, Debug)]
pub struct ShardedForward<T: World> {
    /// The rank-local forward. Identical on every rank.
    pub local: LoweringInput,
    /// Per source of the input forward (same indices): its slice law.
    pub sources: Vec<SourceShard>,
    /// `op_map[i]` = the local op computing the input forward's op `i` (in its placement).
    pub op_map: Vec<usize>,
    /// Every collective woven in, in local op order.
    pub collectives: Vec<CollectiveSite>,
    /// Per op of the input forward: the placement its local op produces.
    pub placements: Vec<Placement>,
    /// The stated [`RowGather`]s whose table split by columns — each one's row is
    /// [`SourceShard::Partial`], and whoever fills it on a rank gathers only that rank's columns.
    pub gathered: Vec<RowGather>,
    /// The world every rank of which runs [`Self::local`].
    pub world: core::marker::PhantomData<T>,
}

/// The analysis's working state. Everything it decides is written exactly once.
struct Weave<'a, T: World> {
    input: &'a LoweringInput,
    /// The world the forward is sharded for — every split count is `T::RANKS`.
    world: core::marker::PhantomData<T>,
    granule: SplitGranule,
    settle: PartialSettle,
    /// Global `(rows, cols)` of every input op's output.
    shape: Vec<(u32, u32)>,
    /// The same, with each extent's dim.
    extent: Vec<(Extent, Extent)>,
    /// The per-rank forward's dims: the input's, and the quotients its splits make.
    dims: Dims,
    place: Vec<Placement>,
    src: Vec<Option<SourceShard>>,
    ops: Vec<OpDesc>,
    op_map: Vec<usize>,
    /// The whole-placed local op standing for input op `j`, once a collective made one.
    whole_of: Vec<Option<usize>>,
    /// The same, for a partial source.
    whole_of_src: Vec<Option<usize>>,
    collectives: Vec<CollectiveSite>,
    /// Per input op: its split is a padded block ([`SourceShard::ColBlocks`]) — readable only by
    /// the ops that carry it to the result.
    padded: Vec<bool>,
    /// The vocabulary projection computing the forward's result, when it ends with one: the one
    /// contraction whose N-split may pad.
    result_projection: Option<usize>,
    /// Whether this analysis takes the copied kv heads, and on which projections.
    copies: KvCopies<'a>,
}

/// ⭐ ONE ANALYSIS EITHER TAKES EVERY COPIED KV HEAD OR NONE. An attention op carries the model's
/// attention facts, both classes of them, and a target reads its classes off those facts: a
/// forward in which some attentions state the rank's share and others the whole model's has two
/// families of facts and lowers on no target. So the copies are one decision for a forward.
#[derive(Clone, Copy)]
enum KvCopies<'a> {
    /// Per input op: where a K or V projection's output lives ([`kv_copy_projections`]) — stated
    /// only where an attention has fewer kv heads than ranks.
    Taken(&'a [Option<Placement>]),
    /// No projection computes a copy, and no attention with a copied class is rank-local
    /// ([`Weave::rank_local`]): the analysis of a forward whose kv heads do not split.
    Withdrawn,
}

impl KvCopies<'_> {
    /// Where input op `i`'s output lives, when it is a K or V projection computing a copied head.
    fn at(self, i: usize) -> Option<Placement> {
        match self {
            Self::Taken(copy) => copy[i],
            Self::Withdrawn => None,
        }
    }
}

/// What one op's rule decided: the local op to emit, its output placement, its operands, and
/// the source slices it commits.
struct Decision {
    op: SubOp<crate::subtile_ir::NeoX, crate::subtile_ir::Arch>,
    out: Placement,
    inputs: Vec<InputRef>,
    adopt: Vec<(usize, SourceShard)>,
}

/// How a non-voting operand of a channel-local op takes the placement its voters agreed on.
enum Follow {
    /// An op output as wide as the output: it is one of the voters.
    Votes,
    /// A source, loaded by this slice.
    Adopts(usize, SourceShard),
    /// Cannot take the placement: the op is replicated instead.
    Blocks,
}

impl<T: World> Weave<'_, T> {
    fn src_shape(&self, e: usize) -> (u32, u32) {
        let s = self.input.sources[e];
        (s.rows.len(), s.cols.len())
    }

    fn operand_shape(&self, r: InputRef) -> (u32, u32) {
        match r {
            InputRef::Op(j) => self.shape[j],
            InputRef::Ext(e) => self.src_shape(e),
        }
    }

    /// Where operand `r` lives: its producer's placement, or a source's — whole unless it is a
    /// gathered row's partial sum.
    fn place_of(&self, r: InputRef) -> Placement {
        match r {
            InputRef::Op(j) => self.place[j],
            InputRef::Ext(e) if self.src[e] == Some(SourceShard::Partial) => Placement::Partial,
            InputRef::Ext(_) => Placement::Whole,
        }
    }

    /// Whether `extent` splits into `W` blocks that are each a whole number of granules.
    fn splits(&self, extent: u32) -> bool {
        ColBlock::split::<T>(extent, self.granule).is_some()
    }

    /// Whether source `e` can be loaded as `want` — unset, or already that.
    fn can_adopt(&self, e: usize, want: SourceShard) -> bool {
        let fits = match want {
            SourceShard::Whole => true,
            SourceShard::Rows => self.input.sources[e].rows.len().is_multiple_of(T::RANKS),
            SourceShard::Cols => self.input.sources[e].cols.len().is_multiple_of(T::RANKS),
            SourceShard::HeadRows { heads } => {
                heads.get().is_multiple_of(T::RANKS)
                    && (self.input.sources[e].rows.len()).is_multiple_of(heads.get())
            }
            SourceShard::GroupRows { group, .. } => {
                self.input.sources[e].rows.len().is_multiple_of(group.get())
            }
            SourceShard::Partial
            | SourceShard::ColBlocks { .. }
            | SourceShard::RowBlocks { .. } => true,
            SourceShard::ColCopies { blocks } => {
                T::RANKS.is_multiple_of(blocks.get())
                    && self.input.sources[e]
                        .cols
                        .len()
                        .is_multiple_of(blocks.get())
            }
            SourceShard::RowCopies { blocks } => {
                T::RANKS.is_multiple_of(blocks.get())
                    && self.input.sources[e]
                        .rows
                        .len()
                        .is_multiple_of(blocks.get())
            }
        };
        fits && self.src[e].is_none_or(|s| s == want)
    }

    /// How contraction `i`'s `n` output columns split, when they do: the local width and the
    /// weight's and a per-channel scale's slice laws (`(cols law, rows law)`). Even everywhere; the
    /// padded block ([`split_block`]) only for the result's projection; and a K or V projection of
    /// an attention with fewer kv heads than ranks ([`Self::copies`]) computes the rank's one kv
    /// head — the whole of it, unsplit, when the attention has one kv head.
    fn n_split(&self, i: usize, n: u32) -> Option<(u32, SourceShard, SourceShard)> {
        match self.copies.at(i) {
            Some(Placement::Split(Axis::ColCopies { blocks })) => {
                return Some((
                    n / blocks,
                    SourceShard::ColCopies { blocks },
                    SourceShard::RowCopies { blocks },
                ));
            }
            // One kv head: every rank computes it whole.
            Some(_) => return None,
            None => {}
        }
        if self.splits(n) {
            return Some((n / T::RANKS, SourceShard::Cols, SourceShard::Rows));
        }
        if self.result_projection != Some(i) {
            return None;
        }
        let block = split_block::<T>(n, self.granule)?;
        Some((
            block.get(),
            SourceShard::ColBlocks { block },
            SourceShard::RowBlocks { block },
        ))
    }

    /// The local operand standing for `r` in a WHOLE placement — the edge where the analysis
    /// weaves a collective in, once per value however many consumers demand it. A source is
    /// loaded whole by its slice law unless it is a gathered row's partial sum, which is reduced
    /// here exactly as a K-split projection's output is.
    fn whole(&mut self, r: InputRef) -> Result<InputRef, ShardRefusal> {
        match r {
            InputRef::Op(j) => self.whole_op(j).map(InputRef::Op),
            InputRef::Ext(e) if self.place_of(r) == Placement::Partial => {
                if let Some(k) = self.whole_of_src[e] {
                    return Ok(InputRef::Op(k));
                }
                // ⭐ A PARTIAL VALUE'S WHOLE FORM: the one spelling, [`Self::settle_partial`].
                let (rows, cols) = (self.input.sources[e].rows, self.input.sources[e].cols);
                let at = self.settle_partial(r, rows, cols);
                self.whole_of_src[e] = Some(at);
                Ok(InputRef::Op(at))
            }
            InputRef::Ext(_) => Ok(r),
        }
    }

    /// ⭐ A PARTIAL VALUE SETTLED TO ITS WHOLE FORM — the one spelling of the lattice's law, read
    /// off the target's [`PartialSettle`]: `ScatterGather` and a width that splits
    /// ([`ColBlock::split`], the even-split law stated once) — a reduce-scatter leaves every rank
    /// its column block of the sum, and the all-gather restores the whole (`AllGather` of the
    /// scatter is the all-reduce bit for bit — the same sums, the same rank order); otherwise an
    /// all-reduce. Returns the op holding the whole value.
    fn settle_partial(&mut self, reads: InputRef, m: Extent, cols: Extent) -> usize {
        match (self.settle, ColBlock::split::<T>(cols.len(), self.granule)) {
            (PartialSettle::ScatterGather, Some(block)) => {
                let rs_cols = ColsDim::Of(self.dims.quotient(cols, T::RANKS).dim());
                let rs = self.weave(
                    SubOp::ReduceScatter { cols: block },
                    CollectiveKind::ReduceScatter,
                    reads,
                    m,
                    rs_cols,
                );
                self.weave(
                    SubOp::AllGather { cols: cols.len() },
                    CollectiveKind::AllGather,
                    InputRef::Op(rs),
                    m,
                    ColsDim::Of(cols.dim()),
                )
            }
            _ => self.weave(
                SubOp::AllReduce,
                CollectiveKind::AllReduce,
                reads,
                m,
                ColsDim::Derived,
            ),
        }
    }

    /// Push collective `op` reading the local value `reads` (`m` rows, its width's dim `cols`)
    /// and record its site.
    fn weave(
        &mut self,
        op: SubOp<crate::subtile_ir::NeoX, crate::subtile_ir::Arch>,
        kind: CollectiveKind,
        reads: InputRef,
        m: Extent,
        cols: ColsDim,
    ) -> usize {
        let at = self.ops.len();
        self.ops.push(OpDesc {
            op,
            m,
            inputs: vec![reads],
            cols,
        });
        self.collectives.push(CollectiveSite {
            op: at,
            reads,
            kind,
        });
        at
    }

    /// [`Self::whole`] of input op `j`'s output: the local op computing it whole — its own local
    /// op when it is already whole, else the collective woven in to make it so.
    fn whole_op(&mut self, j: usize) -> Result<usize, ShardRefusal> {
        if self.place[j] != Placement::Whole && self.input.ops[j].op.tp_rule() == TpRule::Encode {
            return self.encode_whole(j);
        }
        if let Some(k) = self.whole_of[j] {
            return Ok(k);
        }
        let (kind, op, cols) = match self.place[j] {
            Placement::Whole => return Ok(self.op_map[j]),
            // ⭐ A PARTIAL VALUE'S WHOLE FORM: the one spelling, [`Self::settle_partial`].
            Placement::Partial => {
                let at = self.settle_partial(
                    InputRef::Op(self.op_map[j]),
                    self.input.ops[j].m,
                    self.extent[j].1,
                );
                self.whole_of[j] = Some(at);
                return Ok(at);
            }
            Placement::Split(Axis::Cols) => (
                CollectiveKind::AllGather,
                SubOp::AllGather {
                    cols: self.shape[j].1,
                },
                ColsDim::Of(self.extent[j].1.dim()),
            ),
            Placement::Split(Axis::HeadRows { .. }) => {
                return Err(ShardRefusal::HeadRowsEscape { op: j });
            }
            Placement::Split(Axis::Groups { .. }) => {
                return Err(ShardRefusal::GroupsEscape { op: j });
            }
            // A copy is held by several ranks: gathering it would need an all-gather that reads
            // one rank of each block, which no target lowers. [`shard`] analyses the forward
            // again with every copy withdrawn.
            Placement::Split(Axis::ColCopies { .. } | Axis::HeadRowCopies { .. }) => {
                return Err(ShardRefusal::HeadCopyEscape { op: j });
            }
        };
        let reads = InputRef::Op(self.op_map[j]);
        let at = self.weave(op, kind, reads, self.input.ops[j].m, cols);
        self.whole_of[j] = Some(at);
        Ok(at)
    }

    /// [`Self::whole_op`] of an [`TpRule::Encode`] op `j`: the op again, over its operands made
    /// whole — so the collective that makes them whole moves the activation, and the encoded
    /// value every rank reads is encoded on that rank.
    fn encode_whole(&mut self, j: usize) -> Result<usize, ShardRefusal> {
        if let Some(k) = self.whole_of[j] {
            return Ok(k);
        }
        let desc = self.input.ops[j].clone();
        let mut inputs = Vec::with_capacity(desc.inputs.len());
        for r in &desc.inputs {
            inputs.push(self.whole(*r)?);
        }
        let at = self.ops.len();
        self.ops.push(OpDesc { inputs, ..desc });
        self.whole_of[j] = Some(at);
        Ok(at)
    }

    /// The local operand standing for `r` as it already is (its producer's placement).
    fn as_is(&self, r: InputRef) -> InputRef {
        match r {
            InputRef::Op(j) => InputRef::Op(self.op_map[j]),
            ext => ext,
        }
    }

    /// The dim of local `op`'s width, standing for input op `i` placed `out`: none for a width the
    /// registry derives, input op `i`'s own for a width the split left whole, the quotient by the
    /// world for an even share, the quotient by the blocks for a copied one, and a padded block's
    /// own number.
    fn local_cols(
        &mut self,
        i: usize,
        op: &SubOp<crate::subtile_ir::NeoX, crate::subtile_ir::Arch>,
        out: Placement,
    ) -> ColsDim {
        if !op.carries_cols() {
            return ColsDim::Derived;
        }
        let desc = &self.input.ops[i];
        let local = op.out_cols(|k| self.operand_shape(desc.inputs[k]).1);
        let whole = self.extent[i].1;
        if local == whole.len() {
            desc.cols
        } else if local * T::RANKS == whole.len() {
            ColsDim::Of(self.dims.quotient(whole, T::RANKS).dim())
        } else if let Placement::Split(Axis::ColCopies { blocks }) = out
            && local * blocks.get() == whole.len()
        {
            ColsDim::Of(self.dims.quotient(whole, blocks.get()).dim())
        } else {
            ColsDim::Lit
        }
    }

    /// The decision that replicates op `i`: whole operands, whole sources, whole output.
    fn replicate(&mut self, i: usize) -> Result<Decision, ShardRefusal> {
        let desc = &self.input.ops[i];
        let (op, refs) = (desc.op, desc.inputs.clone());
        let mut inputs = Vec::with_capacity(refs.len());
        for r in refs {
            inputs.push(self.whole(r)?);
        }
        let adopt = Self::whole_sources(&inputs);
        Ok(Decision {
            op,
            out: Placement::Whole,
            inputs,
            adopt,
        })
    }

    /// The sources a decision reads as they are, loaded whole. A partial source never appears:
    /// [`Self::whole`] already stood its all-reduce in for it.
    fn whole_sources(inputs: &[InputRef]) -> Vec<(usize, SourceShard)> {
        inputs
            .iter()
            .filter_map(|r| match r {
                InputRef::Ext(e) => Some((*e, SourceShard::Whole)),
                InputRef::Op(_) => None,
            })
            .collect()
    }

    /// Whole sources adopted by everything but the listed operand positions.
    fn ext_whole_except(&self, i: usize, keep: &[usize]) -> Vec<(usize, SourceShard)> {
        self.input.ops[i]
            .inputs
            .iter()
            .enumerate()
            .filter(|(k, _)| !keep.contains(k))
            .filter_map(|(_, r)| match r {
                InputRef::Ext(e) => Some((*e, SourceShard::Whole)),
                InputRef::Op(_) => None,
            })
            .collect()
    }

    fn decide(&mut self, i: usize) -> Result<Decision, ShardRefusal> {
        let desc = self.input.ops[i].clone();
        match desc.op.tp_rule() {
            TpRule::Collective => Err(ShardRefusal::StatedCollective { op: i }),
            TpRule::Whole => self.replicate(i),
            TpRule::Contract => self.contract(i, &desc),
            TpRule::Linear => self.channel_local(i, &desc, true),
            TpRule::Pointwise | TpRule::Encode => self.channel_local(i, &desc, false),
            TpRule::Rowwise => self.rowwise(i, &desc),
            TpRule::GroupContract => self.group_contract(i, &desc),
            TpRule::LinearInFirst => self.linear_in_first(i, &desc),
            TpRule::Heads => self.heads(i, &desc),
            TpRule::View => self.view(i, &desc),
        }
    }

    /// `[act, W]` or `[act, W, w_scale]`, `W` a `[K, N]` source.
    fn contract(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        let SubOp::MatmulTile { n, weight } = desc.op else {
            return self.replicate(i);
        };
        let (act, InputRef::Ext(we)) = (desc.inputs[0], desc.inputs[1]) else {
            return self.replicate(i);
        };
        let scale = desc.inputs.get(2).copied();
        let k = self.operand_shape(act).1;
        let act_place = self.place_of(act);
        // The per-channel scale follows N along whichever of its axes is N long.
        let split = self.n_split(i, n);
        let scale_on_n = |me: &Self| -> Option<(usize, SourceShard)> {
            let InputRef::Ext(se) = scale? else {
                return None;
            };
            let (_, cols_law, rows_law) = split?;
            let (sr, sc) = me.src_shape(se);
            let shard = if sr == n && sc != n {
                rows_law
            } else {
                cols_law
            };
            Some((se, shard))
        };
        let act_padded = matches!(act, InputRef::Op(j) if self.padded[j]);
        // A rank's K block is a weight of its own: its blocks must tile it.
        let group_ok = |kk: u32| weight.scheme().tiles(n, kk).is_ok();
        match act_place {
            // A split reduced axis: each rank contracts its K block — the result is partial.
            Placement::Split(Axis::Cols)
                if !act_padded
                    && self.can_adopt(we, SourceShard::Rows)
                    && group_ok(k / T::RANKS)
                    && scale.is_none_or(|s| match s {
                        InputRef::Ext(se) => self.can_adopt(se, SourceShard::Whole),
                        InputRef::Op(_) => false,
                    }) =>
            {
                let mut adopt = vec![(we, SourceShard::Rows)];
                if let Some(InputRef::Ext(se)) = scale {
                    adopt.push((se, SourceShard::Whole));
                }
                Ok(Decision {
                    op: desc.op,
                    out: Placement::Partial,
                    inputs: desc.inputs.iter().map(|r| self.as_is(*r)).collect(),
                    adopt,
                })
            }
            // Split rows contract independently against the whole weight.
            Placement::Split(Axis::HeadRows { heads })
                if self
                    .ext_whole_except(i, &[0])
                    .iter()
                    .all(|(e, s)| self.can_adopt(*e, *s)) =>
            {
                Ok(Decision {
                    op: desc.op,
                    out: Placement::Split(Axis::HeadRows { heads }),
                    inputs: desc.inputs.iter().map(|r| self.as_is(*r)).collect(),
                    adopt: self.ext_whole_except(i, &[0]),
                })
            }
            _ => {
                let act_whole = self.whole(act)?;
                let scale_shard = scale_on_n(self);
                let n_split = split.filter(|&(_, cols_law, _)| {
                    self.can_adopt(we, cols_law)
                        && scale_shard.is_none_or(|(se, s)| self.can_adopt(se, s))
                });
                let mut inputs = vec![act_whole, desc.inputs[1]];
                if let Some(s) = scale {
                    inputs.push(s);
                }
                if let Some((local_n, cols_law, _)) = n_split {
                    let mut adopt = vec![(we, cols_law)];
                    adopt.extend(scale_shard);
                    // The output is cut as the weight's columns are: a copied projection's by
                    // its blocks, every other N-split's by the world.
                    let axis = match cols_law {
                        SourceShard::ColCopies { blocks } => Axis::ColCopies { blocks },
                        _ => Axis::Cols,
                    };
                    Ok(Decision {
                        op: SubOp::MatmulTile { n: local_n, weight },
                        out: Placement::Split(axis),
                        inputs,
                        adopt,
                    })
                } else {
                    let adopt = Self::whole_sources(&inputs);
                    Ok(Decision {
                        op: desc.op,
                        out: Placement::Whole,
                        inputs,
                        adopt,
                    })
                }
            }
        }
    }

    /// Each rank's block of a `group`-wide extent split `W` ways: the even share when the
    /// extent divides into whole granules, else [`split_block`]'s padded block. `None` when the
    /// law leaves nothing to split.
    fn group_block(&self, group: u32) -> Option<NonZeroU32> {
        if self.splits(group) {
            return NonZeroU32::new(group / T::RANKS);
        }
        split_block::<T>(group, self.granule)
    }

    /// `[rows, routing, bank]` — `rows` a group of `k` per row, contracted against `bank`, whose
    /// rows are `group`-row blocks (one per member of the bank; each row of `routing` names the
    /// block each of its pairs reads). Over a WHOLE `rows`, each rank computes block `r` of every
    /// group's `n` output channels ([`Axis::Groups`]) from those rows of every block
    /// ([`SourceShard::GroupRows`]). Over a GROUP-SPLIT `rows` whose group is the bank's
    /// contracted width, each rank contracts its block of it against those columns of the bank —
    /// zero past the width, so a padded block's lanes contribute nothing whatever they hold — and
    /// the result is partial.
    ///
    /// A bank's scale ([`crate::lower::ExpertWeight::scale_operand`]) follows its bank when it is
    /// one value per output channel — a source of the bank's rows, one column, the same value for
    /// every contracted column: the bank's [`SourceShard::GroupRows`] under an N-split, whole
    /// under a K-split, where the partial sums scale exactly as the whole one does. A scale of any
    /// other form keeps the op replicated, at N as at K, so a block whose down projection cannot
    /// split never has its gate and up split either.
    fn group_contract(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        let (
            SubOp::ExpertMatmul {
                proj,
                n,
                k,
                weight,
                bundle,
            },
            [rows, routing, InputRef::Ext(bank), ..],
        ) = (desc.op, desc.inputs.as_slice())
        else {
            return self.replicate(i);
        };
        let (rows, routing, bank) = (*rows, *routing, *bank);
        let (bank_rows, bank_cols) = self.src_shape(bank);
        let scale = match weight.scale_operand().map(|s| desc.inputs.get(s)) {
            None => None,
            Some(Some(&InputRef::Ext(se))) if self.src_shape(se) == (bank_rows, 1) => Some(se),
            Some(_) => return self.replicate(i),
        };
        // The op's operands with `rows` and `routing` as placed; the bank and its scale as stated.
        let inputs = |rows: InputRef, routing: InputRef| {
            let mut v = vec![rows, routing, InputRef::Ext(bank)];
            v.extend(scale.map(InputRef::Ext));
            v
        };
        if let Placement::Split(Axis::Groups { group, block }) = self.place_of(rows) {
            let law = if block.get() * T::RANKS == group.get() {
                SourceShard::Cols
            } else {
                SourceShard::ColBlocks { block }
            };
            if bank_cols != group.get()
                || !self.can_adopt(bank, law)
                || !scale.is_none_or(|se| self.can_adopt(se, SourceShard::Whole))
            {
                return self.replicate(i);
            }
            let routing = self.whole(routing)?;
            let mut adopt = vec![(bank, law)];
            adopt.extend(scale.map(|se| (se, SourceShard::Whole)));
            return Ok(Decision {
                op: desc.op,
                out: Placement::Partial,
                inputs: inputs(self.as_is(rows), routing),
                adopt,
            });
        }
        let (Some(group), Some(block)) = (NonZeroU32::new(n), self.group_block(n)) else {
            return self.replicate(i);
        };
        let law = SourceShard::GroupRows { group, block };
        if !bank_rows.is_multiple_of(n)
            || !self.can_adopt(bank, law)
            || !scale.is_none_or(|se| self.can_adopt(se, law))
        {
            return self.replicate(i);
        }
        let (rows, routing) = (self.whole(rows)?, self.whole(routing)?);
        let mut adopt = vec![(bank, law)];
        adopt.extend(scale.map(|se| (se, law)));
        Ok(Decision {
            op: SubOp::ExpertMatmul {
                proj,
                n: block.get(),
                k,
                weight,
                bundle,
            },
            out: Placement::Split(Axis::Groups { group, block }),
            inputs: inputs(rows, routing),
            adopt,
        })
    }

    /// Linear in operand 0, every other operand read whole: a partial operand 0 gives a partial
    /// result. An op that adds a term no operand states ([`SubOp::adds_an_unstated_term`]) is not
    /// linear in its operands alone and is replicated.
    fn linear_in_first(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        let Some((&first, rest)) = desc.inputs.split_first() else {
            return self.replicate(i);
        };
        if desc.op.adds_an_unstated_term() || self.place_of(first) != Placement::Partial {
            return self.replicate(i);
        }
        let mut inputs = vec![self.as_is(first)];
        for r in rest {
            inputs.push(self.whole(*r)?);
        }
        let adopt = Self::whole_sources(&inputs);
        Ok(Decision {
            op: desc.op,
            out: Placement::Partial,
            inputs,
            adopt,
        })
    }

    /// The channel-local rules. Op operands as wide as the output VOTE for its placement;
    /// every other operand must [`Follow`] it. `linear` admits a partial sum — but only when every
    /// source operand is a scalar multiplier, since a partial plus a whole addend counts the
    /// addend `W` times.
    fn channel_local(
        &mut self,
        i: usize,
        desc: &OpDesc,
        linear: bool,
    ) -> Result<Decision, ShardRefusal> {
        let out = self.shape[i];
        let voters: Vec<Placement> = desc
            .inputs
            .iter()
            .filter_map(|r| match r {
                InputRef::Op(j) if self.shape[*j] == out => Some(self.place[*j]),
                _ => None,
            })
            .collect();
        let agreed = voters
            .first()
            .copied()
            .filter(|p| voters.iter().all(|q| q == p))
            .filter(|p| match p {
                Placement::Whole => false,
                Placement::Partial => linear,
                Placement::Split(_) => true,
            });
        // A padded value's sources would need its padded block, and a padded column is never a
        // value: it is carried only through source-free ops (the logit epilogues).
        let padded = desc
            .inputs
            .iter()
            .any(|r| matches!(r, InputRef::Op(j) if self.padded[*j]));
        let carried = agreed.and_then(|p| {
            let mut adopt = Vec::new();
            for r in &desc.inputs {
                match self.follow(p, out, *r) {
                    Follow::Votes => {}
                    Follow::Adopts(e, s) if !padded && self.can_adopt(e, s) => adopt.push((e, s)),
                    Follow::Adopts(..) | Follow::Blocks => return None,
                }
            }
            Some((p, adopt))
        });
        match carried {
            Some((p, adopt)) => Ok(Decision {
                op: desc.op,
                out: p,
                inputs: desc.inputs.iter().map(|r| self.as_is(*r)).collect(),
                adopt,
            }),
            None => self.replicate(i),
        }
    }

    /// How operand `r` of a channel-local op whose output is `out` takes the placement `p`.
    fn follow(&self, p: Placement, out: (u32, u32), r: InputRef) -> Follow {
        match r {
            InputRef::Op(j) if self.shape[j] == out => Follow::Votes,
            // A narrower op operand (a broadcast row or column) would have to be whole, and no
            // non-whole placement is carried past a whole broadcast operand here.
            InputRef::Op(_) => Follow::Blocks,
            // A partial source votes for nothing: its whole form is an all-reduce.
            InputRef::Ext(_) if self.place_of(r) == Placement::Partial => Follow::Blocks,
            InputRef::Ext(e) => {
                let (rows, cols) = self.src_shape(e);
                match p {
                    Placement::Whole => Follow::Adopts(e, SourceShard::Whole),
                    Placement::Partial if rows == 1 && cols == 1 => {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Partial => Follow::Blocks,
                    Placement::Split(Axis::Cols) if cols == out.1 => {
                        Follow::Adopts(e, SourceShard::Cols)
                    }
                    Placement::Split(Axis::Cols) if cols == 1 => {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Split(Axis::HeadRows { heads }) if rows == out.0 => {
                        Follow::Adopts(e, SourceShard::HeadRows { heads })
                    }
                    Placement::Split(Axis::HeadRows { .. }) if rows == 1 => {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Split(Axis::ColCopies { blocks }) if cols == out.1 => {
                        Follow::Adopts(e, SourceShard::ColCopies { blocks })
                    }
                    Placement::Split(Axis::ColCopies { .. }) if cols == 1 => {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Split(Axis::HeadRowCopies { .. }) if rows == 1 => {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Split(_) => Follow::Blocks,
                }
            }
        }
    }

    /// A row reduction keeps a row split (rows are independent) and needs whole rows otherwise.
    fn rowwise(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        let p = match desc.inputs.first() {
            Some(InputRef::Op(j)) => self.place[*j],
            _ => Placement::Whole,
        };
        if let Placement::Split(axis @ (Axis::HeadRows { .. } | Axis::HeadRowCopies { .. })) = p {
            let rest: Vec<(usize, SourceShard)> = self.ext_whole_except(i, &[0]);
            if rest.iter().all(|(e, s)| self.can_adopt(*e, *s)) {
                return Ok(Decision {
                    op: desc.op,
                    out: Placement::Split(axis),
                    inputs: desc.inputs.iter().map(|r| self.as_is(*r)).collect(),
                    adopt: rest,
                });
            }
        }
        self.replicate(i)
    }

    /// How a head-local operand placed `p` is cut: the slice law a source takes, and the number
    /// of column blocks its width is cut into. `None` for a placement no head-local operand takes.
    fn head_cut(p: Placement) -> Option<(SourceShard, u32)> {
        match p {
            Placement::Whole => Some((SourceShard::Whole, 1)),
            Placement::Split(Axis::Cols) => Some((SourceShard::Cols, T::RANKS)),
            Placement::Split(Axis::ColCopies { blocks }) => {
                Some((SourceShard::ColCopies { blocks }, blocks.get()))
            }
            Placement::Split(
                Axis::HeadRows { .. } | Axis::HeadRowCopies { .. } | Axis::Groups { .. },
            )
            | Placement::Partial => None,
        }
    }

    /// The rank's share of `attention` in this analysis: [`Attention::rank_local`], and none for
    /// an attention with a copied class once the copies are withdrawn ([`KvCopies::Withdrawn`]) —
    /// its kv heads then neither split nor copy, so it is replicated.
    ///
    /// [`Attention::rank_local`]: scratchy_ir::model_facts::Attention::rank_local
    fn rank_local(
        &self,
        attention: scratchy_ir::model_facts::Attention,
    ) -> Option<scratchy_ir::model_facts::Attention> {
        match self.copies {
            KvCopies::Withdrawn if attention.copies_kv_heads::<T>() => None,
            KvCopies::Taken(_) | KvCopies::Withdrawn => attention.rank_local::<T>(),
        }
    }

    /// The head-local rules. Rotary carries the head-aligned cut its activation has — the world's
    /// column split, or a copied kv head — and the KV writers theirs; attention carries one when
    /// its query heads split `W` ways and its kv heads go with them ([`kv_place`]), so each rank's
    /// query heads read exactly the kv heads that rank holds.
    fn heads(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        // The operands that split by heads (op outputs must already be head-split; sources
        // adopt a column split), the head dim the split must fall on, the local op, and the
        // attention sinks' own slice (one sink per query head) when there are sinks.
        // ⭐ A ROTARY TABLE SPLITS WITH ITS ACTIVATION WHEN IT IS AS WIDE AS IT. `cos`/`sin` are
        // either one head's `[·, head_dim]` table, broadcast over every head (whole on every
        // rank), or that table already repeated across the heads (`[·, heads · head_dim]`, as
        // wide as the rotated activation), in which case each rank's heads read their own
        // columns of it. The shape says which; a whole wide table against a split activation is
        // a rope whose views disagree about the width.
        let tables_as_wide = |me: &Self| -> Vec<usize> {
            let width = me.operand_shape(desc.inputs[0]).1;
            [1, 2]
                .into_iter()
                .filter(|k| {
                    desc.inputs
                        .get(*k)
                        .is_some_and(|r| me.operand_shape(*r).1 == width)
                })
                .collect()
        };
        // Each split operand with the placement it must be in, and the output's own.
        let by_world = Placement::Split(Axis::Cols);
        let placed = |at: Vec<usize>, p: Placement| -> Vec<(usize, Placement)> {
            at.into_iter().map(|k| (k, p)).collect()
        };
        let (split, hd, op, sinks, out) = match desc.op {
            SubOp::RopeRotate { head_dim, .. } => {
                // The cut the rotated activation has. A float8 cache's K is rotated here, ahead
                // of its quantize and its writer ([`crate::kv_codec::expand_kv_quantize`]), so a
                // copied kv head passes through as the writer's own rotation carries it.
                let cut = match desc.inputs[0] {
                    InputRef::Op(j) => match self.place[j] {
                        copied @ Placement::Split(Axis::ColCopies { .. }) => copied,
                        _ => by_world,
                    },
                    InputRef::Ext(_) => by_world,
                };
                let mut split = vec![0];
                split.extend(tables_as_wide(self));
                (placed(split, cut), head_dim.get(), desc.op, None, cut)
            }
            // `[K, cos, sin, V, K_cache, V_cache]` (a legacy fixture may stop at V). The op carries
            // the model's attention facts, so the rank-local op carries the rank's share of them.
            SubOp::RopeAppend {
                attention,
                rope,
                layer,
                attn,
                pairing,
                layout,
                _form,
            } => {
                let Some(local) = self.rank_local(attention) else {
                    return self.replicate(i);
                };
                let kv = kv_place::<T>(attention.class(attn.class()));
                let mut split: Vec<usize> = [0, 3, 4, 5]
                    .into_iter()
                    .filter(|k| *k < desc.inputs.len())
                    .collect();
                split.extend(tables_as_wide(self));
                let op = SubOp::RopeAppend {
                    attention: local,
                    rope,
                    layer,
                    attn,
                    pairing,
                    layout,
                    _form,
                };
                (
                    placed(split, kv),
                    rope.head_dim(attention).get(),
                    op,
                    None,
                    kv,
                )
            }
            // `[K, V, K_cache, V_cache]`.
            SubOp::KvAppend {
                attention,
                head_dim,
                layer,
                attn,
                layout,
            } => {
                let Some(local) = self.rank_local(attention) else {
                    return self.replicate(i);
                };
                let kv = kv_place::<T>(attention.class(attn.class()));
                let op = SubOp::KvAppend {
                    attention: local,
                    head_dim,
                    layer,
                    attn,
                    layout,
                };
                (placed(vec![0, 1, 2, 3], kv), head_dim.get(), op, None, kv)
            }
            SubOp::AttnDecode {
                attention,
                valid_len,
                mask,
                ..
            } => {
                let geom = attention.class(mask.class());
                let nq = geom.q_heads().get();
                let Some(local) = self.rank_local(attention) else {
                    return self.replicate(i);
                };
                // `[q, (k, v)…]`, or `[q, pk, pv, nk, nv, sinks]`.
                let n = desc.inputs.len();
                let sinks = if n == 6 {
                    let InputRef::Ext(se) = desc.inputs[5] else {
                        return self.replicate(i);
                    };
                    let (sr, sc) = self.src_shape(se);
                    let shard = match (sr == nq, sc == nq) {
                        (_, true) => SourceShard::Cols,
                        (true, false) => SourceShard::Rows,
                        (false, false) => return self.replicate(i),
                    };
                    Some((se, shard))
                } else {
                    None
                };
                let segs = if sinks.is_some() { 5 } else { n };
                let op = SubOp::attn_decode(local, valid_len, mask);
                // The query by the world; every K and V segment as the class's kv heads go.
                let kv = kv_place::<T>(geom);
                let mut split = vec![(0, by_world)];
                split.extend(placed((1..segs).collect(), kv));
                (split, geom.head_dim().get(), op, sinks, by_world)
            }
            _ => return self.replicate(i),
        };
        let head_split = |me: &Self, r: InputRef, p: Placement| -> bool {
            let Some((law, blocks)) = Self::head_cut(p) else {
                return false;
            };
            match r {
                InputRef::Op(j) => {
                    me.place[j] == p && !me.padded[j] && (me.shape[j].1 / blocks).is_multiple_of(hd)
                }
                InputRef::Ext(e) => {
                    me.can_adopt(e, law) && (me.src_shape(e).1 / blocks).is_multiple_of(hd)
                }
            }
        };
        if !split
            .iter()
            .all(|(k, p)| head_split(self, desc.inputs[*k], *p))
        {
            return self.replicate(i);
        }
        let mut adopt: Vec<(usize, SourceShard)> = sinks.into_iter().collect();
        for (k, r) in desc.inputs.iter().enumerate() {
            let InputRef::Ext(e) = *r else { continue };
            if sinks.is_some_and(|(se, _)| se == e) {
                continue;
            }
            let shard = split
                .iter()
                .find(|(at, _)| *at == k)
                .and_then(|(_, p)| Self::head_cut(*p))
                .map_or(SourceShard::Whole, |(law, _)| law);
            adopt.push((e, shard));
        }
        if !adopt.iter().all(|(e, s)| self.can_adopt(*e, *s)) {
            return self.replicate(i);
        }
        Ok(Decision {
            op,
            out,
            inputs: desc.inputs.iter().map(|r| self.as_is(*r)).collect(),
            adopt,
        })
    }

    /// The per-head view: `[m, heads·c] → [m·heads, c]` turns a head-aligned column split into a
    /// head-row split, and the view back over the same `heads` turns it into a column split again.
    /// A view is linear, so a partial passes through unchanged.
    fn view(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        let SubOp::Reshape { rows, cols } = desc.op else {
            return self.replicate(i);
        };
        let Some(InputRef::Op(j)) = desc.inputs.first().copied() else {
            return self.replicate(i);
        };
        let in_cols = self.shape[j].1;
        let w = T::RANKS;
        let local = |rows, cols| SubOp::Reshape { rows, cols };
        let decided = match (self.place[j], rows) {
            (Placement::Partial, _) => Some((desc.op, Placement::Partial)),
            (Placement::Split(Axis::Cols), RowScale::Times(heads))
                if !self.padded[j]
                    && in_cols == heads.get() * cols
                    && heads.get().is_multiple_of(w) =>
            {
                NonZeroU32::new(heads.get() / w).map(|lh| {
                    (
                        local(RowScale::Times(lh), cols),
                        Placement::Split(Axis::HeadRows { heads }),
                    )
                })
            }
            (Placement::Split(Axis::HeadRows { heads }), RowScale::Times(one))
                if one.get() == 1 && cols == heads.get() * in_cols =>
            {
                Some((local(rows, cols / w), Placement::Split(Axis::Cols)))
            }
            // A copied head: the rank holds one head, so its view is one row a token, and the
            // view back is that head's columns.
            (Placement::Split(Axis::ColCopies { blocks }), RowScale::Times(heads))
                if heads == blocks && in_cols == heads.get() * cols =>
            {
                Some((
                    local(RowScale::Times(NonZeroU32::MIN), cols),
                    Placement::Split(Axis::HeadRowCopies { heads }),
                ))
            }
            (Placement::Split(Axis::HeadRowCopies { heads }), RowScale::Times(one))
                if one.get() == 1 && cols == heads.get() * in_cols =>
            {
                Some((
                    local(rows, cols / heads),
                    Placement::Split(Axis::ColCopies { blocks: heads }),
                ))
            }
            _ => None,
        };
        match decided {
            Some((op, out)) => Ok(Decision {
                op,
                out,
                inputs: vec![self.as_is(desc.inputs[0])],
                adopt: vec![],
            }),
            None => self.replicate(i),
        }
    }
}

/// Every op's output `(rows, cols)`, through the registry exactly as `lower_region` derives them —
/// the shapes the analysis reasons over (on the input) and the per-rank shapes a target sizes its
/// collectives by (on [`ShardedForward::local`]).
pub fn op_shapes(input: &LoweringInput) -> Vec<(u32, u32)> {
    let mut shape: Vec<(u32, u32)> = Vec::with_capacity(input.ops.len());
    for desc in &input.ops {
        let dims = |r: InputRef, shape: &[(u32, u32)]| match r {
            InputRef::Op(j) => shape[j],
            InputRef::Ext(e) => (input.sources[e].rows.len(), input.sources[e].cols.len()),
        };
        let cols = desc.op.out_cols(|k| dims(desc.inputs[k], &shape).1);
        let rows = desc
            .op
            .out_rows(desc.m.len(), |k| dims(desc.inputs[k], &shape).0);
        shape.push((rows, cols));
    }
    shape
}

/// [`op_shapes`] with each extent's dim: every op's output `(rows, cols)` through the registry's
/// extent derivations, as `lower_region` derives them, the dims a row scale makes interned into
/// `dims`.
pub fn op_extents(input: &LoweringInput, dims: &mut Dims) -> Vec<(Extent, Extent)> {
    let mut shape: Vec<(Extent, Extent)> = Vec::with_capacity(input.ops.len());
    for desc in &input.ops {
        let of = |r: InputRef, shape: &[(Extent, Extent)]| match r {
            InputRef::Op(j) => shape[j],
            InputRef::Ext(e) => (input.sources[e].rows, input.sources[e].cols),
        };
        let cols = desc
            .op
            .out_cols_extent(|k| of(desc.inputs[k], &shape).1, desc.cols);
        let rows = desc
            .op
            .out_rows_extent(desc.m, |k| of(desc.inputs[k], &shape).0, dims);
        shape.push((rows, cols));
    }
    shape
}

/// The vocabulary projection computing `input`'s result — an arity-2 contraction under
/// single-input logit epilogues (a scale, a softcap) — as an op index.
fn result_projection(input: &LoweringInput) -> Option<usize> {
    let table = input.vocab_table()?;
    let mut at = input.result;
    loop {
        let od = &input.ops[at];
        match (od.op, od.inputs.as_slice()) {
            (SubOp::MatmulTile { .. }, &[_, InputRef::Ext(w)]) if w == table => return Some(at),
            (SubOp::ScalarMul { .. } | SubOp::TanhSoftCap { .. }, &[InputRef::Op(j)]) => at = j,
            _ => return None,
        }
    }
}

/// ⭐ WHERE THE K AND V OF A CLASS LIVE once its attention is rank-local
/// ([`scratchy_ir::model_facts::HeadGeometry::rank_local`]): split `W` ways when its kv heads
/// divide by the world; where there are fewer kv heads than ranks, each rank's copy of the one
/// head it reads ([`Axis::ColCopies`]) — which, of a single kv head, is the whole value.
fn kv_place<T: World>(geom: scratchy_ir::model_facts::HeadGeometry) -> Placement {
    match geom.kv_copies::<T>() {
        None => Placement::Split(Axis::Cols),
        Some(blocks) if blocks.get() == 1 => Placement::Whole,
        Some(blocks) => Placement::Split(Axis::ColCopies { blocks }),
    }
}

/// The projection behind the value `r`, reached back through the ops that carry a head's columns
/// unmixed (the per-head view, a row reduction, a channel-local op, a head-local one), each by its
/// first op operand: the contraction against a weight that computed it. `None` when anything else
/// stands between. An op that does not carry a copy on is no hazard to name here: it asks for the
/// whole value, and [`shard`] analyses the forward with the copies withdrawn.
fn projection_behind(input: &LoweringInput, mut r: InputRef) -> Option<usize> {
    loop {
        let InputRef::Op(j) = r else {
            return None;
        };
        let od = &input.ops[j];
        match od.op.tp_rule() {
            TpRule::Contract => {
                return matches!(od.inputs.as_slice(), [_, InputRef::Ext(_), ..]).then_some(j);
            }
            TpRule::View
            | TpRule::Rowwise
            | TpRule::Linear
            | TpRule::Pointwise
            | TpRule::Encode
            | TpRule::Heads => {
                r = *od.inputs.iter().find(|x| matches!(x, InputRef::Op(_)))?;
            }
            TpRule::GroupContract | TpRule::LinearInFirst | TpRule::Collective | TpRule::Whole => {
                return None;
            }
        }
    }
}

/// ⭐ THE PROJECTIONS THAT COMPUTE A COPIED KV HEAD, read off the dataflow: per input op, where the
/// K or V it projects must live ([`kv_place`]), for a class with fewer kv heads than ranks
/// ([`scratchy_ir::model_facts::HeadGeometry::kv_copies`]) whose attention is rank-local. A KV
/// writer names its class and its K and V operands; the projection is the one behind each
/// ([`projection_behind`]), `kv_heads · head_dim` wide. On such a projection each rank computes the
/// one kv head its query heads read ([`Weave::n_split`]), so K and V reach the writer and the
/// attention with no collective. Nothing at one rank.
fn kv_copy_projections<T: World>(input: &LoweringInput) -> Vec<Option<Placement>> {
    let mut copy = vec![None; input.ops.len()];
    if !T::SHARDED {
        return copy;
    }
    for od in &input.ops {
        let (attention, class, kv_side): (_, _, [usize; 2]) = match od.op {
            SubOp::RopeAppend {
                attention, attn, ..
            } => (attention, attn.class(), [0, 3]),
            SubOp::KvAppend {
                attention, attn, ..
            } => (attention, attn.class(), [0, 1]),
            _ => continue,
        };
        if attention.rank_local::<T>().is_none() {
            continue;
        }
        let geom = attention.class(class);
        if geom.kv_copies::<T>().is_none() {
            continue;
        }
        for k in kv_side {
            let behind = od.inputs.get(k).and_then(|r| projection_behind(input, *r));
            if let Some(p) = behind
                && matches!(input.ops[p].op, SubOp::MatmulTile { n, .. } if n == geom.kv_width())
            {
                copy[p] = Some(kv_place::<T>(geom));
            }
        }
    }
    copy
}

/// Weave tensor parallelism into `input`: the forward every rank of world `T` runs, each source's
/// slice law, and every collective the dataflow demands. `settle` is the target's economics input
/// ([`PartialSettle`]); `gathers` are the sources the front end states as gathered rows
/// ([`RowGather`]). See the module docs.
///
/// A K or V projection of an attention with fewer kv heads than ranks computes each rank's copy of
/// one kv head ([`kv_copy_projections`]). A copy has no whole form a collective makes, so where a
/// reader of one turns out to need the whole value the forward is analysed once more with every
/// copy withdrawn ([`KvCopies::Withdrawn`]): each such attention is replicated, and no attention
/// of the forward states facts another does not.
pub fn shard<T: World>(
    input: &LoweringInput,
    granule: SplitGranule,
    settle: PartialSettle,
    gathers: &[RowGather],
) -> Result<ShardedForward<T>, ShardRefusal> {
    let copy = kv_copy_projections::<T>(input);
    match shard_copying::<T>(input, granule, settle, gathers, KvCopies::Taken(&copy)) {
        Err(ShardRefusal::HeadCopyEscape { .. }) => {
            shard_copying::<T>(input, granule, settle, gathers, KvCopies::Withdrawn)
        }
        done => done,
    }
}

/// [`shard`] under one statement of the copied kv heads (`copies`): taken on the projections that
/// compute them, or withdrawn.
fn shard_copying<T: World>(
    input: &LoweringInput,
    granule: SplitGranule,
    settle: PartialSettle,
    gathers: &[RowGather],
    copies: KvCopies<'_>,
) -> Result<ShardedForward<T>, ShardRefusal> {
    let () = T::NONEMPTY;
    let n = input.ops.len();
    let shape = op_shapes(input);
    let mut dims = input.dims.clone();
    let extent = op_extents(input, &mut dims);
    let mut wv = Weave::<T> {
        input,
        world: core::marker::PhantomData,
        granule,
        settle,
        shape,
        extent,
        dims,
        place: Vec::with_capacity(n),
        src: vec![None; input.sources.len()],
        ops: Vec::with_capacity(n),
        op_map: Vec::with_capacity(n),
        whole_of: vec![None; n],
        whole_of_src: vec![None; input.sources.len()],
        collectives: Vec::new(),
        padded: Vec::with_capacity(n),
        result_projection: result_projection(input),
        copies,
    };
    // ⭐ THE GATHER'S RULE, DECIDED BEFORE ITS ROW IS READ. A row is read by the forward's first
    // ops, its table by the vocabulary projection at the end; the row's placement is the table's
    // column split, so that split is taken here, by the same test the projection's N-split uses
    // ([`Weave::splits`] on the table's columns), and the projection finds its weight already cut
    // the way it would cut it.
    let mut gathered = Vec::new();
    for &g in gathers {
        let (Some(row), Some(table)) = (input.sources.get(g.row), input.sources.get(g.table))
        else {
            return Err(ShardRefusal::MalformedGather { gather: g });
        };
        if row.cols.len() != table.rows.len() || g.row == g.table || wv.src[g.row].is_some() {
            return Err(ShardRefusal::MalformedGather { gather: g });
        }
        // The table's column law is the projection's own when the table is the result
        // projection's weight (padded where that one pads), else the even law.
        let projection = wv
            .result_projection
            .filter(|&p| input.ops[p].inputs.get(1) == Some(&InputRef::Ext(g.table)));
        let law = match projection {
            Some(p) => (wv.n_split(p, table.cols.len())).map(|(_, cols_law, _)| cols_law),
            None => wv.splits(table.cols.len()).then_some(SourceShard::Cols),
        };
        if let Some(law) = law.filter(|l| T::SHARDED && wv.can_adopt(g.table, *l)) {
            wv.src[g.table] = Some(law);
            wv.src[g.row] = Some(SourceShard::Partial);
            gathered.push(g);
        }
    }
    for (i, input_op) in input.ops.iter().enumerate() {
        let d = if !T::SHARDED {
            // ⭐ THE IDENTITY AT W = 1, by construction rather than by every rule happening to
            // agree: a one-rank world has nothing to split and nothing to collect.
            if input_op.op.tp_rule() == TpRule::Collective {
                return Err(ShardRefusal::StatedCollective { op: i });
            }
            Decision {
                op: input_op.op,
                out: Placement::Whole,
                inputs: input_op.inputs.clone(),
                adopt: vec![],
            }
        } else {
            wv.decide(i)?
        };
        for (e, s) in d.adopt {
            // `can_adopt` was every rule's gate, so a commit never overwrites a different slice.
            debug_assert!(
                wv.src[e].is_none_or(|p| p == s),
                "source {e} sliced two ways"
            );
            wv.src[e] = Some(s);
        }
        // Padded: a contraction whose local width is not an even share of its own, or an op
        // carrying a padded operand's split on.
        let split_cols = d.out == Placement::Split(Axis::Cols);
        let pads = match (d.op, input_op.op) {
            (SubOp::MatmulTile { n: local, .. }, SubOp::MatmulTile { n, .. }) => {
                local * T::RANKS != n
            }
            _ => false,
        };
        let inherits = input_op
            .inputs
            .iter()
            .any(|r| matches!(r, InputRef::Op(j) if wv.padded[*j]));
        wv.padded.push(split_cols && (pads || inherits));
        wv.op_map.push(wv.ops.len());
        let cols = wv.local_cols(i, &d.op, d.out);
        wv.ops.push(OpDesc {
            op: d.op,
            m: input_op.m,
            inputs: d.inputs,
            cols,
        });
        wv.place.push(d.out);
    }
    // The forward's result and exported hidden state are read by the host: whole.
    let result = wv.whole_op(input.result)?;
    let exported = input.exported.map(|e| wv.whole_op(e)).transpose()?;
    let sources: Vec<SourceShard> = wv
        .src
        .iter()
        .map(|s| s.unwrap_or(SourceShard::Whole))
        .collect();
    let local_sources = input
        .sources
        .iter()
        .zip(&sources)
        .map(|(s, sh)| sh.local_shape::<T>(*s, &mut wv.dims))
        .collect();
    Ok(ShardedForward {
        local: LoweringInput {
            sources: local_sources,
            dims: wv.dims,
            ops: wv.ops,
            result,
            exported,
        },
        sources,
        op_map: wv.op_map,
        collectives: wv.collectives,
        placements: wv.place,
        gathered,
        world: core::marker::PhantomData,
    })
}

/// [`shard`] over a whole compiler→target handoff: the sharded forward, plus every fact the handoff
/// keeps parallel to the forward's ops carried onto the op that now computes it. A collective the
/// analysis inserted realizes no FUF tile and belongs to no expansion, so it carries neither.
///
/// Sources keep their indices (only their per-rank shapes change), so the source bindings carry over
/// unchanged; how each one is sliced is [`ShardedForward::sources`].
pub fn shard_lowered<T: World, E: crate::handoff::EmbedState>(
    lowered: &crate::handoff::LoweredDecode<E>,
    granule: SplitGranule,
    settle: PartialSettle,
    gathers: &[RowGather],
) -> Result<(crate::handoff::LoweredDecode<E>, ShardedForward<T>), ShardRefusal> {
    let sharded = shard::<T>(&lowered.input, granule, settle, gathers)?;
    let n_local = sharded.local.ops.len();
    let at = |i: usize| sharded.op_map[i];
    let mut op_tiles = vec![None; n_local];
    let mut op_expansion = vec![None; n_local];
    for (i, (tile, exp)) in lowered
        .op_tiles
        .iter()
        .zip(&lowered.op_expansion)
        .enumerate()
    {
        op_tiles[at(i)] = *tile;
        op_expansion[at(i)] = *exp;
    }
    let out = lowered.with_ops(
        sharded.local.clone(),
        op_tiles,
        lowered
            .norm_gain_add_tiles
            .iter()
            .map(|(&i, &tile)| (at(i), tile))
            .collect(),
        op_expansion,
        lowered
            .unnamed_reads
            .iter()
            .map(|&(w, r)| (at(w), at(r)))
            .collect(),
    );
    Ok((out, sharded))
}

/// ⭐ ONE STAGED COPY, ONE CUT. Every bundle of a sharded world reads the weights the world stages
/// ONCE per rank, so a staged source (a weight, its scale, a bundle tensor) that two forwards both
/// bind must be cut alike by both analyses. `first` and `second` pair each forward's source
/// bindings with its slice laws ([`ShardedForward::sources`]); the first staged binding they cut
/// apart is refused, naming the binding and both cuts. A per-step input (a gathered row, a prompt's
/// rows, a cache) is each bundle's own and is not compared.
pub fn staged_cut_apart<'a>(
    first: (&'a [crate::handoff::SourceBinding], &'a [SourceShard]),
    second: (&'a [crate::handoff::SourceBinding], &'a [SourceShard]),
) -> Option<(&'a crate::handoff::SourceBinding, SourceShard, SourceShard)> {
    use crate::handoff::SourceBinding as B;
    second
        .0
        .iter()
        .zip(second.1)
        .filter(|(b, _)| {
            matches!(
                b,
                B::Weight { .. } | B::WeightScale { .. } | B::BundleTensor { .. }
            )
        })
        .find_map(|(b, &cut)| {
            first
                .0
                .iter()
                .zip(first.1)
                .find(|(fb, _)| *fb == b)
                .and_then(|(_, &other)| (other != cut).then_some((b, other, cut)))
        })
}

/// An element the slice law can cut: a value with a ZERO, for the ranks that hold none of a
/// [`SourceShard::Partial`] value. The host reference's `f32`, and a loader's raw element bytes
/// (`[u8; N]`, any width).
pub trait SliceElement: Copy {
    const ZERO: Self;
}

impl SliceElement for f32 {
    const ZERO: Self = 0.0;
}

impl<const N: usize> SliceElement for [u8; N] {
    const ZERO: Self = [0; N];
}

/// THE SLICE LAW: rank `rank`'s share of a source of `shape` under `shard`. One function, read
/// by the loader that stages a rank's weights and by [`eval_ranks`]' reference alike. The law
/// itself is [`SourceShard::share_box`], stated once; this is its share form — a buffer born
/// zeros at the share's full extent, each of the box's rows written at its own row offset (the
/// block laws' zero tails are the birth's own).
pub fn slice_source<E: SliceElement, T: World>(
    full: &[E],
    shape: SourceShape,
    shard: SourceShard,
    rank: Rank<T>,
) -> Vec<E> {
    debug_assert_eq!(
        full.len(),
        (shape.rows.len() as usize) * (shape.cols.len() as usize),
        "source buffer vs its shape"
    );
    cut_box(
        full,
        shard.share_box(shape, rank),
        shard.local_extents::<T>(shape),
    )
}

/// THE CUT BY A BOX: the `(rows, cols)` share box `b` holds of `full` — a buffer born zeros at
/// those extents, each of the box's real rows ([`ShareBox::rows_from`]) written at its own row
/// offset. The extents hold the box: the slice law's local extents for a box
/// [`SourceShard::share_box`] minted, the staged bank's for one [`ShareBox::staged`] stepped.
pub fn cut_box<E: SliceElement>(full: &[E], b: ShareBox, (rows, cols): (usize, usize)) -> Vec<E> {
    let mut out = vec![E::ZERO; rows * cols];
    let mut i = 0;
    while i < b.rows {
        match b.rows_from(i) {
            ShareRows::Real(n) => {
                for row in i..i + n {
                    let at = b.row_offset(row);
                    out[row * cols..][..b.cols].copy_from_slice(&full[at..at + b.cols]);
                }
                i += n;
            }
            ShareRows::Zeros(Some(n)) => i += n,
            ShareRows::Zeros(None) => break,
        }
    }
    out
}

/// ⭐ THE PAIRWISE TREE — an all-reduce's own sums. In round `i` every rank adds its partner's
/// running sum ([`scratchy_tp_world::pairwise_partner`]) to its own, so after `log2(W)` rounds
/// every rank holds the same tree, `((x0 + x1) + (x2 + x3)) + …` (spyre-comms'
/// `AllReduce_PairwisePow2`). The ONE statement of the reduction order: the all-reduce and the
/// reduce-scatter both consume it, so their sums are the same bits, and so does a lockstep test
/// that sums a target kernel's per-rank results.
pub fn pairwise_tree(mut sums: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let w = sums.len() as u32;
    assert!(
        w.is_power_of_two(),
        "a pairwise all-reduce over {w} ranks: a power-of-two world"
    );
    for round in 0..w.trailing_zeros() {
        sums = (0..w)
            .map(|r| {
                let partner = scratchy_tp_world::pairwise_partner(r, round);
                sums[r as usize]
                    .iter()
                    .zip(&sums[partner as usize])
                    .map(|(mine, theirs)| *mine + *theirs)
                    .collect()
            })
            .collect();
    }
    sums
}

/// ⭐ WHAT A COLLECTIVE MEANS — its value, given every rank's buffers in ABSOLUTE RANK ORDER
/// (`ranks[r]` is rank `r`'s). An [`SubOp::AllReduce`] is the PAIRWISE TREE sum of its operand
/// ([`pairwise_tree`]); an [`SubOp::AllGather`] concatenates their column blocks in rank order.
/// Both write the same bytes on every rank — the one value this returns. The one law
/// [`eval_ranks`] and any lockstep reference over a rank's own buffers read.
///
/// # Panics
/// On a node that is not a collective, or an all-reduce over a world that is not a power of two
/// (no typed world is one: [`World::PAIRWISE_ROUNDS`]).
pub fn eval_collective<F: RopeForm>(
    node: &crate::subtile_ir::SubtileNode<F>,
    graph: &SubtileIR<F>,
    ranks: &[&[Vec<f32>]],
) -> Vec<f32> {
    use crate::subtile_ir::gather;
    match node.op {
        SubOp::AllReduce => pairwise_tree(
            ranks
                .iter()
                .map(|b| gather(&node.inputs[0], graph, b).0)
                .collect(),
        )
        .swap_remove(0),
        SubOp::AllGather { cols } => {
            let parts: Vec<(Vec<f32>, u32, u32)> = ranks
                .iter()
                .map(|b| gather(&node.inputs[0], graph, b))
                .collect();
            let (rows, lc) = (parts[0].1 as usize, parts[0].2 as usize);
            let cols = cols as usize;
            assert!(
                lc * ranks.len() >= cols,
                "{} blocks of {lc} columns cannot restore {cols}",
                ranks.len()
            );
            let mut all = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                let row_start = all.len();
                for p in &parts {
                    all.extend_from_slice(&p.0[i * lc..(i + 1) * lc]);
                }
                // A padded last block's tail past the real width is cropped off.
                all.truncate(row_start + cols);
            }
            all
        }
        _ => panic!("{} is not a collective", node.op.name()),
    }
}

/// ⭐ A COLLECTIVE'S BYTES ON EVERY RANK — one `Vec` per rank, in ABSOLUTE RANK ORDER (`ranks[r]`
/// is rank `r`'s). The all-reduce and the all-gather write the same bytes everywhere: their one
/// value ([`eval_collective`]), `W` times. The reduce-scatter does not: rank `r` holds column
/// block `r` of the pairwise-tree sum — exactly the all-reduce's own rounds over the FULL
/// operand ([`pairwise_tree`]), then sliced at the rank's block. No collective is assumed to
/// write the same bytes on every rank; [`eval_ranks`] reads this law.
///
/// # Panics
/// On a node that is not a collective, or a tree over a world that is not a power of two
/// ([`pairwise_tree`]).
pub fn eval_collective_ranks<F: RopeForm>(
    node: &crate::subtile_ir::SubtileNode<F>,
    graph: &SubtileIR<F>,
    ranks: &[&[Vec<f32>]],
) -> Vec<Vec<f32>> {
    use crate::subtile_ir::gather;
    match node.op {
        SubOp::AllReduce | SubOp::AllGather { .. } => {
            vec![eval_collective(node, graph, ranks); ranks.len()]
        }
        SubOp::ReduceScatter { cols } => {
            let parts: Vec<(Vec<f32>, u32, u32)> = ranks
                .iter()
                .map(|b| gather(&node.inputs[0], graph, b))
                .collect();
            // The blocks are the op's own `ColBlock` — the even-split law the type carries, so
            // the host reference states no width check of its own.
            let (rows, whole, lc) = (
                parts[0].1 as usize,
                parts[0].2 as usize,
                cols.get() as usize,
            );
            let sums = pairwise_tree(parts.into_iter().map(|p| p.0).collect());
            sums.into_iter()
                .enumerate()
                .map(|(r, sum)| {
                    let origin = r * lc;
                    (0..rows)
                        .flat_map(|i| sum[i * whole + origin..i * whole + origin + lc].to_vec())
                        .collect()
                })
                .collect()
        }
        _ => panic!("{} is not a collective", node.op.name()),
    }
}

/// Evaluate a sharded forward's local graph on every rank IN LOCKSTEP — the host reference for
/// what the collectives mean. `sources(r)` is rank `r`'s source buffers (already sliced). Every
/// non-collective node runs per rank through [`crate::subtile_ir::eval_node`]; an
/// [`SubOp::AllReduce`] sums its operand over ranks as the pairwise tree and an
/// [`SubOp::AllGather`] concatenates column blocks in rank order ([`eval_collective`]), both
/// writing the same bytes on every rank, and a [`SubOp::ReduceScatter`] leaves rank `r` its
/// column block `r` of the tree sum ([`eval_collective_ranks`]) — a collective writes what it
/// writes on each rank, never one value assumed everywhere. Returns every rank's buffers,
/// `[rank]`.
pub fn eval_ranks<F: RopeForm, T: World>(
    graph: &SubtileIR<F>,
    scale_site: crate::subtile_ir::AttnScaleSite,
    sources: impl Fn(Rank<T>) -> Vec<Vec<f32>>,
) -> Vec<Vec<Vec<f32>>> {
    use crate::subtile_ir::{eval_node, scatter};
    let mut bufs: Vec<Vec<Vec<f32>>> = ranks::<T>()
        .map(|r| {
            let srcs = sources(r);
            let mut b: Vec<Vec<f32>> = graph
                .tensors
                .iter()
                .map(|t| vec![0f32; (t.rows.len() * t.cols.len()) as usize])
                .collect();
            for (s, src) in srcs.iter().enumerate() {
                b[s].copy_from_slice(src);
            }
            b
        })
        .collect();
    for node in &graph.nodes {
        let shape: TensorShape = graph.shape(node.output.tensor);
        let outs: Vec<Vec<f32>> = match node.op {
            SubOp::AllReduce | SubOp::AllGather { .. } | SubOp::ReduceScatter { .. } => {
                let ranks: Vec<&[Vec<f32>]> = bufs.iter().map(|b| b.as_slice()).collect();
                eval_collective_ranks(node, graph, &ranks)
            }
            _ => bufs
                .iter()
                .map(|b| eval_node(node, graph, scale_site, b))
                .collect(),
        };
        for (b, out) in bufs.iter_mut().zip(outs) {
            scatter(b, node.output.tensor, node.output.region, &out, shape);
        }
    }
    bufs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{one_layer_input, routed_block};
    use crate::subtile_ir::{eval_dag, lower_region};

    const NB: NonZeroU32 = NonZeroU32::new(128).unwrap();

    /// Deterministic, non-degenerate source data (a fixed LCG; no RNG dependency).
    fn fill(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 0.25
            })
            .collect()
    }

    fn sources_of(input: &LoweringInput) -> Vec<Vec<f32>> {
        input
            .sources
            .iter()
            .enumerate()
            .map(|(e, s)| fill((s.rows.len() * s.cols.len()) as usize, e as u32))
            .collect()
    }

    fn kinds<T: World>(sf: &ShardedForward<T>) -> Vec<CollectiveKind> {
        sf.collectives.iter().map(|c| c.kind).collect()
    }

    /// One rank has nothing to split and nothing to collect: the forward comes back as it went
    /// in, op for op, and every source loads whole.
    #[test]
    fn one_rank_is_the_identity() {
        let input = one_layer_input();
        let sf = shard::<TpWorld<1>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[],
        )
        .unwrap();
        assert!(sf.collectives.is_empty());
        assert!(sf.sources.iter().all(|s| *s == SourceShard::Whole));
        assert_eq!(sf.local.ops.len(), input.ops.len());
        assert_eq!(format!("{:?}", sf.local), format!("{input:?}"));
    }

    /// ⭐ MEGATRON, DERIVED. Nothing told the analysis which projection is which: q/k/v and
    /// gate/up come out column-split, o/down row-split, the KV caches head-split, the norms
    /// replicated — and exactly ONE settling per sublayer lands on each residual add's partial
    /// operand, spelled by the settle: a reduce-scatter (the width splits) and the gather after
    /// it under [`PartialSettle::ScatterGather`], one all-reduce under
    /// [`PartialSettle::AllReduce`].
    #[test]
    fn a_decode_layer_shards_as_megatron_from_the_dataflow_alone() {
        megatron_from_the_dataflow_alone::<TpWorld<4>>(PartialSettle::ScatterGather);
    }

    /// The same layer under the all-reduce settle: main's decode weave, one all-reduce per
    /// sublayer's partial.
    #[test]
    fn a_decode_layer_shards_as_megatron_by_all_reduce() {
        megatron_from_the_dataflow_alone::<TpWorld<4>>(PartialSettle::AllReduce);
    }

    fn megatron_from_the_dataflow_alone<T: World>(settle: PartialSettle) {
        let input = one_layer_input();
        let sf = shard::<T>(&input, SplitGranule::of::<64>(), settle, &[]).unwrap();
        use SourceShard::*;
        // Sources: x, rms0, q, k, v, cos, sin, kc, vc, o, rms1, gate, up, down.
        assert_eq!(
            sf.sources,
            vec![
                Whole, Whole, Cols, Cols, Cols, Whole, Whole, Cols, Cols, Rows, Whole, Cols, Cols,
                Rows
            ]
        );
        let expected = match settle {
            PartialSettle::ScatterGather => vec![
                CollectiveKind::ReduceScatter,
                CollectiveKind::AllGather,
                CollectiveKind::ReduceScatter,
                CollectiveKind::AllGather,
            ],
            PartialSettle::AllReduce => vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
        };
        assert_eq!(kinds(&sf), expected);
        // Each settling reads a K-split projection; under `ScatterGather` the gather after the
        // scatter reads the scatter; whatever whole form the settle made feeds the residual add.
        for c in &sf.collectives {
            let InputRef::Op(reads) = c.reads else {
                panic!("a collective reading a source in a forward that gathers no row")
            };
            match c.kind {
                CollectiveKind::ReduceScatter => {
                    assert!(
                        matches!(sf.local.ops[reads].op, SubOp::MatmulTile { .. }),
                        "a reduce-scatter at {} reading a non-projection",
                        c.op
                    );
                }
                CollectiveKind::AllGather => {
                    assert!(
                        matches!(sf.local.ops[reads].op, SubOp::ReduceScatter { .. }),
                        "a gather at {} not reading the reduce-scatter before it",
                        c.op
                    );
                }
                CollectiveKind::AllReduce => {
                    assert!(
                        matches!(sf.local.ops[reads].op, SubOp::MatmulTile { .. }),
                        "an all-reduce at {} reading a non-projection",
                        c.op
                    );
                }
            }
        }
        let whole_form = |c: &CollectiveSite| match c.kind {
            CollectiveKind::AllGather => c.op,
            CollectiveKind::ReduceScatter => c.op + 1,
            CollectiveKind::AllReduce => c.op,
        };
        for c in &sf.collectives {
            if c.kind == CollectiveKind::ReduceScatter {
                continue;
            }
            let feeds_add = sf.local.ops.iter().any(|o| {
                matches!(o.op, SubOp::Elementwise(crate::subtile_ir::EwKind::Add))
                    && o.inputs.contains(&InputRef::Op(whole_form(c)))
            });
            assert!(feeds_add, "a settle at {} that no residual add reads", c.op);
        }
        assert_eq!(sf.placements[input.result], Placement::Whole);
    }

    /// ⭐ THE SETTLE IS THE TARGET'S INPUT, NOT THE FORWARD'S. The same splitting MLP partial —
    /// the down projection's output, summed over the K the world split — weaves ONE all-reduce
    /// under [`PartialSettle::AllReduce`] and a reduce-scatter and its all-gather under
    /// [`PartialSettle::ScatterGather`], and nothing else about the sharding moves: the sources
    /// cut the same, the placements land the same, the forward is the unsharded one either way.
    #[test]
    fn the_same_partial_settles_as_the_target_states() {
        let input = crate::fixtures::mlp_sublayer(2048, 8192);
        let sf = shard::<TpWorld<4>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        assert_eq!(kinds(&sf), vec![CollectiveKind::AllReduce]);
        let sf = shard::<TpWorld<4>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[],
        )
        .unwrap();
        assert_eq!(
            kinds(&sf),
            vec![CollectiveKind::ReduceScatter, CollectiveKind::AllGather]
        );
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
    }

    /// A tensor-parallel forward computes the same function, under every settle: every rank's
    /// result equals the unsharded forward's, to f32 reassociation — and every rank's result is
    /// BIT-IDENTICAL to every other's, because the settle sums the same pairwise tree everywhere.
    fn sharded_equals_unsharded<T: World>() {
        let input = one_layer_input();
        let full = sources_of(&input);
        let reference = {
            let g = lower_region(&input, NB);
            let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
            let bufs = eval_dag(&g, &refs);
            bufs[g.result.index()].clone()
        };
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            let sf = shard::<T>(&input, SplitGranule::of::<64>(), settle, &[]).unwrap();
            let g = lower_region(&sf.local, NB);
            let per_rank = |r: Rank<T>| -> Vec<Vec<f32>> {
                full.iter()
                    .zip(&input.sources)
                    .zip(&sf.sources)
                    .map(|((buf, shape), shard)| slice_source(buf, *shape, *shard, r))
                    .collect()
            };
            let bufs = eval_ranks(&g, crate::subtile_ir::AttnScaleSite::InKernel, per_rank);
            assert_eq!(bufs.len() as u32, T::RANKS);
            let first = &bufs[0][g.result.index()];
            assert_eq!(first.len(), reference.len());
            for (r, b) in bufs.iter().enumerate() {
                assert_eq!(
                    &b[g.result.index()],
                    first,
                    "rank {r}'s whole result differs from rank 0's"
                );
            }
            let worst = first
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "{settle:?}: sharded result off by {worst}");
        }
    }

    #[test]
    fn two_ranks_compute_the_unsharded_forward() {
        sharded_equals_unsharded::<TpWorld<2>>();
    }

    #[test]
    fn four_ranks_compute_the_unsharded_forward() {
        sharded_equals_unsharded::<TpWorld<4>>();
    }

    /// Eight ranks: 32 query heads / 8 kv heads still split, one kv head per rank.
    #[test]
    fn eight_ranks_compute_the_unsharded_forward() {
        sharded_equals_unsharded::<TpWorld<8>>();
    }

    /// Sixteen ranks cannot split 24 query heads: attention is replicated instead (its q/k/v
    /// gathered), and the forward is still the unsharded one. An unsplittable op costs
    /// collectives, never correctness.
    #[test]
    fn an_unsplittable_attention_is_replicated_not_refused() {
        let input = crate::fixtures::one_layer_input_shaped(1536, 512, 8192, 64);
        let sf = shard::<TpWorld<16>>(
            &input,
            SplitGranule::of::<1>(),
            PartialSettle::ScatterGather,
            &[],
        )
        .unwrap();
        assert!(kinds(&sf).contains(&CollectiveKind::AllGather));
        assert_eq!(sf.placements[6], Placement::Whole, "the attention");
        sharded_equals_unsharded_at::<TpWorld<16>>(&input, SplitGranule::of::<1>());
    }

    /// The two settles of a decode layer whose attention is rank-local — after the output
    /// projection and after the MLP — as `settle` spells them, and nothing else: no gather.
    fn two_settles(settle: PartialSettle) -> Vec<CollectiveKind> {
        match settle {
            PartialSettle::ScatterGather => vec![
                CollectiveKind::ReduceScatter,
                CollectiveKind::AllGather,
                CollectiveKind::ReduceScatter,
                CollectiveKind::AllGather,
            ],
            PartialSettle::AllReduce => vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
        }
    }

    /// ⭐ FEWER KV HEADS THAN RANKS: EACH RANK HOLDS THE ONE ITS QUERY HEADS READ. Two kv heads at
    /// four and eight ranks, eight at sixteen: the K and V projections compute one head a rank,
    /// the writer and the caches hold it, the attention splits by its query heads — no gather of
    /// Q, K or V — and the forward is the unsharded one.
    #[test]
    fn fewer_kv_heads_than_ranks_are_copied_not_gathered() {
        fn placed<T: World>(kv_heads: u32, settle: PartialSettle) {
            let input = crate::fixtures::one_layer_input_shaped(2048, kv_heads * 64, 8192, 64);
            let sf = shard::<T>(&input, SplitGranule::of::<1>(), settle, &[]).unwrap();
            assert_eq!(kinds(&sf), two_settles(settle), "tp{}", T::RANKS);
            let blocks = NonZeroU32::new(kv_heads).unwrap();
            // K, V and the rope append: one kv head a rank.
            for i in [2, 3, 5] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::ColCopies { blocks }),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            // The query's rope and the attention: the query heads, split by the world.
            for i in [4, 6] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::Cols),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            // k_w, v_w and the two caches load the rank's head.
            for e in [3, 4, 7, 8] {
                assert_eq!(
                    sf.sources[e],
                    SourceShard::ColCopies { blocks },
                    "tp{} source {e}",
                    T::RANKS
                );
            }
        }
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            placed::<TpWorld<4>>(2, settle);
            placed::<TpWorld<8>>(2, settle);
            placed::<TpWorld<16>>(8, settle);
        }
        let two = crate::fixtures::one_layer_input_shaped(2048, 128, 8192, 64);
        sharded_equals_unsharded_at::<TpWorld<4>>(&two, SplitGranule::of::<1>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&two, SplitGranule::of::<1>());
        sharded_equals_unsharded_at::<TpWorld<16>>(&one_layer_input(), SplitGranule::of::<1>());
    }

    /// The op indices of one [`hybrid_layers`] layer the placements are asserted at.
    struct HybridLayer {
        kv_proj: usize,
        writer: usize,
        attention: usize,
        /// The layer's output: its residual sum.
        out: usize,
    }

    /// [`hybrid_layers_of`] with two global kv heads (`gemma4-moe.py`).
    fn hybrid_layers() -> (LoweringInput, [HybridLayer; 2]) {
        hybrid_layers_of(2)
    }

    /// A hybrid model's two attention layers as a front end states them: a sliding layer of 8 kv
    /// heads, then a global one of `global_kv` kv heads twice as wide, 16 query heads in both.
    /// The q and k norms are per head; the sliding V has its own projection and the global V is
    /// the unit norm of the K projection's per-head view; the rotary tables are tiled to each
    /// rope's full width; the output projection is normed before it joins the residual.
    fn hybrid_layers_of(global_kv: u32) -> (LoweringInput, [HybridLayer; 2]) {
        use crate::subtile_ir::{AttnMask, EwKind, GainConvention, RopeClass, RopeFormTag};
        use scratchy_ir::model_facts::{
            Attention, AttnScale, BlockSize, HeadDim, HeadGeometry, KvHeads, KvRope, QueryHeads,
            Rope, RopePairing, RotDim,
        };
        let (h, q) = (2048u32, 16u32);
        let geom = |kv: u32, hd: u32| {
            HeadGeometry::new(
                QueryHeads::new(q),
                KvHeads::new(kv),
                HeadDim::new(hd),
                RotDim::new(hd),
                BlockSize::new(16),
            )
        };
        let attention = Attention::new(
            geom(8, 64),
            geom(global_kv, 128),
            AttnScale::new(0.125),
            None,
            None,
            Some(Rope::new(RopePairing::Standard, KvRope::AtWrite, None)),
        );
        fn src(sources: &mut Vec<SourceShape>, rows: u32, cols: u32) -> InputRef {
            sources.push(SourceShape::lit(rows, cols));
            InputRef::Ext(sources.len() - 1)
        }
        fn push(ops: &mut Vec<OpDesc>, op: crate::lower::ArchOp, inputs: Vec<InputRef>) -> usize {
            ops.push(OpDesc::literal(op, 1, inputs));
            ops.len() - 1
        }
        let norm = SubOp::RmsNorm {
            eps: 1e-6,
            gain: GainConvention::Scale,
        };
        let dense = |n: u32| SubOp::MatmulTile {
            n,
            weight: crate::lower::GemmWeight::DENSE,
        };
        let view = |heads: u32, cols: u32| SubOp::Reshape {
            rows: RowScale::Times(NonZeroU32::new(heads).unwrap()),
            cols,
        };
        let mut sources = vec![SourceShape::lit(1, h)];
        let mut ops: Vec<OpDesc> = Vec::new();
        let (s, o) = (&mut sources, &mut ops);
        let mut x = InputRef::Ext(0);
        let window = NonZeroU32::new(4).unwrap();
        let classes = [
            (
                0,
                8,
                64,
                AttnMask::SlidingWindow { window },
                RopeClass::Base,
            ),
            (1, global_kv, 128, AttnMask::Causal, RopeClass::Global),
        ];
        let [sliding, global] = classes.map(|(layer, kvh, hd, mask, rope)| {
            let (qd, kvd) = (q * hd, kvh * hd);
            let normed = push(o, norm, vec![x, src(s, 1, h)]);
            let q_proj = push(o, dense(qd), vec![InputRef::Op(normed), src(s, h, qd)]);
            let q_heads = push(o, view(q, hd), vec![InputRef::Op(q_proj)]);
            let q_normed = push(o, norm, vec![InputRef::Op(q_heads), src(s, 1, hd)]);
            let q_flat = push(o, view(1, qd), vec![InputRef::Op(q_normed)]);
            let kv_proj = push(o, dense(kvd), vec![InputRef::Op(normed), src(s, h, kvd)]);
            let k_heads = push(o, view(kvh, hd), vec![InputRef::Op(kv_proj)]);
            let k_normed = push(o, norm, vec![InputRef::Op(k_heads), src(s, 1, hd)]);
            let k_flat = push(o, view(1, kvd), vec![InputRef::Op(k_normed)]);
            let v_heads = match mask {
                AttnMask::Causal => k_heads,
                AttnMask::SlidingWindow { .. } => {
                    let v_proj = push(o, dense(kvd), vec![InputRef::Op(normed), src(s, h, kvd)]);
                    push(o, view(kvh, hd), vec![InputRef::Op(v_proj)])
                }
            };
            let v_normed = push(
                o,
                SubOp::RmsNormUnit { eps: 1e-6 },
                vec![InputRef::Op(v_heads)],
            );
            let v_flat = push(o, view(1, kvd), vec![InputRef::Op(v_normed)]);
            let (cos_q, sin_q) = (src(s, 1, qd), src(s, 1, qd));
            let (cos_k, sin_k) = (src(s, 1, kvd), src(s, 1, kvd));
            let (pk, pv) = (src(s, 8, kvd), src(s, 8, kvd));
            let q_rot = push(
                o,
                SubOp::rope_rotate(HeadDim::new(hd)),
                vec![InputRef::Op(q_flat), cos_q, sin_q],
            );
            let writer = push(
                o,
                SubOp::rope_append(attention, rope, layer, mask, RopeFormTag::NeoX),
                vec![
                    InputRef::Op(k_flat),
                    cos_k,
                    sin_k,
                    InputRef::Op(v_flat),
                    pk,
                    pv,
                ],
            );
            let attn = push(
                o,
                SubOp::attn_decode(attention, 2, mask),
                vec![
                    InputRef::Op(q_rot),
                    pk,
                    pv,
                    InputRef::Op(writer),
                    InputRef::Op(v_flat),
                ],
            );
            let o_proj = push(o, dense(h), vec![InputRef::Op(attn), src(s, qd, h)]);
            let o_normed = push(o, norm, vec![InputRef::Op(o_proj), src(s, 1, h)]);
            let res = push(
                o,
                SubOp::Elementwise(EwKind::Add),
                vec![InputRef::Op(o_normed), x],
            );
            x = InputRef::Op(res);
            HybridLayer {
                kv_proj,
                writer,
                attention: attn,
                out: res,
            }
        });
        (
            LoweringInput {
                dims: Dims::default(),
                exported: None,
                sources,
                ops,
                result: global.out,
            },
            [sliding, global],
        )
    }

    /// ⭐ A HYBRID MODEL SPLITS BOTH ITS CLASSES AT EVERY WIDTH, as its front end states them: the
    /// sliding class's 8 kv heads split by the world, the global class's 2 are split at two ranks
    /// and copied at four and eight — and every attention of the rank's forward states the SAME
    /// rank-local facts, the one statement a target reads its classes off. One settle a layer,
    /// after the output projection; the forward is the unsharded one.
    #[test]
    fn a_hybrid_model_splits_both_classes_at_every_width() {
        fn placed<T: World>() {
            let (input, [sliding, global]) = hybrid_layers();
            let sf = shard::<T>(
                &input,
                SplitGranule::of::<64>(),
                PartialSettle::AllReduce,
                &[],
            )
            .unwrap();
            let tp = T::RANKS;
            assert_eq!(
                kinds(&sf),
                vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
                "tp{tp}: placements {:?}",
                sf.placements
            );
            let by_world = Placement::Split(Axis::Cols);
            let two = NonZeroU32::new(2).unwrap();
            let global_kv = if tp == 2 {
                by_world
            } else {
                Placement::Split(Axis::ColCopies { blocks: two })
            };
            assert_eq!(sf.placements[sliding.kv_proj], by_world, "tp{tp}");
            assert_eq!(sf.placements[sliding.writer], by_world, "tp{tp}");
            assert_eq!(sf.placements[global.kv_proj], global_kv, "tp{tp}");
            assert_eq!(sf.placements[global.writer], global_kv, "tp{tp}");
            for l in [&sliding, &global] {
                assert_eq!(sf.placements[l.attention], by_world, "tp{tp}");
            }
            let stated: Vec<_> =
                sf.local
                    .ops
                    .iter()
                    .filter_map(|d| match d.op {
                        SubOp::AttnDecode { attention, .. }
                        | SubOp::RopeAppend { attention, .. } => Some(attention),
                        _ => None,
                    })
                    .collect();
            assert_eq!(stated.len(), 4, "tp{tp}");
            assert!(
                stated.iter().all(|a| *a == stated[0]),
                "tp{tp}: the rank's attentions state different facts: {stated:?}"
            );
        }
        placed::<TpWorld<2>>();
        placed::<TpWorld<4>>();
        placed::<TpWorld<8>>();
        let (input, _) = hybrid_layers();
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<64>());
    }

    /// The float8 cache's form of `input`, by the codec's own expansion
    /// ([`crate::kv_codec::expand_kv_quantize`]): each rotating writer becomes a rotation, the K
    /// and V quantizes and a plain append.
    fn float8(input: LoweringInput) -> LoweringInput {
        crate::kv_codec::expand_kv_quantize(
            &crate::fixtures::front_end_lowered(input),
            scratchy_ir::KvCacheScales::Unscaled,
        )
        .unwrap()
        .input
    }

    /// The attention facts every attention and KV writer of `ops` states.
    fn stated_attentions(ops: &[OpDesc]) -> Vec<scratchy_ir::model_facts::Attention> {
        ops.iter()
            .filter_map(|d| match d.op {
                SubOp::AttnDecode { attention, .. }
                | SubOp::RopeAppend { attention, .. }
                | SubOp::KvAppend { attention, .. } => Some(attention),
                _ => None,
            })
            .collect()
    }

    /// ⭐ A FLOAT8 CACHE SPLITS AS THE 16-BIT ONE DOES. Its K is rotated by a step of its own,
    /// ahead of the quantize and the writer; that rotation carries a copied kv head as the
    /// writer's own rotation does. Both classes of the hybrid model at every width: one settle a
    /// layer and no gather, every quantize on the rank's own heads (none encoded again over a
    /// gathered operand), one set of attention facts, and the unsharded forward.
    #[test]
    fn a_float8_cache_splits_both_classes_at_every_width() {
        fn placed<T: World>() {
            let (dense, _) = hybrid_layers();
            let input = float8(dense);
            let sf = shard::<T>(
                &input,
                SplitGranule::of::<64>(),
                PartialSettle::AllReduce,
                &[],
            )
            .unwrap();
            let tp = T::RANKS;
            assert_eq!(
                kinds(&sf),
                vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
                "tp{tp}: placements {:?}",
                sf.placements
            );
            let by_world = Placement::Split(Axis::Cols);
            let global_kv = if tp == 2 {
                by_world
            } else {
                Placement::Split(Axis::ColCopies {
                    blocks: NonZeroU32::new(2).unwrap(),
                })
            };
            // The sliding layer's K and V quantizes and writer, then the global layer's.
            let kv_steps: Vec<Placement> = (input.ops.iter().enumerate())
                .filter(|(_, d)| matches!(d.op, SubOp::KvQuantize { .. } | SubOp::KvAppend { .. }))
                .map(|(i, _)| sf.placements[i])
                .collect();
            assert_eq!(
                kv_steps,
                [
                    by_world, by_world, by_world, global_kv, global_kv, global_kv
                ],
                "tp{tp}"
            );
            let quantizes = (sf.local.ops.iter())
                .filter(|d| matches!(d.op, SubOp::KvQuantize { .. }))
                .count();
            assert_eq!(quantizes, 4, "tp{tp}: a quantize was encoded again");
            let stated = stated_attentions(&sf.local.ops);
            assert_eq!(stated.len(), 4, "tp{tp}");
            assert!(
                stated.iter().all(|a| *a == stated[0]),
                "tp{tp}: the rank's attentions state different facts: {stated:?}"
            );
        }
        placed::<TpWorld<2>>();
        placed::<TpWorld<4>>();
        placed::<TpWorld<8>>();
        let (dense, _) = hybrid_layers();
        let input = float8(dense);
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<64>());
    }

    /// ⭐ ONE GLOBAL KV HEAD BESIDE EIGHT SLIDING ONES SPLITS AT EVERY WIDTH (`gemma4.py`'s 12B
    /// shape), in both cache forms. The global layer's K and V are computed and written whole on
    /// every rank — its writer, and a float8 cache's rotation and quantizes ahead of it — while
    /// the sliding layer's split by the world; both attentions split by their query heads. One
    /// settle a layer, no gather, one set of attention facts, and the unsharded forward.
    #[test]
    fn one_global_kv_head_splits_both_classes_in_both_cache_forms() {
        fn placed<T: World>(input: &LoweringInput) {
            let sf = shard::<T>(
                input,
                SplitGranule::of::<64>(),
                PartialSettle::AllReduce,
                &[],
            )
            .unwrap();
            let tp = T::RANKS;
            assert_eq!(
                kinds(&sf),
                vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
                "tp{tp}: placements {:?}",
                sf.placements
            );
            let by_world = Placement::Split(Axis::Cols);
            // Each layer's cache steps in order: its writer, and a float8 cache's quantizes.
            let cache_steps: Vec<Placement> = (input.ops.iter().enumerate())
                .filter(|(_, d)| {
                    matches!(
                        d.op,
                        SubOp::RopeAppend { .. }
                            | SubOp::KvQuantize { .. }
                            | SubOp::KvAppend { .. }
                    )
                })
                .map(|(i, _)| sf.placements[i])
                .collect();
            let (sliding, global) = cache_steps.split_at(cache_steps.len() / 2);
            assert!(
                sliding.iter().all(|p| *p == by_world),
                "tp{tp}: {sliding:?}"
            );
            assert!(
                global.iter().all(|p| *p == Placement::Whole),
                "tp{tp}: {global:?}"
            );
            let attentions: Vec<Placement> = (input.ops.iter().enumerate())
                .filter(|(_, d)| matches!(d.op, SubOp::AttnDecode { .. }))
                .map(|(i, _)| sf.placements[i])
                .collect();
            assert_eq!(attentions, [by_world, by_world], "tp{tp}");
            let stated = stated_attentions(&sf.local.ops);
            assert_eq!(stated.len(), 4, "tp{tp}");
            assert!(
                stated.iter().all(|a| *a == stated[0]),
                "tp{tp}: the rank's attentions state different facts: {stated:?}"
            );
        }
        let (dense, _) = hybrid_layers_of(1);
        let cached = float8(dense.clone());
        for input in [&dense, &cached] {
            placed::<TpWorld<2>>(input);
            placed::<TpWorld<4>>(input);
            placed::<TpWorld<8>>(input);
            sharded_equals_unsharded_at::<TpWorld<2>>(input, SplitGranule::of::<64>());
            sharded_equals_unsharded_at::<TpWorld<4>>(input, SplitGranule::of::<64>());
            sharded_equals_unsharded_at::<TpWorld<8>>(input, SplitGranule::of::<64>());
        }
    }

    /// ⭐ A COPY READ WHOLE WITHDRAWS EVERY COPY, NEVER ONE LAYER'S. The hybrid model exports its
    /// global layer's K projection, so that copied head is read whole. The forward is then
    /// analysed with no copy: BOTH layers' attentions are replicated and every one states the
    /// model's own facts — never the sliding layers the rank's share and the global ones the
    /// whole model's, which no target lowers. Both cache forms; the forward is the unsharded one.
    #[test]
    fn a_copy_read_whole_withdraws_every_copy() {
        fn withdrawn<T: World>(input: &LoweringInput) {
            let sf = shard::<T>(
                input,
                SplitGranule::of::<64>(),
                PartialSettle::AllReduce,
                &[],
            )
            .unwrap();
            let tp = T::RANKS;
            let attentions: Vec<Placement> = (input.ops.iter().enumerate())
                .filter(|(_, d)| matches!(d.op, SubOp::AttnDecode { .. }))
                .map(|(i, _)| sf.placements[i])
                .collect();
            assert_eq!(attentions, [Placement::Whole, Placement::Whole], "tp{tp}");
            assert_eq!(
                stated_attentions(&sf.local.ops),
                stated_attentions(&input.ops),
                "tp{tp}: a replicated attention states the model's own facts"
            );
            assert!(
                sf.placements.iter().all(|p| !matches!(
                    p,
                    Placement::Split(Axis::ColCopies { .. } | Axis::HeadRowCopies { .. })
                )),
                "tp{tp}: a copy was taken: {:?}",
                sf.placements
            );
        }
        let (mut dense, [_, global]) = hybrid_layers();
        dense.exported = Some(global.kv_proj);
        let cached = float8(dense.clone());
        for input in [&dense, &cached] {
            withdrawn::<TpWorld<4>>(input);
            withdrawn::<TpWorld<8>>(input);
            sharded_equals_unsharded_at::<TpWorld<4>>(input, SplitGranule::of::<64>());
            sharded_equals_unsharded_at::<TpWorld<8>>(input, SplitGranule::of::<64>());
        }
    }

    /// ⭐ ONE KV HEAD IS EVERY RANK'S HEAD. The K and V projections are computed whole on every
    /// rank, never split and gathered back; the attention still splits by its query heads.
    #[test]
    fn one_kv_head_stays_whole_under_a_split_attention() {
        let input = crate::fixtures::one_layer_input_shaped(2048, 64, 8192, 64);
        fn placed<T: World>(input: &LoweringInput, settle: PartialSettle) {
            let sf = shard::<T>(input, SplitGranule::of::<1>(), settle, &[]).unwrap();
            assert_eq!(kinds(&sf), two_settles(settle), "tp{}", T::RANKS);
            for i in [2, 3, 5] {
                assert_eq!(sf.placements[i], Placement::Whole, "tp{} op {i}", T::RANKS);
            }
            for i in [4, 6] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::Cols),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            for e in [3, 4, 7, 8] {
                assert_eq!(
                    sf.sources[e],
                    SourceShard::Whole,
                    "tp{} source {e}",
                    T::RANKS
                );
            }
        }
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            placed::<TpWorld<2>>(&input, settle);
            placed::<TpWorld<4>>(&input, settle);
            placed::<TpWorld<8>>(&input, settle);
        }
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<1>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<1>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<1>());
    }

    /// ⭐ A COPY READ WHOLE IS TAKEN BACK, NOT REFUSED. The forward exports V, so V is read whole:
    /// no collective makes a copy whole, so the forward is analysed with the copies withdrawn and
    /// the attention is replicated. The forward is still the unsharded one.
    #[test]
    fn a_copied_head_read_whole_is_replicated_instead() {
        let mut input = crate::fixtures::one_layer_input_shaped(2048, 128, 8192, 64);
        input.exported = Some(3);
        let sf = shard::<TpWorld<4>>(
            &input,
            SplitGranule::of::<1>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        for i in [5, 6] {
            assert_eq!(sf.placements[i], Placement::Whole, "op {i}");
        }
        assert!(kinds(&sf).contains(&CollectiveKind::AllGather));
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<1>());
    }

    /// The copy laws cut the block [`copy_block`] names: two blocks at four ranks, so ranks 0 and
    /// 1 load the first and ranks 2 and 3 the second.
    #[test]
    fn the_copy_slice_laws_load_the_ranks_block() {
        type W = TpWorld<4>;
        let blocks = NonZeroU32::new(2).unwrap();
        // [2, 4]: 0 1 2 3 / 4 5 6 7.
        let full = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let cols = SourceShard::ColCopies { blocks };
        let rows = SourceShard::RowCopies { blocks };
        let ranks = [
            Rank::<W>::of::<0>(),
            Rank::<W>::of::<1>(),
            Rank::<W>::of::<2>(),
            Rank::<W>::of::<3>(),
        ];
        for (r, rank) in ranks.into_iter().enumerate() {
            let block = if r < 2 { 0.0 } else { 1.0 };
            assert_eq!(
                slice_source(&full, SourceShape::lit(2, 4), cols, rank),
                vec![
                    2.0 * block,
                    2.0 * block + 1.0,
                    4.0 + 2.0 * block,
                    5.0 + 2.0 * block
                ],
                "rank {r} by columns"
            );
            // [4, 2]: 0 1 / 2 3 / 4 5 / 6 7.
            assert_eq!(
                slice_source(&full, SourceShape::lit(4, 2), rows, rank),
                vec![
                    4.0 * block,
                    4.0 * block + 1.0,
                    4.0 * block + 2.0,
                    4.0 * block + 3.0
                ],
                "rank {r} by rows"
            );
        }
    }

    fn sharded_equals_unsharded_at<T: World>(input: &LoweringInput, g: SplitGranule) {
        let full = sources_of(input);
        let gr = lower_region(input, NB);
        let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
        let reference = eval_dag(&gr, &refs)[gr.result.index()].clone();
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            let sf = shard::<T>(input, g, settle, &[]).unwrap();
            let gl = lower_region(&sf.local, NB);
            let per_rank = |r: Rank<T>| -> Vec<Vec<f32>> {
                full.iter()
                    .zip(&input.sources)
                    .zip(&sf.sources)
                    .map(|((buf, shape), shard)| slice_source(buf, *shape, *shard, r))
                    .collect()
            };
            let got = &eval_ranks(&gl, crate::subtile_ir::AttnScaleSite::InKernel, per_rank)[0]
                [gl.result.index()];
            let worst = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "{settle:?}: sharded result off by {worst}");
        }
    }

    /// The handoff's op-parallel facts follow their ops: at one rank the handoff comes back as it
    /// went in; at two, each original op's tile lands on the op that now computes it, and each
    /// inserted collective realizes no tile and belongs to no expansion.
    #[test]
    fn the_handoff_facts_follow_their_ops() {
        use crate::fixtures::front_end_lowered;
        let lowered = front_end_lowered(one_layer_input());
        let (one, _) = shard_lowered::<TpWorld<1>, _>(
            &lowered,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[],
        )
        .unwrap();
        assert_eq!(format!("{one:?}"), format!("{lowered:?}"));

        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            let (two, sf) =
                shard_lowered::<TpWorld<2>, _>(&lowered, SplitGranule::of::<64>(), settle, &[])
                    .unwrap();
            assert_eq!(two.op_tiles.len(), two.input.ops.len());
            assert_eq!(two.op_expansion.len(), two.input.ops.len());
            for (i, &k) in sf.op_map.iter().enumerate() {
                assert_eq!(
                    two.op_tiles[k], lowered.op_tiles[i],
                    "op {i}'s tile moved to {k}"
                );
            }
            for c in &sf.collectives {
                assert_eq!(two.op_tiles[c.op], None);
                assert_eq!(two.op_expansion[c.op], None);
            }
            assert_eq!(
                two.norm_gain_add_tiles.get(&sf.op_map[0]),
                lowered.norm_gain_add_tiles.get(&0)
            );
        }
    }

    /// A front end that states a collective is refused: placement is the analysis's alone.
    #[test]
    fn a_stated_collective_is_refused() {
        let mut input = one_layer_input();
        let last = input.ops.len() - 1;
        input.ops.push(OpDesc::literal(
            SubOp::AllReduce,
            1,
            vec![InputRef::Op(last)],
        ));
        input.result = last + 1;
        assert!(matches!(
            shard::<TpWorld<2>>(
                &input,
                SplitGranule::of::<64>(),
                PartialSettle::ScatterGather,
                &[]
            ),
            Err(ShardRefusal::StatedCollective { .. })
        ));
    }

    /// ⭐ THE LATTICE'S BIT LAW: an all-gather of a reduce-scatter IS the all-reduce, bit for
    /// bit — the same pairwise tree over the FULL operand ([`pairwise_tree`]), the same rank
    /// order, the gather restoring exactly what the scatter split. Random partials, every typed
    /// world.
    fn a_reduce_scatter_then_all_gather_is_the_all_reduce_bit_for_bit<T: World>() {
        let (rows, cols) = (4u32, 4096u32);
        let lc = ColBlock::split::<T>(cols, SplitGranule::of::<64>()).unwrap();
        let input = |ops: Vec<OpDesc>, result: usize| LoweringInput {
            sources: vec![SourceShape::lit(rows, cols)],
            dims: Dims::default(),
            ops,
            result,
            exported: None,
        };
        let ar = lower_region(
            &input(
                vec![OpDesc::literal(
                    SubOp::AllReduce,
                    rows,
                    vec![InputRef::Ext(0)],
                )],
                0,
            ),
            NB,
        );
        let rsag = lower_region(
            &input(
                vec![
                    OpDesc::literal(
                        SubOp::ReduceScatter { cols: lc },
                        rows,
                        vec![InputRef::Ext(0)],
                    ),
                    OpDesc::literal(SubOp::AllGather { cols }, rows, vec![InputRef::Op(0)]),
                ],
                1,
            ),
            NB,
        );
        let partials = |r: Rank<T>| -> Vec<Vec<f32>> {
            vec![fill(
                (rows * cols) as usize,
                0x5EEDu32.wrapping_add(101 * r.get()),
            )]
        };
        let ar_out = eval_ranks(&ar, crate::subtile_ir::AttnScaleSite::InKernel, partials);
        let rsag_out = eval_ranks(&rsag, crate::subtile_ir::AttnScaleSite::InKernel, partials);
        let (a, b) = (
            &ar_out[0][ar.result.index()],
            &rsag_out[0][rsag.result.index()],
        );
        assert_eq!(a.len(), (rows * cols) as usize);
        assert_eq!(a.len(), b.len());
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(differing, 0, "AG(RS(x)) is not AR(x) bit for bit");
        for r in 1..T::RANKS as usize {
            assert_eq!(
                &ar_out[r][ar.result.index()],
                a,
                "the AR differs across ranks"
            );
            assert_eq!(
                &rsag_out[r][rsag.result.index()],
                b,
                "the AG(RS(x)) differs across ranks"
            );
        }
    }

    #[test]
    fn two_ranks_reduce_scatter_then_all_gather_is_the_all_reduce() {
        a_reduce_scatter_then_all_gather_is_the_all_reduce_bit_for_bit::<TpWorld<2>>();
    }

    #[test]
    fn four_ranks_reduce_scatter_then_all_gather_is_the_all_reduce() {
        a_reduce_scatter_then_all_gather_is_the_all_reduce_bit_for_bit::<TpWorld<4>>();
    }

    #[test]
    fn eight_ranks_reduce_scatter_then_all_gather_is_the_all_reduce() {
        a_reduce_scatter_then_all_gather_is_the_all_reduce_bit_for_bit::<TpWorld<8>>();
    }

    /// The tied-embedding decode step: a decode layer under a final norm and a vocabulary
    /// projection whose table is also where the layer's input row came from — `x` (source 0) is
    /// stated as gathered from the table's columns.
    fn tied_head_input(vocab: u32) -> (LoweringInput, RowGather) {
        use crate::subtile_ir::GainConvention;
        let mut input = crate::fixtures::one_layer_input_shaped(256, 128, 512, 64);
        let h = input.sources[0].cols.len();
        let gain = input.sources.len();
        input.sources.push(SourceShape::lit(1, h));
        let table = input.sources.len();
        input.sources.push(SourceShape::lit(h, vocab));
        let norm = input.ops.len();
        input.ops.push(OpDesc::literal(
            SubOp::RmsNorm {
                eps: 1e-5,
                gain: GainConvention::Scale,
            },
            1,
            vec![InputRef::Op(input.result), InputRef::Ext(gain)],
        ));
        input.ops.push(OpDesc::literal(
            SubOp::MatmulTile {
                n: vocab,
                weight: crate::lower::GemmWeight::DENSE,
            },
            1,
            vec![InputRef::Op(norm), InputRef::Ext(table)],
        ));
        input.result = norm + 1;
        (input, RowGather { row: 0, table })
    }

    /// ⭐ A GATHER IS A CONTRACTION. With the vocabulary table split by columns, the row gathered
    /// out of it is a partial sum — the owner's column, zero on every other rank — and the
    /// analysis reduces it exactly where the forward first reads it whole, as it reduces a
    /// K-split projection: the row's width splits, so a reduce-scatter of the input row and the
    /// gather after it, the projection's all-gather at the result, and the table cut ONCE, by
    /// columns, for both readers.
    #[test]
    fn a_row_gathered_from_a_split_table_is_reduced_where_it_is_first_read_whole() {
        row_gathered_from_a_split_table::<TpWorld<2>>(PartialSettle::ScatterGather);
    }

    /// The same gathered row under the all-reduce settle: its one reduction is an all-reduce; the
    /// result's own gather restores a SPLIT value, not a partial one, so the settle never moves
    /// it — and the forward is still the unsharded one.
    #[test]
    fn a_row_gathered_from_a_split_table_settles_by_all_reduce() {
        row_gathered_from_a_split_table::<TpWorld<2>>(PartialSettle::AllReduce);
    }

    fn row_gathered_from_a_split_table<W: World>(settle: PartialSettle) {
        let (input, gather) = tied_head_input(1024);
        let sf = shard::<W>(&input, SplitGranule::of::<64>(), settle, &[gather]).unwrap();
        assert_eq!(sf.gathered, vec![gather]);
        assert_eq!(sf.sources[gather.row], SourceShard::Partial);
        assert_eq!(sf.sources[gather.table], SourceShard::Cols);
        match settle {
            PartialSettle::ScatterGather => {
                let first = sf.collectives[0];
                assert_eq!(
                    (first.kind, first.reads),
                    (CollectiveKind::ReduceScatter, InputRef::Ext(gather.row))
                );
                let after = sf.collectives[1];
                assert_eq!(
                    (after.kind, after.reads),
                    (CollectiveKind::AllGather, InputRef::Op(first.op))
                );
            }
            PartialSettle::AllReduce => {
                let only = sf
                    .collectives
                    .iter()
                    .find(|c| c.reads == InputRef::Ext(gather.row))
                    .expect("the row is reduced once");
                assert_eq!(only.kind, CollectiveKind::AllReduce);
            }
        }
        let last = sf.collectives.last().unwrap();
        assert_eq!(last.kind, CollectiveKind::AllGather);
        assert_eq!(sf.local.result, last.op);
        // The row is reduced once, however many ops read it whole.
        let reduces_row = sf
            .collectives
            .iter()
            .filter(|c| c.reads == InputRef::Ext(gather.row))
            .count();
        assert_eq!(reduces_row, 1);

        // Every rank gathers the drawn token's column out of the block it holds — the column
        // itself on its owner, zero elsewhere — and the forward is the unsharded one.
        let token = 700;
        let mut full = sources_of(&input);
        let (h, vocab) = (input.sources[0].cols.len() as usize, 1024usize);
        full[gather.row] = (0..h)
            .map(|k| full[gather.table][k * vocab + token])
            .collect();
        let gr = lower_region(&input, NB);
        let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
        let reference = eval_dag(&gr, &refs)[gr.result.index()].clone();
        let gl = lower_region(&sf.local, NB);
        let lc = vocab / W::RANKS as usize;
        let per_rank = |r: Rank<W>| -> Vec<Vec<f32>> {
            let mut srcs: Vec<Vec<f32>> = full
                .iter()
                .zip(&input.sources)
                .zip(&sf.sources)
                .map(|((buf, shape), shard)| slice_source(buf, *shape, *shard, r))
                .collect();
            let origin = r.get() as usize * lc;
            srcs[gather.row] = if (origin..origin + lc).contains(&token) {
                let block = &srcs[gather.table];
                (0..h).map(|k| block[k * lc + token - origin]).collect()
            } else {
                vec![0.0; h]
            };
            srcs
        };
        let bufs = eval_ranks(&gl, crate::subtile_ir::AttnScaleSite::InKernel, per_rank);
        for (r, b) in bufs.iter().enumerate() {
            let worst = b[gl.result.index()]
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "rank {r}'s logits off by {worst}");
        }
        assert_eq!(bufs[0][gl.result.index()], bufs[1][gl.result.index()]);
    }

    /// At one rank a stated gather changes nothing: the identity is unconditional.
    #[test]
    fn one_rank_ignores_a_stated_gather() {
        let (input, gather) = tied_head_input(1024);
        let sf = shard::<TpWorld<1>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[gather],
        )
        .unwrap();
        assert!(sf.gathered.is_empty() && sf.collectives.is_empty());
        assert_eq!(format!("{:?}", sf.local), format!("{input:?}"));
    }

    /// A table that does not split leaves its row whole on every rank: nothing to reduce.
    #[test]
    fn a_row_gathered_from_a_whole_table_stays_whole() {
        // One 64-column granule covers the whole vocabulary: no block law splits it.
        let (input, gather) = tied_head_input(64);
        let sf = shard::<TpWorld<2>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[gather],
        )
        .unwrap();
        assert!(sf.gathered.is_empty());
        assert_eq!(sf.sources[gather.row], SourceShard::Whole);
        assert!(
            sf.collectives
                .iter()
                .all(|c| c.reads != InputRef::Ext(gather.row))
        );
    }

    /// A gather whose row is not as wide as its table is tall names no lookup, and is refused.
    #[test]
    fn a_malformed_gather_is_refused() {
        let (input, _) = tied_head_input(1024);
        // Source 3 is the k projection `[256, 128]`; source 5 is `cos`, `[1, 64]`.
        let bad = RowGather { row: 5, table: 3 };
        assert_eq!(
            shard::<TpWorld<2>>(
                &input,
                SplitGranule::of::<64>(),
                PartialSettle::ScatterGather,
                &[bad]
            )
            .unwrap_err(),
            ShardRefusal::MalformedGather { gather: bad }
        );
    }

    /// ⭐ THE CHAINED HEAD OVER THE SPLIT TABLE, END TO END. The two-rank forward is lowered and
    /// the chain minted onto it exactly as onto a one-rank decode: the gather reads this rank's
    /// column block of the table (the projection's own), the analysis's reduce-scatter is its
    /// rows' one reader, and the block the mint reports is the rank's columns. Each rank then stages its
    /// own block's decompose — the token's slab and lane on its owner, the sentinel's zero row on
    /// the other rank — and both ranks' logits are the unsharded forward's with the token's row
    /// staged by the host.
    fn chained_head_over_a_split_table(vocab: u32, token: u32) {
        use crate::subtile_ir::{
            ChainBlock, Range, Region, SubtileId, SubtileNode, TensorId, TensorRegion, chain_l_row,
            chain_l_seed, chain_s_row, chain_s_seed, chain_slab_entries, mint_embed_chain,
        };
        type W = TpWorld<2>;
        let (input, gather) = tied_head_input(vocab);
        let sf = shard::<W>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[gather],
        )
        .unwrap();
        let mut g = lower_region(&sf.local, NB);
        let whole = |t: TensorId, s: TensorShape| TensorRegion {
            tensor: t,
            region: Region {
                rows: Range::new(0, s.rows),
                cols: Range::new(0, s.cols),
            },
        };
        // The draw's stand-in: an op output, one row per request, answering pick 0 (the chain's
        // own tests own the draw; here the stage needs only an answerable pick).
        let logits = g.result;
        let pick = TensorId::from_index(g.tensors.len());
        let pick_shape = g.shape(logits);
        g.tensors.push(pick_shape);
        g.nodes.push(SubtileNode {
            id: SubtileId::from_index(g.nodes.len()),
            op: SubOp::ScalarMul { scale: 0.0 },
            inputs: vec![whole(logits, pick_shape)],
            output: whole(pick, pick_shape),
        });
        g.result = pick;
        let lc = match sf.sources[gather.table] {
            SourceShard::Cols => vocab / W::RANKS,
            SourceShard::ColBlocks { block } => block.get(),
            other => panic!("the table is cut by columns, not {other:?}"),
        };
        let mint = mint_embed_chain(&mut g, TensorId::from_index(gather.row), pick, vocab);
        assert_eq!(mint.block, lc, "the gather reads this rank's block");
        let SubOp::EmbedRowGather { .. } = g.nodes[0].op else {
            panic!("the chain's gather is the forward's first op")
        };
        assert_eq!(
            g.nodes[0].inputs[2].tensor,
            TensorId::from_index(gather.table)
        );
        let rows = g.nodes[0].output.tensor;
        let readers: Vec<bool> = g
            .nodes
            .iter()
            .filter(|n| n.inputs.iter().any(|i| i.tensor == rows))
            .map(|n| matches!(n.op, SubOp::ReduceScatter { .. }))
            .collect();
        assert_eq!(
            readers,
            vec![true],
            "the gathered rows' one reader is the analysis's reduce-scatter"
        );

        // The reference: the one-rank forward with the token's column staged as its row.
        let mut full = sources_of(&input);
        let h = input.sources[0].cols.len() as usize;
        full[gather.row] = (0..h)
            .map(|k| full[gather.table][k * vocab as usize + token as usize])
            .collect();
        let gr = lower_region(&input, NB);
        let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
        let reference = eval_dag(&gr, &refs)[gr.result.index()].clone();

        // Each rank: its slices, then its own block's sticks and tables.
        let k = chain_slab_entries(h as u64) as u32;
        let words = |v: Vec<u32>| -> Vec<f32> { v.into_iter().map(|x| x as f32).collect() };
        let tab_rows = g
            .shape(TensorId::from_index(mint.s_stick.index() + 2))
            .rows
            .len();
        let per_rank = |r: Rank<W>| -> Vec<Vec<f32>> {
            let block = ChainBlock::of_rank(lc, r);
            let mut srcs: Vec<Vec<f32>> = full
                .iter()
                .zip(&input.sources)
                .zip(&sf.sources)
                .map(|((buf, shape), shard)| slice_source(buf, *shape, *shard, r))
                .collect();
            srcs.push(words(chain_s_seed(k, &[token], 1, block)));
            srcs.push(words(chain_l_seed(&[token], h as u32, 1, block)));
            srcs.push(
                (0..tab_rows)
                    .flat_map(|t| words(chain_s_row(k, t, block)))
                    .collect(),
            );
            srcs.push(
                (0..tab_rows)
                    .flat_map(|t| words(chain_l_row(t, h as u32, block)))
                    .collect(),
            );
            srcs
        };
        let gathered_logits = g
            .nodes
            .iter()
            .find(|n| matches!(n.op, SubOp::ScalarMul { scale } if scale == 0.0))
            .expect("the draw's stand-in")
            .inputs[0]
            .tensor;
        let bufs = eval_ranks(&g, crate::subtile_ir::AttnScaleSite::InKernel, per_rank);
        for (r, b) in bufs.iter().enumerate() {
            let worst = b[gathered_logits.index()]
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "rank {r}'s logits off by {worst}");
        }
    }

    /// The chain over an even split (4096 columns, two blocks of 2048) and a padded one (4000
    /// columns, two blocks of 2048 — the last holding 1952 real ones), the token in the second
    /// rank's block both times. Each vocabulary is a whole pick group's pad (4096), the draw's own
    /// law for the extent its tables span.
    #[test]
    fn the_chained_head_over_a_split_table_is_the_unsharded_forward() {
        chained_head_over_a_split_table(4096, 3000);
    }

    #[test]
    fn the_chained_head_over_a_padded_table_is_the_unsharded_forward() {
        chained_head_over_a_split_table(4000, 3000);
    }

    /// ⭐ AN UNEVEN VOCABULARY PADS ITS LAST BLOCK. 1000 columns do not split into two blocks of
    /// whole 64-column granules; the result's projection splits anyway, each rank holding
    /// `ceil(1000 / 2)` rounded up to 512 columns (the last 24 of rank 1's zero), and the
    /// all-gather the result demands crops them off. The forward is the unsharded one.
    #[test]
    fn an_uneven_vocabulary_pads_its_last_block() {
        type W = TpWorld<2>;
        let (input, gather) = tied_head_input(1000);
        let g = SplitGranule::of::<64>();
        let sf = shard::<W>(&input, g, PartialSettle::ScatterGather, &[]).unwrap();
        let block = NonZeroU32::new(512).unwrap();
        assert_eq!(split_block::<W>(1000, g), Some(block));
        assert_eq!(sf.sources[gather.table], SourceShard::ColBlocks { block });
        let last = sf.collectives.last().unwrap();
        assert_eq!(sf.local.result, last.op);
        assert!(matches!(
            sf.local.ops[last.op].op,
            SubOp::AllGather { cols: 1000 }
        ));
        sharded_equals_unsharded_at::<W>(&input, g);
    }

    /// Padding is the result's alone: an MLP 500 wide does not split into whole granules, and
    /// its gate and up projections stay whole — a padded column there would be read as a value
    /// by the activation and the down projection.
    #[test]
    fn an_uneven_width_inside_the_forward_is_replicated_not_padded() {
        type W = TpWorld<2>;
        let input = crate::fixtures::one_layer_input_shaped(256, 128, 500, 64);
        let g = SplitGranule::of::<64>();
        let sf = shard::<W>(&input, g, PartialSettle::ScatterGather, &[]).unwrap();
        // Sources 11 and 12 are gate and up.
        assert_eq!(sf.sources[11], SourceShard::Whole);
        assert_eq!(sf.sources[12], SourceShard::Whole);
        assert!(sf.sources.iter().all(|s| !matches!(
            s,
            SourceShard::ColBlocks { .. } | SourceShard::RowBlocks { .. }
        )));
        sharded_equals_unsharded_at::<W>(&input, g);
    }

    /// One staged weight, two forwards: cut alike, nothing is refused; cut apart (the decode's
    /// table by columns, a rung's whole), the binding and both cuts are named. A per-step input
    /// cut apart (the decode's gathered row, a prompt's whole rows) is each bundle's own.
    #[test]
    fn a_staged_weight_cut_apart_is_refused() {
        use crate::handoff::SourceBinding as B;
        let w = B::Weight { id: 7, index: None };
        let bindings = [B::EmbeddedHidden, w.clone()];
        let decode = [SourceShard::Partial, SourceShard::Cols];
        assert_eq!(
            staged_cut_apart(
                (&bindings, &decode),
                (&bindings, &[SourceShard::Whole, SourceShard::Cols])
            ),
            None,
            "a per-step row cut apart is each bundle's own"
        );
        assert_eq!(
            staged_cut_apart(
                (&bindings, &decode),
                (&bindings, &[SourceShard::Whole, SourceShard::Whole])
            ),
            Some((&w, SourceShard::Cols, SourceShard::Whole))
        );
        // The two forwards' bindings need not share an order: a weight is matched by what it is.
        let rung = [w.clone(), B::EmbeddedHidden];
        assert_eq!(
            staged_cut_apart(
                (&bindings, &decode),
                (&rung, &[SourceShard::Rows, SourceShard::Whole])
            ),
            Some((&w, SourceShard::Cols, SourceShard::Rows))
        );
    }

    /// The padded laws cut whole buffers into blocks and zero what lies past the source.
    #[test]
    fn the_padded_slice_laws_zero_past_the_source() {
        type W = TpWorld<2>;
        let (r0, r1) = (Rank::<W>::of::<0>(), Rank::<W>::of::<1>());
        let block = NonZeroU32::new(2).unwrap();
        // [2, 3]: 0 1 2 / 3 4 5.
        let full = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let shape = SourceShape::lit(2, 3);
        let cols = SourceShard::ColBlocks { block };
        assert_eq!(
            slice_source(&full, shape, cols, r0),
            vec![0.0, 1.0, 3.0, 4.0]
        );
        assert_eq!(
            slice_source(&full, shape, cols, r1),
            vec![2.0, 0.0, 5.0, 0.0]
        );
        // [3, 2]: 0 1 / 2 3 / 4 5.
        let shape = SourceShape::lit(3, 2);
        let rows = SourceShard::RowBlocks { block };
        assert_eq!(
            slice_source(&full, shape, rows, r0),
            vec![0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(
            slice_source(&full, shape, rows, r1),
            vec![4.0, 5.0, 0.0, 0.0]
        );
    }

    /// ⭐ AN ENCODING IS NEVER GATHERED: a split float8 quantize read whole is quantized again
    /// over its gathered operand — the one all-gather moves the projection's activation, never
    /// the quantize's float8 output — and the forward is the unsharded one.
    #[test]
    fn a_split_encoding_read_whole_gathers_its_activation() {
        let input = LoweringInput {
            dims: Dims::default(),
            sources: vec![SourceShape::lit(1, 256), SourceShape::lit(256, 512)],
            ops: vec![
                OpDesc::literal(
                    SubOp::MatmulTile {
                        n: 512,
                        weight: crate::lower::GemmWeight::DENSE,
                    },
                    1,
                    vec![InputRef::Ext(0), InputRef::Ext(1)],
                ),
                OpDesc::literal(
                    SubOp::KvQuantize {
                        operand: crate::subtile_ir::KvOperand::K,
                        scales: scratchy_ir::KvCacheScales::Unscaled,
                    },
                    1,
                    vec![InputRef::Op(0)],
                ),
                OpDesc::literal(SubOp::RmsNormUnit { eps: 1e-6 }, 1, vec![InputRef::Op(1)]),
            ],
            result: 2,
            exported: None,
        };
        for check in [
            |i: &LoweringInput| encoding_gathers_its_activation::<TpWorld<2>>(i),
            |i: &LoweringInput| encoding_gathers_its_activation::<TpWorld<4>>(i),
        ] {
            check(&input);
        }
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
    }

    fn encoding_gathers_its_activation<T: World>(input: &LoweringInput) {
        let sf = shard::<T>(
            input,
            SplitGranule::of::<64>(),
            PartialSettle::ScatterGather,
            &[],
        )
        .unwrap();
        assert_eq!(sf.placements[1], Placement::Split(Axis::Cols));
        assert_eq!(kinds(&sf), vec![CollectiveKind::AllGather]);
        assert_eq!(sf.collectives[0].reads, InputRef::Op(sf.op_map[0]));
        let quantizes: Vec<&OpDesc> = (sf.local.ops.iter())
            .filter(|o| matches!(o.op, SubOp::KvQuantize { .. }))
            .collect();
        assert_eq!(quantizes.len(), 2, "the split quantize and the whole one");
        assert_eq!(quantizes[1].inputs, [InputRef::Op(sf.collectives[0].op)]);
    }

    /// The decode layer with Gemma's V: normed per head (`v_norm`, `RMSNormNoScale(head_dim)`) —
    /// split into its kv heads, unit-normed, flattened back — between `v_proj` and its readers.
    fn per_head_v_norm_input(kv: u32) -> LoweringInput {
        let (h, hd) = (2048, 64);
        let mut input = crate::fixtures::one_layer_input_shaped(h, kv, 8192, hd);
        // Ops after `v_proj` (3) move up by the three the norm inserts; V's readers read the
        // flatten (6) where they read the projection.
        let shift = |r: &mut InputRef| match r {
            InputRef::Op(j) if *j > 3 => *j += 3,
            InputRef::Op(3) => *r = InputRef::Op(6),
            _ => {}
        };
        for o in &mut input.ops[4..] {
            o.inputs.iter_mut().for_each(shift);
        }
        let heads = NonZeroU32::new(kv / hd).unwrap();
        let one = NonZeroU32::new(1).unwrap();
        let norm = [
            OpDesc::literal(
                SubOp::Reshape {
                    rows: crate::subtile_ir::RowScale::Times(heads),
                    cols: hd,
                },
                1,
                vec![InputRef::Op(3)],
            ),
            OpDesc::literal(SubOp::RmsNormUnit { eps: 1e-6 }, 1, vec![InputRef::Op(4)]),
            OpDesc::literal(
                SubOp::Reshape {
                    rows: crate::subtile_ir::RowScale::Times(one),
                    cols: kv,
                },
                1,
                vec![InputRef::Op(5)],
            ),
        ];
        input.ops.splice(4..4, norm);
        input.result += 3;
        input
    }

    /// ⭐ A PER-HEAD NORM KEEPS THE KV WRITE HEAD-SPLIT. The view turns V's column split into a
    /// head-row split, the norm keeps it, the flatten turns it back — so the KV writer and the
    /// attention stay head-split on every rank, with no gather of V, and the forward is the
    /// unsharded one.
    #[test]
    fn a_per_head_v_norm_keeps_the_kv_write_head_split() {
        let input = per_head_v_norm_input(512);
        // At tp4 a rank holds 2 of the 8 KV heads; at tp8 exactly one, so a norm wider than a
        // head could not keep the split there.
        fn placed<T: World>(input: &LoweringInput, settle: PartialSettle) {
            let sf = shard::<T>(input, SplitGranule::of::<64>(), settle, &[]).unwrap();
            // The two partial sites (the 2048-wide hidden splits into whole sticks at tp4 and
            // tp8) — and no gather of V — each settled as the target says.
            let expected = match settle {
                PartialSettle::ScatterGather => vec![
                    CollectiveKind::ReduceScatter,
                    CollectiveKind::AllGather,
                    CollectiveKind::ReduceScatter,
                    CollectiveKind::AllGather,
                ],
                PartialSettle::AllReduce => {
                    vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce]
                }
            };
            assert_eq!(kinds(&sf), expected, "tp{}", T::RANKS);
            // V, its flatten, the rope append and the attention stay column-split.
            for i in [3, 6, 8, 9] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::Cols),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            // The per-head view and its norm split by head rows.
            for i in [4, 5] {
                assert!(
                    matches!(sf.placements[i], Placement::Split(Axis::HeadRows { .. })),
                    "tp{} op {i}: {:?}",
                    T::RANKS,
                    sf.placements[i]
                );
            }
        }
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            placed::<TpWorld<4>>(&input, settle);
            placed::<TpWorld<8>>(&input, settle);
        }
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<64>());
    }

    /// ⭐ THE REFERENCE'S EXPERT SPLIT, DERIVED: each rank computes a block of every expert's
    /// intermediate channels — gate and up from those rows of each bank, the activation on them,
    /// down contracting them against those columns of its bank — so the combine is a partial sum,
    /// and the norm that needs it whole gets the block's one all-reduce. 176 channels over 4 ranks
    /// is 44, under a 64-channel granule: each rank takes the padded block, 64.
    #[test]
    fn a_routed_block_splits_each_experts_channels_and_reduces_once() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let input = routed_block(128, 176, 4, 2);
        let sf = shard::<TpWorld<4>>(
            &input,
            SplitGranule::of::<64>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        let (group, block) = (nz(176), nz(64));
        use SourceShard::*;
        assert_eq!(
            sf.sources,
            vec![
                Whole,
                Whole,
                GroupRows { group, block },
                GroupRows { group, block },
                ColBlocks { block },
                Whole
            ]
        );
        for i in [6, 7, 8] {
            assert_eq!(
                sf.placements[i],
                Placement::Split(Axis::Groups { group, block }),
                "op {i}"
            );
        }
        for i in [9, 10, 11] {
            assert_eq!(sf.placements[i], Placement::Partial, "op {i}");
        }
        assert_eq!(kinds(&sf), vec![CollectiveKind::AllReduce]);
        let InputRef::Op(reads) = sf.collectives[0].reads else {
            panic!("the all-reduce reads an op")
        };
        assert_eq!(reads, sf.op_map[11], "the all-reduce reads the combine");
        assert!(matches!(
            sf.local.ops[sf.op_map[6]].op,
            SubOp::ExpertMatmul { n: 64, .. }
        ));
        assert_eq!(sf.placements[12], Placement::Whole);
    }

    /// Channels that divide into whole granules split evenly: 256 over 4 ranks is 64 each, the
    /// down bank cut by plain columns.
    #[test]
    fn an_even_expert_split_takes_plain_column_blocks() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let sf = shard::<TpWorld<4>>(
            &routed_block(128, 256, 4, 2),
            SplitGranule::of::<64>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        assert_eq!(
            sf.sources[2],
            SourceShard::GroupRows {
                group: nz(256),
                block: nz(64)
            }
        );
        assert_eq!(sf.sources[4], SourceShard::Cols);
    }

    /// [`routed_block`] over scaled banks: each projection's 4th operand a source of its bank's
    /// rows, `cols` wide, its bank stored at a scheme that states a scale
    /// ([`crate::lower::test_schemes::E4M3_PER_CHANNEL`]).
    fn scaled_routed_block(cols: u32) -> LoweringInput {
        use crate::fixtures::routed_block_at::{DOWN, GATE, UP};
        let (hidden, inter, experts) = (128, 176, 4);
        let mut input = routed_block(hidden, inter, experts, 2);
        for (bank, rows) in [
            (GATE, experts * inter),
            (UP, experts * inter),
            (DOWN, experts * hidden),
        ] {
            let scale = input.sources.len();
            input.sources.push(SourceShape::lit(rows, cols));
            let op = input
                .ops
                .iter_mut()
                .find(|o| o.inputs.get(2) == Some(&InputRef::Ext(bank)))
                .expect("every bank has its projection");
            let SubOp::ExpertMatmul { weight, .. } = &mut op.op else {
                panic!("a bank is read by an expert projection")
            };
            *weight = crate::lower::ExpertWeight::mint(
                crate::lower::test_schemes::E4M3_PER_CHANNEL,
                hidden,
                inter,
            )
            .expect("the block tiles");
            op.inputs.push(InputRef::Ext(scale));
        }
        input
    }

    /// ⭐ A SCALED BANK SPLITS AS ITS BANK DOES. Its per-channel scale is a source of the bank's
    /// rows: gate's and up's take their banks' row-group law, and down's, one value per output
    /// channel for every contracted column, stays whole under down's K-split — so the scaled
    /// block is the dense block's split, with the same one all-reduce.
    #[test]
    fn a_scaled_bank_splits_as_its_bank_and_its_scale_follows() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let sf = shard::<TpWorld<4>>(
            &scaled_routed_block(1),
            SplitGranule::of::<64>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        let rows = SourceShard::GroupRows {
            group: nz(176),
            block: nz(64),
        };
        use SourceShard::*;
        assert_eq!(
            sf.sources,
            vec![
                Whole,
                Whole,
                rows,
                rows,
                ColBlocks { block: nz(64) },
                Whole,
                rows,
                rows,
                Whole
            ]
        );
        assert_eq!(kinds(&sf), vec![CollectiveKind::AllReduce]);
        for i in [6, 7, 9] {
            assert_eq!(sf.local.ops[sf.op_map[i]].inputs.len(), 4, "op {i}");
        }
    }

    /// Scales that vary along the contracted columns (two values a channel) are not one value per
    /// output channel: no projection of the block splits, every bank and scale loads whole, and
    /// the block needs no collective — never a gate and up split whose down cannot close it.
    #[test]
    fn a_scale_varying_along_k_keeps_the_block_whole() {
        let sf = shard::<TpWorld<4>>(
            &scaled_routed_block(2),
            SplitGranule::of::<64>(),
            PartialSettle::AllReduce,
            &[],
        )
        .unwrap();
        for i in [6, 7, 9] {
            assert_eq!(sf.placements[i], Placement::Whole, "op {i}");
        }
        assert!(sf.sources.iter().all(|s| *s == SourceShard::Whole));
        assert!(kinds(&sf).is_empty());
    }

    /// The row-group law: rows `[r·b, (r+1)·b)` of every group, zero rows past the group.
    #[test]
    fn the_row_group_law_cuts_a_block_of_every_group() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let (rows, cols) = (6u32, 2u32);
        let full: Vec<f32> = (0..rows * cols).map(|v| v as f32).collect();
        let shape = SourceShape::lit(rows, cols);
        let law = SourceShard::GroupRows {
            group: nz(3),
            block: nz(2),
        };
        let r0 = slice_source(&full, shape, law, Rank::<TpWorld<2>>::of::<0>());
        let r1 = slice_source(&full, shape, law, Rank::<TpWorld<2>>::of::<1>());
        assert_eq!(r0, vec![0., 1., 2., 3., 6., 7., 8., 9.]);
        assert_eq!(r1, vec![4., 5., 0., 0., 10., 11., 0., 0.]);
    }

    /// Rank `r`'s cut of `experts` groups of `group` one-element rows under the padded block
    /// `split_block` gives: its share holds, per expert, its real rows of that expert in order
    /// then zeros, `real[r]` of them; and the ranks' real rows together are each source row once.
    fn padded_groups_cut<T: World>(group: u32, experts: u32, block: u32, real: &[usize]) {
        let g = SplitGranule::of::<64>();
        assert_eq!(split_block::<T>(group, g).map(NonZeroU32::get), Some(block));
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let law = SourceShard::GroupRows {
            group: nz(group),
            block: nz(block),
        };
        let shape = SourceShape::lit(experts * group, 1);
        // Every source row its own index plus one, so a zero row is a row no rank read.
        let full: Vec<f32> = (1..=experts * group).map(|v| v as f32).collect();
        let mut seen = vec![0u32; full.len()];
        for (rank, &real) in ranks::<T>().zip(real) {
            let share = slice_source(&full, shape, law, rank);
            let (b, r) = (block as usize, rank.get() as usize);
            assert_eq!(share.len(), experts as usize * b, "rank {r}'s share");
            for (e, rows) in share.chunks_exact(b).enumerate() {
                let first = e * group as usize + r * b;
                for (j, &v) in rows.iter().enumerate() {
                    if j < real {
                        assert_eq!(v, (first + j + 1) as f32, "rank {r} expert {e} row {j}");
                        seen[first + j] += 1;
                    } else {
                        assert_eq!(v, 0.0, "rank {r} expert {e} row {j}: past the group");
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&n| n == 1),
            "the ranks' real rows are each row once"
        );
    }

    /// ⭐ THE PADDED GROUPS AN EXPERT BANK OF 704 CHANNELS HAS: at tp/4 each rank's block is 192
    /// and the last rank holds 128 real rows of it.
    #[test]
    fn a_short_last_rank_holds_its_real_rows_of_every_group() {
        padded_groups_cut::<TpWorld<4>>(704, 3, 192, &[192, 192, 192, 128]);
    }

    /// At tp/8 the block is 128: rank 5 holds 64 real rows, and ranks 6 and 7 none — their share
    /// boxes hold no real row at all.
    #[test]
    fn a_rank_past_the_group_holds_no_real_row() {
        padded_groups_cut::<TpWorld<8>>(704, 3, 128, &[128, 128, 128, 128, 128, 64, 0, 0]);
        let law = SourceShard::GroupRows {
            group: NonZeroU32::new(704).expect("nonzero"),
            block: NonZeroU32::new(128).expect("nonzero"),
        };
        let shape = SourceShape::lit(3 * 704, 1);
        for rank in [Rank::<TpWorld<8>>::of::<6>(), Rank::<TpWorld<8>>::of::<7>()] {
            let b = law.share_box(shape, rank);
            assert_eq!(
                b.rows_from(0),
                ShareRows::Zeros(None),
                "rank {}",
                rank.get()
            );
        }
    }

    /// ⭐ A BANK STAGED AS ITS KERNEL BINDS IT: a whole bank of 3 experts' 5 rows, staged at 8
    /// rows an expert, holds each expert's 5 rows at the head of its 8, the rest zero; a padded
    /// block's share (rank 1 of 2 holds 2 of each expert's 3-row block) staged at 4 rows keeps its
    /// real rows. A box that is not those groups is refused, naming its numbers.
    #[test]
    fn a_staged_box_holds_each_groups_rows_at_the_head_of_its_staged_ones() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let shape = SourceShape::lit(15, 2);
        let full: Vec<f32> = (1..=30).map(|v| v as f32).collect();
        let whole = SourceShard::Whole.share_box(shape, Rank::<TpWorld<1>>::of::<0>());
        let b = whole
            .staged(nz(3), nz(5), nz(8))
            .expect("a whole bank stages");
        let got = cut_box(&full, b, (24, 2));
        for e in 0..3 {
            for j in 0..8 {
                let want = if j < 5 {
                    let row = e * 5 + j;
                    [full[row * 2], full[row * 2 + 1]]
                } else {
                    [0.0, 0.0]
                };
                assert_eq!(got[(e * 8 + j) * 2..][..2], want, "expert {e} row {j}");
            }
        }
        // Rank 1 of 2 of a [3·5, 2] bank in blocks of 3: 2 real rows an expert, staged at 4.
        let law = SourceShard::GroupRows {
            group: NonZeroU32::new(5).expect("nonzero"),
            block: NonZeroU32::new(3).expect("nonzero"),
        };
        let r1 = Rank::<TpWorld<2>>::of::<1>();
        let share = law.share_box(shape, r1);
        let b = share
            .staged(nz(3), nz(3), nz(4))
            .expect("a padded block stages");
        let got = cut_box(&full, b, (12, 2));
        let cut = slice_source(&full, shape, law, r1);
        for e in 0..3 {
            assert_eq!(
                got[e * 8..][..6],
                cut[e * 6..][..6],
                "expert {e}: the share's rows"
            );
            assert_eq!(
                got[e * 8 + 6..][..2],
                [0.0, 0.0],
                "expert {e}: the staged row"
            );
        }
        assert_eq!(
            whole.staged(nz(2), nz(5), nz(8)),
            Err(UnstagedRows {
                box_rows: 15,
                group_rows: 15,
                experts: 2,
                stated: 5,
                staged: 8
            })
        );
        assert!(
            whole.staged(nz(3), nz(5), nz(4)).is_err(),
            "staged rows below the stated"
        );
    }

    /// A gemm weight's bytes are its stated shape's transpose, where a row-group law has no box:
    /// its byte order refuses it by name, a head split and an expert block alike.
    #[test]
    fn a_gemm_weight_refuses_a_row_group_split() {
        let nz = |v: u32| NonZeroU32::new(v).expect("nonzero");
        let (group, block, heads) = (nz(704), nz(192), nz(8));
        assert_eq!(
            SourceShard::GroupRows { group, block }.disk_order(
                2816,
                128,
                DiskOrder::GemmTransposed
            ),
            Err(GroupSplitGemm::Groups { group, block })
        );
        assert_eq!(
            SourceShard::HeadRows { heads }.disk_order(64, 128, DiskOrder::GemmTransposed),
            Err(GroupSplitGemm::Heads { heads })
        );
    }

    /// ⭐ A PER-HEAD NORM KEEPS A COPIED HEAD A COPY. Two kv heads at four and eight ranks: the
    /// view turns V's one head a rank into one row a token, the norm keeps it, the flatten turns
    /// it back — no gather of V — and the forward is the unsharded one.
    #[test]
    fn a_per_head_v_norm_keeps_a_copied_head() {
        let input = per_head_v_norm_input(128);
        let blocks = NonZeroU32::new(2).unwrap();
        fn placed<T: World>(input: &LoweringInput, blocks: NonZeroU32, settle: PartialSettle) {
            let sf = shard::<T>(input, SplitGranule::of::<64>(), settle, &[]).unwrap();
            assert_eq!(kinds(&sf), two_settles(settle), "tp{}", T::RANKS);
            // V, its flatten and the rope append hold the rank's head.
            for i in [3, 6, 8] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::ColCopies { blocks }),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            // The per-head view and its norm: that head's one row a token.
            for i in [4, 5] {
                assert_eq!(
                    sf.placements[i],
                    Placement::Split(Axis::HeadRowCopies { heads: blocks }),
                    "tp{} op {i}",
                    T::RANKS
                );
            }
            assert_eq!(
                sf.placements[9],
                Placement::Split(Axis::Cols),
                "tp{} the attention",
                T::RANKS
            );
        }
        for settle in [PartialSettle::ScatterGather, PartialSettle::AllReduce] {
            placed::<TpWorld<4>>(&input, blocks, settle);
            placed::<TpWorld<8>>(&input, blocks, settle);
        }
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<64>());
    }
}
