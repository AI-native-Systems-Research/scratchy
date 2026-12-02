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
//! - [`Placement::Split`] — rank `r` holds block `r` of `W` equal blocks of one axis;
//! - [`Placement::Partial`] — every rank holds a same-shaped addend; the value is their sum.
//!
//! Each op's rule maps its operands' placements to its output's, and DEMANDS a placement where
//! it cannot take what it was given. A demand that is not met is exactly where a collective
//! goes: `Partial → Whole` is an [`SubOp::AllReduce`], `Split(cols) → Whole` an
//! [`SubOp::AllGather`]. A `Whole → Split` move needs no collective, so it never appears.
//!
//! # Why this produces Megatron without being told
//!
//! A contraction over a whole activation splits its weight on N (each rank computes its block
//! of output channels); over a column-split activation it splits its weight on K (each rank
//! contracts its block of the reduced axis, so the result is partial). Channel-local ops carry a
//! split through; head-local ops carry it when it falls on head boundaries. So q/k/v and
//! gate/up come out N-split, attention and the MLP activation run on local heads and channels,
//! o/down come out K-split, and the first consumer that needs the whole value — the residual add
//! — gets the all-reduce. The vocabulary projection N-splits and the forward's result demands a
//! whole value, so the lm head gets the all-gather.
//!
//! # The padded block
//!
//! A split is even — `W` equal blocks of whole granules — everywhere but one place: the
//! vocabulary projection that computes the forward's result (through its logit epilogues), whose
//! width need not divide (granite's 49155). There each rank holds `ceil(N / W)` columns rounded up
//! to whole granules ([`split_block`]), the last rank's block zero-padded
//! ([`SourceShard::ColBlocks`]). Padding is taken there because the result's one reader is
//! the all-gather that crops it off ([`SubOp::AllGather`]'s `cols` is the real width): no op ever
//! reads a padded column as a value. The one other place is INSIDE a routed expert bank
//! ([`TpRule::Experts`]): its intermediate axis pads, and the padding is contracted away within
//! the node, so no op outside it reads a padded value either.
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

use std::num::NonZeroU32;

use crate::extent::{Dims, Extent};
use crate::lower::ColsDim;
use crate::lower::{GemmWeight, InputRef, LoweringInput, OpDesc};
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
    /// Local to an attention head.
    Heads,
    /// Re-lays rows against columns (the per-head view).
    View,
    /// Inserted by [`shard`]; never stated by a front end.
    Collective,
    /// A routed expert bank ([`SubOp::Moe`]): every expert's intermediate axis splits — the
    /// gate/up projections by each expert's row block, the down projection by its column block —
    /// while the routing reads whole operands, so each rank runs every routed expert at its own
    /// block and the output is partial.
    Experts,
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
    /// ⭐ FEWER HEAD BLOCKS THAN RANKS: the columns are `blocks` equal blocks of whole heads, each
    /// held by `W / blocks` consecutive ranks — rank `r` holds block `r · blocks / W`. A kv
    /// projection whose heads number fewer than the world takes it, so each rank holds the kv head
    /// its query block reads ([`scratchy_ir::model_facts::HeadGeometry::rank_local`]). No
    /// collective makes it whole: its readers are head-local ([`ShardRefusal::SharedEscape`]).
    SharedCols { blocks: NonZeroU32 },
    /// [`Self::SharedCols`] through a per-head view: `heads` per token, rank `r` holding head block
    /// `r · blocks / W` of every token.
    SharedHeadRows {
        heads: NonZeroU32,
        blocks: NonZeroU32,
    },
}

/// The block of `blocks` shared column (or row) blocks rank `r` of a `w`-rank world holds.
fn shared_block(r: usize, w: usize, blocks: usize) -> usize {
    r * blocks / w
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
    /// The source's rows are `groups` equal groups, and rank `r` loads rows `[r·block,
    /// (r+1)·block)` OF EACH GROUP, zeros past the group's height — [`Self::RowBlocks`] applied
    /// to every group at once: an expert bank's per-expert row block.
    GroupRowBlocks { groups: NonZeroU32, block: NonZeroU32 },
    /// Rank `r` loads column block `r · blocks / W` of `blocks` equal blocks — a kv projection
    /// whose heads are fewer than the ranks ([`Axis::SharedCols`]), and its kv caches.
    SharedCols { blocks: NonZeroU32 },
    /// Rank `r` loads row block `r · blocks / W` of `blocks` equal blocks — a [`Self::SharedCols`]
    /// weight's per-channel scale, and its gemm weight's transposed (on-disk) form.
    SharedRows { blocks: NonZeroU32 },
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
            Self::GroupRowBlocks { groups, block } => SourceShape {
                rows: Extent::lit(groups.get() * block.get()),
                cols: s.cols,
            },
            Self::SharedCols { blocks } => SourceShape {
                rows: s.rows,
                cols: dims.quotient(s.cols, blocks.get()),
            },
            Self::SharedRows { blocks } => SourceShape {
                rows: dims.quotient(s.rows, blocks.get()),
                cols: s.cols,
            },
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

/// Which collective a [`CollectiveSite`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveKind {
    AllReduce,
    AllGather,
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
    /// A shared head-block split ([`Axis::SharedCols`]) reaches a consumer that needs the whole
    /// value: its ranks hold duplicate blocks, so no gather makes it whole. The analysis takes the
    /// split only for a value whose readers are head-local, so this is a forward whose head
    /// structure the pre-pass misread.
    SharedEscape { op: usize },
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
    granule: u32,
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
    /// Per input op: how its head-local readers read its columns ([`head_widths`]).
    head_width: Vec<Option<HeadRead>>,
}

/// How a value's head-local readers read it: one head's width, and whether every such reader's
/// attention splits across the world (`rank_local`) — a value whose reader is replicated takes no
/// split, since its reader would only gather it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeadRead {
    width: u32,
    splits: bool,
}

/// ⭐ HOW EACH VALUE IS READ HEAD BY HEAD — per op output, the width of one head when a head-local
/// op reads it (rotary, a kv writer, attention) and whether that reader splits, carried back
/// through the channel-local and row-wise ops and the per-head views between: the whole heads a
/// contraction producing it must split on ([`Weave::n_split`]). A forward pass alone decides a
/// projection's split before any of its readers, and a block that cuts a head is read by none of
/// them.
fn head_widths<T: World>(input: &LoweringInput, shape: &[(u32, u32)]) -> Vec<Option<HeadRead>> {
    let n = input.ops.len();
    let mut hw: Vec<Option<HeadRead>> = vec![None; n];
    for c in (0..n).rev() {
        let desc = &input.ops[c];
        let at = |width: u32, splits: bool| Some(HeadRead { width, splits });
        for (k, r) in desc.inputs.iter().enumerate() {
            let InputRef::Op(j) = *r else { continue };
            let d = match desc.op {
                // A rotary's own split is its reader's: it carries operand 0 through.
                SubOp::RopeRotate { head_dim, .. } if k == 0 => {
                    at(head_dim.get(), hw[c].is_none_or(|h| h.splits))
                }
                SubOp::RopeAppend {
                    attention, rope, ..
                } if k == 0 || k == 3 => at(
                    rope.head_dim(attention).get(),
                    attention.rank_local::<T>().is_some(),
                ),
                SubOp::KvAppend {
                    attention,
                    head_dim,
                    ..
                } if k < 2 => at(head_dim.get(), attention.rank_local::<T>().is_some()),
                SubOp::AttnDecode {
                    attention, mask, ..
                } if k < 5 => at(
                    attention.class(mask.class()).head_dim().get(),
                    attention.rank_local::<T>().is_some(),
                ),
                SubOp::Reshape { .. } if k == 0 => hw[c],
                _ => match desc.op.tp_rule() {
                    TpRule::Linear | TpRule::Pointwise | TpRule::Encode | TpRule::Rowwise
                        if shape[j] == shape[c] =>
                    {
                        hw[c]
                    }
                    _ => None,
                },
            };
            if let Some(d) = d {
                hw[j] = Some(hw[j].map_or(d, |h| HeadRead {
                    width: h.width.max(d.width),
                    splits: h.splits && d.splits,
                }));
            }
        }
    }
    hw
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
        extent.is_multiple_of(T::RANKS * self.granule)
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
            SourceShard::Partial
            | SourceShard::ColBlocks { .. }
            | SourceShard::RowBlocks { .. } => true,
            SourceShard::GroupRowBlocks { groups, .. } => {
                self.input.sources[e].rows.len().is_multiple_of(groups.get())
            }
            SourceShard::SharedCols { blocks } => {
                self.input.sources[e].cols.len().is_multiple_of(blocks.get())
            }
            SourceShard::SharedRows { blocks } => {
                self.input.sources[e].rows.len().is_multiple_of(blocks.get())
            }
        };
        fits && self.src[e].is_none_or(|s| s == want)
    }

    /// How contraction `i`'s `n` output columns split, when they do: the local width and the
    /// weight's and a per-channel scale's slice laws (`(cols law, rows law)`). Even everywhere; the
    /// padded block ([`split_block`]) only for the result's projection.
    fn n_split(&self, i: usize, n: u32) -> Option<(u32, SourceShard, SourceShard)> {
        // ⭐ A VALUE READ HEAD BY HEAD SPLITS ON WHOLE HEADS ([`head_widths`]): `W` blocks when its
        // heads divide by the world, `heads` shared blocks when the world divides by its heads
        // (each rank the head its query block reads), and not at all otherwise — a block that cuts
        // a head is read by no head-local op.
        if let Some(HeadRead { width: hd, splits }) = self.head_width[i]
            && n.is_multiple_of(hd)
        {
            // Its readers are replicated: split it and they would only gather it back.
            if !splits {
                return None;
            }
            let heads = n / hd;
            if !heads.is_multiple_of(T::RANKS) {
                let blocks = NonZeroU32::new(heads).filter(|_| T::RANKS.is_multiple_of(heads))?;
                return Some((
                    hd,
                    SourceShard::SharedCols { blocks },
                    SourceShard::SharedRows { blocks },
                ));
            }
        }
        if self.splits(n) {
            return Some((n / T::RANKS, SourceShard::Cols, SourceShard::Rows));
        }
        // ⭐ AN UNEVEN WIDTH PADS ([`split_block`]), wherever it is: its padded columns are read by
        // no op as a value — the ops that carry a padded split compute on its zeros, the gather
        // that makes it whole crops them ([`SubOp::AllGather`]'s `cols` is the real width), and a
        // contraction over it reads them against its weight's zero rows ([`SourceShard::RowBlocks`],
        // the K-split arm of [`Self::contract`]), so they add nothing.
        // Every rank's block holds real columns, or it is no split: a rank of padding alone is a
        // block the gather that makes the value whole has nothing to take from.
        let block = split_block::<T>(n, SplitGranule(NonZeroU32::new(self.granule)?))
            .filter(|b| n.div_ceil(b.get()) == T::RANKS)?;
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
                let at = self.weave(
                    SubOp::AllReduce,
                    CollectiveKind::AllReduce,
                    r,
                    self.input.sources[e].rows,
                    ColsDim::Derived,
                );
                self.whole_of_src[e] = Some(at);
                Ok(InputRef::Op(at))
            }
            InputRef::Ext(_) => Ok(r),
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
        let (kind, op, cols) = match self.place[j] {
            Placement::Whole => return Ok(self.op_map[j]),
            Placement::Partial => (
                CollectiveKind::AllReduce,
                SubOp::AllReduce,
                ColsDim::Derived,
            ),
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
            Placement::Split(Axis::SharedCols { .. } | Axis::SharedHeadRows { .. }) => {
                return Err(ShardRefusal::SharedEscape { op: j });
            }
        };
        if let Some(k) = self.whole_of[j] {
            return Ok(k);
        }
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

    /// The dim of local `op`'s width, standing for input op `i`: none for a width the registry
    /// derives, input op `i`'s own for a width the split left whole, the quotient by the world for
    /// an even share, and a padded block's own number.
    fn local_cols(
        &mut self,
        i: usize,
        op: &SubOp<crate::subtile_ir::NeoX, crate::subtile_ir::Arch>,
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
            TpRule::Experts => self.experts(i, &desc),
            TpRule::Contract => self.contract(i, &desc),
            TpRule::Linear => self.channel_local(i, &desc, true),
            TpRule::Pointwise | TpRule::Encode => self.channel_local(i, &desc, false),
            TpRule::Rowwise => self.rowwise(i, &desc),
            TpRule::Heads => self.heads(i, &desc),
            TpRule::View => self.view(i, &desc),
        }
    }

    /// ⭐ A ROUTED EXPERT BANK, SPLIT ON EACH EXPERT'S INTERMEDIATE AXIS — Megatron's MLP inside
    /// every expert. The routing (`x`, the logits, the per-expert scale) reads whole operands, so
    /// every rank routes every token to the same experts; each rank then runs each routed expert
    /// at its own block of the intermediate axis — gate/up by that block of each expert's rows
    /// ([`SourceShard::GroupRowBlocks`]), down by that block of its columns
    /// ([`SourceShard::ColBlocks`]) — and the output is a [`Placement::Partial`] sum the first
    /// whole consumer all-reduces.
    ///
    /// The block is the padded block law's ([`split_block`]), so an intermediate axis that does
    /// not divide into whole granules (704 at four ranks) pads. Unlike a padded projection's, this
    /// padding never leaves the node: a padded gate/up row is zero, so its activation is zero, and
    /// the down projection's padded column contracts it away — no op outside the node reads a
    /// padded value. A bank whose scales are not per output row (MLX-affine) is replicated.
    fn experts(&mut self, i: usize, desc: &OpDesc) -> Result<Decision, ShardRefusal> {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{ExpertProj, MoeOperand};
        let SubOp::Moe { experts, route } = desc.op else {
            return self.replicate(i);
        };
        let bank = experts.bank;
        let groups = bank.experts.nonzero();
        let Some(block) = NonZeroU32::new(self.granule)
            .and_then(|g| split_block::<T>(bank.inter.len(), SplitGranule(g)))
        else {
            return self.replicate(i);
        };
        let rows_law = SourceShard::GroupRowBlocks { groups, block };
        let cols_law = SourceShard::ColBlocks { block };
        // Each operand's slice law: the bank's weights by their projection's law; a scale by
        // its weight's when it is the weight (a dense bank) or one per output row of it (fp8:
        // gate/up's rows split with their weight, down's `hidden` rows stay whole).
        let mut laws = vec![SourceShard::Whole; desc.inputs.len()];
        for proj in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down] {
            let (w, s) = MoeOperand::bank(proj);
            let (w_law, s_law) = match (proj, bank.weight) {
                (_, ExpertWeight::Affine(_)) => return self.replicate(i),
                (ExpertProj::Down, ExpertWeight::Dense) => (cols_law, cols_law),
                (ExpertProj::Down, ExpertWeight::Fp8Dynamic) => (cols_law, SourceShard::Whole),
                (_, ExpertWeight::Dense | ExpertWeight::Fp8Dynamic) => (rows_law, rows_law),
            };
            laws[w] = w_law;
            laws[s] = s_law;
        }
        let adopt: Vec<(usize, SourceShard)> = desc
            .inputs
            .iter()
            .zip(&laws)
            .filter_map(|(r, &law)| match r {
                InputRef::Ext(e) => Some((*e, law)),
                InputRef::Op(_) => None,
            })
            .collect();
        // A bank operand computed by an op, or a source another consumer loads by another law,
        // cannot take its block: the bank is replicated.
        let bank_ops = [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down]
            .iter()
            .flat_map(|&p| {
                let (w, s) = MoeOperand::bank(p);
                [w, s]
            });
        if bank_ops
            .clone()
            .any(|k| matches!(desc.inputs[k], InputRef::Op(_)))
            || adopt.iter().any(|&(e, s)| !self.can_adopt(e, s))
        {
            return self.replicate(i);
        }
        let mut inputs = Vec::with_capacity(desc.inputs.len());
        for (k, r) in desc.inputs.iter().enumerate() {
            inputs.push(if laws[k] == SourceShard::Whole {
                self.whole(*r)?
            } else {
                *r
            });
        }
        let local = crate::subtile_ir::MoeBank {
            inter: Extent::lit(block.get()),
            ..bank
        };
        Ok(Decision {
            op: SubOp::Moe {
                experts: crate::subtile_ir::MoeExperts::new(local, |a, b| {
                    Extent::lit(a.len() * b.len())
                }),
                route,
            },
            out: Placement::Partial,
            inputs,
            adopt,
        })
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
        let group_ok = |kk: u32| match weight {
            GemmWeight::Affine { affine } => kk.is_multiple_of(affine.group().get()),
            GemmWeight::Dense | GemmWeight::Fp8Dynamic => true,
        };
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
            // A PADDED reduced axis: each rank contracts its padded K block against the weight's
            // same rows, zeros past the real height, so the padded columns add nothing — the
            // result is partial.
            Placement::Split(Axis::Cols)
                if act_padded
                    && let Some(block) = NonZeroU32::new(self.granule)
                        .and_then(|g| split_block::<T>(k, SplitGranule(g)))
                    && self.can_adopt(we, SourceShard::RowBlocks { block })
                    && group_ok(block.get())
                    && scale.is_none_or(|s| match s {
                        InputRef::Ext(se) => self.can_adopt(se, SourceShard::Whole),
                        InputRef::Op(_) => false,
                    }) =>
            {
                let mut adopt = vec![(we, SourceShard::RowBlocks { block })];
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
                    // The output's columns split as the weight's do: `W` blocks, or the shared
                    // head blocks of a value whose heads are fewer than the ranks.
                    let out = match cols_law {
                        SourceShard::SharedCols { blocks } => {
                            Placement::Split(Axis::SharedCols { blocks })
                        }
                        _ => Placement::Split(Axis::Cols),
                    };
                    Ok(Decision {
                        op: SubOp::MatmulTile { n: local_n, weight },
                        out,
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
                    Placement::Split(Axis::SharedCols { blocks }) if cols == out.1 => {
                        Follow::Adopts(e, SourceShard::SharedCols { blocks })
                    }
                    Placement::Split(Axis::HeadRows { .. } | Axis::SharedHeadRows { .. })
                        if rows == 1 =>
                    {
                        Follow::Adopts(e, SourceShard::Whole)
                    }
                    Placement::Split(Axis::SharedCols { .. }) if cols == 1 => {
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
        if let Placement::Split(axis @ (Axis::HeadRows { .. } | Axis::SharedHeadRows { .. })) = p {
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

    /// The head-local rules. Rotary and the KV writers carry a column split that falls on head
    /// boundaries; attention carries one when BOTH its query and its kv heads split `W` ways, so
    /// each rank's query heads read exactly that rank's kv heads.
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
        let (split, hd, op, sinks): (Vec<usize>, u32, _, Option<(usize, SourceShard)>) =
            match desc.op {
                SubOp::RopeRotate { head_dim, .. } => {
                    let mut split = vec![0];
                    split.extend(tables_as_wide(self));
                    (split, head_dim.get(), desc.op, None)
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
                    let Some(local) = attention.rank_local::<T>() else {
                        return self.replicate(i);
                    };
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
                    (split, rope.head_dim(attention).get(), op, None)
                }
                // `[K, V, K_cache, V_cache]`.
                SubOp::KvAppend {
                    attention,
                    head_dim,
                    layer,
                    attn,
                    layout,
                } => {
                    let Some(local) = attention.rank_local::<T>() else {
                        return self.replicate(i);
                    };
                    let op = SubOp::KvAppend {
                        attention: local,
                        head_dim,
                        layer,
                        attn,
                        layout,
                    };
                    (vec![0, 1, 2, 3], head_dim.get(), op, None)
                }
                SubOp::AttnDecode {
                    attention,
                    valid_len,
                    mask,
                    ..
                } => {
                    let geom = attention.class(mask.class());
                    let nq = geom.q_heads().get();
                    let Some(local) = attention.rank_local::<T>() else {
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
                    ((0..segs).collect(), geom.head_dim().get(), op, sinks)
                }
                _ => return self.replicate(i),
            };
        // ⭐ ONE PLACEMENT PER ROLE. Attention's query (operand 0) splits its heads `W` ways; its
        // kv operands take ONE placement between them — `W` column blocks, or the shared head
        // blocks of kv heads fewer than the ranks ([`Axis::SharedCols`]), read off the first kv
        // operand an op computed. Every other head-local op carries operand 0's placement through.
        let attention = matches!(desc.op, SubOp::AttnDecode { .. });
        let placed = |k: usize| match desc.inputs.get(k) {
            Some(InputRef::Op(j)) => Some(self.place[*j]),
            _ => None,
        };
        let kv_place = if attention {
            split.iter().skip(1).find_map(|&k| placed(k))
        } else {
            placed(0)
        }
        .unwrap_or(Placement::Split(Axis::Cols));
        // A placement's source law and the blocks it cuts the columns into.
        let law = |p: Placement| match p {
            Placement::Split(Axis::Cols) => Some((SourceShard::Cols, T::RANKS)),
            Placement::Split(Axis::SharedCols { blocks }) => {
                Some((SourceShard::SharedCols { blocks }, blocks.get()))
            }
            _ => None,
        };
        let role = |k: usize| {
            if attention && k == 0 {
                Placement::Split(Axis::Cols)
            } else {
                kv_place
            }
        };
        let head_split = |me: &Self, k: usize| -> bool {
            let p = role(k);
            let Some((shard, parts)) = law(p) else {
                return false;
            };
            match desc.inputs[k] {
                InputRef::Op(j) => {
                    me.place[j] == p
                        && !me.padded[j]
                        && (me.shape[j].1 / parts).is_multiple_of(hd)
                }
                InputRef::Ext(e) => {
                    me.can_adopt(e, shard) && (me.src_shape(e).1 / parts).is_multiple_of(hd)
                }
            }
        };
        if !split.iter().all(|k| head_split(self, *k)) {
            return self.replicate(i);
        }
        let mut adopt: Vec<(usize, SourceShard)> = sinks.into_iter().collect();
        for (k, r) in desc.inputs.iter().enumerate() {
            let InputRef::Ext(e) = *r else { continue };
            if sinks.is_some_and(|(se, _)| se == e) {
                continue;
            }
            let shard = match (split.contains(&k), law(role(k))) {
                (true, Some((shard, _))) => shard,
                _ => SourceShard::Whole,
            };
            adopt.push((e, shard));
        }
        if !adopt.iter().all(|(e, s)| self.can_adopt(*e, *s)) {
            return self.replicate(i);
        }
        Ok(Decision {
            op,
            out: role(0),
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
            // A shared head-block split views the same way, its `blocks` standing for the world.
            (Placement::Split(Axis::SharedCols { blocks }), RowScale::Times(heads))
                if in_cols == heads.get() * cols && heads.get().is_multiple_of(blocks.get()) =>
            {
                NonZeroU32::new(heads.get() / blocks).map(|lh| {
                    (
                        local(RowScale::Times(lh), cols),
                        Placement::Split(Axis::SharedHeadRows { heads, blocks }),
                    )
                })
            }
            (Placement::Split(Axis::SharedHeadRows { heads, blocks }), RowScale::Times(one))
                if one.get() == 1 && cols == heads.get() * in_cols =>
            {
                Some((
                    local(rows, cols / blocks),
                    Placement::Split(Axis::SharedCols { blocks }),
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

/// Weave tensor parallelism into `input`: the forward every rank of world `T` runs, each source's
/// slice law, and every collective the dataflow demands. `gathers` are the sources the front end
/// states as gathered rows ([`RowGather`]). See the module docs.
pub fn shard<T: World>(
    input: &LoweringInput,
    granule: SplitGranule,
    gathers: &[RowGather],
) -> Result<ShardedForward<T>, ShardRefusal> {
    let () = T::NONEMPTY;
    let n = input.ops.len();
    let shape = op_shapes(input);
    let mut dims = input.dims.clone();
    let extent = op_extents(input, &mut dims);
    let mut wv = Weave::<T> {
        input,
        world: core::marker::PhantomData,
        granule: granule.get(),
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
        head_width: head_widths::<T>(input, &op_shapes(input)),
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
        let cols = wv.local_cols(i, &d.op);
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
    gathers: &[RowGather],
) -> Result<(crate::handoff::LoweredDecode<E>, ShardedForward<T>), ShardRefusal> {
    let sharded = shard::<T>(&lowered.input, granule, gathers)?;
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
/// by the loader that stages a rank's weights and by [`eval_ranks`]' reference alike.
pub fn slice_source<E: SliceElement, T: World>(
    full: &[E],
    shape: SourceShape,
    shard: SourceShard,
    rank: Rank<T>,
) -> Vec<E> {
    let (rows, cols) = (shape.rows.len() as usize, shape.cols.len() as usize);
    let (w, r) = (T::RANKS as usize, rank.get() as usize);
    debug_assert_eq!(full.len(), rows * cols, "source buffer vs its shape");
    match shard {
        SourceShard::Whole => full.to_vec(),
        SourceShard::Partial if r == 0 => full.to_vec(),
        SourceShard::Partial => vec![E::ZERO; full.len()],
        SourceShard::Rows => {
            let lr = rows / w;
            full[r * lr * cols..(r + 1) * lr * cols].to_vec()
        }
        SourceShard::Cols => {
            let lc = cols / w;
            (0..rows)
                .flat_map(|i| {
                    full[i * cols + r * lc..i * cols + (r + 1) * lc]
                        .iter()
                        .copied()
                })
                .collect()
        }
        SourceShard::HeadRows { heads } => {
            let h = heads.get() as usize;
            let lh = h / w;
            (0..rows / h)
                .flat_map(|t| {
                    let first = t * h + r * lh;
                    full[first * cols..(first + lh) * cols].iter().copied()
                })
                .collect()
        }
        SourceShard::ColBlocks { block } => {
            let b = block.get() as usize;
            (0..rows)
                .flat_map(|i| {
                    (r * b..(r + 1) * b).map(move |c| {
                        if c < cols {
                            full[i * cols + c]
                        } else {
                            E::ZERO
                        }
                    })
                })
                .collect()
        }
        SourceShard::RowBlocks { block } => {
            let b = block.get() as usize;
            (r * b..(r + 1) * b)
                .flat_map(|i| {
                    (0..cols).map(move |c| {
                        if i < rows {
                            full[i * cols + c]
                        } else {
                            E::ZERO
                        }
                    })
                })
                .collect()
        }
        SourceShard::GroupRowBlocks { groups, block } => {
            let (g, b) = (groups.get() as usize, block.get() as usize);
            let gr = rows / g;
            (0..g)
                .flat_map(|grp| {
                    (r * b..(r + 1) * b).flat_map(move |i| {
                        (0..cols).map(move |c| {
                            if i < gr {
                                full[(grp * gr + i) * cols + c]
                            } else {
                                E::ZERO
                            }
                        })
                    })
                })
                .collect()
        }
        SourceShard::SharedCols { blocks } => {
            let lc = cols / blocks.get() as usize;
            let c0 = shared_block(r, w, blocks.get() as usize) * lc;
            (0..rows)
                .flat_map(|i| full[i * cols + c0..i * cols + c0 + lc].iter().copied())
                .collect()
        }
        SourceShard::SharedRows { blocks } => {
            let lr = rows / blocks.get() as usize;
            let r0 = shared_block(r, w, blocks.get() as usize) * lr;
            full[r0 * cols..(r0 + lr) * cols].to_vec()
        }
    }
}

/// ⭐ THE SLICE LAW FOR EVERY RANK AT ONCE, cut in ONE pass over `full` in SOURCE
/// ORDER: `out[r]` is exactly `slice_source(full, shape, shard, Rank::of::<r>())`
/// (pinned by test, for every law and world), but each source element is READ exactly
/// once however wide the world is. The per-rank cuts each walk the whole source, so
/// `W` of them at once re-read every source page `W` times — a sharded boot's weight
/// cut over a file-backed checkpoint measured at tp/8 as 8 concurrent strided walks
/// over the same pages, the weights window's whole residual. Here one walk in source
/// order feeds every rank's output buffer: for a `Cols` cut each row's bytes are read
/// left to right once, each rank's contiguous block appended to its own buffer; the
/// block laws are the same walk with their zero tails written, not read.
pub fn slice_source_all_ranks<E: SliceElement, T: World>(
    full: &[E],
    shape: SourceShape,
    shard: SourceShard,
) -> Vec<Vec<E>> {
    let (rows, cols) = (shape.rows.len() as usize, shape.cols.len() as usize);
    let w = T::RANKS as usize;
    debug_assert_eq!(full.len(), rows * cols, "source buffer vs its shape");
    let mut out = vec![Vec::new(); w];
    match shard {
        SourceShard::Whole => out.iter_mut().for_each(|v| *v = full.to_vec()),
        SourceShard::Partial => {
            out[0] = full.to_vec();
            for v in &mut out[1..] {
                *v = vec![E::ZERO; full.len()];
            }
        }
        // Contiguous row blocks: each rank's share is one range of the source.
        SourceShard::Rows => {
            let lr = rows / w * cols;
            for (r, v) in out.iter_mut().enumerate() {
                *v = full[r * lr..(r + 1) * lr].to_vec();
            }
        }
        // One row at a time, each rank's contiguous column block in rank order.
        SourceShard::Cols => {
            let lc = cols / w;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(rows * lc));
            for i in 0..rows {
                let row = &full[i * cols..(i + 1) * cols];
                for (r, v) in out.iter_mut().enumerate() {
                    v.extend_from_slice(&row[r * lc..(r + 1) * lc]);
                }
            }
        }
        // One token's head rows at a time, each rank's head block in rank order.
        SourceShard::HeadRows { heads } => {
            let h = heads.get() as usize;
            let lh = h / w;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(rows * cols / w));
            for t in 0..rows / h {
                for (r, v) in out.iter_mut().enumerate() {
                    let first = t * h + r * lh;
                    v.extend_from_slice(&full[first * cols..(first + lh) * cols]);
                }
            }
        }
        SourceShard::ColBlocks { block } => {
            let b = block.get() as usize;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(rows * b));
            for i in 0..rows {
                let row = &full[i * cols..(i + 1) * cols];
                for (r, v) in out.iter_mut().enumerate() {
                    // Rank r's block `[r·b, (r+1)·b)`, its tail past the width ZERO — the
                    // block laws' own zero is WRITTEN, never read out of the source.
                    let start = r * b;
                    let real = cols.saturating_sub(start).min(b);
                    if real > 0 {
                        v.extend_from_slice(&row[start..start + real]);
                    }
                    v.resize(v.len() + b - real, E::ZERO);
                }
            }
        }
        SourceShard::RowBlocks { block } => {
            let b = block.get() as usize;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(b * cols));
            for (r, v) in out.iter_mut().enumerate() {
                for i in r * b..(r + 1) * b {
                    if i < rows {
                        v.extend_from_slice(&full[i * cols..(i + 1) * cols]);
                    } else {
                        v.resize(v.len() + cols, E::ZERO);
                    }
                }
            }
        }
        // One group at a time, each rank's row block of it in rank order.
        SourceShard::GroupRowBlocks { groups, block } => {
            let (g, b) = (groups.get() as usize, block.get() as usize);
            let gr = rows / g;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(g * b * cols));
            for grp in 0..g {
                let group = &full[grp * gr * cols..(grp + 1) * gr * cols];
                for (r, v) in out.iter_mut().enumerate() {
                    let start = r * b;
                    let real = gr.saturating_sub(start).min(b);
                    if real > 0 {
                        v.extend_from_slice(&group[start * cols..(start + real) * cols]);
                    }
                    v.resize(v.len() + (b - real) * cols, E::ZERO);
                }
            }
        }
        // One row at a time, each rank its shared column block.
        SourceShard::SharedCols { blocks } => {
            let lc = cols / blocks.get() as usize;
            out.iter_mut()
                .for_each(|v| *v = Vec::with_capacity(rows * lc));
            for i in 0..rows {
                let row = &full[i * cols..(i + 1) * cols];
                for (r, v) in out.iter_mut().enumerate() {
                    let c0 = shared_block(r, w, blocks.get() as usize) * lc;
                    v.extend_from_slice(&row[c0..c0 + lc]);
                }
            }
        }
        // Each rank its shared row block: one range of the source.
        SourceShard::SharedRows { blocks } => {
            let lr = rows / blocks.get() as usize * cols;
            for (r, v) in out.iter_mut().enumerate() {
                let r0 = shared_block(r, w, blocks.get() as usize);
                *v = full[r0 * lr..(r0 + 1) * lr].to_vec();
            }
        }
    }
    out
}

/// ⭐ WHAT A COLLECTIVE MEANS — its value on every rank, given every rank's buffers in ABSOLUTE
/// RANK ORDER (`ranks[r]` is rank `r`'s). An [`SubOp::AllReduce`] is the PAIRWISE TREE sum of its
/// operand (spyre-comms' `AllReduce_PairwisePow2`): in round `i` every rank adds its partner's
/// running sum ([`scratchy_tp_world::pairwise_partner`]) to its own, so after `log2(W)` rounds every
/// rank holds the same tree, `((x0 + x1) + (x2 + x3)) + …`; an [`SubOp::AllGather`] concatenates
/// their column blocks in rank order. The one law [`eval_ranks`] and any lockstep reference over a
/// rank's own buffers read.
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
        SubOp::AllReduce => {
            let mut sums: Vec<Vec<f32>> = ranks
                .iter()
                .map(|b| gather(&node.inputs[0], graph, b).0)
                .collect();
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
            sums.swap_remove(0)
        }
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

/// Evaluate a sharded forward's local graph on every rank IN LOCKSTEP — the host reference for
/// what the collectives mean. `sources(r)` is rank `r`'s source buffers (already sliced). Every
/// non-collective node runs per rank through [`crate::subtile_ir::eval_node`]; an
/// [`SubOp::AllReduce`] sums its operand over ranks as the pairwise tree and an
/// [`SubOp::AllGather`] concatenates column blocks in rank order ([`eval_collective`]), and both
/// write the same bytes to every rank. Returns every rank's buffers, `[rank]`.
pub fn eval_ranks<F: RopeForm, T: World>(
    graph: &SubtileIR<F>,
    scale_site: crate::subtile_ir::AttnScaleSite,
    sources: impl Fn(Rank<T>) -> Vec<Vec<f32>>,
) -> Vec<Vec<Vec<f32>>> {
    use crate::subtile_ir::{eval_node, scatter};
    let w = T::RANKS as usize;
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
            SubOp::AllReduce | SubOp::AllGather { .. } => {
                let ranks: Vec<&[Vec<f32>]> = bufs.iter().map(|b| b.as_slice()).collect();
                vec![eval_collective(node, graph, &ranks); w]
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
    use crate::fixtures::one_layer_input;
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
        let sf = shard::<TpWorld<1>>(&input, SplitGranule::of::<64>(), &[]).unwrap();
        assert!(sf.collectives.is_empty());
        assert!(sf.sources.iter().all(|s| *s == SourceShard::Whole));
        assert_eq!(sf.local.ops.len(), input.ops.len());
        assert_eq!(format!("{:?}", sf.local), format!("{input:?}"));
    }

    /// ⭐ MEGATRON, DERIVED. Nothing told the analysis which projection is which: q/k/v and
    /// gate/up come out column-split, o/down row-split, the KV caches head-split, the norms
    /// replicated — and exactly ONE collective per sublayer, an all-reduce, lands on each
    /// residual add's partial operand.
    #[test]
    fn a_decode_layer_shards_as_megatron_from_the_dataflow_alone() {
        let input = one_layer_input();
        let sf = shard::<TpWorld<4>>(&input, SplitGranule::of::<64>(), &[]).unwrap();
        use SourceShard::*;
        // Sources: x, rms0, q, k, v, cos, sin, kc, vc, o, rms1, gate, up, down.
        assert_eq!(
            sf.sources,
            vec![
                Whole, Whole, Cols, Cols, Cols, Whole, Whole, Cols, Cols, Rows, Whole, Cols, Cols,
                Rows
            ]
        );
        assert_eq!(
            kinds(&sf),
            vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce]
        );
        // Each all-reduce reads a K-split projection and feeds a residual add.
        for c in &sf.collectives {
            let InputRef::Op(reads) = c.reads else {
                panic!("an all-reduce reading a source in a forward that gathers no row")
            };
            assert!(matches!(sf.local.ops[reads].op, SubOp::MatmulTile { .. }));
            let feeds_add = sf.local.ops.iter().any(|o| {
                matches!(o.op, SubOp::Elementwise(crate::subtile_ir::EwKind::Add))
                    && o.inputs.contains(&InputRef::Op(c.op))
            });
            assert!(
                feeds_add,
                "an all-reduce at {} that no residual add reads",
                c.op
            );
        }
        assert_eq!(sf.placements[input.result], Placement::Whole);
    }

    /// A tensor-parallel forward computes the same function: every rank's result equals the
    /// unsharded forward's, to f32 reassociation — and every rank's result is BIT-IDENTICAL to
    /// every other's, because the all-reduce sums the same pairwise tree everywhere.
    fn sharded_equals_unsharded<T: World>() {
        let input = one_layer_input();
        let full = sources_of(&input);
        let reference = {
            let g = lower_region(&input, NB);
            let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
            let bufs = eval_dag(&g, &refs);
            bufs[g.result.index()].clone()
        };
        let sf = shard::<T>(&input, SplitGranule::of::<64>(), &[]).unwrap();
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
        assert!(worst < 1e-4, "sharded result off by {worst}");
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

    /// Sixteen ranks over 8 kv heads SHARE them: each pair of ranks holds the one kv head its query
    /// heads read ([`Axis::SharedCols`]) — the k/v projections and the caches cut into 8 shared
    /// blocks — so attention stays head-local with no gather, and the forward is the unsharded one.
    #[test]
    fn kv_heads_fewer_than_the_ranks_are_shared_not_gathered() {
        let input = one_layer_input();
        let sf = shard::<TpWorld<16>>(&input, SplitGranule::of::<1>(), &[]).unwrap();
        assert!(!kinds(&sf).contains(&CollectiveKind::AllGather), "no gather");
        let shared = SourceShard::SharedCols {
            blocks: NonZeroU32::new(8).expect("8"),
        };
        // Sources 3, 4 are the k/v weights and 7, 8 their caches.
        for s in [3, 4, 7, 8] {
            assert_eq!(sf.sources[s], shared, "source {s}");
        }
        assert_eq!(sf.sources[2], SourceShard::Cols, "the query heads split 16 ways");
        sharded_equals_unsharded_at::<TpWorld<16>>(&input, SplitGranule::of::<1>());
    }

    /// Twenty-four query heads over sixteen ranks do not split: attention is replicated instead
    /// (its q/k/v gathered), and the forward is still the unsharded one. An unsplittable op costs
    /// collectives, never correctness.
    #[test]
    fn an_unsplittable_attention_is_replicated_not_refused() {
        let input = crate::fixtures::one_layer_input_shaped(24 * 64, 512, 8192, 64);
        let sf = shard::<TpWorld<16>>(&input, SplitGranule::of::<1>(), &[]).unwrap();
        assert!(kinds(&sf).contains(&CollectiveKind::AllGather));
        sharded_equals_unsharded_at::<TpWorld<16>>(&input, SplitGranule::of::<1>());
    }

    fn sharded_equals_unsharded_at<T: World>(input: &LoweringInput, g: SplitGranule) {
        let full = sources_of(input);
        let gr = lower_region(input, NB);
        let refs: Vec<&[f32]> = full.iter().map(|v| v.as_slice()).collect();
        let reference = eval_dag(&gr, &refs)[gr.result.index()].clone();
        let sf = shard::<T>(input, g, &[]).unwrap();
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
        assert!(worst < 1e-4, "sharded result off by {worst}");
    }

    /// The handoff's op-parallel facts follow their ops: at one rank the handoff comes back as it
    /// went in; at two, each original op's tile lands on the op that now computes it, and each
    /// inserted collective realizes no tile and belongs to no expansion.
    #[test]
    fn the_handoff_facts_follow_their_ops() {
        use crate::fixtures::front_end_lowered;
        let lowered = front_end_lowered(one_layer_input());
        let (one, _) =
            shard_lowered::<TpWorld<1>, _>(&lowered, SplitGranule::of::<64>(), &[]).unwrap();
        assert_eq!(format!("{one:?}"), format!("{lowered:?}"));

        let (two, sf) =
            shard_lowered::<TpWorld<2>, _>(&lowered, SplitGranule::of::<64>(), &[]).unwrap();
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
            shard::<TpWorld<2>>(&input, SplitGranule::of::<64>(), &[]),
            Err(ShardRefusal::StatedCollective { .. })
        ));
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
                weight: GemmWeight::Dense,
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
    /// K-split projection: one all-reduce of the input row, the projection's all-gather at the
    /// result, and the table cut ONCE, by columns, for both readers.
    #[test]
    fn a_row_gathered_from_a_split_table_is_reduced_where_it_is_first_read_whole() {
        type W = TpWorld<2>;
        let (input, gather) = tied_head_input(1024);
        let sf = shard::<W>(&input, SplitGranule::of::<64>(), &[gather]).unwrap();
        assert_eq!(sf.gathered, vec![gather]);
        assert_eq!(sf.sources[gather.row], SourceShard::Partial);
        assert_eq!(sf.sources[gather.table], SourceShard::Cols);
        let first = sf.collectives[0];
        assert_eq!(
            (first.kind, first.reads),
            (CollectiveKind::AllReduce, InputRef::Ext(gather.row))
        );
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
        let sf = shard::<TpWorld<1>>(&input, SplitGranule::of::<64>(), &[gather]).unwrap();
        assert!(sf.gathered.is_empty() && sf.collectives.is_empty());
        assert_eq!(format!("{:?}", sf.local), format!("{input:?}"));
    }

    /// A table that does not split leaves its row whole on every rank: nothing to reduce.
    #[test]
    fn a_row_gathered_from_a_whole_table_stays_whole() {
        // One 64-column granule covers the whole vocabulary: no block law splits it.
        let (input, gather) = tied_head_input(64);
        let sf = shard::<TpWorld<2>>(&input, SplitGranule::of::<64>(), &[gather]).unwrap();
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
            shard::<TpWorld<2>>(&input, SplitGranule::of::<64>(), &[bad]).unwrap_err(),
            ShardRefusal::MalformedGather { gather: bad }
        );
    }

    /// ⭐ THE CHAINED HEAD OVER THE SPLIT TABLE, END TO END. The two-rank forward is lowered and
    /// the chain minted onto it exactly as onto a one-rank decode: the gather reads this rank's
    /// column block of the table (the projection's own), the analysis's all-reduce is its rows'
    /// one reader, and the block the mint reports is the rank's columns. Each rank then stages its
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
        let sf = shard::<W>(&input, SplitGranule::of::<64>(), &[gather]).unwrap();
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
            .map(|n| matches!(n.op, SubOp::AllReduce))
            .collect();
        assert_eq!(
            readers,
            vec![true],
            "the gathered rows' one reader is the analysis's all-reduce"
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
        let sf = shard::<W>(&input, g, &[]).unwrap();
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

    /// A routed fp8 expert bank 96 wide at two ranks of 64-element granules: its intermediate
    /// axis pads to a 64 block — gate/up (and their per-row scales) by each expert's row block,
    /// down by its column block, down's per-`hidden` scale whole — the routing reads whole
    /// operands, the local node runs at the block, and its partial output is all-reduced before
    /// the residual add reads it.
    #[test]
    fn an_expert_bank_splits_each_experts_intermediate_axis() {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{
            EwKind, ExpertBody, ExpertBundle, GatedAct, MoeBank, MoeExperts, MoeOperand,
            MoeRoute, NumExperts, RouterBundle, SharedExpertBound, TopK,
        };
        type W = TpWorld<2>;
        let (m, h, e, k, i) = (3u32, 64u32, 4u32, 2u32, 96u32);
        let nz = |n| NonZeroU32::new(n).expect("non-zero");
        let bank = MoeBank {
            experts: NumExperts::new(nz(e)),
            k: TopK::new(nz(k)),
            top_k: Extent::lit(k),
            inter: Extent::lit(i),
            hidden: Extent::lit(h),
            weight: ExpertWeight::Fp8Dynamic,
            bundle: ExpertBundle::SwitchGlu,
            body: ExpertBody::Gated(GatedAct::Gelu),
            shared: SharedExpertBound(None),
        };
        let lit = SourceShape::lit;
        let sources = vec![
            lit(m, h),
            lit(h, e),
            lit(1, e),
            lit(e * i, h),
            lit(e * i, 1),
            lit(e * i, h),
            lit(e * i, 1),
            lit(e * h, i),
            lit(e * h, 1),
        ];
        let router = RouterBundle::Gemma;
        let moe = SubOp::Moe {
            experts: MoeExperts::new(bank, |a, b| Extent::lit(a.len() * b.len())),
            route: MoeRoute::SoftmaxOfTopK {
                logit_scale: 0.125,
                router,
            },
        };
        let bank_of = |proj| {
            let (w, s) = MoeOperand::bank(proj);
            (InputRef::Ext(w), InputRef::Ext(s))
        };
        let ops = vec![
            OpDesc::literal(
                SubOp::RouterLogits {
                    experts: NumExperts::new(nz(e)),
                    router,
                },
                m,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            ),
            OpDesc::literal(
                moe,
                m,
                MoeOperand::inputs(InputRef::Ext(0), InputRef::Op(0), InputRef::Ext(2), bank_of),
            ),
            OpDesc::literal(
                SubOp::Elementwise(EwKind::Add),
                m,
                vec![InputRef::Op(1), InputRef::Ext(0)],
            ),
        ];
        let input = LoweringInput {
            sources,
            dims: crate::extent::Dims::default(),
            ops,
            result: 2,
            exported: None,
        };
        let sf = shard::<W>(&input, SplitGranule::of::<64>(), &[]).unwrap();
        let (groups, block) = (nz(e), nz(64));
        let rows = SourceShard::GroupRowBlocks { groups, block };
        assert_eq!(
            sf.sources,
            [
                SourceShard::Whole,
                SourceShard::Whole,
                SourceShard::Whole,
                rows,
                rows,
                rows,
                rows,
                SourceShard::ColBlocks { block },
                SourceShard::Whole,
            ]
        );
        let local = &sf.local.ops[sf.op_map[1]];
        let SubOp::Moe { experts, .. } = local.op else {
            panic!("the bank stays one node: {:?}", local.op)
        };
        assert_eq!(experts.bank.inter.len(), 64, "the node runs at its rank's block");
        let add = &sf.local.ops[sf.op_map[2]];
        let InputRef::Op(reduced) = add.inputs[0] else {
            panic!("the add reads an op")
        };
        assert!(
            matches!(sf.local.ops[reduced].op, SubOp::AllReduce),
            "the partial output is all-reduced before the add: {:?}",
            sf.local.ops[reduced].op
        );
        assert_eq!(
            sf.sources[3].local_shape::<W>(input.sources[3], &mut crate::extent::Dims::default()),
            SourceShape::lit(e * 64, h),
            "a rank holds every expert's block"
        );
    }

    /// An MLP 500 wide does not split into whole granules: it PADS. Gate and up take the padded
    /// block of their columns (256 a rank, the last 12 zero), the activation carries the padded
    /// split, and down contracts each rank's padded block against its weight's same rows — zeros
    /// past the real height — so the padded columns add nothing, and the forward is the
    /// unsharded one.
    #[test]
    fn an_uneven_width_inside_the_forward_pads_and_contracts_its_padding_away() {
        type W = TpWorld<2>;
        let input = crate::fixtures::one_layer_input_shaped(256, 128, 500, 64);
        let g = SplitGranule::of::<64>();
        let sf = shard::<W>(&input, g, &[]).unwrap();
        let block = NonZeroU32::new(256).expect("256");
        // Sources 11 and 12 are gate and up, 13 down.
        assert_eq!(sf.sources[11], SourceShard::ColBlocks { block });
        assert_eq!(sf.sources[12], SourceShard::ColBlocks { block });
        assert_eq!(sf.sources[13], SourceShard::RowBlocks { block });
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

    /// ⭐ THE ALL-RANKS CUT IS THE PER-RANK CUT, for every rank, over every law and world —
    /// the one-pass scatter cut may change HOW the bytes are read, never WHICH bytes each
    /// rank holds. Shapes cover every law's arithmetic: even splits, a head split that
    /// divides, and both padded block laws with a zero tail past the source.
    #[test]
    fn the_all_ranks_cut_is_the_per_rank_cut_for_every_rank() {
        let laws = [
            SourceShard::Whole,
            SourceShard::Partial,
            SourceShard::Rows,
            SourceShard::Cols,
            SourceShard::HeadRows {
                heads: NonZeroU32::new(4).unwrap(),
            },
            SourceShard::ColBlocks {
                block: NonZeroU32::new(3).unwrap(),
            },
            SourceShard::RowBlocks {
                block: NonZeroU32::new(3).unwrap(),
            },
            // Two groups (3 rows each of a 6-row source, 4 of an 8-row one) at block 2: a
            // group's last rank block runs past it, and at four ranks whole blocks are zero.
            SourceShard::GroupRowBlocks {
                groups: NonZeroU32::new(2).unwrap(),
                block: NonZeroU32::new(2).unwrap(),
            },
        ];
        // [rows, cols]: 6 rows of 8 columns (even splits at 2 and 4, 4 heads of 2 rows),
        // and both padded-block orientations ([5, 8] / [8, 5], block 3) so the last
        // rank's block runs past the source.
        let cases = [
            (SourceShape::lit(6, 8), 2),
            (SourceShape::lit(6, 8), 4),
            (SourceShape::lit(5, 8), 2),
            (SourceShape::lit(8, 5), 4),
        ];
        for (shape, w) in cases {
            for law in laws {
                let full = fill(
                    (shape.rows.len() * shape.cols.len()) as usize,
                    shape.cols.len() * 7 + w,
                );
                macro_rules! check {
                    ($t:ty) => {{
                        let all = slice_source_all_ranks::<f32, $t>(&full, shape, law);
                        assert_eq!(all.len() as u32, <$t as World>::RANKS);
                        for r in ranks::<$t>() {
                            assert_eq!(
                                all[r.get() as usize],
                                slice_source(&full, shape, law, r),
                                "{law:?} at {:?} × {} ranks: rank {}'s share differs",
                                shape,
                                <$t as World>::RANKS,
                                r.get()
                            );
                        }
                    }};
                }
                match w {
                    2 => check!(TpWorld<2>),
                    4 => check!(TpWorld<4>),
                    _ => unreachable!(),
                }
            }
        }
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
                        weight: crate::lower::GemmWeight::Dense,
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
        let sf = shard::<T>(input, SplitGranule::of::<64>(), &[]).unwrap();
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
    fn per_head_v_norm_input() -> LoweringInput {
        let (h, kv, hd) = (2048, 512, 64);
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
        let input = per_head_v_norm_input();
        // At tp4 a rank holds 2 of the 8 KV heads; at tp8 exactly one, so a norm wider than a
        // head could not keep the split there.
        fn placed<T: World>(input: &LoweringInput) {
            let sf = shard::<T>(input, SplitGranule::of::<64>(), &[]).unwrap();
            assert_eq!(
                kinds(&sf),
                vec![CollectiveKind::AllReduce, CollectiveKind::AllReduce],
                "tp{}",
                T::RANKS
            );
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
        placed::<TpWorld<4>>(&input);
        placed::<TpWorld<8>>(&input);
        sharded_equals_unsharded_at::<TpWorld<2>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<4>>(&input, SplitGranule::of::<64>());
        sharded_equals_unsharded_at::<TpWorld<8>>(&input, SplitGranule::of::<64>());
    }
}
