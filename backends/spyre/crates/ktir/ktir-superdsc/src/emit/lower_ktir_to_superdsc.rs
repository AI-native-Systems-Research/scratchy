// SPDX-License-Identifier: Apache-2.0
//! KTIR → SuperDSC — **`ibm/main`'s `lower_*_node` bodies, with exactly one thing changed: their
//! input door.**
//!
//! ⛔⛔⛔ NOTHING HERE IS A GENERIC OP WALK, AND THAT IS THE WHOLE POINT. A walk that mapped each
//! `arith.*`/`math.*`/`linalg.*` op to an `OpFunc` lived here and was deleted: KTIR names ops at a
//! grain this device does not have descriptors for, so the walk kept asking the dxp scheduler for
//! shapes it refuses — a `linalg.transpose` of a per-step `[1, 64]` key became a restickify whose
//! stick extent is 1, which is not a whole multiple of the 64-element SEN169_FP16 stick. main's
//! attention never transposes a `[1, 64]` key: its Kᵀ is a whole-page re-transpose. The mapping
//! authority is main's bodies, not a per-op table.
//!
//! ⛔ AND NOTHING HERE SERIALIZES ANYTHING. These bodies build SuperDSC as VALUES through the SAME
//! proven builders the SubtileIR path used — `pw1`/`pw2`/`assemble_matmul`/`assemble_rmsnorm`/
//! `assemble_attn` — and everything after that is main's mechanism, unchanged: `render_dxp_input`
//! renders, `launch_index` partitions, and the `superdsc_bake` queue stages, seals and compiles.
//!
//! ⭐ THE DOOR. Each body took a `&SubtileNode` and read its output tensor, its input regions and its
//! op attributes off it. It now takes the node's KTIR program, where all of that is already carried:
//!
//!   * `KtirNode::args[i]` is the SubtileIR tensor the `i`-th parameter points at — that field's own
//!     doc says "the pairing is CARRIED, not re-derived" — and `crate::place::act_name(tid)` is the
//!     operand-name spelling every proven builder and `BundleLayout` agree on, i.e. exactly what
//!     `ds_name` gave the SubtileIR path;
//!   * a parameter's `ktdp.construct_memory_view` states the buffer's `[rows, cols]` and its
//!     `ktdp.construct_access_tile` states the window taken of it — together, the `TensorRegion`;
//!   * a model constant (a ScalarMul scale, an rmsnorm eps, the attention multiplier) arrives as a
//!     parameter at its RESERVED tid, so its registry index is recovered by inverting
//!     `scalarmul_scale_tid` rather than by a value lookup;
//!   * the node KIND is the program's own name, written by the producer (`matmul_s2`, `rmsnorm_s1`,
//!     `attn_s7`, …). Reading that name is not recognition.
//!
//! ⭐ [`super::ktir_matmul_fp8`] IS THIS PATTERN ALREADY DONE — main's `lower_matmul_node` arity-3
//! branch, unchanged, reached from facts the KTIR states — and the fp8 arm below calls it.

use super::padded::{Buf, PadAxes, Padded};
use super::{
    ConvertBand, ConvertBandSide, EmittedOp, In, assemble_convert, assemble_convert_band,
    assemble_pointwise_broadcast_off, bmm_site, check_pointwise_cols, check_pointwise_cols_df,
    emit_sdsc_tiled, flat_rows, op_func_from_str, pointwise_chunk_out_offset, pw1, pw2, rb, rb_df,
    rbo,
};
use crate::extent::Extent;
use crate::ir::bridge::tiled_op_sdsc_op::reduce::{
    ReduceAccumLeg, ReduceDataLeg, ReduceDivision, ReduceGeometry, ReduceSplit,
    assemble_reduce_split, partial_accum_handle, reduce_data_handle,
};
use crate::ir::bridge::tiled_op_sdsc_op::{
    assemble_matmul_off, assemble_matmul_seeded, assemble_matmul_windowed,
};
use crate::ir::bridge::tiled_op_sdsc_op::{
    assemble_pointwise_broadcast_off_from_tile, assemble_pointwise_seeded_from_tile,
    assemble_rmsnorm, assemble_rmsnorm_unit, assemble_tanhsoftcap,
};
use crate::ir::island::tile_op::{TileOp, TileOpKind};
use crate::ktir_node::{Elementwise, KtirNode};
use crate::place::{PlaceId, SynthRole};
use crate::placement::{BundleLayout, syn};
use crate::reserved_tids::{LAST_HIDDEN_TID, scalarmul_scale_tid};
use crate::sdsc_abstract::{KernelTag, Stk};
use crate::sdsc_abstract::{MatK, MatM, MatN};
use crate::superdsc_opspec::{
    DataFormat, Df, Fp8, Fp16, Fp32, ItDim, SdscFoldSet, SenUint32, StickExtent,
};
use crate::work::{CoreSplit, DeviceWidth, FP16_ELEMS_PER_STICK};
use ktir_core::affine::AffineExpr;
use ktir_core::attrkey::AttrKey;
use ktir_core::ddl_binds::DeviceOp;
use ktir_core::ir::{Attr, IRFunction, Operation, Ssa};
use ktir_core::opkind::OpKind;

#[derive(Debug)]
pub struct Error {
    pub message: String,
}

pub fn err<T>(message: String) -> Result<T, Error> {
    Err(Error { message })
}

impl From<crate::superdsc_error::SuperDscError> for Error {
    fn from(e: crate::superdsc_error::SuperDscError) -> Self {
        Error { message: e.0 }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE DOOR — a `TensorRegion`, recovered from the program that states it.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The SubtileIR `TensorRegion` one KTIR parameter carries: the tensor it points at, the whole
/// buffer's `[rows, cols]`, and the window this program takes of it.
///
/// ⛔ EVERY FIELD IS READ OUT OF THE PROGRAM, none is threaded in beside it. `tid` comes from
/// [`KtirNode::args`], the buffer extent from the parameter's `ktdp.construct_memory_view` `Shape`,
/// and the window from the `ktdp.construct_access_tile` built over that view — its `Shape` is the
/// extent and its two index operands are the corner, which is where a column-chunked node's
/// `region.cols.start` lives.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    /// The SubtileIR tensor id — `crate::place::act_name(tid)` is its operand name.
    pub tid: u32,
    /// The buffer's own declared `[rows, cols]` extent — the parameter's
    /// `ktdp.construct_memory_view` `Shape`.
    ///
    /// ⭐ NOT ALWAYS THE TENSOR'S SHAPE, AND THAT IS THE POINT. The rope program views `x` as
    /// `[rows·heads, hd]`, so this states the HEAD DIM directly.
    ///
    /// ⛔ `v_rows` USED TO BE DROPPED, AND THAT COST THE FIRST GENERATED TOKEN. The prefill lm-head
    /// tail's extraction addresses `hidden[mq, hidden]` as the tall-narrow `[(hidden/64)·mq, 64]` it
    /// physically is, and the row it copies is `j·mq + row` — so `mq` is a term of the ADDRESS, not
    /// decoration. Recovering it as `r_start + 1` from the SSOT identity `selector_lastrow_col(m) =
    /// m - 1` would be an inference; the view states it, so it is read.
    pub v_rows: Extent,
    pub v_cols: Extent,
    /// The window the program takes of the buffer (the access tile's corner + `Shape`). Equal to the
    /// whole view when the program reads all of it.
    ///
    /// ⛔⛔⛔ `r_start` USED TO BE DISCARDED INTO `_r_start`, AND THAT WAS THE DEFECT. The mq>1
    /// prefill lm-head tail states its row in the KTIR — the matmul puts
    /// `selector_lastrow_col(mq)` on its activation access tile as an `arith.constant` — and this
    /// walk threw it away, so `matmul` built `rb(&a.name(), m, k)` at the BUFFER BASE and the
    /// vocab-wide tail read the wrong `hidden` bytes. MEASURED, granite-3.1-2b fp8, prompt `hi`
    /// (14 tokens on the m=15 rung): first generated token `yun` where main gives `Hello`, then a
    /// perfectly fluent continuation — and still wrong on `hi there`, which fills the rung EXACTLY
    /// (`m_used=15 prefill_m=15`), so it was never the zero-padded row it looked like.
    ///
    /// Every emitter here addresses the buffer BASE (`rb(name, rows, cols)` takes no offset — which
    /// is precisely why main MATERIALIZES the row, see [`lmlast`]). So a nonzero `r_start` reaching
    /// one is a fact the descriptor cannot carry, and the emitters below REFUSE it by name rather
    /// than silently addressing row 0.
    pub r_start: u32,
    pub c_start: u32,
    pub r_len: Extent,
    pub c_len: Extent,
    /// The row span EVERY access tile over this view covers, as `(first row, one past the last)` —
    /// `(0, r_len)` for a program that takes one window, `(0, m)` for one that ROW-BLOCKS its region
    /// into `ceil(m / blk)` windows. See [`node_rows`], which is the only reader: a body whose
    /// descriptor spans the whole node needs to know the blocks tile the node, and `r_len` above is
    /// block 0's height alone.
    pub r_cover: (u32, u32),
    /// The COLUMN span every access tile over this view covers — `r_cover`'s twin. The reshape door
    /// is the reader: a re-laying copy is stated as one `[1, 64]` tile per stick (the `lmlast`
    /// mechanism, which the splice's kernel mirrors), so its FIRST tile is a stick and `c_len`
    /// understates the buffer by the stick count — the COVERS are the form-independent statement of
    /// "the program takes the whole view on this axis", and a chunked window (`(8192, 12800)` of a
    /// 12800-wide view) answers differently than a whole one.
    pub c_cover: (u32, u32),
    /// This parameter is the program's OUTPUT — a `ktdp.store` writes through its view.
    ///
    /// ⛔ NOT "THE LAST PARAMETER". Parameters are minted in FIRST-USE order, and a model constant
    /// first used after the output's view (a matmul's zero seed, read by `splat_zero` only once the
    /// contraction is built) lands after it. The store is what says which buffer is written.
    pub is_out: bool,
    /// The element type this parameter's view states — the IR's own type of the buffer, which
    /// every lowering reads its operand's format from. `F16` where the view states none.
    pub elem: ktir_core::dtypes::DType,
    /// ⭐⭐⭐ THE FLUSH ROW BAND a per-core uniform row corner states — `None` for every
    /// ordinary region. See [`RowBand`]: the launch's own tiles tile this region's rows
    /// flush, so a swept op over it must hold the BAND's height, not one core's tile —
    /// and the band is typed (constructed only by the whole-function door's uniform-row
    /// arm) precisely so that no other site can claim it.
    pub band: Option<RowBand>,
}

/// ⭐⭐⭐ THE FLUSH ROW BAND — `positions` cores each computing `stride` rows, flush.
///
/// A per-core uniform row corner (`stride·core_id + base`, the form
/// `uniform_corners` recognizes) resolves its region as the BAND
/// `[base, base + positions·stride)`: the launch's own tiles tile it flush, and the
/// WORK DIVISION carries each core's rows, so the corner is redundant with the
/// division. The band can therefore EQUAL THE WHOLE VIEW (`base 0`, band == view)
/// and still be a band — shape-identical to a whole-view read, which is exactly why
/// it is a TYPED fact and not a shape test: the mint of an op whose per-row operand
/// is a `[1, ·]` tile cornered at `pid` must mint at the BAND's height (`[B, ·]`), and
/// no extent comparison can tell that `[1, ·]`-per-core from an ordinary one-tile read.
///
/// ⛔ CONSTRUCTED ONLY BY [`crate::emit::whole_function::windowed_region`]'s uniform
/// row arm — private fields, one `pub(crate)` constructor named for that arm — so no
/// other code in any crate can state a band a program did not. Rope is the
/// card-proven instance (32 positions × 32-row tiles over 1024 rows); the batched
/// sampler is the flush band (`pid`-cornered `[1, ·]` tiles over `B` rows).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowBand {
    /// Rows per core — the tile's own row height (the arm requires stride == `tr`).
    stride: u32,
    /// The launch's position count (`grid.x · grid.y · grid.z`).
    positions: u32,
}

impl RowBand {
    /// The band a launch's own tiles tile flush: `positions` tiles of `stride` rows.
    /// `pub(crate)`: only the whole-function door's uniform-row arm may state one.
    pub(crate) fn flush(stride: u32, positions: u32) -> Self {
        Self { stride, positions }
    }

    /// The band's height — `positions · stride`, the rows a swept op over it must hold.
    pub fn height(&self) -> u32 {
        self.stride * self.positions
    }
}

impl Region {
    /// The whole `[rows, cols]` view of buffer `tid`: one window, at the origin, covering it.
    pub fn whole(tid: u32, [rows, cols]: [Extent; 2], is_out: bool) -> Region {
        Region {
            tid,
            v_rows: rows,
            v_cols: cols,
            r_start: 0,
            c_start: 0,
            r_len: rows,
            c_len: cols,
            r_cover: (0, rows.get()),
            c_cover: (0, cols.get()),
            is_out,
            elem: ktir_core::dtypes::DType::F16,
            band: None,
        }
    }

    /// The operand name — the spelling `ds_name` produced for the SubtileIR path.
    pub fn name(&self) -> String {
        crate::place::act_name(self.tid)
    }
}

/// ⭐⭐⭐ A GATHER THE PROGRAM STATES — the index parameter, the gathered parameter, and how many
/// entries are taken.
///
/// `ktdp.construct_indirect_access_tile` is the ONE op that says "the row index is data": its first
/// operand is the DATA view and its second the INDEX view, and each view's own first operand is the
/// function parameter it reinterprets. So all three facts are read off the program; none is threaded in.
#[derive(Clone, Copy, Debug)]
pub struct Gather {
    /// The index vector, [`Filled`](super::padded::Filled): the gather computes addresses from it.
    /// `crate::place::act_name(index.tid())` is its operand name.
    pub index: super::padded::Filled,
    /// The parameter being gathered FROM (the table).
    pub value_tid: u32,
    /// Entries the gather takes: the gathered tile's SLOW extent, one index per gathered row.
    pub entries: u32,
    /// ⭐ WHERE THIS GATHER'S RUN OF ENTRIES STARTS IN THE INDEX BUFFER — the indirect dim's own
    /// subscript offset, which an unrolled sweep states per trip. The tile's `dim_subs[0]` is
    /// `Add(Sym(0), Dim(0))`: enumeration row `Dim(0)` reads index word `Sym(0) + row`, and
    /// `Sym(0)` is `intermediate_vars[0]`'s constant. A one-block program states 0; an unrolled
    /// KV sweep's trip `b` states `b · BLOCK_N`, and dropping it gathers every trip's rows through
    /// block 0's ids — the right shape, the right dtype, the wrong rows, from a clean bake. The
    /// value is in ENTRIES (one `SenUint32` word per entry), which is what
    /// [`crate::superdsc_opspec::EntryBase`] reports and what the index operand's
    /// `with_offset` takes. An [`EntryBase`], so it is stick-aligned by construction (issue 201
    /// item 7) — `gathers_of` builds it through `of_entries` and an unaligned anchor refuses at
    /// the walk, before any descriptor exists.
    pub first_entry: crate::superdsc_opspec::EntryBase,
    /// ⭐ THE TILE'S OWN RESULT — the `ktdp.construct_indirect_access_tile` value this gather was
    /// read from. Carried so every joiner (the whole-function walk, the matmul materializer) reads
    /// THIS gather's tile by identity instead of re-filtering `KtdpConstructIndirectAccessTile` and
    /// matching by enumeration index — three walks that must agree by position are three walks that
    /// can silently disagree (issue 201 item 3).
    pub tile: Ssa,
    /// ⭐ THE GATHERED LOAD — the `ktdp.load` over [`Gather::tile`] whose result carries the
    /// gathered rows. This is the identity an op's input must BE for this gather to be the one it
    /// reads: a TID comparison cannot prove it (a plain load of the same table resolves to the
    /// same tid), the load's own SSA can.
    pub load: Ssa,
    /// ⭐ WHEN THE RUN'S POSITION IS ITSELF READ THROUGH A TABLE — spyre-inference's decode gather
    /// `k_pages[kv_row_pool.index_select(0, page_index[0, 0:1])]`: the index view is `kv_row_pool`
    /// and the run starts at `page · scale`, `page` read from the page table. `None` for a run whose
    /// start is a constant ([`Gather::first_entry`]).
    pub via: Option<ChainedIndex>,
}

/// ⭐ A CHAINED INDEX — a gather's run of index words starts at `position · scale`, the position read
/// from entry `via_entry` of `via`. The card runs it as the two gathers it is: one entry of the
/// index table (the run, [`INDEX_RUN_WORDS`] per position) copied through `via` into a scratch,
/// then the gather through the scratch — the two device ops torch-spyre runs for the same two
/// subscripts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainedIndex {
    /// The parameter the position is read from — an index, so [`Filled`](super::padded::Filled).
    pub via: super::padded::Filled,
    /// The entry of `via` holding the position.
    pub via_entry: crate::superdsc_opspec::EntryBase,
    /// Index words per position: position `p`'s run is the words `p · scale ..`.
    pub scale: u32,
}

/// ⭐ THE CARD WIDTH OF ONE POSITION'S INDEX RUN, in int32 words — what a chained index's first
/// gather copies per position ([`index_run_gather`]), and so the pitch the index table holds each
/// position's run at on the card. The copy is `zero + run` (dxp binds no int32 `identity`) against
/// the host-staged zero stick ([`PAGED_INT32_ZERO_TID`](crate::reserved_tids::PAGED_INT32_ZERO_TID)),
/// at the 64-element device width the int32 ops mint at (one 32-word stick does not): two SENUINT32
/// sticks, the run's words in the first.
pub const INDEX_RUN_WORDS: u32 = crate::work::FP16_ELEMS_PER_STICK;

/// [`Gather`] for this program, or `None` when it states no indirect access.
///
/// ⛔ MORE THAN ONE IS REFUSED BY NAME. `computeOp_.indirectAccessIndexLabeledDs` is a list, but no
/// shipped vendor input has more than one entry and nothing states how a second index pairs with its
/// operand — and the pairing this crate emits IS the operand adjacency ([`Role::KernelIdx`]), which two
/// indices cannot both have. So a two-gather program is a refusal, not a guess.
///
/// ⛔ AND THE INDEX MAY NOT BE A VIEW OF THE TENSOR BEING GATHERED. An indirect tile whose indices come
/// out of the buffer it indexes is a self-reference the alloc pair cannot express (one alloc node cannot
/// be both `index_tensor` and `value_tensor`), and it is also certainly a producer bug.
pub fn gather_of(k: &KtirNode) -> Result<Option<Gather>, Error> {
    let mut all = gathers_of(k)?;
    match all.len() {
        0 => Ok(None),
        1 => Ok(Some(all.remove(0))),
        n => err(format!(
            "{}: {n} `ktdp.construct_indirect_access_tile` op(s). One descriptor carries ONE index \
             operand, paired with the tensor it gathers by POSITION (the index sits immediately \
             after it, which is what `DSC2ToDataflowIR.cpp:51` requires), and two indices cannot \
             both be adjacent to their own operand. Split the program into one node per gather.",
            k.func.name,
        )),
    }
}

/// ⭐⭐⭐ EVERY `Gather` THE PROGRAM STATES, ONE PER INDIRECT TILE — the multi-gather reading.
///
/// The vendor's contract carries ONE index operand per descriptor (`DSC2ToDataflowIR.cpp:51` pairs
/// an index with the tensor it gathers BY POSITION), which is why [`gather_of`] refuses two tiles
/// in one program: one descriptor cannot carry two indices. But the Triton front end's trip unroll
/// (`unroll_constant_trip_loops`) SPLICES a time-tiled KV sweep into straight-line trips, each trip
/// carrying its own `ktdp.construct_indirect_access_tile` over the SAME index and table parameters
/// — the paged multi-block shape, where every trip gathers a different block's rows through the
/// same two buffers. That is not two descriptors on one op; it is N ops, each with its own index
/// operand, which the contract admits and the one-gather reading refuses only because it counts
/// tiles instead of ops.
///
/// ⭐⭐ AND THE PAIRS MAY DIFFER — the batched paged-decode shape. That kernel gathers TWO tables
/// through ONE ids buffer: K^T whole pages and V whole pages, each feeding its own contraction,
/// so its tiles span two (index, value) pairs in one function. This is safe for the same reason
/// the unrolled sweep is: the one-index law is a PER-DESCRIPTOR fact, and the whole-function walk
/// joins EACH op to its own tile by the identity of the gathered LOAD (`op_gather`), appending
/// that tile's index region to THAT op's operand list — two ops gathering different tables are
/// two descriptors, each carrying its own single index operand. The shapes that would violate the
/// per-descriptor law are refused downstream, by name: an op reading a gathered value reaches the
/// walk's ScalarMul-or-materialized rule, the materializer demands the gather be the matmul's B
/// with exactly one consumer, and a tile no descriptor declares trips the uncarried check. None
/// of those guards looks at a SECOND tile, so none is weakened by admitting one.
///
/// What the multi-pair reading DOES add is a fact the placement owns: the set of index buffers.
/// A program may now state SEVERAL distinct index tids, and the layout sizes every one of them
/// `SenUint32` (a 4 B/elem index is per-INDEX-BUFFER, not per-program), dtype-checks each, and
/// gives each its flush-at-end fetch slack.
///
/// A gather the walk below does not carry is still the silent-direct-read hazard `gather_of`'s
/// comment names, so callers refuse an uncarried one exactly as before.
pub fn gathers_of(k: &KtirNode) -> Result<Vec<Gather>, Error> {
    let f = &k.func;
    let consts = index_constants(&k.func);
    // A tile a `ktdp.store` writes THROUGH is a SCATTER ([`scatters_of`]), not a gather: its rows
    // are a destination, and no load reads them.
    let tiles: Vec<&Operation<'_>> = f
        .operations
        .iter()
        .filter(|o| {
            o.op_type == OpKind::KtdpConstructIndirectAccessTile && !stored_through(f, o.result)
        })
        .collect();
    let mut out: Vec<Gather> = Vec::with_capacity(tiles.len());
    for tile in &tiles {
        let param = |slot: usize, what: &str| indirect_tile_param(k, tile, slot, what);
        let value_tid = param(0, "gathered")?.tid();
        let index = param(1, "index")?;
        if value_tid == index.tid() {
            return err(format!(
                "{}: the gather's index view and the tensor it gathers are the SAME parameter \
                 (t{value_tid}) — one HBM allocation cannot be both this gather's `index_tensor` and \
                 its `value_tensor`, which is the bidirectional `relatedIndirectAccessAlloc_` pair dbo \
                 follows in both directions.",
                f.name
            ));
        }
        let (entries, _) = shape_2d(tile).ok_or_else(|| Error {
            message: format!(
                "{}: the indirect access tile states no 2-D `shape`, so the number of gathered \
                 entries is unknown",
                f.name
            ),
        })?;
        // ⭐⭐⭐ THE TRIP'S ANCHOR — where this tile's run of entries starts in the index buffer.
        // `dim_kinds[0]` is `"indirect"` and its `dim_subs[0]` is `Add(Sym(0), Dim(0))`: enumeration
        // row `Dim(0)` reads index word `Sym(0) + row`, with `Sym(0)` named by `intermediate_vars[0]`.
        // A one-block program states 0 (folded away or cast, both of which `index_constants`
        // resolves); an unrolled sweep's trip `b` states `b · BLOCK_N`, and this walk refuses a
        // tile whose anchor is NOT a constant by name rather than gathering from index word 0 —
        // the silent wrong-row shape `EntryBase` exists to make unrepresentable at the emitter.
        // The constructor IS the stick-alignment check (issue 201 item 1): an anchor that is
        // not a whole `SenUint32` stick into the index buffer refuses HERE, at the walk,
        // before any descriptor exists — on both the uncut and the cut arm.
        let (anchor, via) = match chained_index_of(k, tile, &consts)? {
            Some(chain) => (0, Some(chain)),
            None => (indirect_tile_anchor(k, tile, &consts)?, None),
        };
        let first_entry =
            crate::superdsc_opspec::EntryBase::of_entries(anchor).map_err(|msg| Error {
                message: format!("{}: {msg}", f.name),
            })?;
        // ⭐ NO CROSS-TILE PAIR CHECK — deliberately. The one-index law is per DESCRIPTOR, and the
        // walk below joins each op to its own tile by load identity, so two tiles over different
        // pairs are two descriptors each carrying one index operand — the batched paged-decode
        // shape (K^T and V gathered through one ids buffer). The per-op guards downstream (the
        // ScalarMul-or-materialized rule, the materializer's B-side and single-consumer demands,
        // the uncarried-tile check) are what enforce the law where it binds; a pair check HERE
        // would refuse a shape those guards admit, which is how this reading used to stop one
        // generalization short.
        // ⭐ THIS TILE'S GATHERED LOAD — the `ktdp.load` over the tile, found HERE so the value
        // travels with the gather. Exactly one load per tile: the tile IS the statement "the row
        // index is data", and a tile with no load states a gather nothing reads (refused below as
        // uncarried) while two loads over one tile would be two gathers on one descriptor shape.
        let Some(tv) = tile.result else {
            return err(format!(
                "{}: an indirect access tile states no result, so no `ktdp.load` can read it and \
                 the gather it describes never happens",
                f.name,
            ));
        };
        let loads: Vec<&Operation<'_>> = f
            .operations
            .iter()
            .filter(|o| o.op_type == OpKind::KtdpLoad && o.operands.first() == Some(&tv))
            .collect();
        let [load] = loads[..] else {
            return err(format!(
                "{}: {} `ktdp.load` op(s) over one indirect access tile — one tile is ONE gather \
                 (one index operand per descriptor, DSC2ToDataflowIR.cpp:51), and its rows reach \
                 consumers through one value",
                f.name,
                loads.len(),
            ));
        };
        let Some(load) = load.result else {
            return err(format!(
                "{}: the indirect access tile's `ktdp.load` states no result, so the gathered rows \
                 have no identity to join by",
                f.name,
            ));
        };
        out.push(Gather {
            index,
            value_tid,
            entries,
            first_entry,
            tile: tv,
            load,
            via,
        });
    }
    Ok(out)
}

/// The parameter an indirect access tile's operand `slot` names — slot 0 is the DATA view (the
/// tensor read or written through the index), slot 1 the INDEX view — resolved to its bound buffer.
/// One reading for [`gathers_of`] and [`scatters_of`], so the two cannot disagree about which
/// parameter a tile's view names.
fn indirect_tile_param(
    k: &KtirNode,
    tile: &Operation<'_>,
    slot: usize,
    what: &str,
) -> Result<super::padded::Filled, Error> {
    let f = &k.func;
    let view_v = tile.operands.get(slot).copied().ok_or_else(|| Error {
        message: format!(
            "{}: the indirect access tile states no {what} operand — a gather needs both the \
                 tensor it reads and the index vector that chooses the rows",
            f.name
        ),
    })?;
    let view = f
        .operations
        .iter()
        .find(|o| o.result == Some(view_v) && o.op_type == OpKind::KtdpConstructMemoryView)
        .ok_or_else(|| Error {
            message: format!(
                "{}: the indirect access tile's {what} operand is not a \
                     `ktdp.construct_memory_view`, so no parameter can be named for it",
                f.name
            ),
        })?;
    let ptr = view.operands.first().copied();
    let i = f
        .arguments
        .iter()
        .position(|(a, _)| Some(*a) == ptr)
        .ok_or_else(|| Error {
            message: format!(
                "{}: the indirect access tile's {what} view does not reinterpret a PARAMETER, \
                     so the buffer it names has no binding and no placement",
                f.name
            ),
        })?;
    super::padded::Filled::parameter(k, i).ok_or_else(|| Error {
        message: format!("{}: parameter {i} has no bound buffer", f.name),
    })
}

/// Where an indirect access tile's run of entries starts in its index buffer — the tile's
/// `Sym(0) + Dim(0)` subscript folded to a constant, in entries. One reading for [`gathers_of`]
/// (which holds every gather to a stick-aligned start) and [`scatters_of`] (whose per-row stores
/// coalesce into stick-aligned runs at the emitter, [`paged_kv_write`]).
fn indirect_tile_anchor(
    k: &KtirNode,
    tile: &Operation<'_>,
    consts: &std::collections::HashMap<Ssa, i64>,
) -> Result<u32, Error> {
    let f = &k.func;
    let kinds = tile.attr(AttrKey::DimKinds);
    let vars = tile.attr(AttrKey::IntermediateVars);
    let subs = tile.attr(AttrKey::DimSubs);
    let (Some(Attr::StrList(kinds)), Some(Attr::Ssas(vars)), Some(Attr::AffineMapList(subs))) =
        (kinds, vars, subs)
    else {
        return err(format!(
            "{}: an indirect access tile states no `dim_kinds`/`intermediate_vars`/`dim_subs` \
                 triple, so where its run of entries starts in the index buffer is unknown — the \
                 gather would read index word 0 by default",
            f.name
        ));
    };
    let Some(d) = kinds.iter().position(|k| *k == "indirect") else {
        return err(format!(
            "{}: an indirect access tile states no `indirect` dim, so no subscript names the \
                 index buffer it reads",
            f.name
        ));
    };
    let Some(sub) = subs.get(d) else {
        return err(format!(
            "{}: the indirect access tile's dim {d} carries no `dim_subs` map",
            f.name
        ));
    };
    // ⛔ THE SUBSCRIPT MUST BE `Sym(0) + Dim(0)` AND NOTHING ELSE — the one form
    // `gather_subscripts` builds and the one this reading can fold into an entry base. A
    // tile with a scaled or second-symbol subscript names a different addressing program,
    // and guessing its constant is an address; refusing names the map.
    let anchor = match sub.exprs.first() {
        Some(AffineExpr::Add(a, b)) => match (a, b) {
            (AffineExpr::Sym(i), AffineExpr::Dim(j)) if *i < vars.len() && *j == 0 => {
                consts.get(&vars[*i]).copied()
            }
            (AffineExpr::Dim(j), AffineExpr::Sym(i)) if *i < vars.len() && *j == 0 => {
                consts.get(&vars[*i]).copied()
            }
            _ => None,
        },
        Some(AffineExpr::Dim(j)) if *j == 0 => Some(0),
        _ => None,
    };
    let Some(anchor) = anchor else {
        return err(format!(
            "{}: the indirect access tile's subscript for dim {d} is not the form this \
                 reader folds (`Sym(0) + Dim(0)` with `Sym(0)` a constant, or a bare `Dim(0)`), so \
                 where this gather's entries start in the index buffer is unknown — the gather \
                 would read index word 0 by default. State the trip's anchor as a constant.",
            f.name
        ));
    };
    if anchor < 0 || anchor > u32::MAX as i64 {
        return err(format!(
            "{}: the indirect access tile's index anchor is {anchor}, which is not a u32 \
                 entry count",
            f.name
        ));
    }
    Ok(anchor as u32)
}

/// ⭐ THE CHAINED INDEX an indirect tile states, if its run starts at a position read from a table:
/// the indirect dim's `Sym(0) + Dim(0)` subscript with `Sym(0)` the value
///
/// ```text
///   index_cast( muli( tensor.extract( ktdp.load( construct_access_tile %table[c] ) ), scale ) )
/// ```
///
/// (`muli` absent at scale 1), `c` a constant entry of the table's view. `None` when the subscript's
/// symbol is a constant or not this chain — [`indirect_tile_anchor`] then reads it, and names any
/// other form.
fn chained_index_of(
    k: &KtirNode,
    tile: &Operation<'_>,
    consts: &std::collections::HashMap<Ssa, i64>,
) -> Result<Option<ChainedIndex>, Error> {
    let f = &k.func;
    let (Some(Attr::StrList(kinds)), Some(Attr::Ssas(vars)), Some(Attr::AffineMapList(subs))) = (
        tile.attr(AttrKey::DimKinds),
        tile.attr(AttrKey::IntermediateVars),
        tile.attr(AttrKey::DimSubs),
    ) else {
        return Ok(None);
    };
    let Some(d) = kinds.iter().position(|k| *k == "indirect") else {
        return Ok(None);
    };
    let sym = match subs.get(d).and_then(|m| m.exprs.first()) {
        Some(AffineExpr::Add(a, b)) => match (a, b) {
            (AffineExpr::Sym(i), AffineExpr::Dim(0)) | (AffineExpr::Dim(0), AffineExpr::Sym(i)) => {
                vars.get(*i).copied()
            }
            _ => None,
        },
        _ => None,
    };
    let Some(sym) = sym.filter(|v| !consts.contains_key(v)) else {
        return Ok(None);
    };
    let def = |v: Ssa| f.operations.iter().find(|o| o.result == Some(v));
    let Some(cast) = def(sym).filter(|o| o.op_type == OpKind::ArithIndexCast) else {
        return Ok(None);
    };
    let Some(mut v) = cast.operands.first().copied() else {
        return Ok(None);
    };
    let mut scale = 1i64;
    if let Some(mul) = def(v).filter(|o| o.op_type == OpKind::ArithMuli) {
        let (Some(&a), Some(&b)) = (mul.operands.first(), mul.operands.get(1)) else {
            return Ok(None);
        };
        let (x, c) = match (consts.get(&a), consts.get(&b)) {
            (_, Some(&c)) => (a, c),
            (Some(&c), _) => (b, c),
            _ => return Ok(None),
        };
        scale = c;
        v = x;
    }
    let Some(extract) = def(v).filter(|o| o.op_type == OpKind::TensorExtract) else {
        return Ok(None);
    };
    let Some(load) = extract
        .operands
        .first()
        .and_then(|&l| def(l))
        .filter(|o| o.op_type == OpKind::KtdpLoad)
    else {
        return Ok(None);
    };
    let Some(read) = load
        .operands
        .first()
        .and_then(|&t| def(t))
        .filter(|o| o.op_type == OpKind::KtdpConstructAccessTile)
    else {
        return Ok(None);
    };
    let entry = read.operands.get(1).and_then(|c| consts.get(c)).copied();
    let Some(entry) = entry.filter(|e| (0..=i64::from(u32::MAX)).contains(e)) else {
        return err(format!(
            "{}: a chained gather reads its position from a table entry this walk cannot fold to              a constant, so which entry the card reads it from is unknown",
            f.name
        ));
    };
    let scale = u32::try_from(scale).ok().filter(|s| (1..=32).contains(s)).ok_or_else(|| Error {
        message: format!(
            "{}: a chained gather's run is {scale} index words per position — the card copies a              position's run as ONE int32 stick, so a run must be 1..=32 words",
            f.name
        ),
    })?;
    let via = indirect_tile_param(k, read, 0, "position table")?;
    let via_entry =
        crate::superdsc_opspec::EntryBase::of_entries(entry as u32).map_err(|msg| Error {
            message: format!("{}: the chained gather's position entry: {msg}", f.name),
        })?;
    Ok(Some(ChainedIndex {
        via,
        via_entry,
        scale,
    }))
}

/// ⭐ A ROW SCATTER OF A COMPUTED VALUE — `entries` rows written to the rows of `value_tid` that
/// `index` names from `first_entry` on, each `cols` wide (spyre-inference's
/// `out.index_copy_(0, query_row_index, attn)`).
#[derive(Clone, Copy, Debug)]
pub struct RowScatter {
    /// The row index, [`Filled`](super::padded::Filled): the scatter computes addresses from it.
    pub index: super::padded::Filled,
    pub value_tid: u32,
    pub entries: u32,
    pub first_entry: crate::superdsc_opspec::EntryBase,
    pub cols: u32,
    /// The destination view's rows — its stick columns sit this many sticks apart.
    pub value_rows: u32,
}

/// The [`RowScatter`] an indirect store tile states.
pub fn row_scatter_of(k: &KtirNode, tile: &Operation<'_>) -> Result<RowScatter, Error> {
    let f = &k.func;
    let consts = index_constants(f);
    let value_tid = indirect_tile_param(k, tile, 0, "scattered")?.tid();
    let index = indirect_tile_param(k, tile, 1, "index")?;
    let (entries, cols) = shape_2d(tile).ok_or_else(|| Error {
        message: format!(
            "{}: the scatter's indirect tile states no 2-D `shape`, so how many rows it writes is \
             unknown",
            f.name
        ),
    })?;
    let first_entry =
        crate::superdsc_opspec::EntryBase::of_entries(indirect_tile_anchor(k, tile, &consts)?)
            .map_err(|msg| Error {
                message: format!("{}: {msg}", f.name),
            })?;
    let value_rows = tile
        .operands
        .first()
        .and_then(|&v| f.operations.iter().find(|o| o.result == Some(v)))
        .and_then(|v| v.result_type)
        .and_then(|t| t.dims())
        .and_then(|d| d.first().copied())
        .ok_or_else(|| Error {
            message: format!(
                "{}: the scatter's destination view states no rows, so where its stick columns \
                 sit is unknown",
                f.name
            ),
        })? as u32;
    Ok(RowScatter {
        index,
        value_tid,
        entries,
        first_entry,
        cols,
        value_rows,
    })
}

/// ⭐ ONE STICK COLUMN AT A TIME — how rows of a stick-major `[a_rows, cols]` buffer move through an
/// index into (or out of) a stick-major `[b_rows, cols]` one. Stick column `j` of row `r` sits at
/// `(j · rows + r) · stick`, so a row's sticks are `rows` sticks apart and no index entry names a
/// whole row; column `j`'s sticks are one contiguous run, so each column moves as its own copy, one
/// stick per entry, from each side's own column base. When both sides are ONE row, the row is one
/// contiguous run on both and moves whole. `(a base, b base, sticks per entry)` per copy, in
/// elements.
/// ⭐ THE RUNS OF INDEX ENTRIES ONE GATHER OR SCATTER EACH SERVES — `(first, count)` over `entries`:
/// as many as one op's cores read, each core one stick of the table
/// ([`crate::work::index_core_split`]), torch-spyre's own 512-entry query gather. A run starts on a
/// stick, and a run no split divides is cut at its last whole stick.
pub fn index_runs(entries: u32) -> Vec<(u32, u32)> {
    let stick = crate::sdsc_abstract::CopyDims::ENTRIES_PER_OP;
    let most = stick * crate::device_gen::BUILD_CORES;
    let mut runs = Vec::new();
    let mut first = 0;
    while first < entries {
        let left = entries - first;
        let n = if left >= most {
            most
        } else if crate::work::index_core_split(left, crate::device_gen::BUILD_CORES, stick)
            .is_some()
        {
            left
        } else {
            left - left % stick
        };
        runs.push((first, n));
        first += n;
    }
    runs
}

fn stick_columns(a_rows: u32, b_rows: u32, cols: u32) -> Vec<(u32, u32, u32)> {
    let stick = Fp16::ELEMS_PER_STICK;
    if a_rows == 1 && b_rows == 1 {
        return vec![(0, 0, cols / stick)];
    }
    (0..cols / stick)
        .map(|j| (j * a_rows * stick, j * b_rows * stick, 1))
        .collect()
}

/// [`RowScatter`]'s card form: the stick-major `[entries, cols]` rows of `src` written through the
/// index onto the stick-major destination's rows ([`stick_columns`]), one scatter per stick column and
/// per 32 index entries — the same scatter a parameter's rows take ([`load_scatters`]).
pub fn row_scatter<T: crate::collective::Tp>(
    name: &str,
    src: &Region,
    sc: RowScatter,
    dst_rows: u32,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let stick = Fp16::ELEMS_PER_STICK;
    if sc.cols == 0 || !sc.cols.is_multiple_of(stick) {
        return err(format!(
            "{name}: a scatter of {}-wide rows — a scattered row is a whole number of \
             {stick}-element sticks",
            sc.cols
        ));
    }
    if (src.v_rows.get(), src.v_cols.get()) != (sc.entries, sc.cols) {
        return err(format!(
            "{name}: the scattered value is `[{}, {}]` and the store writes {} rows of {}",
            src.v_rows.get(),
            src.v_cols.get(),
            sc.entries,
            sc.cols
        ));
    }
    let (src_name, dst_name, index_name) = (
        src.name(),
        crate::place::act_name(sc.value_tid),
        crate::place::act_name(sc.index.tid()),
    );
    let mut ops = Vec::new();
    for (c, (src_base, dst_base, page_sticks)) in stick_columns(sc.entries, dst_rows, sc.cols)
        .into_iter()
        .enumerate()
    {
        let page = crate::superdsc_opspec::PageExtent::of_positions(page_sticks);
        for (i, (first, entries)) in index_runs(sc.entries).into_iter().enumerate() {
            let base =
                crate::superdsc_opspec::EntryBase::of_entries(sc.first_entry.entries() + first)
                    .map_err(|message| Error {
                        message: format!("{name}: {message}"),
                    })?;
            let scatter = crate::superdsc_opspec::GatherIndex::of_scratch_rows(
                index_name.clone(),
                page,
                base,
            );
            let op = crate::ir::bridge::tiled_op_sdsc_op::assemble_scatter_copy(
                &format!("scatter{c}_{i}_o{}", sc.value_tid),
                &src_name,
                &dst_name,
                scatter,
                crate::ir::bridge::tiled_op_sdsc_op::ScatterCopySpec {
                    rows: entries * page_sticks,
                    cols: stick,
                    df: Df::Fp16,
                    src_elems: src_base + first * page_sticks * stick,
                    dst_elems: dst_base,
                },
                sym_id_base,
                layout,
            )
            .map_err(|message| Error { message })?;
            ops.push(op);
        }
    }
    Ok(ops)
}

/// ⭐ A ROW GATHER FROM A STICK-MAJOR TABLE — `g.entries` rows of the `[table_rows, cols]` table
/// through the index, landed stick-major `[g.entries, cols]` in `out` ([`stick_columns`]): one gather
/// per stick column and per 32 index entries, each moving one stick per entry from the column's own
/// base (spyre-inference's `query.index_select(0, query_row_index)`).
pub fn row_gather<T: crate::collective::Tp>(
    name: &str,
    g: &Gather,
    table_rows: u32,
    cols: u32,
    out: &Region,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    use crate::ir::bridge::tiled_op_sdsc_op::{
        GatheredWords, PageGatherRows, assemble_page_gather_copy,
    };
    let stick = Fp16::ELEMS_PER_STICK;
    if cols == 0
        || !cols.is_multiple_of(stick)
        || (out.v_rows.get(), out.v_cols.get()) != (g.entries, cols)
    {
        return err(format!(
            "{name}: a gather of {} {cols}-wide rows into t{} `[{}, {}]` — a gathered row is a whole \
             number of {stick}-element sticks, landed at its own shape",
            g.entries,
            out.tid,
            out.v_rows.get(),
            out.v_cols.get()
        ));
    }
    let mut ops = Vec::new();
    for (c, (src_base, dst_base, page_sticks)) in stick_columns(table_rows, g.entries, cols)
        .into_iter()
        .enumerate()
    {
        for (i, (first, entries)) in index_runs(g.entries).into_iter().enumerate() {
            let base =
                crate::superdsc_opspec::EntryBase::of_entries(g.first_entry.entries() + first)
                    .map_err(|message| Error {
                        message: format!("{name}: {message}"),
                    })?;
            let gather = crate::superdsc_opspec::GatherIndex::of_scratch_rows(
                crate::place::act_name(g.index.tid()),
                crate::superdsc_opspec::PageExtent::of_positions(page_sticks),
                base,
            );
            let op = assemble_page_gather_copy(
                &format!("gather{c}_{i}_o{}", out.tid),
                &crate::place::act_name(g.value_tid),
                &out.name(),
                gather,
                PageGatherRows {
                    rows: entries * page_sticks,
                    words: GatheredWords::Fp16,
                    src_elems: src_base,
                    dst_elems: dst_base + first * page_sticks * stick,
                },
                sym_id_base,
                layout,
            )
            .map_err(|message| Error {
                message: format!("{name}: {message}"),
            })?;
            ops.push(op);
        }
    }
    Ok(ops)
}

/// Whether a `ktdp.store` writes THROUGH the value `tile` — the tile is then a scatter's destination.
fn stored_through(f: &IRFunction<'static>, tile: Option<Ssa>) -> bool {
    tile.is_some_and(|t| {
        f.operations
            .iter()
            .any(|o| o.op_type == OpKind::KtdpStore && o.operands.get(1) == Some(&t))
    })
}

/// ⭐⭐⭐ A PARAMETER'S ROWS SCATTERED — a `ktdp.store` of a `ktdp.load` through a
/// `ktdp.construct_indirect_access_tile`: rows of [`Scatter::src_tid`] written to the rows of
/// [`Scatter::value_tid`] that [`Scatter::index`] names. The mirror of [`Gather`], read off the
/// same tile operands (slot 0 the destination's view, slot 1 the index's). A store of a COMPUTED
/// value through an indirect tile is that op's own scatter ([`RowScatter`]).
#[derive(Clone, Copy, Debug)]
pub struct Scatter {
    /// The row index of every written row, [`Filled`](super::padded::Filled): the scatter computes
    /// addresses from it.
    pub index: super::padded::Filled,
    /// The parameter written THROUGH the index.
    pub value_tid: u32,
    /// The parameter the stored rows are loaded from.
    pub src_tid: u32,
    /// Rows the store writes: the tile's slow extent, one index entry per row.
    pub entries: u32,
    /// Where this store's run of entries starts in the index buffer, in entries — any entry: a
    /// per-row store writes one row at its own entry, and [`load_scatters`] coalesces the runs.
    pub first_entry: u32,
    /// Elements in one stored row — the tile's width (a head: 128 at head dim 128). Its sticks are
    /// the format's ([`load_scatters`] reads the format off the views).
    pub width: u32,
    /// Where this store's rows start in the source, counted in rows of [`Self::width`] elements. The
    /// source is stick-major `[rows, cols]` and its stick columns group into rows `sticks` wide, so
    /// row `r` of the group at column `c` is `(c / (sticks · stick)) · rows + r` — spyre-inference's
    /// `key[:, h]` row `t` is `h · T + t`, which is where their head-major `kv_write_index` puts its
    /// entry. At one stick a row it is the source's own stick.
    pub src_row: u32,
    /// The stored value — the rows as loaded, which names the scratch a multi-stick run is relaid
    /// through ([`load_scatters`]).
    pub value: Ssa,
}

/// [`Scatter`] for every `ktdp.store` of a `ktdp.load` the program makes through an indirect access
/// tile.
pub fn scatters_of(k: &KtirNode) -> Result<Vec<Scatter>, Error> {
    let f = &k.func;
    let consts = index_constants(&k.func);
    let mut out = Vec::new();
    for store in f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::KtdpStore)
    {
        let (Some(&value), Some(&tv)) = (store.operands.first(), store.operands.get(1)) else {
            continue;
        };
        let Some(tile) = f
            .operations
            .iter()
            .find(|o| o.result == Some(tv) && o.op_type == OpKind::KtdpConstructIndirectAccessTile)
        else {
            continue;
        };
        let value_tid = indirect_tile_param(k, tile, 0, "written")?.tid();
        let index = indirect_tile_param(k, tile, 1, "index")?;
        if value_tid == index.tid() {
            return err(format!(
                "{}: the scatter's index view and the tensor it writes are the SAME parameter \
                 (t{value_tid}) — one allocation cannot be both the `index_tensor` and the \
                 `value_tensor` of one pair",
                f.name
            ));
        }
        let (entries, _) = shape_2d(tile).ok_or_else(|| Error {
            message: format!(
                "{}: the scatter's indirect access tile states no 2-D `shape`, so the number of \
                 written rows is unknown",
                f.name
            ),
        })?;
        // A parameter's rows: a plain `ktdp.load` over an access tile of the source parameter.
        // Any other stored value is computed, and its op scatters it.
        let Some(load) = f
            .operations
            .iter()
            .find(|o| o.result == Some(value) && o.op_type == OpKind::KtdpLoad)
        else {
            continue;
        };
        let first_entry = indirect_tile_anchor(k, tile, &consts)?;
        let src = param_rows(k, &consts, load)?;
        out.push(Scatter {
            index,
            value_tid,
            src_tid: src.src_tid,
            entries,
            first_entry,
            width: src.width,
            src_row: src.src_row(),
            value,
        });
    }
    Ok(out)
}

/// ⭐ THE ROWS A PLAIN LOAD READS OF A PARAMETER — the source side of a store through an indirect
/// tile: which parameter, the window's corner and extent, and the view it reads. Read once, here,
/// for every reader of a stored row's source ([`scatters_of`]).
pub(crate) struct ParamRows {
    /// The parameter the rows are loaded from.
    pub src_tid: u32,
    /// The window's row corner.
    pub row: u32,
    /// The window's column corner, a multiple of its width.
    pub col: u32,
    /// The window's width, a whole number of fp16 sticks.
    pub width: u32,
    /// The view's rows.
    pub view_rows: u32,
}

impl ParamRows {
    /// The window's first row in the source's stick-major row grouping: the source is stick-major
    /// `[view_rows, view_cols]` and its stick columns group into rows `width` wide, so row `r` of the
    /// group at column `c` is `(c / width) · view_rows + r` — spyre-inference's `key[:, h]` row `t` is
    /// `h · T + t`, which is where their head-major `kv_write_index` puts its entry. At one stick a
    /// row it is the source's own stick.
    pub fn src_row(&self) -> u32 {
        (self.col / self.width) * self.view_rows + self.row
    }
}

/// [`ParamRows`] of `load`, a `ktdp.load` over a plain access tile of a parameter's view.
fn param_rows(
    k: &KtirNode,
    consts: &std::collections::HashMap<Ssa, i64>,
    load: &Operation<'_>,
) -> Result<ParamRows, Error> {
    let f = &k.func;
    let src_tile_v = load.operands.first().copied();
    let src_tile = f
        .operations
        .iter()
        .find(|o| o.result == src_tile_v && o.op_type == OpKind::KtdpConstructAccessTile)
        .ok_or_else(|| Error {
            message: format!(
                "{}: the scatter's stored rows are not loaded through a plain access tile",
                f.name
            ),
        })?;
    let src_view_v = src_tile.operands.first().copied();
    let src_view = f
        .operations
        .iter()
        .find(|o| o.result == src_view_v && o.op_type == OpKind::KtdpConstructMemoryView)
        .ok_or_else(|| Error {
            message: format!("{}: the scatter's source tile reads no memory view", f.name),
        })?;
    let ptr = src_view.operands.first().copied();
    let i = f
        .arguments
        .iter()
        .position(|(a, _)| Some(*a) == ptr)
        .ok_or_else(|| Error {
            message: format!(
                "{}: the scatter's source view does not reinterpret a parameter",
                f.name
            ),
        })?;
    let src_tid = k.bindings.get(i).map(|b| b.get()).ok_or_else(|| Error {
        message: format!("{}: parameter {i} has no bound buffer", f.name),
    })?;
    let corner = |slot: usize| {
        src_tile
            .operands
            .get(slot)
            .and_then(|r| consts.get(r).copied())
            .and_then(|r| u32::try_from(r).ok())
    };
    let (Some(row), Some(col)) = (corner(1), corner(2)) else {
        return err(format!(
            "{}: the scatter's source tile states no constant corner, so which source rows it \
             writes is unknown",
            f.name
        ));
    };
    let stick = Fp16::ELEMS_PER_STICK;
    let view_rows = src_view
        .result_type
        .and_then(|t| t.dims())
        .and_then(|d| d.first().copied())
        .unwrap_or(0) as u32;
    let (_, width) = shape_2d(src_tile).unwrap_or((0, 0));
    if width == 0 || !width.is_multiple_of(stick) || !col.is_multiple_of(width) {
        return err(format!(
            "{}: the scatter's source rows are {width} wide at column {col} — a scattered row is a \
             whole number of {stick}-element sticks of the source, its own head, at a column that \
             is a multiple of its width",
            f.name
        ));
    }
    Ok(ParamRows {
        src_tid,
        row,
        col,
        width,
        view_rows,
    })
}

/// One store's share of a scatter run: where its entries start, how many rows it writes, and the
/// source row it writes first. Ordered by entry, so a run's pieces sort into program order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RunPiece {
    entry: u32,
    rows: u32,
    src_row: u32,
}

/// The stores of one `(source, destination, table)` triple — one run of rows [`load_scatters`]
/// cuts into index-stick ops — with the width of their rows and the first store's value.
struct ScatterRun {
    key: (u32, u32, super::padded::Filled),
    width: u32,
    value: Ssa,
    pieces: Vec<RunPiece>,
}

/// ⭐⭐⭐ A PARAMETER'S ROWS SCATTERED, ON THE CARD — the program's `ktdp.store`s of loaded rows
/// through indirect access tiles ([`scatters_of`]) as hardware scatters: every stored row lands in its
/// destination at the row the index names, through the index registers. Empty when the program
/// states none. (spyre-inference's `reshape_and_cache_head_major` is nothing else.)
///
/// Each stored row is one head's row of the stick-major source: at eight rows or more one store per
/// head (`k_rows.index_copy_(0, idx, key[:, h])`), one per row below Triton's scatter floor, and row
/// `t` of `key[:, h]` is the source's row `h · T + t` ([`Scatter::src_row`]). When the index puts that
/// row at entry `h · T + t` (their head-major `kv_write_index`), source row and index entry advance
/// together across every store of one (source, destination, table) triple, and the stores COALESCE
/// into one run: rows `s0..s0 + n` of the source through entries `e0..e0 + n` of the table, cut into
/// ops of one index stick each ([`assemble_scatter_copy`], the vendor's `test_scatter_1core` shape). A
/// store that does not continue the run is refused by name: the copy moves source row `s0 + j`
/// through entry `e0 + j`, and nothing else.
///
/// ⭐ A ROW OF SEVERAL STICKS (head dim 128) moves whole, as one entry of that many sticks. The
/// destination is allocated row-outermost (spyre-inference's `head_major_kv_layout`), so an entry's
/// sticks are contiguous there; in the stick-major source they are `rows` sticks apart. So the run's
/// rows are first relaid row-major into a scratch, one stick permute per head (the restickify
/// torch-spyre's stickification inserts ahead of their `index_copy_`), and the scatter reads entry
/// `j`'s sticks from the scratch's row `s0 + j`.
pub fn load_scatters<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let scatters = scatters_of(k)?;
    if scatters.is_empty() {
        return Ok(Vec::new());
    }
    let r = regions(k)?;
    let region = |tid: u32| -> Result<&Region, Error> {
        r.iter().find(|x| x.tid == tid).ok_or_else(|| Error {
            message: format!("{name}: t{tid} is not a parameter of the program"),
        })
    };
    // Each (source, destination, table) triple in first-store order, with its stores' pieces.
    let mut runs: Vec<ScatterRun> = Vec::new();
    for sc in &scatters {
        let key = (sc.src_tid, sc.value_tid, sc.index);
        let piece = RunPiece {
            entry: sc.first_entry,
            rows: sc.entries,
            src_row: sc.src_row,
        };
        match runs.iter_mut().find(|r| r.key == key) {
            Some(r) if r.width == sc.width => r.pieces.push(piece),
            Some(r) => {
                return err(format!(
                    "{name}: stores into t{} write rows of {} and of {} elements through one table",
                    sc.value_tid, r.width, sc.width
                ));
            }
            None => runs.push(ScatterRun {
                key,
                width: sc.width,
                value: sc.value,
                pieces: vec![piece],
            }),
        }
    }
    let mut ops = Vec::new();
    for ScatterRun {
        key: (src_tid, dst_tid, index),
        width,
        value,
        mut pieces,
    } in runs
    {
        let RunExtent { e0, s0, total } = run_extent(name, &mut pieces)?;
        let (src, dst, index) = (region(src_tid)?, region(dst_tid)?, region(index.tid())?);
        // ⭐ THE RUN MOVES BYTES AT THE TYPE ITS VIEWS STATE ([`Region::elem`]): a scatter copies,
        // so its source and destination are one type, and the run is lowered at it.
        let run = RunAt {
            src,
            dst,
            index,
            width,
            s0,
            e0,
            total,
            value,
        };
        use ktir_core::dtypes::DType;
        ops.extend(match (src.elem, dst.elem) {
            (DType::Fp8E4m3, DType::Fp8E4m3) => {
                run.at::<crate::superdsc_opspec::Fp8, T>(name, k, layout, sym_id_base)?
            }
            (DType::F16, DType::F16) => run.at::<Fp16, T>(name, k, layout, sym_id_base)?,
            (s, d) => {
                return err(format!(
                    "{name}: rows of t{src_tid} ({s:?}) are scattered into t{dst_tid} ({d:?}) — a \
                     scatter copies rows of one type"
                ));
            }
        });
    }
    Ok(ops)
}

/// One coalesced run of a parameter's scattered rows, before its format is chosen: the views,
/// the row width in elements, and where the run sits.
struct RunAt<'a> {
    src: &'a Region,
    dst: &'a Region,
    index: &'a Region,
    width: u32,
    s0: u32,
    e0: u32,
    total: u32,
    value: Ssa,
}

impl RunAt<'_> {
    /// The run at format `DF` — its row width whole `DF` sticks ([`StickExtent`]), its card form
    /// [`scatter_run`]'s.
    fn at<DF: DataFormat, T: crate::collective::Tp>(
        &self,
        name: &str,
        k: &KtirNode,
        layout: Option<&BundleLayout>,
        sym_id_base: &mut i64,
    ) -> Result<Vec<EmittedOp<T>>, Error> {
        let width = StickExtent::<DF>::new(self.width).map_err(|message| Error {
            message: format!("{name}: {message}"),
        })?;
        scatter_run::<DF, T>(
            name,
            k,
            layout,
            RunCopy {
                src: &self.src.name(),
                src_rows: self.src.v_rows.get(),
                groups: self.src.v_cols.get() / width.elems(),
                width,
                s0: self.s0,
                e0: self.e0,
                total: self.total,
                dst: self.dst,
                index: self.index,
                key: self.value,
            },
            sym_id_base,
        )
    }
}

/// ⭐ WHERE ONE SCATTER RUN SITS — its first entry `e0`, the source row `s0` it reads first, and its
/// row count. The card's scatter copies source row `s0 + j` through entry `e0 + j` and nothing else,
/// so every store of the run continues it in order: its entry the run's end so far, its source row as
/// far past `s0` as its entry is past `e0`. A store that does not is refused by name. The one
/// statement of the run law, taken by a parameter's rows ([`load_scatters`]).
pub(crate) struct RunExtent {
    pub e0: u32,
    pub s0: u32,
    pub total: u32,
}

fn run_extent(name: &str, pieces: &mut [RunPiece]) -> Result<RunExtent, Error> {
    pieces.sort_unstable();
    let (e0, s0) = pieces
        .first()
        .map(|p| (p.entry, p.src_row))
        .unwrap_or_default();
    let mut next = e0;
    for &RunPiece {
        entry,
        rows,
        src_row,
    } in pieces.iter()
    {
        if entry != next || src_row - s0 != entry - e0 {
            return err(format!(
                "{name}: a store writes source rows {src_row}.. through index entries \
                 {entry}.. where the run so far ends at {next} — the card's scatter copies \
                 source row `{s0} + j` through entry `{e0} + j`, so the program's stores must \
                 tile the run in order"
            ));
        }
        next += rows;
    }
    Ok(RunExtent {
        e0,
        s0,
        total: next - e0,
    })
}

/// ⭐ WHAT ONE SCATTER RUN MOVES — `total` rows of `width` from row `s0` of `src` (stick-major
/// `[src_rows, groups·width]`, its column groups heads `src_rows` rows tall) through index entries
/// `e0..` of `index` onto the rows of `dst`, at format `DF`. `key` names the run's mints.
pub struct RunCopy<'a, DF: DataFormat> {
    pub src: &'a str,
    pub src_rows: u32,
    pub groups: u32,
    pub width: StickExtent<DF>,
    pub s0: u32,
    pub e0: u32,
    pub total: u32,
    pub dst: &'a Region,
    pub index: &'a Region,
    pub key: Ssa,
}

/// ⭐⭐⭐ ONE SCATTER RUN, ON THE CARD — the one card form of every run: a parameter's loaded rows
/// ([`load_scatters`]), at the format its views state. A row of one stick, or a source
/// of one row, is read in place; a wider row is relaid row-major through a scratch first, one stick
/// permute per head group (the restickify torch-spyre's stickification inserts ahead of their
/// `index_copy_`), because the destination is allocated row-outermost and takes an entry's sticks
/// contiguous. Then one scatter per index run of the run's entries ([`index_runs`]), each entry
/// `width` wide.
pub fn scatter_run<DF: DataFormat, T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    layout: Option<&BundleLayout>,
    run: RunCopy<'_, DF>,
    sym_id_base: &mut i64,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let RunCopy {
        src,
        src_rows,
        groups,
        width,
        s0,
        e0,
        total,
        dst,
        index,
        key,
    } = run;
    let stick = DF::ELEMS_PER_STICK;
    let sticks = width.stick_count();
    let width = width.elems();
    let dst_tid = dst.tid;
    if dst.v_cols.get() != width {
        return err(format!(
            "{name}: t{dst_tid} is written as {}-wide rows by stores of {width}-wide rows — the \
             scatter copies one stored row per index entry",
            dst.v_cols.get()
        ));
    }
    if s0 + total > src_rows * groups {
        return err(format!(
            "{name}: the stores write rows {s0}..{} of {src}, whose view holds {}",
            s0 + total,
            src_rows * groups
        ));
    }
    let mut ops = Vec::new();
    // Where the scatter reads its rows: the source itself at one stick a row, or at one row a
    // view (a decode step's — stick-major and row-major are then the same bytes), else the
    // scratch its rows are relaid into, row-major.
    let from = if sticks == 1 || src_rows == 1 {
        src.to_string()
    } else {
        let Some(layout) = layout else {
            return err(format!(
                "{name}: rows of {sticks} sticks are relaid through a scratch, which needs a \
                 `BundleLayout` to hold it"
            ));
        };
        if !layout.is_row_outermost(dst_tid) {
            return err(format!(
                "{name}: t{dst_tid} takes rows of {sticks} sticks one entry each, which needs it \
                 allocated row-outermost (`BundleLayout::allocate_row_outermost`), its rows \
                 contiguous"
            ));
        }
        let tid = super::whole_function::mint_scratch(
            k,
            layout,
            super::whole_function::mint_floor(k),
            key,
            crate::ktir_node::Scratch::RelayoutMid,
        );
        layout.synth_df(
            crate::place::SynthId::Act(tid),
            &[src_rows * groups, width],
            DF::DF,
        );
        let scratch = crate::place::act_name(tid);
        // Each head's group of columns, stick-major `[sticks][rows]` in the source, to row-major
        // `[rows][sticks]` at the same base in the scratch.
        for g in s0 / src_rows..=(s0 + total - 1) / src_rows {
            let base = g * src_rows * width;
            ops.push(
                crate::ir::bridge::tiled_op_sdsc_op::assemble_stick_permute(
                    &format!("scatter_rows{g}_o{dst_tid}"),
                    src,
                    &scratch,
                    crate::ir::bridge::tiled_op_sdsc_op::StickPermuteSpec {
                        rows: Extent::lit(src_rows),
                        sticks: Extent::lit(sticks),
                        df: DF::DF,
                        direction: crate::ir::bridge::tiled_op_sdsc_op::StickPermute::StickToRow,
                        src_elems: base,
                        dst_elems: base,
                    },
                    sym_id_base,
                    Some(layout),
                )
                .map_err(|message| Error {
                    message: format!("{name}: {message}"),
                })?,
            );
        }
        scratch
    };
    let page = crate::superdsc_opspec::PageExtent::of_positions(sticks);
    let (dst_name, index_name) = (dst.name(), index.name());
    for (i, (first, entries)) in index_runs(total).into_iter().enumerate() {
        let base =
            crate::superdsc_opspec::EntryBase::of_entries(e0 + first).map_err(|message| Error {
                message: format!("{name}: {message}"),
            })?;
        let scatter =
            crate::superdsc_opspec::GatherIndex::of_scratch_rows(index_name.clone(), page, base);
        let op = crate::ir::bridge::tiled_op_sdsc_op::assemble_scatter_copy(
            &format!("scatter_run{i}_o{dst_tid}"),
            &from,
            &dst_name,
            scatter,
            crate::ir::bridge::tiled_op_sdsc_op::ScatterCopySpec {
                rows: entries * sticks,
                cols: stick,
                df: DF::DF,
                src_elems: (s0 + first) * width,
                dst_elems: 0,
            },
            sym_id_base,
            layout,
        )
        .map_err(|message| Error { message })?;
        ops.push(op);
    }
    Ok(ops)
}

/// ⛔⛔⛔ THE GUARD FOR THE FACT THIS FILE USED TO DROP: an operand this emitter addresses at the
/// BUFFER BASE may not carry a row corner.
///
/// `rb(name, rows, cols)` — every operand spelling below — names a tensor, not an offset into one, so
/// the only row a base-addressed descriptor can read is row 0. A KTIR program CAN state a row
/// (the matmul puts `selector_lastrow_col(mq)` on its activation access tile), and for the
/// two years' worth of programs here the corner is 0 — except the prefill lm-head tail, whose corner
/// this walk discarded, producing a wrong first generated token with a fluent continuation behind it.
///
/// So the row corner is now a fact, and a fact the descriptor cannot carry is a BUILD ERROR naming
/// the op — not row 0 by default. The one emitter that CAN place a row is [`lmlast`], which does it
/// main's way: `hidden/64` single-stick copies into a `[1, hidden]` synthetic, addressed on the
/// tall-narrow reinterpretation where a row offset IS representable.
fn base_addressed(name: &str, r: &Region, role: &str) -> Result<(), Error> {
    if r.r_start != 0 {
        return err(format!(
            "{name}: {role} t{} states row corner {} of its `[{}, {}]` view, and this operand is \
             addressed at the BUFFER BASE (`rb` names a tensor, not an offset into one) — so the \
             descriptor would read row 0 and the program would compute a different row's answer. \
             A row offset is representable only on the tall-narrow `[(cols/64)·rows, 64]` \
             reinterpretation; materialize the row first, the way `lmlast` does.",
            r.tid,
            r.r_start,
            r.v_rows.get(),
            r.v_cols.get(),
        ));
    }
    Ok(())
}

/// ⛔⛔⛔ THE NODE'S ROW COUNT, WHICH IS NOT ITS FIRST WINDOW'S HEIGHT.
///
/// main's pointwise bodies (`lower_elementwise_node`, `lower_silumul_node`, `lower_rmsnorm_node`,
/// `lower_scalarmul_node`) were each called ONCE per node with `node.output.region.rows.len` and emit
/// descriptors spanning all of it. The KTIR side states that same number on
/// [`KtirNode::out_shape`] — and it has to, because a producer arm may ROW-BLOCK its region so the
/// emulator's per-core LX holds the live tile set (silu_mul always does; elementwise and
/// scalarmul do above `EW_LX_ELEMS`), which makes the program `ceil(m / blk)` windows rather than one.
/// Reading `Region::r_len` there yields the BLOCK HEIGHT, and a descriptor cut to the block height
/// leaves every later block's rows unwritten on the card — MEASURED as `mb_=16` beside `mb_=31` in
/// granite-3.1-2b's prefill layer, which is the whole ktir→superdsc prefill divergence above rung 16.
///
/// So the row count comes from the node, and the blocks are checked to TILE the node: they must cover
/// `0..out_shape.0` exactly, since the emitted descriptor computes all of it. A program whose windows
/// do not is a build error naming it, never a descriptor that spans rows the program never states.
/// ⛔ IT WAS `KtirNode::out_shape.0`, CHECKED AGAINST THIS. The check forced the two equal, so the
/// declared row count was never independent information — it was a copy of what the store windows
/// already say, travelling `SubtileIR → record → SuperDSC` past the IR. The windows are the source
/// now, and the guard stays inside the program: they must start at row 0 and reach exactly the output
/// view's own row extent, so a descriptor still cannot span rows the program never states.
fn node_rows(name: &str, out: &Region) -> Result<Extent, Error> {
    if out.r_cover != (0, out.v_rows.get()) {
        return err(format!(
            "{name}: the program's store windows over its output t{} cover rows {}..{} while that \
             output's own view states {} row(s) — a descriptor spanning the view would compute rows \
             the program never stores. Its windows must tile `0..{}`.",
            out.tid,
            out.r_cover.0,
            out.r_cover.1,
            out.v_rows.get(),
            out.v_rows.get(),
        ));
    }
    Ok(out.v_rows)
}

/// ⭐⭐⭐⭐⭐ THE FORM AN OPERAND HOLDS THE OP'S ROW SWEEP IN — the ONE typed predicate behind both
/// the extents law ([`pointwise_extents_agree`], the SELECTOR) and the row-basis pickers
/// ([`pointwise_rows`], the DESCRIPTOR). One predicate, minted once per operand, so the two can
/// never drift: the form the law admits is the form the descriptor addresses.
///
/// * [`OperandView::Window`] — the operand's OWN WINDOW is the sweep: `r_len` rows of a taller
///   view, fitting it at `r_start`. This is the form every SPLIT program states: an unrolled row
///   block's load or minted piece, whose tile presents the window it itself covers
///   (`whole_function`'s `at_own_extent` — a pointwise op's parameter tiles state their own
///   windows as their extents). The window form is checked FIRST, so the cover never overrides
///   what the operand's own window states.
/// * [`OperandView::View`] — the operand IS the sweep: the whole view, `v_rows == rows` at row 0,
///   with its cover `(0, v_rows)` as the program's own EVIDENCE (never the selector): the folded
///   row-blocked family's leader, whose one descriptor spans every member's load.
///
/// `None` is neither form — the operand holds no sweep this law recognises, and every reader
/// refuses it by name. THE NEW ADMISSION SET (auditor-ruled, #1112) beyond the old law is
/// exactly `{cover = the full view ∧ r_len == rows}`: the split program's windowed operand
/// whose cover happens to span the view — the case the old, cover-selected law sent to the
/// view form and refused.
enum OperandView {
    Window,
    View,
}

impl OperandView {
    fn of(r: &Region, rows: u32) -> Option<OperandView> {
        if r.r_len.get() == rows && r.r_start + r.r_len.get() <= r.v_rows.get() {
            Some(OperandView::Window)
        } else if r.r_cover == (0, r.v_rows.get()) && is_whole_view(r, rows) {
            Some(OperandView::View)
        } else {
            None
        }
    }
}

/// ⭐ THE WHOLE-VIEW PREDICATE — ONE law, every reader: a region whose view is the op's own row
/// count at row 0 IS the op's whole sweep, so the door addresses it as a same-rows stick-major
/// parent (a whole-stick column window) rather than a band of a taller one. The two-form doors
/// (`elementwise`, `scalarmul_scaled`) pick their form by it, and [`OperandView::of`]'s view arm
/// reads it as its own clause — the cover beside it there is the program's EVIDENCE, never the
/// selector. `c_start` is deliberately NOT part of the law: a whole-view region can still sit
/// at a column corner (a column-blocked piece of a same-rows view), which is [`chunk_window`]'s
/// business, not this one.
fn is_whole_view(x: &Region, rows: u32) -> bool {
    x.r_start == 0 && x.v_rows.get() == rows
}

/// ⭐⭐⭐ THE ROW BASIS AN ELEMENTWISE OP SWEEPS — the matmul windowing arm's law, stated once for the
/// pointwise arms.
///
/// [`node_rows`] folds a ROW-BLOCKED program: its store windows tile `0..v_rows.get()` and one descriptor
/// spans all of them, which is the only shape a whole-view sweep can serve. A GRID program states the
/// opposite — ONE window, at a corner this program instance owns — and its inputs are INTERMEDIATES
/// at the window's own height (an unrolled flash block's `p·V` is `[64, 128]` against a `[1024, 128]`
/// output view). Sweeping the view there would read 960 rows nobody wrote and write 960 rows nobody
/// stores; sweeping the WINDOW is exactly what `matmul_oriented` already does (`m = out.r_len.get()`).
///
/// The corner itself is still [`base_addressed`]'s business — `split_out` refuses a nonzero row
/// corner on every operand, so a windowed op here is always at row 0 of its view (the grid's block 0
/// or an unrolled trip whose corner the fold pass carried away). A program whose window sits at a
/// nonzero row is the 16-tile grid-corner case, and it is refused by that guard rather than here.
fn pointwise_rows(name: &str, out: &Region) -> Result<Extent, Error> {
    // ⭐ THE DESCRIPTOR'S READER OF [`OperandView::of`] — the same one predicate the extents law
    // admits by, so the basis the descriptor sweeps is the form the law proved. The out holds the
    // view form when its cover spans it at row 0 (the folded row-blocked program, one descriptor
    // over every member's store): the basis is the view's own rows. Every other form — whole-view
    // window included, where the number is the same — is the op's own window, and the basis is
    // the window's height.
    match OperandView::of(out, out.v_rows.get()) {
        Some(OperandView::View) => Ok(out.v_rows),
        _ => {
            // The window basis is only honest if the op's rows ARE the window's: the caller's
            // extent checks compare every operand against this number, and `r_len` is the window
            // one tile states. A cover that is neither the whole view nor a single window (two
            // disjoint windows, say) is a program shape this basis does not describe, and is
            // refused by name rather than folded.
            if out.r_cover.1 - out.r_cover.0 != out.r_len.get() {
                return err(format!(
                    "{name}: the output t{}'s store windows cover rows {}..{} in blocks of {} \
                     row(s) — neither a row-blocked program one descriptor can fold (windows tiling \
                     the view) nor a grid program's single window. The pointwise arms sweep one \
                     rectangle; this program states several disjoint ones.",
                    out.tid,
                    out.r_cover.0,
                    out.r_cover.1,
                    out.r_len.get(),
                ));
            }
            Ok(out.r_len)
        }
    }
}

/// This program's parameters as [`Region`]s, in parameter order.
///
/// ⭐ THE PAIRING IS A ZIP, NOT A SEARCH. A func's `arguments` are `%0..%{n-1}` in first-use order
/// and `KtirNode::args[i]` is the tensor the `i`-th points at, so the join is by position; what this
/// walk adds is each parameter's declared extent, found by following the ONE
/// `ktdp.construct_memory_view` whose address operand is that parameter.
pub fn regions(k: &KtirNode) -> Result<Vec<Region>, Error> {
    if k.func.arguments.len() != k.bindings.len() {
        return err(format!(
            "{}: {} parameters against {} bound buffers — a launch binds one address per parameter, \
             so the two must be the same length and in the same order",
            k.func.name,
            k.func.arguments.len(),
            k.bindings.len()
        ));
    }
    let consts = index_constants(&k.func);
    let written = WrittenBuffers::of(k)?;
    let mut out = Vec::with_capacity(k.bindings.len());
    for (i, ((ptr, _), tid)) in k.func.arguments.iter().zip(k.bindings.iter()).enumerate() {
        let view = k
            .func
            .operations
            .iter()
            .find(|o| {
                o.op_type == OpKind::KtdpConstructMemoryView && o.operands.first() == Some(ptr)
            })
            .ok_or_else(|| Error {
                message: format!(
                    "{}: parameter {i} (t{tid}) states no `ktdp.construct_memory_view`, so nothing \
                     says how wide the buffer it addresses is",
                    k.func.name
                ),
            })?;
        let [rows_e, cols_e] = shape_2d_of(k, view).ok_or_else(|| Error {
            message: format!(
                "{}: parameter {i} (t{tid})'s view states no 2-D `shape`",
                k.func.name
            ),
        })?;
        let (rows, cols) = (rows_e.get(), cols_e.get());
        // The FIRST access tile over this view — the window the program takes. A program that tiles
        // one buffer many ways (attention's per-head reads) is not addressed through this field;
        // those bodies read their geometry from the node kind's own facts instead.
        let (r_start, c_start, r_len, c_len) = k
            .func
            .operations
            .iter()
            .find(|o| {
                o.op_type == OpKind::KtdpConstructAccessTile
                    && o.operands.first() == view.result.as_ref()
            })
            .and_then(|t| {
                let [tr, tc] = shape_2d_of(k, t)?;
                let rs = t.operands.get(1).and_then(|s| consts.get(s).copied())?;
                let cs = t.operands.get(2).and_then(|s| consts.get(s).copied())?;
                Some((rs as u32, cs as u32, tr, tc))
            })
            .unwrap_or((0, 0, rows_e, cols_e));
        // ⛔⛔⛔ A WINDOW STATED INSIDE AN `scf.for` IS NOT A WINDOW THIS WALK CAN SEE, AND THE
        // FALLBACK ABOVE IS SILENT ABOUT IT.
        //
        // Every reader here — the `find` above, `param_tiles`, `r_cover` below — walks
        // `f.operations`, which is the TOP LEVEL only. `IRFunction::ops_deep`'s own doc says what
        // that costs: "a time-tiled op puts its whole computation inside an `scf.for` body, so
        // anything asking 'what does this program do' and reading `operations` alone sees a loop and
        // nothing else — and reports the tiled case as empty rather than as tiled". Here the empty
        // case is not reported at all: `unwrap_or((0, 0, rows, cols))` says "the window is the whole
        // buffer", which is the ONE answer a K-blocked program never means. A `[128, 256]` weight
        // read `[128, 64]` per trip is then described at `[128, 256]`, and the descriptor computes a
        // tile four times the width of the one the program states — well-formed, and wrong.
        //
        // ⭐ INERT FOR A STRAIGHT-LINE PRODUCER, WHICH IS EVERY PROGRAM THIS CRATE HAS SEEN. Neither
        // this crate nor the producer mentions `scf.for` anywhere (`grep -rn ScfFor` is empty in
        // both), so the guard fires only for a program shape that has never reached here — a Triton
        // front end's K-blocked MLP, whose windows all live in the loop body. It changes nothing for a
        // program whose tiles are at the top level, and nothing for one with no tiles at all.
        // ⛔ AND IT IS `deep > top`, NOT `top == 0`. A parameter loaded whole ABOVE a loop and
        // re-blocked INSIDE it has a top-level tile, so a "no window at the top level" test passes it
        // — and then `r_cover` silently omits every in-loop window from the span it hands
        // [`node_rows`], which is the same unaccounted-window defect with a first block in front of
        // it. Counting both sides means the guard asks the real question: is there a window this walk
        // cannot see? Equal counts is the straight-line case and stays free.
        let top = param_tiles(&k.func, ptr).count();
        let deep = param_tiles_deep(&k.func, ptr);
        if deep > top {
            return err(format!(
                "{}: parameter {i} (t{tid}) states {} of its {deep} `ktdp.construct_access_tile` \
                 window(s) INSIDE a region (an `scf.for` body), and every reader here walks the \
                 function's TOP LEVEL — so {} and every body below would describe a tile the program \
                 never takes. A time-tiled program has to be split into one node per trip, or its \
                 windows hoisted, before a descriptor can span it.",
                k.func.name,
                deep - top,
                if top == 0 {
                    format!("the window would fall back to the whole `[{rows}, {cols}]` view")
                } else {
                    format!("the {top} visible window(s) would stand for all {deep} of them")
                },
            ));
        }
        // ⛔⛔⛔ EVERY access tile's ROW SPAN, because "the FIRST" is not "the program's". A producer
        // arm that ROW-BLOCKS its region for the emulator's LX (silu_mul; main's
        // `lower_elementwise_node_rows`, `lower_scalarmul_node`'s `by_row`) states one access tile per
        // block, and the field above keeps only block 0 — so a ported body reading its row count off
        // it emitted main's descriptors over the BLOCK HEIGHT and every later block's rows were never
        // written. MEASURED, granite-3.1-2b prefill at mq=31: `silu_o461`/`mulsilu_o461` carried
        // `mb_=16` where every other op in the layer carried `mb_=31`, so rows 16..30 of all 40
        // layers' MLP output kept whatever the buffer held. This states the span so
        // [`node_rows`] can prove the blocks tile the node before a body spans them with one
        // descriptor.
        //
        // ⛔ AND IT IS EVERY VIEW OF THE PARAMETER, NOT THE ONE FOUND ABOVE. The producer mints
        // a FRESH `ktdp.construct_memory_view` per call and `store_region` calls it once per block, so
        // a row-blocked program states `ceil(m / blk)` views of the same pointer — the `find` above
        // reaches block 0's alone. Collecting only its tiles reported `rows 0..16` for a 31-row node
        // (and would have refused the build instead of fixing it).
        let param_views: Vec<Ssa> = k
            .func
            .operations
            .iter()
            .filter(|o| {
                o.op_type == OpKind::KtdpConstructMemoryView && o.operands.first() == Some(ptr)
            })
            .filter_map(|o| o.result)
            .collect();
        let r_cover = k
            .func
            .operations
            .iter()
            .filter(|o| {
                o.op_type == OpKind::KtdpConstructAccessTile
                    && o.operands.first().is_some_and(|v| param_views.contains(v))
            })
            .filter_map(|t| {
                let (tr, _) = shape_2d(t)?;
                let rs = t.operands.get(1).and_then(|s| consts.get(s).copied())? as u32;
                Some((rs, rs + tr))
            })
            .fold(None::<(u32, u32)>, |acc, (s, e)| match acc {
                None => Some((s, e)),
                Some((s0, e0)) => Some((s0.min(s), e0.max(e))),
            })
            .unwrap_or((0, rows));
        // `r_cover`'s twin over columns — see the field's doc for who reads it.
        let c_cover = k
            .func
            .operations
            .iter()
            .filter(|o| {
                o.op_type == OpKind::KtdpConstructAccessTile
                    && o.operands.first().is_some_and(|v| param_views.contains(v))
            })
            .filter_map(|t| {
                let (_, tc) = shape_2d(t)?;
                let cs = t.operands.get(2).and_then(|s| consts.get(s).copied())? as u32;
                Some((cs, cs + tc))
            })
            .fold(None::<(u32, u32)>, |acc, (s, e)| match acc {
                None => Some((s, e)),
                Some((s0, e0)) => Some((s0.min(s), e0.max(e))),
            })
            .unwrap_or((0, cols));
        let is_out = written.contains(tid.get());
        let elem = view
            .attributes
            .iter()
            .find_map(|(key, v)| match (key, v) {
                (AttrKey::Dtype, Attr::Dtype(d)) => Some(*d),
                _ => None,
            })
            .unwrap_or(ktir_core::dtypes::DType::F16);
        out.push(Region {
            tid: tid.get(),
            v_rows: rows_e,
            v_cols: cols_e,
            r_start,
            c_start,
            r_len,
            c_len,
            r_cover,
            c_cover,
            is_out,
            elem,
            band: None,
        });
    }
    Ok(out)
}

/// ⭐ A MEMORY VIEW'S STATED ELEMENT TYPE — the `Dtype` its `ktdp.construct_memory_view` carries: the
/// one KTIR fact a lowering reads a buffer's format from. `None` when the view states none. Each
/// door that turns it into a type is ONE match over this answer, at the arm that reads the view.
pub fn view_elem(f: &IRFunction<'static>, view: Ssa) -> Option<ktir_core::dtypes::DType> {
    f.operations
        .iter()
        .find(|o| o.result == Some(view) && o.op_type == OpKind::KtdpConstructMemoryView)
        .and_then(|o| {
            o.attributes.iter().find_map(|(k, v)| match (k, v) {
                (AttrKey::Dtype, Attr::Dtype(d)) => Some(*d),
                _ => None,
            })
        })
}

/// The element type the view an indirect access tile reads or writes through (its operand 0)
/// states ([`view_elem`]).
pub fn indirect_view_elem(f: &IRFunction<'static>, tile: Ssa) -> Option<ktir_core::dtypes::DType> {
    f.operations
        .iter()
        .find(|o| o.result == Some(tile) && o.op_type == OpKind::KtdpConstructIndirectAccessTile)
        .and_then(|t| t.operands.first().copied())
        .and_then(|view| view_elem(f, view))
}

/// The element type the view of parameter `ptr` states ([`view_elem`]).
pub fn param_elem(f: &IRFunction<'static>, ptr: Ssa) -> Option<ktir_core::dtypes::DType> {
    f.operations
        .iter()
        .find(|o| o.op_type == OpKind::KtdpConstructMemoryView && o.operands.first() == Some(&ptr))
        .and_then(|o| o.result)
        .and_then(|view| view_elem(f, view))
}

/// ⭐ THE BUFFERS A PROGRAM WRITES — its OUTPUTS, ONE answer every reader takes: the parameter
/// behind every `ktdp.store`'s view, at any depth (a walk's body stores too) and through a direct
/// or an indirect tile alike (a pool's scatter, `out.index_copy_`'s rows). [`regions`] marks a
/// parameter [`Region::is_out`] iff its buffer is here, and a bundle walk tells
/// [`super::ktir_matmul_fp8::QuantizedActivations::written`] every buffer here, so a held fp8
/// quantize never outlives the bytes it was taken of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrittenBuffers(Vec<u32>);

impl WrittenBuffers {
    /// The buffers `k` writes, ascending.
    pub fn of(k: &KtirNode) -> Result<Self, Error> {
        let deep = k.func.ops_deep();
        let def = |v: Option<&Ssa>| v.and_then(|v| deep.iter().find(|o| o.result == Some(*v)));
        let mut out = Vec::new();
        for st in deep.iter().filter(|o| o.op_type == OpKind::KtdpStore) {
            // ⛔ A STORE WHOSE BUFFER CANNOT BE NAMED IS REFUSED, NOT SKIPPED: a skipped one is an
            // output no reader hears of — a launch that reads back nothing, a held quantize whose
            // bytes were replaced.
            let tid = def(st.operands.get(1))
                .and_then(|tile| def(tile.operands.first()))
                .and_then(|view| view.operands.first())
                .and_then(|ptr| k.func.arguments.iter().position(|(a, _)| a == ptr))
                .and_then(|i| k.bindings.get(i))
                .ok_or_else(|| Error {
                    message: format!(
                        "{}: a `ktdp.store` whose tile does not resolve to a parameter's view — the \
                         buffer it writes cannot be named",
                        k.func.name
                    ),
                })?;
            out.push(tid.get());
        }
        out.sort_unstable();
        out.dedup();
        Ok(Self(out))
    }

    /// Whether the program writes buffer `tid`.
    pub fn contains(&self, tid: u32) -> bool {
        self.0.binary_search(&tid).is_ok()
    }

    /// Every buffer the program writes, ascending.
    pub fn tids(&self) -> &[u32] {
        &self.0
    }
}

/// Every `arith.constant` index in the func, by the SSA it defines — an access tile's corner is one
/// of these, and a corner is what carries a column-chunked node's `region.cols.start`.
pub fn index_constants(f: &IRFunction<'static>) -> std::collections::HashMap<Ssa, i64> {
    let mut m = std::collections::HashMap::new();
    for op in f.operations.iter() {
        if op.op_type != OpKind::ArithConstant {
            continue;
        }
        let Some(r) = op.result else { continue };
        if let Some(v) = op.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Int(i)) => Some(*i),
            _ => None,
        }) {
            m.insert(r, v);
        }
    }
    // A Triton front end wraps its tile corners in `arith.index_cast` (an i64 constant narrowed
    // to the index width), so a cast of a constant is a constant too and is recorded under the
    // CAST's result. Chains resolve iteratively; a cast of anything non-constant stays absent.
    loop {
        let mut grew = false;
        for op in f.operations.iter() {
            if op.op_type != OpKind::ArithIndexCast {
                continue;
            }
            let Some(r) = op.result else { continue };
            let Some(src) = op.operands.first() else {
                continue;
            };
            if !m.contains_key(&r)
                && let Some(v) = m.get(src)
            {
                m.insert(r, *v);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    m
}

/// A corner's affine form over the launch position: `stride · core_id + base`.
///
/// The door's half of the shared contract with triton-ktir's
/// `uniform_grid_corners::uniform_corners` — the recognizer that crate's fire gate consults
/// and whose pass mints the spelling this one reads. This crate is a serde-only leaf and
/// cannot depend on that one, so the family is stated twice; the bridge test in
/// `triton-ktir-superdsc` runs one module through both and asserts they agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Uniform {
    pub stride: i64,
    pub base: i64,
}

/// Every SSA the affine-form propagation can state as `stride · core_id + base` over the
/// landmark — the door's twin of triton-ktir's `uniform_corners`, built the same way
/// `index_constants` builds its constants: one pass over the function's top-level ops in
/// program order (SSA definitions precede uses), seeded with the landmark itself.
///
/// SOUND by the same law as the twin: only ops closed under affine forms propagate — an
/// `index_cast` is transparent, an `addi` of a constant or another uniform composes, a
/// `muli` by a constant scales. Division, remainder, and a product of two position terms
/// are dropped, so nothing is claimed the twin cannot also claim. Only the landmark's own
/// `result` seeds the position: a multi-axis `ktdp.get_compute_tile_id` (scratchy's own
/// producer emits those) names its other axes in `result_names`, and an axis coordinate is
/// not the flat position — a corner riding one is not claimed rather than misclaimed.
pub fn uniform_corners(
    f: &IRFunction<'static>,
    consts: &std::collections::HashMap<Ssa, i64>,
) -> std::collections::HashMap<Ssa, Uniform> {
    let mut out: std::collections::HashMap<Ssa, Uniform> = std::collections::HashMap::new();
    let Some(landmark) = f
        .operations
        .iter()
        .find(|o| o.op_type == OpKind::KtdpGetComputeTileId)
        .and_then(|o| o.result)
    else {
        return out;
    };
    out.insert(landmark, Uniform { stride: 1, base: 0 });
    for op in f.operations.iter() {
        let Some(r) = op.result else { continue };
        // ⛔ THE UNPACK IS PER-ARM, NOT UP FRONT: an `arith.index_cast` is UNARY (operand 1 is
        // absent), so a two-operand tuple match would skip every cast — and the canonical
        // spelling is `index_cast(muli(index_cast(landmark), S))`, three casts deep. The casts
        // must propagate or NOTHING does.
        let form: Option<Uniform> = match op.op_type {
            OpKind::ArithIndexCast => op.operands.first().and_then(|a| out.get(a).copied()),
            OpKind::ArithAddi | OpKind::ArithMuli => {
                let (Some(a), Some(b)) =
                    (op.operands.first().copied(), op.operands.get(1).copied())
                else {
                    continue;
                };
                let (fa, fb, ka, kb) = (
                    out.get(&a).copied(),
                    out.get(&b).copied(),
                    consts.get(&a).copied(),
                    consts.get(&b).copied(),
                );
                if op.op_type == OpKind::ArithAddi {
                    match (fa, fb, ka, kb) {
                        (Some(x), Some(y), _, _) => {
                            compose(x.stride.checked_add(y.stride), x.base.checked_add(y.base))
                        }
                        (Some(x), None, _, Some(c)) => {
                            compose(Some(x.stride), x.base.checked_add(c))
                        }
                        (None, Some(y), Some(c), _) => {
                            compose(Some(y.stride), y.base.checked_add(c))
                        }
                        _ => None,
                    }
                } else {
                    // A product of two position terms is quadratic, not uniform: only mul by a
                    // CONSTANT propagates — the same deliberate narrowing the twin states.
                    match (fa, fb, ka, kb) {
                        (Some(x), None, _, Some(c)) => {
                            compose(x.stride.checked_mul(c), x.base.checked_mul(c))
                        }
                        (None, Some(y), Some(c), _) => {
                            compose(y.stride.checked_mul(c), y.base.checked_mul(c))
                        }
                        _ => None,
                    }
                }
            }
            _ => None,
        };
        if let Some(form) = form {
            out.insert(r, form);
        }
    }
    out
}

/// `Some` for a form inside the i32 domain, `None` for one that left it (or whose
/// arithmetic overflowed) — the same guard the twin applies, so a form one side refuses
/// the other refuses too.
fn compose(stride: Option<i64>, base: Option<i64>) -> Option<Uniform> {
    let stride = stride.filter(|s| (i32::MIN as i64..=i32::MAX as i64).contains(s))?;
    let base = base.filter(|b| (i32::MIN as i64..=i32::MAX as i64).contains(b))?;
    Some(Uniform { stride, base })
}

/// An op's `[.., rows, cols]` from its own `shape` attribute or result type — the same reading
/// `logical_2d` did, kept because a 1-D shape is a ROW (our per-channel vectors are `[hidden]`).
pub(crate) fn shape_2d(op: &Operation<'_>) -> Option<(u32, u32)> {
    let dims = op
        .attributes
        .iter()
        .find(|(k, _)| *k == AttrKey::Shape)
        .and_then(|(_, v)| match v {
            Attr::IntList(l) => Some(l.to_vec()),
            _ => None,
        })
        .or_else(|| op.result_type.and_then(|t| t.dims().map(|d| d.to_vec())))?;
    Some(match dims.as_slice() {
        [] => (1, 1),
        [a] => (1, *a as u32),
        // ⭐⭐⭐ RANK > 2 IS READ IN THE FLAT FRAME: every axis but the last folded into rows, the
        // last the columns. Row-major, a rank-N tile and its `[prod(leading..=second-last), last]`
        // flattening are the SAME BYTES at the same offsets — the batched paged-decode kernel's
        // `[B, G, PS]` score tile IS the `[B·G, PS]` tile its pointwise consumers address — so this
        // is a reading, not a relayout. For rank 2 the leading fold is the empty product (1) and
        // the pair is exactly what it always was, so every existing caller is byte-identical; the
        // OLD `[.., a, b]` arm took the LAST TWO AXES ONLY (`[256, 4, 256]` read as `(4, 256)`),
        // which drops the batch multiplier and was never reachable anyway — no rank-3 op survived
        // the ladder to reach it until the batched dot and the reshape bridge landed.
        [rest @ .., a, b] => (
            rest.iter()
                .copied()
                .chain(std::iter::once(*a))
                .product::<i64>() as u32,
            *b as u32,
        ),
    })
}

/// [`shape_2d`] as extents: the flat frame ([`crate::extent::flat_frame`]) of the shape the
/// producer knows of the op's result ([`KtirNode::value_dims`]), else the literals [`shape_2d`]
/// reads.
pub(crate) fn shape_2d_of(k: &KtirNode, op: &Operation<'_>) -> Option<[Extent; 2]> {
    let (rows, cols) = shape_2d(op)?;
    Some(
        op.result
            .and_then(|v| k.value_dims(v))
            .map_or([Extent::lit(rows), Extent::lit(cols)], |dims| {
                crate::extent::flat_frame(&dims)
            }),
    )
}

/// The registry slot a reserved-tid parameter names — the inverse of [`scalarmul_scale_tid`],
/// computed by search so no arithmetic about the reserved block is restated here.
fn scale_idx_of(layout: Option<&BundleLayout>, tid: u32) -> Option<usize> {
    let n = layout.map(|l| l.scalarmul_scales.len()).unwrap_or(0);
    (0..n).find(|&i| scalarmul_scale_tid(i) == tid)
}

/// The `TileOp` a node's kind declares, rebuilt from the extents the KTIR states.
///
/// ⛔ IT IS `node_to_tile_ops`' OWN DECLARATION, NOT A NEW ONE. That function builds `mb` from the
/// output's rows, `out` from its cols (`is_stick`), a size-1 `y`, and `n_operands` from the operand
/// count — pure shape, nothing that needs the node. `in`(K) is added for a matmul, and a ScalarMul's
/// `out` is the DEVICE width. Those are the three arms, and they are the three arms here — plus the
/// `y` PARAMETER the row-split broadcast mode adds: the one arm that states a real `y > 1` is the
/// leading-axis broadcast consumer (`elementwise_broadcast`'s Y arm, which derives `y` and
/// `mb = rows/y` from the checked [`crate::sdsc_abstract::RowSplitFrame`]); every other caller
/// passes 1 and keeps the size-1 dim this doc describes.
pub(crate) fn pointwise_tile_op(rows: Extent, cols: Extent, y: Extent, n_operands: u32) -> TileOp {
    pointwise_tile_op_df(rows, cols, y, n_operands, Df::Fp16)
}

/// What a gained norm chain states beyond its regions: its epsilon and gain offset, read off the
/// chain.
#[derive(Clone, Copy, Debug)]
pub struct NormChain {
    pub eps: f32,
    pub ones: Option<f32>,
}

/// What an elementwise op's tile states beyond its regions: its result format.
#[derive(Clone, Copy, Debug)]
pub struct EwTile {
    pub df: Df,
}

/// [`pointwise_tile_op`] at a stated [`Df`] — the torch-spyre fp32-rmsnorm precedent's own law
/// ([`pointwise_broadcast_opspec_df`](crate::emit::pointwise_broadcast_opspec_df)): the stick basis
/// is the ACTUAL dtype's (fp32 = 32-element
/// stick), because an fp32 op's `out` dim measured on the fp16 basis would state the wrong
/// `stickSize_`/`wordLength` for every operand the tile feeds. `Df::Fp16` keeps the proven basis
/// verbatim (`cols.max(1)` — `cols` is already whole-stick by [`check_pointwise_cols`], and `0`
/// passes that check, so the `StickExtent` round-trip is not imposed on it); every other format
/// rounds at its own stick, which is a no-op for a whole-stick `cols` and the fix for a
/// sub-fp16-stick-but-whole-own-stick one (a per-row fp32 lane is 32, valid fp32, NOT a
/// 64-multiple — `pointwise_broadcast_opspec_df`'s own note).
pub(crate) fn pointwise_tile_op_df(
    rows: Extent,
    cols: Extent,
    y: Extent,
    n_operands: u32,
    df: Df,
) -> TileOp {
    let out_size = {
        let cols = cols.get();
        match df {
            Df::Fp16 => cols.max(1),
            Df::Fp32 => StickExtent::<Fp32>::new(cols)
                .expect("check_pointwise_cols_df already proved cols a whole fp32 stick")
                .elems(),
            // SENUINT32 — the integer pointwise form's own basis (4-byte / 32-element stick), the same
            // round-at-own-stick law the fp32 arm states. Reached from [`int_binary`] only; every
            // other pointwise caller keeps `Df::Fp16`/`Fp32` verbatim.
            Df::SenUint32 => StickExtent::<SenUint32>::new(cols)
                .expect("check_pointwise_cols_df already proved cols a whole SENUINT32 stick")
                .elems(),
            // FP8, the copy forms' basis (128-element stick): only the byte-moving relayouts reach
            // here at fp8 (stick permute, runs copy, bands copy), each stating whole sticks of its
            // `df`. An fp8 KV write of a 256-wide head scatters 2-stick rows, so it takes the
            // relayout path. Arithmetic at fp8 is still refused at [`elementwise_df`].
            Df::Fp8 => StickExtent::<Fp8>::new(cols)
                .expect("the copy forms state cols in whole fp8 sticks of their own df")
                .elems(),
            // ⛔ NO OTHER FORMAT REACHES HERE: [`elementwise_df`] refuses a non-fp16/fp32 `df` by
            // name before building a tile, and the copy forms carry fp16/fp32/senuint32/fp8 only.
            // Stated rather than `_`-ed so a new format is an E0004 here, at the seam that would
            // have to learn it.
            other => unreachable!("elementwise_df refused the {other:?} pointwise form by name"),
        }
    };
    // The width rounded to a stick of the op's own format is the target's number, not the dim's.
    let out = if out_size == cols.get() {
        cols
    } else {
        Extent::lit(out_size)
    };
    TileOp::new(
        TileOpKind::PointwiseOrReduce { n_operands },
        &[
            ItDim {
                dim: crate::wire::Dim::Mb,
                size: rows,
                is_reduction: false,
                is_stick: false,
                df,
            },
            ItDim {
                dim: crate::wire::Dim::Out,
                size: out,
                is_reduction: false,
                is_stick: true,
                df,
            },
            ItDim {
                dim: crate::wire::Dim::Y,
                size: if y.get() == 0 { Extent::lit(1) } else { y },
                is_reduction: false,
                is_stick: false,
                df,
            },
        ],
        df,
    )
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE PORTED BODIES. Each one is main's, verbatim below its door.
//
//  ⭐ EACH IS `pub`, AND THAT IS THE PUBLIC API. The name-keyed dispatch that used to call them is
//  `scratchy-target-spyre`'s `lower_ktir_to_superdsc::lower`, because two of them ([`attn_at`],
//  [`rope_at`]) are reached through a model-geometry const door whose match arms are generated from
//  the CONSUMER's model inventory. A third-party producer picks the body for its node kind and
//  crosses that door itself — the extraction's two recorded decisions ("the public API takes the
//  node kind explicitly", and "the caller crosses the geometry door"), made real.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// THE POINTWISE TABLE: an [`Elementwise`] kind's dxp op-func key and its arity.
///
/// ⛔ THE STRING IS A DESCRIPTOR NAME, NOT A LABEL. [`elementwise`] renders it as
/// `format!("{op_func}_o{tid}")`, and that name feeds the bundle FINGERPRINT — so each key here is
/// the EXACT `op_func_from_str` key, and the four that already shipped (`silu`, `gelu`, `multiply`,
/// `add`) keep their spelling to the byte. In particular `multiply` must NOT become `mul` and `gelu`
/// must NOT become `gelufwd`: those are `OpFunc::name()`'s dxp spellings, which the emitted
/// descriptor's `opFuncName` gets from the `OpFunc` — this key is the *input* to
/// `op_func_from_str`, a different string with a different job. The test module pins all four.
///
/// ⛔ ENUMERATED, NEVER `_`: a producer that gains a new elementwise kind is an E0004 here, which is
/// the whole reason the kind is not a `&str` any more.
pub fn elementwise_op_func(name: &str, kind: Elementwise) -> Result<(DeviceOp, usize), Error> {
    Ok(match kind {
        Elementwise::Silu => (DeviceOp::Silu, 1),
        // A REAL DDL primitive (`OpFunc::Gelu`), not a decomposition: the SFP
        // constant table ships gelu's polynomial, so this is one pointwise op.
        Elementwise::Gelu => (DeviceOp::Gelu, 1),
        Elementwise::Mul => (DeviceOp::Multiply, 2),
        Elementwise::Add => (DeviceOp::Add, 2),
        // ⛔ `Sub` WAS REFUSED HERE, AND THE STATED REASON WAS FALSE IN EVERY CLAUSE. It read "Sub
        // takes a [m, 1] broadcast operand that pw2 cannot express (see the two-operand arity
        // law)". There is no arity law on `pw2`; `In::col` expresses precisely the `[m, 1]` operand
        // and is live on card (`ktir_matmul_fp8`, `attn`, `rmsnorm`); and THIS FUNCTION NEVER CALLS
        // `pw2` — it calls `assemble_pointwise_seeded_from_tile`. A non-broadcasting subtract is
        // structurally identical to `add`/`multiply`, `OpFunc::Subtract` spells `"sub"`, and `"sub"`
        // is in the on-card-verified recognized set (`tests/superdsc_time_tile.rs`, asserted against
        // dxp's own `dscdefn.cpp opFuncsToString`). The reference evaluator permits `bc == ac ||
        // bc == 1` for Mul/Add/Sub ALIKE, so broadcasting was never Sub-specific either.
        //
        // The hazard the old refusal gestured at is real but general, and it is now guarded where it
        // belongs — [`pointwise_extents_agree`], for EVERY binary kind.
        Elementwise::Sub => (DeviceOp::Sub, 2),
        // ── The rest of the `OpFunc` pointwise set. Each already had an `OpFunc` variant AND an
        // `op_func_from_str` arm before this table named it, and most are already emitted on card by
        // the attention / rmsnorm / fp8-quantiser bodies; what was missing was only the door.
        Elementwise::Exp => (DeviceOp::Exp, 1),
        Elementwise::Log => (DeviceOp::Log, 1),
        Elementwise::Neg => (DeviceOp::Neg, 1),
        Elementwise::Rsqrt => (DeviceOp::Rsqrt, 1),
        Elementwise::Sqrt => (DeviceOp::Sqrt, 1),
        Elementwise::Abs => (DeviceOp::Abs, 1),
        Elementwise::Reciprocal => (DeviceOp::Reciprocal, 1),
        Elementwise::Sigmoid => (DeviceOp::Sigmoid, 1),
        Elementwise::Tanh => (DeviceOp::Tanh, 1),
        Elementwise::Mish => (DeviceOp::Mish, 1),
        Elementwise::RealDiv => (DeviceOp::RealDiv, 2),
        Elementwise::Maximum => (DeviceOp::Maximum, 2),
        Elementwise::Minimum => (DeviceOp::Minimum, 2),
        // The equality mask. `OpFunc::Equal` realizes as `EQUAL` into a BOOL state reg then
        // `SELECT(plus1, zero)` (`broadcast_ops.ddl:41`), so the wire-level result IS an fp16
        // 0.0/1.0 tensor — the same shape every pointwise here already emits, NOT a bool tile
        // needing a dtype lane of its own. NaN compares FALSE on the SFP unit, which is the
        // emulator's ordered `cmpf oeq` verbatim, so the numeric rung and the card compute the
        // same predicate. Used by the first-max sampler's one-hot selectors.
        Elementwise::Equal => (DeviceOp::Equal, 2),
        // The device's select: `where3(mask, a, b)` — the mask first, then the chosen-when-nonzero
        // and the chosen-when-zero operands (`broadcast_ops.ddl:291-296`).
        Elementwise::Where => (DeviceOp::Where3, 3),
        Elementwise::Identity => (DeviceOp::Identity, 1),
        // ⛔ THE DDL HAS NO PRIMITIVE FOR THESE TWO, AND SUBSTITUTING THE NEAREST ONE IS THE BUG.
        // `QuickGelu` is x·σ(1.702x) and `GeluErf` is the exact-erf gelu — neither is
        // `OpFunc::Gelu`'s tanh polynomial, so emitting "gelu" for them would run a DIFFERENT
        // function and report success. There is no `OpFunc` variant for either.
        //
        // They reach this emitter because the SHARED front end now expresses the whole
        // arch vocabulary — that is the point: the op exists in the IR, and the TARGET
        // says whether it has a kernel. Before, the lowering panicked for everyone.
        Elementwise::QuickGelu | Elementwise::GeluErf => {
            return err(format!(
                "Elementwise({kind:?}) {name} has no dxp DDL primitive: quick-gelu is x·σ(1.702x) \
                 and exact-erf gelu is the erf form, while OpFunc::Gelu is a TANH polynomial — \
                 emitting \"gelu\" for either would run a DIFFERENT function and report success. \
                 There is no OpFunc variant for either, so a target that needs them must decompose \
                 them in the producer."
            ));
        }
    })
}

/// ⛔⛔⛔ THE GUARD FOR THE FACT THIS EMITTER NEVER CHECKED: every operand is addressed at the
/// OUTPUT's extent, so an operand of a DIFFERENT extent is silently mis-addressed.
///
/// [`pointwise_opspec_from_tile`](crate::ir::bridge::tiled_op_sdsc_op::pointwise_opspec_from_tile)
/// computes `device_dims` ONCE — off the tile, which [`elementwise`] builds from the OUTPUT's
/// `[node_rows, c_len]` — and hands the SAME dims to every `TensorArg` it makes, inputs and output
/// alike. Nothing downstream re-reads an input's own view. So a `[1, n]` row-broadcast source or a
/// `[m, 1]` per-row scalar is addressed as a full `[rows, cols]` dense tile: the descriptor walks
/// past the end of the operand and every row after the first reads the wrong bytes. It compiles, it
/// bakes, and it reports success.
///
/// ⛔ IT IS A REFUSAL, NOT A WARNING, AND IT IS NOT SPECIAL-CASED. A broadcast operand IS
/// expressible on this device — but only through the [`EwOperand`](crate::emit::EwOperand) builders,
/// `pw2` with `In::col`, which mark the operand out-broadcast so the descriptor states the
/// broadcast. This seeded whole-tensor path has no way to say it, so the only honest answer is to
/// name the operand and stop.
///
/// ⭐ EVERY INPUT, NOT JUST A BINARY'S SECOND. The builder gives a unary's single input the output's
/// dims too, so the same silence applies; the invariant is "all operands share the output's extent",
/// and stating it per-arity would be the scattered logic this crate exists to avoid.
/// ⭐⭐⭐ TWO FORMS, ONE LAW — [`OperandView::of`], the ONE typed predicate behind this selector
/// and the descriptor's basis picker ([`pointwise_rows`]) alike: every operand must hold the op's
/// row sweep (`rows` — the basis `pointwise_rows` reads off the OUTPUT), and the form an operand
/// holds it in is the operand's own. THE NEW ADMISSION SET (auditor-ruled, #1112) beyond the old
/// law is exactly `{cover = the full view ∧ r_len == rows}`: the split program's windowed operand
/// whose cover spans the view — the case the old, cover-selected law sent to the view form and
/// refused. The window form is checked FIRST so the cover never overrides what the operand's own
/// window states; the view form takes the cover `(0, v_rows)` as the folded family leader's own
/// EVIDENCE, never as the selector.
///
/// The c_len equality is unchanged — the op's width is one number every operand shares.
/// `what` is the refusal's label — the caller's own kind spelling (`Elementwise({kind:?})`, or
/// [`int_binary`]'s `IntBinary`), so the message names the door that refused it.
fn pointwise_extents_agree(
    name: &str,
    what: &str,
    ins: &[Region],
    out: &Region,
    rows: u32,
) -> Result<(), Error> {
    for (i, x) in ins.iter().enumerate() {
        // ⭐ THE SELECTOR'S READER OF [`OperandView::of`] — the one predicate the descriptor's
        // basis picker ([`pointwise_rows`]) reads too, so what admits here is what the
        // descriptor addresses.
        if OperandView::of(x, rows).is_none() || x.c_len.get() != out.c_len.get() {
            // The message picks its form the same way — an operand whose own window is its
            // view is told its extent disagrees; a windowed one is told which window.
            if OperandView::of(x, x.v_rows.get()).is_some() {
                return err(format!(
                    "{what} {name}: input {i} t{} is `[{}, {}]` (view rows × window \
                     cols) but the output t{} is `[{}, {}]`, and this emitter addresses EVERY operand \
                     at the OUTPUT's extent — `pointwise_opspec_from_tile` computes `device_dims` once \
                     from the output tile and hands the same dims to every TensorArg, so nothing \
                     downstream ever reads this input's own view. The descriptor would read a {}-row × \
                     {}-col tile out of a {}-row × {}-col operand, running off its end and taking the \
                     wrong bytes for every row after the first — silently, and reporting success. \
                     A row-broadcast `[1, n]` source or a per-row `[m, 1]` scalar is expressible only \
                     through the EwOperand builders (`pw2` + `In::col`), which mark the operand \
                     out-broadcast so the descriptor STATES the broadcast; this seeded whole-tensor \
                     path cannot express it, so it refuses rather than mis-address it.",
                    x.tid,
                    x.v_rows.get(),
                    x.c_len.get(),
                    out.tid,
                    out.v_rows.get(),
                    out.c_len.get(),
                    rows,
                    out.c_len.get(),
                    x.v_rows.get(),
                    x.c_len.get(),
                ));
            }
            return err(format!(
                "{what} {name}: input {i} t{}'s window is `[{}, {}]` at row {} of its \
                 `[{}, {}]` view, but the op sweeps `[{}, {}]` (the output t{}'s basis) — a windowed \
                 operand must hold the sweep as its OWN window (`r_len` the sweep, fitting the view), \
                 or the descriptor would read the wrong rows of this operand for the rows the output \
                 states. The column extent is shared (`c_len`), so a mismatch there is the same \
                 refusal; a row-broadcast `[1, n]` source or a per-row `[m, 1]` scalar is expressible \
                 only through the EwOperand builders (`pw2` + `In::col`), which state the broadcast.",
                x.tid,
                x.r_len.get(),
                x.c_len.get(),
                x.r_start,
                x.v_rows.get(),
                x.v_cols.get(),
                rows,
                out.c_len.get(),
                out.tid,
            ));
        }
    }
    Ok(())
}

/// WHICH AXIS a pointwise operand is broadcast along.
///
/// The three are not interchangeable and the device says which through a different [`In`] builder, so
/// they are a variant rather than a `bool`: [`In::col`] marks the operand out-broadcast (a per-row
/// scalar sprayed along the stick axis) and [`In::mb`] marks it mb-broadcast (a row vector sprayed
/// down the rows). Emitting one for the other reads a `[m, 1]` operand as a `[1, n]` and takes the
/// wrong bytes for every row after the first. [`In::y_broadcast`] marks the ROW-SPLIT form — a
/// multi-row `[mb, out]` source sprayed down the op's LEADING dim — whose count is carried in the
/// variant because the op's `[mb, out, y]` facts are a function of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BcastAxis {
    /// `[m, 1]` → `[m, n]`: a per-row scalar (a row reduction's result) sprayed along the columns.
    /// The softmax's `m[:, None]` and `l[:, None]`.
    Col,
    /// `[1, n]` → `[m, n]`: a row vector (an rmsnorm gain) sprayed down the rows. `n1[None, :]`.
    Mb,
    /// `[mb, out]` → `[y, mb, out]` or `[mb, y, out]`: a MULTI-row source sprayed `y` times along
    /// the rows — the row-split form. OUTER: down a new LEADING dim, the batched paged-decode
    /// kernel's J-slot merge (`[64, 4] -> [4, 64, 4]`, `Dimensions=[0]` over a source the walk-back
    /// proved to be `y·mb` rows). INNER: down the dim just before the stick, each source row
    /// repeated `y` times in a row (a decode batch's mask over its query-head group). The count is
    /// the broadcast's own stated extent; the consumer checks it against the source region's frame
    /// ([`crate::sdsc_abstract::RegionFrame::split_rows`]) before building the operand.
    Y(Spray),
}

/// A row spray: `count` copies of a multi-row source, at `order` among the op's rows
/// ([`crate::emit::SprayOrder`]), of the source's whole rows or of one value per source row
/// ([`SprayOf`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spray {
    pub count: u32,
    pub order: crate::emit::SprayOrder,
    pub of: SprayOf,
}

/// What a row spray copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprayOf {
    /// The source's whole `[mb, out]` rows.
    Tile,
    /// One value per source row, sprayed along the stick as well — a per-row scalar (`Col`)
    /// sprayed down a leading axis too (`[B, KV, G] -> [J, B, KV, G, block]`, a decode batch's
    /// one-chunk running max against its scores), or repeated in a row down the axis before the
    /// stick (`[K, 1, 1] -> [K, G, block]`, each of `K` values over its own `G` rows). The source is the reduction's `[rows, 1]`
    /// column at one stick per row, read at `out`'s stride-0 stick and `y`'s stride-0 dim.
    RowScalars,
}

impl Spray {
    pub const fn outer(count: u32) -> Spray {
        Spray {
            count,
            order: crate::emit::SprayOrder::Outer,
            of: SprayOf::Tile,
        }
    }

    pub const fn inner(count: u32) -> Spray {
        Spray {
            count,
            order: crate::emit::SprayOrder::Inner,
            of: SprayOf::Tile,
        }
    }

    pub const fn outer_row_scalars(count: u32) -> Spray {
        Spray {
            count,
            order: crate::emit::SprayOrder::Outer,
            of: SprayOf::RowScalars,
        }
    }

    pub const fn inner_row_scalars(count: u32) -> Spray {
        Spray {
            count,
            order: crate::emit::SprayOrder::Inner,
            of: SprayOf::RowScalars,
        }
    }
}

/// main's `lower_elementwise_node` (main 8362-8432). Its door: the [`Elementwise`] kind is stated by
/// the caller, the operand names are the parameters, and the row count is the node's ([`node_rows`] —
/// the producer row-blocks a region wider than the LX holds, so the first window is not the node).
///
/// `bcast[i]` is the axis input `i` is broadcast along, `None` for a dense operand. The caller proves
/// it from the program (see `whole_function::program_broadcast_chains`, which reads the
/// `expand_shape`'s degenerate dim and cross-checks the `linalg.broadcast`'s `Dimensions`, then
/// checks the axis against the resolved source's own extent). An empty slice means "no operand is
/// broadcast", which is every existing caller.
pub fn elementwise<T: crate::collective::Tp>(
    name: &str,
    kind: Elementwise,
    r: &[Region],
    bcast: &[Option<BcastAxis>],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let tile = EwTile { df: Df::Fp16 };
    elementwise_df(name, kind, r, bcast, tile, sym_id_base, layout)
}

/// [`elementwise`] at a stated [`Df`] — the torch-spyre fp32-rmsnorm precedent's own door
/// ([`pointwise_broadcast_opspec_df`](crate::emit::pointwise_broadcast_opspec_df)): an op whose
/// RESULT is fp32 (the widen island's
/// multiply-add) states `df` on every `ItDim`, the `TileOp`, and every `TensorArg`, because the
/// stick basis and the `dataFormat_`/`wordLength` the descriptor declares are properties of the
/// ACTUAL dtype — an fp16-annotated descriptor over fp32 buffers mis-stripes every stick.
///
/// ⛔⛔ THE fp32 FORMS ADMITTED HERE ARE THE DENSE CORNER-FREE ONE AND THE BROADCAST ONE, AND THE
/// OTHER ARMS REFUSE THEM BY NAME RATHER THAN EMIT THEM UNSTATED:
///   * the SEEDED whole-tensor path ([`assemble_pointwise_seeded_from_tile`]) cannot state `df`
///     at all — its `TensorArg`s carry no `with_df` — so an fp32 op routed there would emit an
///     fp16-annotated descriptor over fp32 buffers: right shape, wrong `dataFormat_`, silently.
///     The fp32 dense form therefore rides the [`EwOperand`] builder
///     ([`assemble_pointwise_broadcast_off_from_tile`], all-`In::full` operands — the documented
///     degenerate case of the generalization), which threads `tile_op.df` into every arg.
///   * a BROADCAST operand rides the SAME df-carrying builder — the operand modes
///     (`In::col`/`In::mb`/`In::y_broadcast`) are broadcast FLAGS plus a column offset,
///     df-agnostic — so the arm's whole stick basis ([`elementwise_broadcast`]: the Col storage
///     width, the per-row one-stick fold, the Y-mode frame, the tile's out dim) is stated at
///     `df.elems_per_stick()`/`df` via [`pointwise_tile_op_df`], and an fp32 broadcast lowers as
///     the generalization of the fp16 arm. `Df::Fp16` keeps that path byte-identical — every
///     `df`-stated expression reduces to the fp16 constant it replaced.
///   * the PER-ROW one-stick chain ([`elementwise_per_row`], lane 0 of a 64-element fp16 stick)
///     and the CORNERED windows ([`chunk_window`]/[`band_corner`] address in `Df::Fp16`
///     elements) are fp16-proven forms; an fp32 op in either shape is a form this door has not
///     proven, and it is refused by name here rather than mis-addressed.
pub fn elementwise_df<T: crate::collective::Tp>(
    name: &str,
    kind: Elementwise,
    r: &[Region],
    bcast: &[Option<BcastAxis>],
    tile: EwTile,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let EwTile { df } = tile;
    let (op, arity) = elementwise_op_func(name, kind)?;
    let op_func = op.op_func();
    // ⭐ SPLIT WITHOUT THE BASE-ADDRESS GUARD: the dense arm below places row corners
    // per-operand (the windowed emission), so which operands are inputs is a fact about the
    // parameter list, not about how one arm addresses them. The arms that CANNOT carry a corner
    // are refused it by the guard just below; every other body keeps `split_out`'s guard.
    let (ins, out) = split_regions(name, r, layout, arity, &[])?;
    if !bcast.is_empty() && bcast.len() != ins.len() {
        return err(format!(
            "Elementwise({kind:?}) {name}: {} broadcast flags for {} inputs — the flags are \
             POSITIONAL (flag `i` selects input `i`'s operand mode), so a length mismatch would \
             address some other operand as the vector",
            bcast.len(),
            ins.len(),
        ));
    }
    // ⛔ A UNARY'S ONLY INPUT CANNOT BE THE BROADCAST. `f(vector) -> tile` is not a pointwise op at
    // all — it is a broadcast MATERIALIZATION with an `f` applied, and emitting it as one would put
    // the whole output's worth of work on a descriptor whose only input is one lane per row. The
    // ONE unary that IS a materialization is the byte move: `identity` over a spray writes the
    // dense tile the spray states (the walk's spray materializer, the form [`fill`] emits over a
    // sprayed scalar). Every other unary is named rather than given a meaning here.
    if arity == 1 && op != DeviceOp::Identity && bcast.iter().any(Option::is_some) {
        return err(format!(
            "Elementwise({kind:?}) {name}: the only input of a unary op is marked broadcast, so the \
             output would be a SPRAY of a vector rather than a function of a tile. A broadcast is an \
             operand mode of an op that also reads a dense operand; a materialization is the byte \
             move's, and this door does not invent another"
        ));
    }
    // ⛔⛔⛔ THE BROADCAST AND PER-ROW ARMS CANNOT CARRY A CORNER — COLUMN OR ROW — AND ONE NEVER
    // REACHES THEM FROM THIS FRONT END. A broadcast operand is addressed at its OWN extent (`In::col`:
    // one lane per row; `In::mb`: one row of values) and the per-row chain writes LANE 0 of a
    // one-stick output at the buffer base — neither form can state "columns
    // `[c_start, c_start+c_len)` of a wider stick-blocked tensor" (what a column-blocked chunk is)
    // nor "rows `[r_start, r_start+r_len)` of a taller one" (what a banded program's window is).
    // The column-tiling set (`subtile_ir.rs`: `EwKind::Silu | Mul | Add`, `ScalarMul`, `SiluMul`)
    // is all DENSE, so a corner arriving at either arm is a producer shape this door refuses BY
    // NAME rather than mis-addressing — the same contract `base_addressed` states for a row corner
    // on every other body. The DENSE arm below carries both corners; this guard is what keeps the
    // other two from silently dropping them.
    // ⭐ EXCEPT ONE ROW OF A ONE-STICK SOURCE READ AS A ROW VECTOR ([`mb_row_at`]): that row is one
    // stick at a known element of the stick-major source, which `In::mb_at` places exactly; AND A
    // ROW OF A WIDER ONE BESIDE A WIDER OUTPUT ([`mb_rows_by_column`]), whose column-wise spray
    // places the row at each column.
    // ⭐ AND A ROW-SPLIT SOURCE'S ROW WINDOW where its spray runs column-wise ([`y_body`]), which
    // addresses every operand at its own row window (a trip's experts' rows of a per-channel scale,
    // each sprayed over the trip's tokens).
    // ⭐ AND A DENSE OPERAND'S ROW BAND beside a flat broadcast ([`flat_broadcast`]), which that
    // form addresses as the dense arm does ([`band_corner`]).
    let corner_free_or_placed = |(i, x): (usize, &Region)| {
        let mode = bcast.get(i).copied().flatten();
        (x.c_start == 0 && x.r_start == 0)
            || (x.c_start == 0 && mode.is_none() && flat_broadcast(&ins, bcast, &out, df))
            || mb_row_at(x, mode, df).is_some()
            || (x.c_start == 0 && mb_rows_by_column(x, mode, &out, df))
            || (x.c_start == 0
                && matches!(mode, Some(BcastAxis::Y(_)))
                && matches!(
                    y_body(&ins, bcast, &out, df, layout),
                    YBody::ByColumn | YBody::BySourceRow
                ))
    };
    if (bcast.iter().any(Option::is_some) || out.c_len.get() == 1)
        && (out.c_start != 0
            || out.r_start != 0
            || !ins.iter().enumerate().all(corner_free_or_placed))
    {
        let (who, corner) = ins
            .iter()
            .map(|x| (format!("input t{}", x.tid), x))
            .chain(std::iter::once((format!("the output t{}", out.tid), &out)))
            .find(|(_, x)| x.c_start != 0 || x.r_start != 0)
            .map(|(who, x)| {
                let corner = if x.c_start != 0 {
                    format!("column corner {}", x.c_start)
                } else {
                    format!("row corner {}", x.r_start)
                };
                (who, corner)
            })
            .unwrap_or_default();
        return err(format!(
            "Elementwise({kind:?}) {name}: {who} states {corner} of its view, and the \
             arm this shape routes to (a broadcast operand or the per-row one-stick chain) \
             addresses its operands at the BUFFER BASE or at a broadcast mode — neither can place \
             a column window, and neither a row corner (`base_addressed`'s own argument). A \
             column-blocked chunk or a banded window is DENSE elementwise; the dense arm carries \
             both corners, so give the broadcast/per-row chains whole-tensor regions.",
        ));
    }
    // ⛔⛔⛔ THE NON-fp16 GATE — everything below this block is the fp16-proven machinery, and a
    // non-fp16 op may take only the DENSE CORNER-FREE form and the BROADCAST form (the module doc
    // above states why each other arm refuses). The forms admitted: `Df::Fp32`, no per-row output,
    // no corner on any operand — the whole-stick `[rows, cols]` fp32 multiply-add of the widen
    // island, emitted through the df-carrying [`EwOperand`] builder at offset 0 — and the
    // broadcast form, routed to [`elementwise_broadcast`] with the `df` so the arm states its
    // whole stick basis at `df.elems_per_stick()`/`df` instead of the fp16 constants.
    if df != Df::Fp16 {
        // A move is of bytes, not values: an fp8 `identity` is the copy forms' own op
        // ([`pointwise_tile_op_df`]'s fp8 basis), so it takes the fp32 arms' forms at fp8's stick.
        // Arithmetic at fp8 is refused.
        let moves_bytes = df == Df::Fp8 && kind == Elementwise::Identity;
        if !matches!(df, Df::Fp32) && !moves_bytes {
            return err(format!(
                "Elementwise({kind:?}) {name}: the op's result format is {df:?}, and this door \
                 lowers pointwise ops in Fp16 and Fp32 only (and an fp8 identity, a move of its \
                 bytes) — the stick basis, the operand modes \
                 and the window offsets below are all stated on one of those two, so any other \
                 format is a producer form this door refuses by name rather than guessing a \
                 basis for"
            ));
        }
        if out.c_len.get() == 1 {
            return err(format!(
                "Elementwise({kind:?}) {name}: a per-row one-stick fp32 output — the one-stick \
                 chain rides lane 0 of a 64-element fp16 stick ([`elementwise_per_row`]'s own \
                 law), and the broadcast arm's one-stick fold would state the width at the fp32 \
                 stick over a form this door has not proven. The fp32 per-row output is refused \
                 by name rather than emitted on an unproven basis"
            ));
        }
        if bcast.iter().any(Option::is_some) {
            return elementwise_broadcast(
                BcastReq {
                    name,
                    what: &format!("Elementwise({kind:?})"),
                    op_func,
                    ins: &ins,
                    out: &out,
                    bcast,
                    df,
                },
                sym_id_base,
                layout,
            );
        }
        // ⭐ A ROW BAND OF A WHOLE-COLUMN TENSOR IS ADDRESSED AT `df`'s STICK BASIS: its corner is
        // a row of its parent ([`band_corner`] at `df`), and its columns are the parent's whole
        // width, so the sweep is the parent's stored row. A COLUMN window — a corner or a width
        // narrower than its view — is a shape this door has not proven at a non-fp16 format, and
        // is refused by name rather than mis-addressed.
        let whole_cols = |x: &Region| x.c_start == 0 && x.c_len.get() == x.v_cols.get();
        if !(whole_cols(&out) && ins.iter().all(whole_cols)) {
            return err(format!(
                "Elementwise({kind:?}) {name}: a COLUMN-WINDOWED {df:?} op — a corner or a width \
                 narrower than its view on the stick axis is a shape this door has not proven at a \
                 non-fp16 format. It is refused by name rather than mis-addressed"
            ));
        }
        // ⭐ A ROW NARROWER THAN THE POINTWISE UNIT WALKS THE WHOLE UNIT, as an fp16 one walks its
        // stick: the buffers it addresses are reserved at the same width
        // ([`DeviceWidth::for_pointwise_row`]), and the lanes past the row are pad nobody reads.
        let cols = DeviceWidth::for_pointwise_row(out.c_len.get(), df).get();
        check_pointwise_cols_df(cols, "Elementwise", out.tid, df)?;
        let rows_e = pointwise_rows(name, &out)?;
        let rows = rows_e.get();
        pointwise_extents_agree(name, &format!("Elementwise({kind:?})"), &ins, &out, rows)?;
        let op_name = format!("{op_func}_o{}", out.tid);
        // HANDLE-FLOW, the broadcast arm's own discipline: the handles are bound once and the
        // operands borrow them, because an `EwOperand` holds a `&Stk` that must outlive the
        // builder call. All-dense `In::full` — the documented degenerate case of the
        // generalization — with the `df` riding the `TileOp` into every `TensorArg`.
        // Every handle declares its STORAGE — its view's rows at the padded `cols` — so a band's
        // corner addresses within its parent.
        let out_h = rb(&out.name(), out.v_rows.get(), cols);
        let in_names: Vec<String> = ins.iter().map(|x| x.name()).collect();
        // Every operand is swept at the padded `cols` the output is (their extents agree, above).
        let in_handles: Vec<_> = in_names
            .iter()
            .zip(ins.iter())
            .map(|(n, x)| rb(n, x.v_rows.get(), cols))
            .collect();
        let ew: Vec<_> = in_handles
            .iter()
            .zip(ins.iter())
            .map(|(h, x)| dense_operand(name, h, x, rows, df))
            .collect::<Result<Vec<_>, Error>>()?;
        let out_off: crate::addr::OutCorner = if is_whole_view(&out, rows) {
            crate::addr::DevOff::ZERO.into()
        } else {
            crate::addr::OutCorner::Row(band_corner(name, rows, &out, df)?)
        };
        let (mb, out_ext) = (rows_e, Extent::lit(cols));
        let tile_op = pointwise_tile_op_df(mb, out_ext, Extent::lit(1), arity as u32 + 1, df);
        return Ok(vec![assemble_pointwise_broadcast_off_from_tile(
            &op_name,
            &tile_op,
            op_func,
            rows,
            cols,
            &ew,
            &out_h,
            out_off,
            sym_id_base,
            layout,
        )?]);
    }
    if bcast.iter().any(Option::is_some) {
        // `df` is `Fp16` here (the non-fp16 gate above returned or routed already), so this is
        // the proven arm verbatim — the `df` parameter exists for the gate's fp32 route, which
        // lands in the same body with the stick basis stated at `df.elems_per_stick()`.
        return elementwise_broadcast(
            BcastReq {
                name,
                what: &format!("Elementwise({kind:?})"),
                op_func,
                ins: &ins,
                out: &out,
                bcast,
                df,
            },
            sym_id_base,
            layout,
        );
    }
    // ⭐⭐⭐ THE PER-ROW CHAIN TAKES THE ONE-STICK ARM — see [`elementwise_per_row`]. A `[rows, 1]`
    // output is the running-max/alpha/denominator chain of an online softmax, which the
    // hardware-proven attention body lowers at one stick wide (value in lane 0), not one column.
    if out.c_len.get() == 1 {
        return elementwise_per_row(name, kind, (&ins, &out), sym_id_base, layout);
    }
    // ⛔ THIS COMMENT USED TO SAY `assemble_pointwise` EMITS THE SFP POLYNOMIAL TABLE "via
    // `constant_info(op_func)`". THERE IS NO SUCH FUNCTION. `constant_info` is a local in `emit_sdsc`
    // derived from the TYPED `op.op_info`, and the table is gated on
    // `OpFunc::needs_sfp_const_table()`, whose body is `let _ = self; false` — UNCONDITIONALLY false.
    // So `OpInfo::SfpConstTable` is never selected and `sfp_constant_table()` is dead on this path.
    //
    // That is not an accident: the crate's own note on `needs_sfp_const_table` records that shipping a
    // 20-entry table SHADOWED the DDL's internal Newton bit-trick constants and made `rsqrt` compute
    // `1/x`, and the fix was to stop shipping it rather than to hand-build the iteration. The DSM fills
    // them. A comment claiming we emit the table describes the bug, not the fix.
    let cols = out.c_len.get();
    // ⭐ THE SWEEP IS COMPUTED BEFORE THE EXTENTS LAW, because the law is now stated OVER it: a
    // windowed (banded) output's sweep is its window, not its whole view, and the operands are
    // held to that basis ([`pointwise_extents_agree`]'s two-basis law below).
    let rows_e = pointwise_rows(name, &out)?;
    let rows = rows_e.get();
    pointwise_extents_agree(name, &format!("Elementwise({kind:?})"), &ins, &out, rows)?;
    let op_name = format!("{op_func}_o{}", out.tid);
    // ⛔⛔⛔ A COLUMN-BLOCKED CHUNK IS DENSE ELEMENTWISE WITH A CORNER, AND THE CORNER MUST RIDE
    // EVERY OPERAND — the 12b gemma-4 garbage. `subtile_ir.rs`'s column-tiling set
    // (`EwKind::Silu | Mul | Add`, `ScalarMul`, `SiluMul`) splits a wide op into nb-blocks that
    // SHARE one output tensor; `SiluMul`'s body (`silumul`) carries each chunk's `region.cols.start` through `col_of`, but this door emitted every chunk
    // at offset 0 — so chunk 1 RE-COMPUTED chunk 0's columns at base 0 and the columns past the
    // first block were NEVER WRITTEN. MEASURED on the 12b card run: the gated-act product
    // `t1121[8192..15360]` read back ALL ZERO at every one of 48 layers, the down-GEMM contracted
    // a half-zero activation (residual row-norm correlates 0.937 with the chunk-1 activation
    // norm), and |d_card|/|d_emu| = 0.687 against sqrt(8192/15360) = 0.73 predicted for a missing
    // chunk. The tiny fixture never split (one block), which is why the class was invisible at
    // small geometry. The fix is `silumul`'s own mechanism, verbatim: every read `In::sliced`
    // through `col_of(rows, full_cols, c_start)`, the write at the same corner, `full_cols` the
    // WHOLE tensor width (`c_start + c_len`) because the nest's row stride is a property of the
    // storage, not of this chunk's view.
    //
    // ⭐ A WHOLE-TENSOR PROGRAM KEEPS THE SEEDED EMISSION, BYTE-IDENTICAL. The `broadcast_off`
    // path and the seeded path produce different `TensorArg` forms at offset 0 (rank-2
    // stick-major vs the seeded rank-3), and every whole-tensor elementwise program this crate
    // has ever baked went through the seeded one — nine-plus fixtures verified on card. The
    // offset is the ONLY thing this change adds, so it is the only thing that may change the
    // bytes: any corner on any operand routes to the offset form, and a corner-free program does
    // not.
    //
    // ⛔ AND "CORNER-FREE" MEANS ROWS TOO. The seeded form addresses every operand at the buffer
    // base — a banded op whose every COLUMN corner happens to be 0 (a rope copy's first half)
    // would silently read the wrong band at the base if the row corner were not part of this
    // gate. The row term joins the column term here rather than in `base_addressed`, because the
    // arm below this one CAN place it.
    //
    // ⛔ AND "BASE" MEANS THE WHOLE VIEW. The seeded form presents every operand as a whole
    // `[rows, cols]` tensor — a split piece's head block (rows `[0, 42)` of a 64-row value)
    // has every corner 0 but a TALLER view, and seeding it would declare the parent a
    // `[42, cols]` tensor of its own: the op's own bytes would be right, but the buffer the
    // program states is the parent's, and the piece's mint is the sweep the program states.
    // Such an operand is a row band of a taller parent and routes to the banded form below,
    // which carries the parent's row count by type.
    //
    // ⭐ A WHOLE AXIS WALKS ITS STICK-PADDED STORAGE ([`StickExtent::padding`]): every operand here
    // is its whole tensor, so a sub-stick width is the axis's whole width, and the allocator's
    // whole sticks are what the op sweeps — the pad lanes computed unmasked, as the vendor's own
    // pointwise computes them. A sub-stick COLUMN WINDOW of a wider tensor has no pad of its own
    // (its next lanes are its neighbour's columns), so the windowed forms below keep the
    // whole-stick law.
    if out.c_start == 0
        && ins.iter().all(|x| x.c_start == 0)
        && is_whole_view(&out, rows)
        && ins.iter().all(|x| is_whole_view(x, rows))
        && out.c_len.get() == out.v_cols.get()
        && ins.iter().all(|x| x.c_len.get() == x.v_cols.get())
    {
        let in_names: Vec<String> = ins.iter().map(|x| x.name()).collect();
        let in_refs: Vec<&str> = in_names.iter().map(|s| s.as_str()).collect();
        let out_ext = StickExtent::<Fp16>::padding(cols)
            .map_err(|message| Error {
                message: format!("Elementwise({kind:?}) {name}: {message}"),
            })?
            .extent();
        let tile_op = pointwise_tile_op(rows_e, out_ext, Extent::lit(1), arity as u32 + 1);
        let op = assemble_pointwise_seeded_from_tile(
            &op_name,
            &tile_op,
            op_func,
            &in_refs,
            &out.name(),
            sym_id_base,
            layout,
        )?;
        return Ok(vec![op]);
    }
    // ⭐ A WHOLE COLUMN AXIS WALKS ITS STICK-PADDED STORAGE IN A BAND TOO: a row band whose columns
    // are its tensor's whole width owns each row's stick, pad lanes included, so the band sweeps the
    // stick as the whole-view arm above does. A sub-stick column window has no pad of its own and
    // keeps the whole-stick law.
    let whole_cols = |x: &Region| x.c_start == 0 && x.c_len.get() == x.v_cols.get();
    let padded = whole_cols(&out) && ins.iter().all(whole_cols);
    let stored = |c: u32| -> Result<u32, Error> {
        if padded {
            Ok(StickExtent::<Fp16>::padding(c)
                .map_err(|message| Error {
                    message: format!("Elementwise({kind:?}) {name}: {message}"),
                })?
                .extent()
                .get())
        } else {
            Ok(c)
        }
    };
    let cols = stored(cols)?;
    check_pointwise_cols(cols, "Elementwise", out.tid)?;
    // ⛔⛔⛔ THE CORNERS ARE PER-OPERAND, AND THE PAIRING IS THE PROGRAM'S OWN — the rotate-half
    // finding. The old law here required every input's column corner to equal the output's,
    // because the tiling front end mints one block per operand set and nothing else was known to
    // reach this arm. But a rotate-half rope pairs the halves' windows over ONE view: `x1` reads
    // columns `[0, 64)` while `x2` reads `[64, 128)` of the SAME tensor, and each product's
    // operands sit at their OWN corners (`x1·cos` reads `x1@0` against `cos@0`, `x2·sin` reads
    // `x2@64` against a `sin` window of its own view) — a single shared corner cannot state any
    // of it. So the corner is per-operand now: every operand — input or output — is addressed at
    // the window ITS OWN region states, and the extents law above is what makes that safe (every
    // operand holds the same `[rows, cols]` sweep; only the corner differs). Equal corners —
    // every column-blocked chunk the front end mints — emit exactly the bytes the shared-corner
    // form did: same offset on every operand, same [`crate::addr::ColWindow`].
    //
    // ⭐ TWO FORMS, ONE BUILDER, PICKED BY THE FRAME. A WHOLE operand — row corner 0 and the
    // view at the op's own row count — is a whole-stick COLUMN window of a same-rows
    // stick-major parent: a [`crate::addr::ColWindow`], so the piece is presented stick-major
    // and the work-division law reaches it (#622; the 12b gemma-4 chunk family, card-proven).
    // Any other operand is a BAND — a row band of a taller view, at row 0 of a taller parent
    // (a split piece's head block) or at a nonzero row corner (one core's band of a banded
    // program) — and is a [`crate::addr::RowWindow`] through [`band_corner`]: the same
    // rectangle at `(r_start, c_start)` of the parent, carrying the parent's row count so the door
    // states it as the operand's `mb` pitch (`TensorArg::with_pitch`, back gap `parent − rows`) and
    // strides the parent's column planes at the parent's pitch (card-proven bit-exact on
    // multi-stick bands).
    let out_off: crate::addr::OutCorner = if is_whole_view(&out, rows) {
        chunk_window(name, rows, &out)?.into()
    } else {
        crate::addr::OutCorner::Row(band_corner(name, rows, &out, Df::Fp16)?)
    };
    // HANDLE-FLOW, `silumul`'s own discipline: the handles are bound once and the operands
    // borrow them, because an `EwOperand` holds a `&Stk` that must outlive the builder call.
    // ⭐ AND THE HANDLE DECLARES THE **STORAGE**, NOT THE WINDOW: each region's own view
    // `[v_rows, v_cols]` — the parent the corner arithmetic (`chunk_window`/`band_corner` over
    // `rc_of`'s nest) addresses within. A handle declared at the window `[rows, cols]` makes the
    // corner itself past-the-end (chunk 1 of the `[25, 15360]` MLP intermediate: corner 204800
    // against a 179200-element declaration), which the operand mint refuses — the same
    // annotation-only dims the `rbo` comment promises nothing reads but the checks.
    let out_h = rb(&out.name(), out.v_rows.get(), stored(out.v_cols.get())?);
    let in_handles: Vec<_> = ins
        .iter()
        .map(|x| Ok(rb(&x.name(), x.v_rows.get(), stored(x.v_cols.get())?)))
        .collect::<Result<Vec<_>, Error>>()?;
    let ew: Vec<_> = in_handles
        .iter()
        .zip(ins.iter())
        .map(|(h, x)| {
            Ok(if is_whole_view(x, rows) {
                In::col_window(h, chunk_window(name, rows, x)?).ew()
            } else {
                In::row_window(h, band_corner(name, rows, x, Df::Fp16)?).ew()
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let (mb, out_ext) = (rows_e, Extent::lit(cols));
    let tile_op = pointwise_tile_op(mb, out_ext, Extent::lit(1), arity as u32 + 1);
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &op_name,
        &tile_op,
        op_func,
        rows,
        cols,
        &ew,
        &out_h,
        out_off,
        sym_id_base,
        layout,
    )?])
}

/// ⛔⛔⛔ EVERY OPERAND A COLUMN-BLOCKED PIECE NAMES IS ADDRESSED AT THAT PIECE's WINDOW — the class law,
/// checked on what was EMITTED, not on what a body meant to emit.
///
/// The front end column-tiles a wide pointwise node into pieces that share one output tensor
/// (`subtile_ir.rs`: `Elementwise(Silu | Mul | Add)`, `ScalarMul`, `SiluMul`). Each piece's [`Region`]s state their corner; a body that drops it emits every
/// piece at the buffer base, and the columns past the first piece are never written. That happened
/// twice: `elementwise` (the gemma-4 12b gated-act product, half zero) and `scalarmul_scaled` (granite's
/// logits past column 8191, never written). Both bodies passed every test of their own, because each
/// test asked the body and the body agreed with itself.
///
/// So this asks the emission. For every op of the node and every operand binding naming a tensor the
/// program windows at a corner — a COLUMN corner, or the ROW corner of a banded window, which the
/// windowed pointwise emission places the same way — the binding's `offset_elems` must be that
/// window's corner in the tensor's storage (`rc_of` over the region's own view, the plane term
/// `c/64·v_rows·64` plus the row term; at row 0 it is the column corner alone); the node's ops must
/// start at least one write at the output's corner. A body that ignores a stated corner cannot
/// produce a bundle: the door returns this `Err` and the bake fails naming the op.
///
/// A whole-tensor node (every corner 0) passes without looking, so nothing that is not windowed
/// pays for it.
pub fn column_windows_are_honoured<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    ops: &[EmittedOp<T>],
) -> Result<(), Error> {
    let windowed: Vec<&Region> = r
        .iter()
        .filter(|x| x.c_start != 0 || x.r_start != 0)
        .collect();
    if windowed.is_empty() {
        return Ok(());
    }
    for x in windowed {
        let rows = x.v_rows.get();
        let want = crate::addr::rc_of(rows, x.v_cols.get(), x.r_start, x.c_start, Df::Fp16)
            .into_raw_elems();
        let buf = x.name();
        let mut seen = false;
        for op in ops {
            for b in op.arg_bindings.iter().filter(|b| b.buffer == buf) {
                seen = true;
                if b.offset_elems != want {
                    return err(format!(
                        "{name}: op `{}` addresses t{} at element {} of its buffer, but the program \
                         windows that tensor at rows {}..{} × columns {}..{} — element {want} of its \
                         `[{rows}, {}]` storage. A windowed piece that does not address its own \
                         window recomputes another piece's bytes and leaves its own unwritten.",
                        op.op_name,
                        x.tid,
                        b.offset_elems,
                        x.r_start,
                        x.r_start + x.r_len.get(),
                        x.c_start,
                        x.c_start + x.c_len.get(),
                        x.c_start + x.c_len.get(),
                    ));
                }
            }
        }
        if x.is_out && !seen {
            return err(format!(
                "{name}: the program writes t{} at rows {}..{} × columns {}..{}, and no emitted op \
                 names it",
                x.tid,
                x.r_start,
                x.r_start + x.r_len.get(),
                x.c_start,
                x.c_start + x.c_len.get(),
            ));
        }
    }
    Ok(())
}

/// ⭐ A COLUMN-BLOCKED PIECE's WINDOW as a [`crate::addr::ColWindow`] — the device element offset of
/// column `c_start` in its stick-blocked `[rows, full]` storage, `(c/64)·(rows·64)` through the
/// address nest (`full` the storage's width `c_start + c_len`, because the nest's row stride is a
/// property of the storage, not of this piece's view), carrying the fact that a column-blocked
/// piece is a whole-stick window of its stick-major storage, so the door presents it rank-2
/// stick-major and the work-division law reaches it (#622). `Err`, naming the op, when the piece's
/// corner is not a whole stick.
fn chunk_window(name: &str, rows: u32, out: &Region) -> Result<crate::addr::ColWindow, Error> {
    crate::addr::col_window_of(
        rows,
        out.c_start + out.c_len.get(),
        pointwise_chunk_out_offset(out.c_start),
        Df::Fp16,
    )
    .map_err(|e| Error {
        message: format!("{name}: {e}"),
    })
}

/// ⭐ THE WINDOW OF A BANDED OPERAND — a row band `[r_len, c_len]` at `(r_start, c_start)` of a
/// stick-blocked `[v_rows, v_cols]` view, as a [`crate::addr::RowWindow`]: the rectangle's first
/// element in the view's own nest (`rc_of` — the parent's plane stride `v_rows·lanes` and row
/// stride `lanes` both stated by the VIEW, never by the window), CARRYING the parent's row count
/// so the door that addresses it can declare the parent's pitch (`device_extent`). A rope copy's
/// window is `[band, 64]` at `(r_start, 0)` or `(r_start, 64)` of its `[v_rows, 128]` view; a
/// split piece's head block is `[rows, cols]` at `(0, 0)` of a TALLER `[v_rows, cols]` parent —
/// one law for both, the band of a taller parent.
///
/// ⛔ THE BAND IS THE OP'S WHOLE ROW SWEEP, INSIDE THE PARENT. `r_len` must equal the op's rows
/// (a band that sweeps fewer rows than the op is a different computation wearing the op's name)
/// and `r_start + r_len` must not pass `v_rows` (a band past the parent's last row addresses
/// bytes the parent does not have). Both refused BY NAME, here, where the geometry says so.
///
/// ⛔ THE COLUMN CORNER IS A WHOLE STICK, AT THE WINDOW'S OWN DF. A sub-stick corner sits
/// mid-plane, and no stick-major presentation of the parent reaches the window's bytes —
/// refused by [`crate::addr::row_window_of`], which owns that law. The WIDTH is unconstrained:
/// every band is reached by stating the parent's row count as its `mb` PITCH (the walk's back
/// gap, card-measured bit-exact 2026-11-08), one law at every width.
fn band_corner(name: &str, rows: u32, x: &Region, df: Df) -> Result<crate::addr::RowWindow, Error> {
    if x.r_len.get() != rows {
        return err(format!(
            "{name}: t{}'s window is `[{}, {}]` at row {} of its `[{}, {}]` view, but the op \
             sweeps {rows} rows — a banded operand must state the op's whole row sweep, never a \
             piece of it. Widen the sweep or split the op.",
            x.tid,
            x.r_len.get(),
            x.c_len.get(),
            x.r_start,
            x.v_rows.get(),
            x.v_cols.get(),
        ));
    }
    if x.r_start + x.r_len.get() > x.v_rows.get() {
        return err(format!(
            "{name}: t{}'s window is `[{}, {}]` at row {} of its `[{}, {}]` view — the band \
             passes the parent's last row, addressing bytes the parent does not have.",
            x.tid,
            x.r_len.get(),
            x.c_len.get(),
            x.r_start,
            x.v_rows.get(),
            x.v_cols.get(),
        ));
    }
    crate::addr::row_window_of(
        x.v_rows.get(),
        x.v_cols.get(),
        x.r_start,
        x.c_start,
        x.c_len.get(),
        df,
    )
    .map_err(|e| Error {
        message: format!("{name}: {e}"),
    })
}

/// ⭐ A DENSE OPERAND AT AN OP'S SWEEP OF `rows`, as every arm that reads one whole-stick from
/// column 0 reads it — ONE selection: its whole view ([`is_whole_view`]) read whole, any other
/// window a band of its taller parent at the band's corner ([`band_corner`], whose law refuses a
/// band that is not the sweep).
fn dense_operand<'a, K: crate::sdsc_abstract::KindTag>(
    name: &str,
    h: &'a Stk<K>,
    x: &Region,
    rows: u32,
    df: Df,
) -> Result<super::EwOperand<'a>, Error> {
    Ok(if is_whole_view(x, rows) {
        In::full(h).ew()
    } else {
        In::row_window(h, band_corner(name, rows, x, df)?).ew()
    })
}

/// ⭐⭐⭐ THE PER-ROW CLASS — `[rows, 1]` elementwise, the running-max/alpha/denominator chain of an
/// online softmax.
///
/// The seeded path above refuses `cols=1` because `assemble_pointwise` emits no `coordinateMasking_`
/// and a one-column output is not a whole stick. But the hardware-proven attention body HAS this
/// class and lowers it at ONE STICK WIDE, not one column: `attn.rs`'s `newm`/`corrsubt`/`corr`/
/// `lcorr`/`ladd` all state `BlockCols::of_one_stick(Lanes::FP16)`, the value rides in LANE 0 and
/// lanes 1..63 are never read (every consumer reads the buffer through `In::col`, the one-stick
/// broadcast mode, or a reduce accumulator that keeps the same lane-0 law). That is proven emission
/// on card, not a new shape being invented here.
///
/// The footprint already agrees: `synth_footprint_bytes` rounds a `[rows, 1]` intermediate's inner
/// extent up to a whole stick, so the reserved buffer is `rows × 64` fp16 — exactly what an op at
/// `cols = 64` spans. Emitting one column would UNDERWRITE the buffer, not preserve it.
///
/// ⛔ ONLY THE DENSE PER-ROW CHAIN TAKES THIS ARM. A broadcast operand still needs the operand-mode
/// path below (`elementwise_broadcast`), because a spray is an addressing mode, not a width. And
/// `rows` comes from [`node_rows`], the same source the dense path reads, so a windowed program is
/// spanned rather than re-blocked.
fn elementwise_per_row<T: crate::collective::Tp>(
    name: &str,
    kind: Elementwise,
    (ins, out): (&[Region], &Region),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (op, arity) = elementwise_op_func(name, kind)?;
    let op_func = op.op_func();
    // EVERY operand must be the same per-row shape — this is the dense path's law ([`pointwise_extents_agree`])
    // restated for the one-stick emission: the op computes lane 0 of every row of every operand.
    for (i, x) in ins.iter().enumerate() {
        if (x.v_rows.get(), x.c_len.get()) != (out.v_rows.get(), out.c_len.get()) {
            return err(format!(
                "Elementwise({kind:?}) {name}: input {i} t{} is `[{}, {}]` but the output t{} is \
                 `[{}, {}]` — a per-row op computes LANE 0 of matching rows, so a mismatched operand \
                 is the same out-of-end read the dense path refuses",
                x.tid,
                x.v_rows.get(),
                x.c_len.get(),
                out.tid,
                out.v_rows.get(),
                out.c_len.get(),
            ));
        }
    }
    let cols = FP16_ELEMS_PER_STICK;
    let rows_e = pointwise_rows(name, out)?;
    let op_name = format!("{op_func}_o{}", out.tid);
    // The one stick each value rides is the target's.
    let tile_op = pointwise_tile_op(rows_e, Extent::lit(cols), Extent::lit(1), arity as u32 + 1);
    let in_names: Vec<String> = ins.iter().map(|x| x.name()).collect();
    let in_refs: Vec<&str> = in_names.iter().map(|s| s.as_str()).collect();
    let op = assemble_pointwise_seeded_from_tile(
        &op_name,
        &tile_op,
        op_func,
        &in_refs,
        &out.name(),
        sym_id_base,
        layout,
    )?;
    Ok(vec![op])
}

/// An elementwise WRAPPING i32 op — the noise hash's integer class. Not a [`Program`] variant:
/// `Program` is matched exhaustively by consumers outside this crate, and a bare integer op is
/// reachable only through the whole-function walk (a per-`Program` producer states no integer
/// node), so the kind lives here at the emission door — the same trade [`ConvertKind`] makes.
///
/// ⭐ THE CARD FORM IS B1'S OWN, MEASURED: `muli32toi32`/`addi32toi32` opFuncs
/// (`arch_enums.cpp:496/:497`, sfp unit) over `SENUINT32` labeledDs at wordLength 4 with the
/// computeOp's `dataFormat_` marker `IEEE_FP32` — the SFP unit's fp32-mode datapath executes the
/// wrapping i32 op, so the marker states the MODE, never the data (the same law
/// `emit`'s ComputeAttrs arm states for the value-cast converts). Leg B1's cells bit-matched
/// host wrapping i32 mul/add over these exact shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntBinary {
    /// `arith.muli` — `muli32toi32`.
    Mul,
    /// `arith.addi` — `addi32toi32`.
    Add,
}

impl IntBinary {
    /// The `op_func_from_str` key — a DESCRIPTOR NAME feeding the bundle fingerprint
    /// ([`elementwise_op_func`]'s own law), so it is the exact input key, never the
    /// `OpFunc::name()` dxp spelling.
    pub fn op_func(self) -> &'static str {
        match self {
            IntBinary::Mul => "muli32toi32",
            IntBinary::Add => "addi32toi32",
        }
    }
}

/// THE INTEGER POINTWISE DOOR: one wrapping i32 binary op, two tensor inputs, one output, all
/// three `SENUINT32` — the DENSE CORNER-FREE form (B1's own measured card form) plus the
/// ONE-ROW `Col` BROADCAST operand mode, [`elementwise_df`]'s own non-fp16 gate restated at the
/// integer basis.
///
/// ⭐ THE BROADCAST ADMISSION IS MEASURED (front-b-noise, auditor order 2026-10-26; the
/// int-bcast card leg on nickm2, 2026-10-26T22:31:15Z, the leg's `intb-verdict.json`): a
/// single `addi32toi32` — a `[1, 512]` dense i32 row + a `[1, 1]` Col-broadcast i32, baked
/// through THIS door's shared [`elementwise_broadcast`] body at `Df::SenUint32` — came back
/// BIT-FOR-BIT against the host wrapping add: 512/512 lanes, 0 mismatches (b = 0x85EBCA77;
/// a = wrapping multiples of 0x9E3779B1 with 0/1/INT_MIN/INT_MAX pinned at the head, so the
/// wrap cases were staged on card). B1 proved the DENSE form; this leg proved the ONE-ROW
/// `Col` operand mode — the production form, since the sampler is one program per row. The
/// specimen is `int_bcast_probe.py` (case `int_bcast`), the runner kit
/// `.claude/fb-noise-probe/intb-leg.sh`.
/// The sampler's own hash needs `Col`: its per-row seed words (`slo`/`shi`/`stp`) are
/// `[rows, 1]` i32 tables added against the `[rows, PAD_V]` hash tile (the row word is
/// gone from the key — the P3 localization ruling, 2026-10-27). The sampler's PROGRAM
/// is one row at a time (`sample_fwd.py`'s own grid law), but the batched rung's mint types
/// the chain at the BAND's height (the flush-band law: every intermediate of a banded chain
/// mints at the band's height), so a decode rung at `rows > 1` hands this door `[rows, 1]`
/// `Col` operands against a `[rows, cols]` tile — production's own form, measured by the
/// multi-row legs below.
///
/// ⭐ THE `Mul` HALF OF THE `Col` ADMISSION IS CARD-PROVEN (int-mul-bcast leg,
/// nickm2, verdict saved `.claude/fb-noise-probe/verdicts/intm-verdict-20261027T0002Z.json`):
/// `muli32toi32` over a `[1, 512]` dense SENUINT32 tile plus the `[1, 1]`
/// `Col`-broadcast i32 word 0x85EBCA77 — 512/512 lanes BIT-FOR-BIT against the
/// host `(a[j] * b[0]) mod 2^32`, 0 mismatches, 2026-10-27T00:02:55Z. The
/// wall-5 fold's uniform multipliers (`hc1`/`hc2`/`hc3`, the wrap-fold's
/// `c256`) are `[rows, 1]` tables — the seed words' own class (the auditor's
/// 2026-10-27 restage ruling), the same word at every row's stick head —
/// broadcast OPERANDS of `muli32toi32`
/// through this door's shared body at the same stick basis — and the leg
/// measured exactly that broadcast form (the specimen
/// `int_mul_bcast_probe.py`, case `intmul_bcast`, the runner kit
/// `.claude/fb-noise-probe/intm-leg.sh`). The `Add` leg measured the operand
/// mode for the add; this leg measured it for the mul. The admission stands.
///
/// ⭐ THE MULTI-ROW `Col` ADMISSION IS CARD-PROVEN (front-b-noise, scatter-harness
/// re-leg, nickm2, 2026-10-27T03:30Z, verdict saved
/// `.claude/fb-noise-probe/verdicts/intmr-scatter-verdict-20261027T0330Z.json`): the
/// batched decode seat needs it — a band-typed rung mints its per-request seed words
/// as `[rows, 1]` against a `[rows, cols]` tile at `rows > 1`. The first intmr legs
/// (2026-10-27T02:02Z, verdict banked beside the scatter one) measured the form
/// WRONG with an `s mod rows` signature — which the auditor's ruling identified as
/// the DEVICE'S OWN STICK-MAJOR LAYOUT (forward_tape.rs:299: stick k of row r at
/// flat stick `k*rows + r`; the Rust law's 64 counts fp16-sized slots, so at
/// fp32/u32 the granule is 32 words) seen through a ROW-MAJOR harness: a
/// position-wise op commutes with a consistent permutation, so the dense controls
/// passed while every row-sensitive cell failed with the scatter's own signature.
/// The `[rows, 1]` `Col` tables are fixed points of the scatter (one stick per
/// row), so the card's per-row semantics were never wrong. The corrected leg —
/// every multi-row input staged through `stick_scatter`, every output
/// un-scattered, each staged input cross-checked against its own generator —
/// measured FIVE cells bit-for-bit at rows=2: `[2,512]` dense+dense `add` and
/// `mul` (0/1024 each), `[2,512]`+`[2,1]` fp32 `Col` `add` (0/1024), the
/// production-width `[2,65536]`+`[2,1]` fp32 `Col` `add` (0/131072), and the
/// reduce-chain twin `max(axis=1) → expand_dims → add` (0/131072, distinct row
/// maxima 65535/296605 — the equality's own writer→reader pair). Front A's
/// batched b2/b4 card cells (distinct prompts, per-row correct tokens) corroborate.
/// The admission stands at every row count, citing these legs.
///
/// ⛔ NO `Y`, NO CORNER, NO PER-ROW FORM — the row-split mode and every corner are
/// refused by name below: none is measured, none is ordered, and this door states only
/// what a leg has measured. A program wanting one is a producer form refused BY NAME
/// here, not lowered as the nearest measured thing. Order a specimen and the refusal
/// opens. (`Mb` joined the measured set at wall 10 — see the admission at the door.)
pub fn int_binary<T: crate::collective::Tp>(
    name: &str,
    kind: IntBinary,
    r: &[Region],
    bcast: &[Option<BcastAxis>],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let op_func = kind.op_func();
    let (ins, out) = split_regions(name, r, layout, 2, &[])?;
    // ⛔ NO CORNER ON ANY ROUTE — dense or broadcast: the dense arm's window offsets and the
    // broadcast arm's at-own-extent/buffer-base addressing are alike unable to place a corner,
    // and the corner basis itself is fp16 ([`chunk_window`]/[`band_corner`]), a shape a
    // SENUINT32 window has not proven. The guard fires BEFORE the broadcast route for the same
    // reason [`elementwise_df`] orders its own: a corner arriving at the broadcast arm would be
    // silently dropped rather than refused.
    if out.c_start != 0
        || ins.iter().any(|x| x.c_start != 0)
        || out.r_start != 0
        || ins.iter().any(|x| x.r_start != 0)
    {
        return err(format!(
            "IntBinary({kind:?}) {name}: a CORNERED integer op — the window corners are \
             addressed on the fp16 element basis ([`chunk_window`]/[`band_corner`] state \
             `Df::Fp16` offsets), and a SENUINT32 window is a shape this door has not proven. It \
             is refused by name rather than mis-addressed"
        ));
    }
    if !bcast.is_empty() && bcast.iter().any(Option::is_some) {
        // The flags are POSITIONAL (flag `i` selects input `i`'s operand mode) — the same law
        // [`elementwise_df`] states before its own route, and the guard the want loop below
        // indexes against.
        if bcast.len() != ins.len() {
            return err(format!(
                "IntBinary({kind:?}) {name}: {} broadcast flags for {} inputs — the flags are \
                 POSITIONAL (flag `i` selects input `i`'s operand mode), so a length mismatch would \
                 address some other operand as the vector",
                bcast.len(),
                ins.len(),
            ));
        }
        // ⛔ THE ROW-SPLIT MODE IS REFUSED FOR THE INTEGER — not measured (the int-bcast card leg
        // measures the ONE-ROW `Col` form only), not ordered, and no integer producer states it.
        // Named rather than admitted on the fp16/fp32 form's coattails.
        if bcast.iter().any(|b| matches!(b, Some(BcastAxis::Y(_)))) {
            return err(format!(
                "IntBinary({kind:?}) {name}: a row-split (`Y`) integer broadcast — the y-major \
                 operand mode over SENUINT32 data is a card form no leg has measured (the \
                 int-bcast leg measures the one-row `Col` form only), so this door refuses it \
                 by name rather than emit an unproven addressing"
            ));
        }
        // ⭐ `Mb` IS ADMITTED FOR THE INTEGER (wall 10, auditor GO 2026-10-27) — the
        // row-vector mode (a `[1, cols]` operand sprayed down the rows) is the batched
        // sampler's own hash form, and no other spelling reaches it: the whole-row
        // `lane` table (`[1, PAD_V]` i32, the no-arange law's per-lane index) against
        // the band-typed `[B, PAD_V]` tile is exactly `sample_fwd.py`'s
        // `h = lane * hc1 + slo` and its re-injection `lane * hc2` at every rung above
        // one row — the per-row key words ride `Col` (wall 9), so the per-lane entropy
        // must then be either SPRAYED (this mode) or MATERIALIZED dense `[B, PAD_V]`
        // (the wall-5 measured law's defect class). CARD-PROVEN by the intmb
        // scatter-harness leg (nickm2, 2026-10-27, the same stick-scatter law as the
        // intmr re-leg; verdict banked at
        // `.claude/fb-noise-probe/verdicts/intmb-scatter-verdict-20261027T042835Z.json`):
        // `[2,512]` and `[2,65536]` dense + `[1,·]` `Mb` int `add`/`mul`, and the
        // Mb×Col production form at both widths, bit-for-bit — with the whole intmr
        // family re-baked under this door md5-identical to its wall-9 bytes
        // (INTMB-BI-MD5-OK, 2026-10-27T04:27Z) and re-verdicted bit-for-bit. The want loop in the shared body below still demands an `Mb`
        // operand be ONE row at the output's own column extent, so a tall operand
        // cannot pose as a vector.
        // ⭐ AND `Col` IS ADMITTED AT EVERY ROW COUNT — the multi-row column vector
        // (`[rows > 1, 1]` against a `[rows > 1, cols]` tile) is the batched decode
        // seat's own form (the band-typed rung's per-request seed words),
        // CARD-PROVEN by the scatter-harness re-leg (nickm2, 2026-10-27T03:30Z,
        // five cells bit-for-bit at rows=2 — see the door's own doc for the full
        // citation). The want loop below still demands a `Col` operand carry the
        // op's FULL row count (one value per row), so a short operand cannot run
        // off its end.
        // ⭐ THE PROBE ADMISSION — the SAME broadcast body the fp16/fp32 doors reach, at the
        // integer's own stick basis, with the INTEGER op_func (the descriptor name that feeds
        // the bundle fingerprint). Measured by the intb/intm one-row legs and the intmr
        // scatter re-leg; see the door's own doc for the citations.
        return elementwise_broadcast(
            BcastReq {
                name,
                what: &format!("IntBinary({kind:?})"),
                op_func,
                ins: &ins,
                out: &out,
                bcast,
                df: Df::SenUint32,
            },
            sym_id_base,
            layout,
        );
    }
    let cols = out.c_len.get();
    check_pointwise_cols_df(cols, "IntBinary", out.tid, Df::SenUint32)?;
    let rows_e = pointwise_rows(name, &out)?;
    let rows = rows_e.get();
    pointwise_extents_agree(name, &format!("IntBinary({kind:?})"), &ins, &out, rows)?;
    let op_name = format!("{op_func}_o{}", out.tid);
    // HANDLE-FLOW, [`elementwise_df`]'s dense-arm discipline verbatim: handles bound once,
    // operands borrow them, all-dense `In::full`, the df (SENUINT32) riding the `TileOp` into
    // every `TensorArg` — the stick basis and `dataFormat_` are the integer dtype's own.
    let out_h = rb(&out.name(), rows, cols);
    let in_names: Vec<String> = ins.iter().map(|x| x.name()).collect();
    let in_handles: Vec<_> = in_names
        .iter()
        .zip(ins.iter())
        .map(|(n, x)| rb(n, x.v_rows.get(), x.c_len.get()))
        .collect();
    let ew: Vec<_> = in_handles.iter().map(|h| In::full(h).ew()).collect();
    let tile_op = pointwise_tile_op_df(
        Extent::lit(rows),
        Extent::lit(cols),
        Extent::lit(1),
        3,
        Df::SenUint32,
    );
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &op_name,
        &tile_op,
        op_func,
        rows,
        cols,
        &ew,
        &out_h,
        // WHOLE-TENSOR by the corner refusal above, not by default.
        crate::addr::DevOff::ZERO,
        sym_id_base,
        layout,
    )?])
}

/// ⭐⭐⭐ [`elementwise`] WITH A BROADCAST OPERAND — the arm [`pointwise_extents_agree`] names in its
/// own refusal, now built.
///
/// A broadcast is an ADDRESSING MODE, not an op: the AIU has no broadcast primitive and needs none.
/// [`EwOperand::scale`] turns [`In::col`] into `out = Scale::RedStick` (a one-stick `alpha_=0`
/// broadcast READ) and [`In::mb`] into `mb = Scale::RedNonStick`, so the DESCRIPTOR states which axis
/// is sprayed and the operand is read at its own extent instead of the output's. That is the whole
/// difference from the seeded path, which computes `device_dims` once off the output tile and hands
/// the same dims to every operand — which is why it has to refuse a degenerate one.
///
/// This is the same emission the hardware-proven bodies already use: `rmsnorm.rs` reads
/// `In::col_at(&rinv, …)` for the per-row `1/rms` (element 8, the first element of the exx2
/// output's E[x²] half-stick — same RedStick
/// broadcast, one-element view step in) and `In::mb(&gamma)` for the `[1, cols]` gain, and
/// `attn.rs`'s softmax reads `In::col(&hm(run_m))` for the per-row max. So the softmax a KTIR producer
/// spells longhand lowers to the operand modes the fused body was already proving on card.
///
/// ⭐ THE OPERAND'S BUFFER IS ALREADY STICK-WIDE, which is what makes a `[m, 1]` region addressable
/// as a per-row scalar. [`synth_footprint_bytes`](crate::placement::synth_footprint_bytes) rounds the
/// INNER extent up to a whole stick at the intermediate's own `df`, so the `[m, 1]` intermediate a
/// row reduction writes reserves `m × 64` fp16 (byte-identical to the `rb(name, rows, 64)` handle
/// `rmsnorm.rs` mints for `rinv`) — and `m × 32` fp32, matching this arm's `df.elems_per_stick()`
/// Col handle exactly. The per-row value sits in lane 0 of each row and `Scale::RedStick` reads
/// exactly that.
///
/// The `df` parameter is the same law [`elementwise_df`]'s module doc states: the operand modes are
/// broadcast flags plus a column offset, df-agnostic, so the whole stick basis below (the Col
/// storage width, the per-row one-stick fold, the Y-mode frame, the tile's out dim) is stated at
/// `df.elems_per_stick()`/`df` — the fp32 broadcast the sampler's noise/inv_t chain needs is this
/// arm at `Df::Fp32`, and `Df::Fp16` reduces every one of those expressions to the fp16 constant
/// it replaced (byte-identical proven path).
///
/// ⛔ THE EXTENTS ARE RE-CHECKED HERE, NOT TRUSTED. The caller proves the axis from the program's
/// attributes; this door proves it from the operand's REGION. The two are independent, and the
/// emission is only correct when both hold — a `Col` flag over an operand that is really `[m, n]`
/// would read one lane and spray it over the whole output, silently.
///
/// THE BROADCAST REQUEST, one struct for the three doors' call shape (the naming pair, the
/// op's own descriptor fact, the operand map, the stick basis) so the shared body's signature
/// stays inside clippy's argument budget with no `#[allow]` — the body destructures it at its
/// head into the bare field names, so the emission code below is the audited form verbatim.
struct BcastReq<'a> {
    name: &'a str,
    what: &'a str,
    op_func: &'static str,
    ins: &'a [Region],
    out: &'a Region,
    bcast: &'a [Option<BcastAxis>],
    df: Df,
}

fn elementwise_broadcast<T: crate::collective::Tp>(
    req: BcastReq<'_>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let BcastReq {
        name,
        what,
        op_func,
        ins,
        out,
        bcast,
        df,
    } = req;
    // THE OP FUNC IS THE CALLER'S OWN FACT, handed over rather than re-derived: the elementwise
    // door holds it from [`elementwise_op_func`] already, and the INTEGER door holds the same
    // class of fact from [`IntBinary::op_func`] — a descriptor name that feeds the bundle
    // fingerprint, so the two doors cannot drift about which op a broadcast arm emits.
    // EVERY OPERAND'S EXTENT AGAINST WHAT ITS FLAG CLAIMS — the dense ones at the output's extent
    // (the law [`pointwise_extents_agree`] states), the broadcast ones degenerate on the sprayed axis
    // and matching the output on the other. A `Col` operand must still have the output's ROW count:
    // it supplies one value per row, so a different row count would run off its end exactly as a
    // dense mismatch does.
    //
    // ⭐ THE ROW BASIS IS THE WINDOW'S when the store windows do not tile the view ([`pointwise_rows`])
    // — the epilogue `out / l[:, None]` of an unrolled flash block writes a `[64, 128]` window of a
    // `[1024, 128]` parameter view, and the dense operand beside the broadcast one is the `[64, 128]`
    // intermediate this block computed. The view is the row-blocked basis; the window is the grid
    // one; comparing a window's inputs against a view's extent is the mismatch that reads rows
    // nobody wrote.
    let rows_e = pointwise_rows(name, out)?;
    let rows = rows_e.get();
    // ⭐⭐⭐ A ROW-SPLIT SPRAY WIDER THAN ONE STICK GOES ONE STICK COLUMN AT A TIME. The split law
    // below states the Y mode at ONE stick of `out` — a stick-major tensor's column `j` is the
    // contiguous `[rows, stick]` block `j·rows·stick` in, and a wider `out` dim would stride past
    // the rows the source occupies. So a multi-stick spray is its stick columns, each exactly that
    // one-stick form: the walk's mask tile `[ROWS, BLOCK]`, sprayed over every kv head's rows.
    // ⭐ AND A ROW VECTOR THAT IS ONE ROW OF A MULTI-ROW STICK-MAJOR VIEW is that spray at one row per
    // spray: its sticks sit a whole row-block apart, so no flat row presents it, and each column
    // reads its one stick at the row's own offset (spyre-inference's decode mask tile, row `i` of the
    // `[num_blocks, block]` stack, added to every kv head's scores).
    // ⭐ A ROW-SPLIT SOURCE THAT IS A WINDOW OF ITS VIEW goes the same way at any width: the split
    // law below addresses the source's whole view, and the column-wise spray addresses its window
    // (spyre-inference's prompt mask tile, rows `i · P..(i + 1) · P` of the `[num_blocks · P,
    // block]` stack).
    let lanes = df.elems_per_stick();
    if ins
        .iter()
        .zip(bcast)
        .any(|(x, b)| mb_rows_by_column(x, *b, out, df))
    {
        let as_rows: Vec<Option<BcastAxis>> = bcast
            .iter()
            .map(|b| match b {
                Some(BcastAxis::Mb) => Some(BcastAxis::Y(Spray::outer(rows))),
                other => *other,
            })
            .collect();
        return elementwise_y_by_column(
            BcastReq {
                name,
                what,
                op_func,
                ins,
                out,
                bcast: &as_rows,
                df,
            },
            (rows, rows_e),
            sym_id_base,
            layout,
        );
    }
    if let Some(y) = bcast.iter().find_map(|b| match b {
        Some(BcastAxis::Y(sp)) => Some(sp.count),
        _ => None,
    }) && (out.c_len.get() > lanes
        || ins.iter().zip(bcast).any(|(x, b)| {
            matches!(b, Some(BcastAxis::Y(_))) && (x.r_start, x.r_len.get()) != (0, x.v_rows.get())
        }))
    {
        return elementwise_y_by_column(
            BcastReq {
                name,
                what,
                op_func,
                ins,
                out,
                bcast,
                df,
            },
            (y, rows_e),
            sym_id_base,
            layout,
        );
    }
    // ⭐⭐⭐ THE ROW-SPLIT (Y) MODE'S FRAME, DERIVED BEFORE THE WANT LOOP — because the want row
    // for a `Y` operand (`rows/y`) is only honest when `y` DIVIDES `rows`, and that divisibility
    // is itself half of the frame law: the output's own device frame `[rows, c_len]` must split
    // into exactly `y` sprays of `rows/y` rows with the `out` dim the ONE stick (the source is
    // single-stick). [`RegionFrame::split_rows`] checks all of it and returns the op's
    // `[mb, out, y]` facts; its `Err` is the refusal, so a row-split the bytes do not support is
    // a build failure here, not a wrong-byte bake (the mb re-row's own defect class).
    // A ROW SPRAY IS NEVER THE `[y, mb, out]` OP: an outer one goes out as the card's flat ops
    // ([`elementwise_by_outer_spray`]), an inner one as one row-vector broadcast
    // ([`elementwise_by_inner_spray`]).
    if let Some(sp) = bcast.iter().find_map(|b| match b {
        Some(BcastAxis::Y(sp)) => Some(*sp),
        _ => None,
    }) {
        let req = BcastReq {
            name,
            what,
            op_func,
            ins,
            out,
            bcast,
            df,
        };
        return match sp.order {
            crate::emit::SprayOrder::Outer => {
                elementwise_by_outer_spray(req, (sp.count, rows_e), sym_id_base, layout)
            }
            crate::emit::SprayOrder::Inner => {
                elementwise_by_inner_spray(req, (sp.count, rows_e), sym_id_base, layout)
            }
        };
    }
    let ymode: Option<u32> = bcast.iter().find_map(|b| match b {
        Some(BcastAxis::Y(sp)) => Some(sp.count),
        _ => None,
    });
    let split = match ymode {
        Some(y) => Some(
            crate::sdsc_abstract::RegionFrame::stick_blocked(
                rows as usize,
                out.c_len.get() as usize,
                df,
            )
            .split_rows(y as usize, (rows / y) as usize)
            .map_err(|e| Error {
                message: format!("{what} {name}: output t{}: {e}", out.tid),
            })?,
        ),
        None => None,
    };
    for (i, x) in ins.iter().enumerate() {
        let want = match bcast[i] {
            None => (rows, out.c_len.get()),
            Some(BcastAxis::Col) => (rows, 1),
            Some(BcastAxis::Mb) => (1, out.c_len.get()),
            // ⭐ THE ROW-SPLIT SOURCE IS THE `[mb, out]` TILE — one spray's worth of the output's
            // rows, at the output's own column extent. The divisibility that makes `rows/y`
            // honest is the frame law above, already proven.
            Some(BcastAxis::Y(sp)) => (
                rows / sp.count,
                match sp.of {
                    SprayOf::Tile => out.c_len.get(),
                    SprayOf::RowScalars => 1,
                },
            ),
        };
        // ⭐ AN `Mb` OPERAND READS ONE ROW FROM ITS BASE, so a one-row window at row 0 of a taller
        // view IS the row it reads — a walk's trip-0 row of a table (`rows.load([j, 0])`), which the
        // relaunch's step moves per trip. A dense operand that is not its view's whole sweep is a
        // band of it ([`dense_operand`], which reads it below), and holds its band. Every other
        // mode holds its view.
        let held = match bcast[i] {
            Some(BcastAxis::Mb) if x.r_start == 0 || mb_row_at(x, bcast[i], df).is_some() => {
                x.r_len.get()
            }
            None if !is_whole_view(x, rows) => x.r_len.get(),
            _ => x.v_rows.get(),
        };
        if (held, x.c_len.get()) != want {
            return err(format!(
                "{what} {name}: input {i} t{} is `[{}, {}]` but its operand mode \
                 ({:?}) requires `[{}, {}]` against the `[{}, {}]` output t{}. A `Col` operand is one \
                 value per row (`[rows, 1]`), an `Mb` operand one row of values (`[1, cols]`), a `Y` \
                 operand one spray's worth of rows (`[rows/y, cols]`), and a \
                 dense operand the whole tile; the descriptor addresses it as its mode says, so an \
                 extent that disagrees reads bytes nobody wrote.",
                x.tid,
                x.v_rows.get(),
                x.c_len.get(),
                bcast[i],
                want.0,
                want.1,
                out.v_rows.get(),
                out.c_len.get(),
                out.tid,
            ));
        }
    }
    // ⭐ A `[rows, 1]` OUTPUT IS THE PER-ROW CHAIN at one stick, the same law the dense arm routes
    // through [`elementwise_per_row`]: the value rides in lane 0 of a one-stick output, which is the
    // width `attn.rs`'s own `lcorr`/`ladd` emissions state. A broadcast OPERAND of a per-row op is
    // still an operand mode (a spray is addressing, not width), so only the width is folded here.
    // The Y mode's width is the frame's `out` — the ONE stick the split law allows — which is the
    // same pad-up a `[rows, 1]` output takes: the mint's footprint already reserved it. The fold is
    // stated at the op's own `df` (an fp16 one-stick is 64, an fp32 one 32), the same basis
    // `synth_footprint_bytes` reserved the intermediate at.
    //
    // ⭐ AND A WHOLE SUB-STICK AXIS WALKS ITS STICK-PADDED STORAGE ([`Df::stick_padded`], the dense
    // arm's own law): the `[rows, 1]` one-stick width is that pad-up at one element, and an
    // `[rows, 8]` row is the same pad-up at eight — the pad lanes computed unmasked, as the
    // vendor's pointwise computes them. A window narrower than its view is not the whole axis and
    // keeps its own width (the whole-stick check below refuses it if it is sub-stick).
    let cols = if let Some(s) = split {
        s.out as u32
    } else if out.c_len.get() == out.v_cols.get() || out.c_len.get() == 1 {
        df.stick_padded(out.c_len.get()).map_err(|message| Error {
            message: format!("{what} {name}: {message}"),
        })?
    } else {
        out.c_len.get()
    };
    check_pointwise_cols_df(cols, what, out.tid, df)?;
    let op_name = format!("{op_func}_o{}", out.tid);
    // The handles: `rb` is RowBlocked, which is what `head_major == false` means on the seeded path —
    // the residual token stream, not the per-head attention layout. An INPUT handle's extents are
    // annotation-only (`In::ew` keeps the name and the two broadcast flags), and the OUTPUT's are too
    // (the builder reads `o.name()` and `O::kind()`), so the emission cannot depend on them; they are
    // stated at the operand's own shape so a reader is not misled.
    let out_h = rb_df(&out.name(), rows, cols, df);
    let in_names: Vec<String> = ins.iter().map(Region::name).collect();
    let in_handles: Vec<_> = in_names
        .iter()
        .zip(ins)
        .zip(bcast)
        .map(|((n, x), b)| match b {
            // ⭐ A `Col` OPERAND'S STORAGE IS STICK-WIDE, not `[rows, 1]`: the row reduction that
            // wrote it reserved `rows × elems_per_stick(df)` (`synth_footprint_bytes` rounds the
            // inner extent up to a whole stick AT THE INTERMEDIATE'S OWN DF — the `rinv` law this
            // arm's own header cites), and the RedStick read sweeps ONE STICK PER ROW. The operand
            // mint checks that swept window against the handle's declaration, so the annotation
            // now states the footprint the storage always had — `rb(name, rows, stick)` at the
            // op's own `df`, the same handle `rmsnorm.rs` mints for `rinv`.
            Some(BcastAxis::Col)
            | Some(BcastAxis::Y(Spray {
                of: SprayOf::RowScalars,
                ..
            })) => Ok(rb_df(n, x.v_rows.get(), df.elems_per_stick(), df)),
            // ⭐⭐⭐ AND IN THE Y MODE EVERY OPERAND IS STICK-WIDE for the same reason: the op's
            // `out` dim IS the one stick the frame law allows, so the dense operand's storage is
            // `[v_rows, 64]` — the footprint its `(v_rows, c_len < 64)` mint already reserved —
            // and the swept window the mint checks (`rows × stick` dense, `rows/y × stick` for
            // the spray) fits it exactly.
            //
            // ⭐ AND A WHOLE-AXIS OPERAND STATES ITS STICK-PADDED STORAGE ([`Df::stick_padded`]),
            // the footprint `synth_footprint_bytes` reserved it at — an `[1, 8]` row is one
            // stick, which is what the padded sweep reads. A stick-multiple axis pads to itself.
            _ => Ok(rb_df(
                n,
                x.v_rows.get(),
                if split.is_some() {
                    cols
                } else if x.c_len.get() == x.v_cols.get() {
                    df.stick_padded(x.c_len.get()).map_err(|message| Error {
                        message: format!("{what} {name}: input t{}: {message}", x.tid),
                    })?
                } else {
                    x.c_len.get()
                },
                df,
            )),
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let ew: Vec<_> = in_handles
        .iter()
        .zip(ins)
        .zip(bcast)
        .map(|((h, x), b)| {
            Ok(match b {
                // ⭐ A DENSE OPERAND IS THE DENSE ARM'S ([`dense_operand`]): a band of a taller
                // stick-major view walks the parent's pitch, so a token's row of a `[T, H]`
                // activation several sticks wide reads the sticks that row's columns hold, a
                // view-height apart.
                None => dense_operand(name, h, x, rows, df)?,
                Some(BcastAxis::Col) => In::col(h).ew(),
                Some(BcastAxis::Mb) => match mb_row_at(x, *b, df) {
                    Some(at) => In::mb_at(h, at).ew(),
                    None => In::mb(h).ew(),
                },
                Some(BcastAxis::Y(sp)) => In::y_broadcast(h, *sp).ew(),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    // The SAME `TileOp` the dense arm builds, so the two arms share one LX-tiling contract and a
    // broadcast op is not silently exempt from it. In the Y mode the tile states the OP's own
    // `[mb, out, y]` dims — `mb` one spray's worth of rows, `y` the spray count — which is the
    // iteration space the y-major TensorArgs (`["y", "mb", "out"]`) walk. The `df` rides the
    // `TileOp` into every `TensorArg` (the whole point of `_df`), so the stick basis the tile
    // states is the actual dtype's.
    // Undivided, the tile is the output's rows and (unpadded) columns, as the producer declares them.
    let (mb_e, cols_e) = match &split {
        None => (
            rows_e,
            if cols == out.c_len.get() {
                out.c_len
            } else {
                Extent::lit(cols)
            },
        ),
        Some(s) => (spray_view_rows(ins, bcast, s.mb as u32), Extent::lit(cols)),
    };
    let tile_op = pointwise_tile_op_df(
        mb_e,
        cols_e,
        match ymode {
            Some(_) => rows_e.per(mb_e),
            None => Extent::lit(1),
        },
        ins.len() as u32 + 1,
        df,
    );
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &op_name,
        &tile_op,
        op_func,
        rows,
        cols,
        &ew,
        &out_h,
        // WHOLE-TENSOR: [`elementwise`] refuses a column corner on any operand before routing
        // here (a broadcast/per-row operand is addressed at its own extent or the buffer base,
        // neither of which can place a column window), so the offset is 0 by proof, not by
        // default.
        crate::addr::DevOff::ZERO,
        sym_id_base,
        layout,
    )?])
}

/// ⭐ ONE ROW OF A ONE-STICK SOURCE, READ AS A ROW VECTOR — its element in the stick-major
/// source. Row `r` of a source one stick wide is the one stick at element `r · stick`, so a
/// row-vector (`Mb`) operand placed there reads exactly the row the program loads (an unrolled
/// walk's per-trip row of a table). `None` for any other operand: a row of a wider source
/// is several sticks a view-height apart, which one row-vector read does not state.
/// ⭐ A ROW VECTOR SEVERAL STICKS WIDE, READ FROM A MULTI-ROW VIEW, BESIDE AN OUTPUT WIDER THAN ONE
/// STICK: [`elementwise_broadcast`] sprays it one stick column at a time
/// ([`elementwise_y_by_column`]), each column's stick read at the row's own offset — so its row
/// corner is placed there, and that arm checks the operand's window against its own law.
pub(crate) fn mb_rows_by_column(x: &Region, mode: Option<BcastAxis>, out: &Region, df: Df) -> bool {
    let lanes = df.elems_per_stick();
    matches!(mode, Some(BcastAxis::Mb))
        && out.c_len.get() > lanes
        && x.v_rows.get() > 1
        && x.v_cols.get() > lanes
}

/// ⭐ THE FLAT BROADCAST FORM — an op [`elementwise_broadcast`] lowers as one descriptor over its
/// output's rows, its broadcast operands `Col` or `Mb` read flat: no row split (`Y`) and no row
/// vector sprayed column-wise ([`mb_rows_by_column`]), the two forms that arm routes elsewhere. Its
/// dense operands are addressed as the dense arm addresses them, a band of a taller view at the
/// band's corner ([`band_corner`]), so a row corner on one is placed, not dropped.
fn flat_broadcast(ins: &[Region], bcast: &[Option<BcastAxis>], out: &Region, df: Df) -> bool {
    bcast.iter().any(Option::is_some)
        && ins
            .iter()
            .zip(bcast)
            .all(|(x, b)| !matches!(b, Some(BcastAxis::Y(_))) && !mb_rows_by_column(x, *b, out, df))
}

fn mb_row_at(x: &Region, mode: Option<BcastAxis>, df: Df) -> Option<crate::addr::DevOff> {
    let stick = df.elems_per_stick();
    (mode == Some(BcastAxis::Mb)
        && x.r_start != 0
        && x.r_len.get() == 1
        && x.c_start == 0
        && x.v_cols.get() <= stick)
        .then(|| crate::addr::DevOff::from_view_step(x.r_start * stick))
}

/// ⭐ THE OPERAND A ROW SPLIT SPRAYS — the `Y` operand, whose rows are one spray's (`mb`: its arm has
/// proved it), so the spray's `mb` and its count `rows / mb` are the extents of the region they are
/// read from. Its window is the rows each spray reads (`r_len`), its view the rows it holds
/// (`v_rows`); each arm reads the one its own extents law checked. `mb` is the arm's number for a
/// split no operand sprays (the arms refuse one).
fn spray_rows(ins: &[Region], bcast: &[Option<BcastAxis>], mb: u32) -> Extent {
    spray_operand(ins, bcast).map_or(Extent::lit(mb), |x| x.r_len)
}

/// [`spray_rows`], read off the operand's view.
fn spray_view_rows(ins: &[Region], bcast: &[Option<BcastAxis>], mb: u32) -> Extent {
    spray_operand(ins, bcast).map_or(Extent::lit(mb), |x| x.v_rows)
}

fn spray_operand<'r>(ins: &'r [Region], bcast: &[Option<BcastAxis>]) -> Option<&'r Region> {
    ins.iter()
        .zip(bcast)
        .find(|(_, b)| matches!(b, Some(BcastAxis::Y(_))))
        .map(|(x, _)| x)
}

/// [`elementwise_broadcast`]'s row-split spray at an `out` wider than one stick: ONE descriptor per
/// stick column `j`, each the one-stick Y form over the contiguous `[rows, stick]` blocks of its
/// operands — a stick-major `[R, C]` tensor holds column `j`'s rows `[r0, r0 + rows)` at element
/// `j·R·stick + r0·stick`, so every operand, its window included, is a base offset per column.
/// Only dense and `Y` operands ride it; a `Col`/`Mb` operand beside a row split is refused.
fn elementwise_y_by_column<T: crate::collective::Tp>(
    req: BcastReq<'_>,
    (y, rows_e): (u32, Extent),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let rows = rows_e.get();
    match y_body(req.ins, req.bcast, req.out, req.df, layout) {
        YBody::BySourceRow => {
            return elementwise_by_source_row(req, (y, rows_e), sym_id_base, layout);
        }
        YBody::Outer => return elementwise_by_outer_spray(req, (y, rows_e), sym_id_base, layout),
        YBody::Inner => return elementwise_by_inner_spray(req, (y, rows_e), sym_id_base, layout),
        YBody::ByColumn => {}
    }
    let BcastReq {
        name,
        what,
        op_func,
        ins,
        out,
        bcast,
        df,
    } = req;
    let stick = df.elems_per_stick();
    let cols = out.c_len.get();
    if y < 2 || !rows.is_multiple_of(y) || !cols.is_multiple_of(stick) || out.c_start != 0 {
        return err(format!(
            "{what} {name}: a row split of {y} over the `[{rows}, {cols}]` output t{} — the spray \
             needs whole sprays of rows and whole {stick}-element stick columns from column 0",
            out.tid
        ));
    }
    let mb = rows / y;
    for (i, x) in ins.iter().enumerate() {
        let want_rows = match bcast[i] {
            None => rows,
            Some(BcastAxis::Y(_)) => mb,
            Some(other) => {
                return err(format!(
                    "{what} {name}: input {i} t{} is a {other:?} operand beside a row split — the \
                     column-wise spray states dense and `Y` operands only",
                    x.tid
                ));
            }
        };
        if x.r_len.get() != want_rows || x.c_len.get() != cols || x.c_start != 0 {
            return err(format!(
                "{what} {name}: input {i} t{} takes `[{}, {}]` at column {} of its view, and its \
                 mode wants `[{want_rows}, {cols}]` from column 0",
                x.tid,
                x.r_len.get(),
                x.c_len.get(),
                x.c_start
            ));
        }
    }
    let at = |x: &Region, j: u32| -> crate::addr::DevOff {
        crate::addr::DevOff::from_view_step(j * x.v_rows.get() * stick + x.r_start * stick)
    };
    let out_h = rb(&out.name(), out.v_rows.get(), out.v_cols.get());
    let handles: Vec<_> = ins
        .iter()
        .map(|x| rb(&x.name(), x.v_rows.get(), x.v_cols.get()))
        .collect();
    let mb_e = spray_rows(ins, bcast, mb);
    let tile_op = pointwise_tile_op_df(
        mb_e,
        Extent::lit(stick),
        rows_e.per(mb_e),
        ins.len() as u32 + 1,
        df,
    );
    let mut ops = Vec::with_capacity((cols / stick) as usize);
    for j in 0..cols / stick {
        let ew: Vec<_> = handles
            .iter()
            .zip(ins)
            .zip(bcast)
            .map(|((h, x), b)| match b {
                Some(BcastAxis::Y(sp)) => In::y_broadcast_at(h, *sp, at(x, j)).ew(),
                _ => In::sliced(h, at(x, j)).ew(),
            })
            .collect();
        ops.push(assemble_pointwise_broadcast_off_from_tile(
            &format!("{op_func}{j}_o{}", out.tid),
            &tile_op,
            op_func,
            rows,
            stick,
            &ew,
            &out_h,
            at(out, j),
            sym_id_base,
            layout,
        )?);
    }
    Ok(ops)
}

/// ⭐⭐⭐ A SPRAY OF A SOURCE ALLOCATED AS ROWS OF ITS ELEMENTS, ONE ROW-VECTOR OP PER SOURCE ROW
/// ([`sprays_source_rows`]) — a bank's per-channel scales, one expert a row, each scaling the run of
/// rows its expert's contraction wrote. Source row `b` is the contiguous run of its view's
/// `v_cols` elements at element `(r_start + b) · v_cols` of the buffer, which read as the one-row
/// buffer it is ([`In::mb_at`]) is the row vector a flat op broadcasts — the rmsnorm gain's form.
/// It scales the op's rows `b · y..(b + 1) · y`, a row band of every dense operand and of the
/// output ([`band_corner`], the band addressed at its parent's row pitch):
///
/// `out[b·y + j, c] = dense[b·y + j, c] ∘ src[r_start + b, c]`, one op per `b`, every column.
fn elementwise_by_source_row<T: crate::collective::Tp>(
    req: BcastReq<'_>,
    (y, rows_e): (u32, Extent),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let rows = rows_e.get();
    let BcastReq {
        name,
        what,
        op_func,
        ins,
        out,
        bcast,
        df,
    } = req;
    let stick = df.elems_per_stick();
    let cols = out.c_len.get();
    if !rows.is_multiple_of(y) || !cols.is_multiple_of(stick) || out.c_start != 0 {
        return err(format!(
            "{what} {name}: a spray of {y} over the `[{rows}, {cols}]` output t{} — the spray of a \
             source's rows needs whole sprays of rows and whole {stick}-element sticks from column 0",
            out.tid
        ));
    }
    let mb = rows / y;
    for (i, x) in ins.iter().enumerate() {
        let (want_rows, whole_row) = match bcast[i] {
            None => (rows, true),
            // A source row is its view's whole row: the run of elements the allocation lays.
            Some(BcastAxis::Y(_)) => (mb, cols == x.v_cols.get()),
            Some(other) => {
                return err(format!(
                    "{what} {name}: input {i} t{} is a {other:?} operand beside the spray of a \
                     source's rows — the row-vector ops state dense and `Y` operands only",
                    x.tid
                ));
            }
        };
        if x.r_len.get() != want_rows || x.c_len.get() != cols || x.c_start != 0 || !whole_row {
            return err(format!(
                "{what} {name}: input {i} t{} takes `[{}, {}]` at column {} of its `[{}, {}]` view, \
                 and its mode wants `[{want_rows}, {cols}]` from column 0, a source row whole",
                x.tid,
                x.r_len.get(),
                x.c_len.get(),
                x.c_start,
                x.v_rows.get(),
                x.v_cols.get()
            ));
        }
    }
    // ⭐ UNDER A TRIP'S BATCHES, THE SOURCE'S ROWS ARE TWO OPS. Where the scratchpad plan divides the
    // program by a trip's batches ([`crate::work::EwDivision::Batches`]) and those batches are the
    // source's rows — `mb` of them, `y` rows each — the op runs in the batched contraction's own
    // `[x, mb, out]` frame, each source row read once for its batch's rows. A row of elements is no
    // frame a read down a batch's rows can take (a marked axis reads only in its layout's own order),
    // so each source's `mb` rows are first restaged stick-major ([`crate::emit::try_assemble_rows_restage`],
    // one `[mb, cols]` scratch under the source's place), and the op then reads them as the stick-major
    // rows a trip's batches spray ([`crate::emit::EwOperand::scale_batched`]), beside dense operands
    // holding the op's whole rows. An op that reads a dense operand a window of its view takes the
    // row-vector ops below.
    let trip_batches = layout.is_some_and(|l| {
        matches!(
            l.ew_law(true, false),
            crate::work::EwDivision::Batches { batches, rows: r, .. } if batches == mb && r == y
        )
    });
    if trip_batches
        && ins
            .iter()
            .zip(bcast)
            .all(|(x, b)| b.is_some() || is_whole_view(x, rows))
    {
        let mut ops = Vec::with_capacity(ins.len() + 1);
        // Each operand's handle: a dense one at its view, a source at its restaged rows.
        let mut held = Vec::with_capacity(ins.len());
        for (x, b) in ins.iter().zip(bcast) {
            held.push(match b {
                Some(BcastAxis::Y(sp)) => {
                    let staged_id = PlaceId::Act(x.tid).synth(crate::place::SynthRole::RowsStaged);
                    let staged = syn(layout, staged_id);
                    if let Some(l) = layout {
                        l.synth_df(staged_id, &[mb, cols], df);
                    }
                    let staged_h = rb_df(&staged, mb, cols, df);
                    let first = crate::addr::Nest::flat(
                        &["row", "feat"],
                        &[x.v_rows.get(), x.v_cols.get()],
                        df,
                    )
                    .view()
                    .at(crate::addr::Idx::<crate::addr::Row>::n(x.r_start))
                    .dev();
                    ops.push(
                        crate::emit::try_assemble_rows_restage(
                            &format!("rstg_o{}", out.tid),
                            (Extent::lit(mb), Extent::lit(cols)),
                            (
                                &flat_rows(&x.name(), x.v_rows.get(), x.v_cols.get(), df),
                                first,
                            ),
                            &staged_h,
                            sym_id_base,
                            layout,
                        )
                        .map_err(|message| Error { message })?,
                    );
                    (staged_h, Some(*sp))
                }
                _ => (rb_df(&x.name(), x.v_rows.get(), cols, df), None),
            });
        }
        let ew: Vec<_> = held
            .iter()
            .map(|(h, sp)| match sp {
                Some(sp) => In::y_broadcast(h, *sp).ew(),
                None => In::full(h).ew(),
            })
            .collect();
        let tile_op = pointwise_tile_op_df(
            rows_e,
            Extent::lit(cols),
            Extent::lit(1),
            ins.len() as u32 + 1,
            df,
        );
        ops.push(assemble_pointwise_broadcast_off_from_tile(
            &format!("{op_func}_o{}", out.tid),
            &tile_op,
            op_func,
            rows,
            cols,
            &ew,
            &rb_df(&out.name(), out.v_rows.get(), cols, df),
            crate::addr::DevOff::ZERO,
            sym_id_base,
            layout,
        )?);
        return Ok(ops);
    }
    // A source is declared as the one row its elements are, every operand else at its view.
    let handles: Vec<_> = ins
        .iter()
        .zip(bcast)
        .map(|(x, b)| match b {
            Some(BcastAxis::Y(_)) => rb(&x.name(), 1, x.v_rows.get() * x.v_cols.get()),
            _ => rb(&x.name(), x.v_rows.get(), x.v_cols.get()),
        })
        .collect();
    let out_h = rb(&out.name(), out.v_rows.get(), out.v_cols.get());
    let tile_op = pointwise_tile_op_df(
        Extent::lit(y),
        Extent::lit(cols),
        Extent::lit(1),
        ins.len() as u32 + 1,
        df,
    );
    // Rows `b · y..(b + 1) · y` of a dense operand or the output: its band, or its view whole.
    let band = |x: &Region, b: u32| Region {
        r_start: x.r_start + b * y,
        r_len: Extent::lit(y),
        ..*x
    };
    let mut ops = Vec::with_capacity(mb as usize);
    for b in 0..mb {
        let ew: Vec<_> = handles
            .iter()
            .zip(ins)
            .zip(bcast)
            .map(|((h, x), m)| {
                Ok(match m {
                    Some(BcastAxis::Y(_)) => {
                        let row = (x.r_start + b) * x.v_cols.get();
                        In::mb_at(
                            h,
                            crate::addr::col_of(1, x.v_rows.get() * x.v_cols.get(), row, df),
                        )
                        .ew()
                    }
                    _ => dense_operand(name, h, &band(x, b), y, df)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let o = band(out, b);
        let out_off: crate::addr::OutCorner = if is_whole_view(&o, y) {
            crate::addr::DevOff::ZERO.into()
        } else {
            crate::addr::OutCorner::Row(band_corner(name, y, &o, df)?)
        };
        ops.push(assemble_pointwise_broadcast_off_from_tile(
            &match mb {
                1 => format!("{op_func}_o{}", out.tid),
                _ => format!("{op_func}r{b}_o{}", out.tid),
            },
            &tile_op,
            op_func,
            y,
            cols,
            &ew,
            &out_h,
            out_off,
            sym_id_base,
            layout,
        )?);
    }
    Ok(ops)
}

/// ⭐⭐⭐ AN INNER ROW SPRAY, AS ONE ROW-VECTOR BROADCAST — each of the source's `mb` one-stick rows
/// repeated `y` times in a row (a decode batch's mask over its query-head group). The whole
/// one-stick buffers, read as stick-major tensors, are already the frame the card's row-vector
/// broadcast runs in:
///
/// * the dense operands and the output, `[mb · y, stick]` with row `b·y + j` at stick `b·y + j`,
///   ARE the stick-major `[y, mb · stick]` whose element `(j, b)` sits at stick `b·y + j`;
/// * the source, `[mb, stick]` with row `b` at stick `b`, IS the stick-major `[1, mb · stick]`.
///
/// So `out[b·y + j] = dense[b·y + j] ∘ src[b]` is `out[j, b] = dense[j, b] ∘ src[0, b]`: one flat
/// op with the source an `Mb` row vector sprayed down `y` rows ([`In::mb`], the rmsnorm gain's own
/// form, card-proven at every prefill). The `[mb, y, out]` op it replaces is the three-axis form
/// the card mis-addresses with a broadcast operand (see [`elementwise_by_outer_spray`]).
///
/// Rows several sticks wide (the prompt trip's scores over a 128-slot page, query-row-major) are
/// their stick planes one after another, each a one-stick buffer of every row: one such op per
/// plane, every operand read at its plane.
fn elementwise_by_inner_spray<T: crate::collective::Tp>(
    req: BcastReq<'_>,
    (y, rows_e): (u32, Extent),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let rows = rows_e.get();
    let BcastReq {
        name,
        what,
        op_func,
        ins,
        out,
        bcast,
        df,
    } = req;
    let stick = df.elems_per_stick();
    let planes = out.c_len.get().div_ceil(stick).max(1);
    if y < 2 || !rows.is_multiple_of(y) || (planes > 1 && !out.c_len.get().is_multiple_of(stick)) {
        return err(format!(
            "{what} {name}: an inner spray of {y} over the `[{rows}, {}]` output t{} — the spray \
             needs rows == y*mb (whole sprays of rows) and whole sticks",
            out.c_len.get(),
            out.tid
        ));
    }
    let mb = rows / y;
    // Each operand's rows from its view's first: the whole one-stick buffer, or its leading rows (a
    // walk's first tile, which the relaunch moves trip by trip).
    let leading = |x: &Region, n: u32| {
        (x.r_start, x.r_len.get(), x.c_start) == (0, n, 0) && n <= x.v_rows.get()
    };
    if !leading(out, rows) {
        return err(format!(
            "{what} {name}: the output t{} takes rows {}.. of its `[{}, {}]` view — an inner spray \
             reads its one-stick buffers from their first row as stick-major `[y, mb · stick]` tensors",
            out.tid,
            out.r_start,
            out.v_rows.get(),
            out.v_cols.get()
        ));
    }
    for (i, (x, b)) in ins.iter().zip(bcast).enumerate() {
        let want = match b {
            None => rows,
            Some(BcastAxis::Y(Spray {
                order: crate::emit::SprayOrder::Inner,
                of: SprayOf::Tile,
                count,
            })) if *count == y => mb,
            Some(other) => {
                return err(format!(
                    "{what} {name}: input {i} t{} is a {other:?} operand beside an inner spray of \
                     {y} — the spray's row-vector op states dense and `Y` operands only",
                    x.tid
                ));
            }
        };
        if !leading(x, want) || x.c_len.get().div_ceil(stick).max(1) != planes {
            return err(format!(
                "{what} {name}: input {i} t{} takes `[{}, {}]` at row {} of its `[{}, {}]` view, \
                 and its mode wants its first `[{want}, {}]` rows",
                x.tid,
                x.r_len.get(),
                x.c_len.get(),
                x.r_start,
                x.v_rows.get(),
                x.v_cols.get(),
                out.c_len.get()
            ));
        }
    }
    // One plane's columns in the stick-major `[y, mb · stick]` frame; every buffer is declared
    // whole, its planes one after another (`[y, planes · mb · stick]`, the same bytes).
    let cols = mb * stick;
    let out_h = rb(&out.name(), y, planes * cols);
    let handles: Vec<_> = ins
        .iter()
        .zip(bcast)
        .map(|(x, b)| match b {
            Some(BcastAxis::Y(_)) => rb(&x.name(), 1, planes * x.v_rows.get() * stick),
            _ => rb(&x.name(), y, planes * cols),
        })
        .collect();
    // Plane `c` of a stick-major buffer: its `c`-th stick column, every row of it.
    let at =
        |x: &Region, c: u32| crate::addr::col_of(x.v_rows.get(), x.v_cols.get(), c * stick, df);
    let mb_e = spray_rows(ins, bcast, mb);
    let tile_op = pointwise_tile_op_df(
        rows_e.per(mb_e),
        mb_e.times(Extent::lit(stick)),
        Extent::lit(1),
        ins.len() as u32 + 1,
        df,
    );
    (0..planes)
        .map(|c| {
            let ew: Vec<_> = handles
                .iter()
                .zip(ins)
                .zip(bcast)
                .map(|((h, x), b)| match b {
                    Some(BcastAxis::Y(_)) => In::mb_at(h, at(x, c)).ew(),
                    _ => In::sliced(h, at(x, c)).ew(),
                })
                .collect();
            Ok(assemble_pointwise_broadcast_off_from_tile(
                &match planes {
                    1 => format!("{op_func}_o{}", out.tid),
                    _ => format!("{op_func}{c}_o{}", out.tid),
                },
                &tile_op,
                op_func,
                y,
                cols,
                &ew,
                &out_h,
                at(out, c),
                sym_id_base,
                layout,
            )?)
        })
        .collect()
}

/// The body a row-split spray runs on ([`elementwise_y_by_column`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YBody {
    /// [`elementwise_by_source_row`]: one row-vector op per source row, the source's rows
    /// allocated as rows of their elements.
    BySourceRow,
    /// [`elementwise_by_outer_spray`]: each source read whole.
    Outer,
    /// [`elementwise_by_inner_spray`]: whole one-stick buffers.
    Inner,
    /// The column-wise spray, one stick column at a time: every operand addressed at its own row
    /// window (`j · v_rows · stick + r_start · stick`).
    ByColumn,
}

/// ⭐ WHICH BODY A ROW SPLIT OF `bcast` OVER `out` RUNS ON — the one statement the spray's router
/// and the corner guard ([`elementwise_df`]) both read: the guard admits a row-split source's row
/// corner exactly where the body it routes to places it.
fn y_body(
    ins: &[Region],
    bcast: &[Option<BcastAxis>],
    out: &Region,
    df: Df,
    layout: Option<&BundleLayout>,
) -> YBody {
    if sprays_source_rows(ins, bcast, layout) {
        YBody::BySourceRow
    } else if sprays_outermost(bcast) {
        YBody::Outer
    } else if out.c_len.get() <= df.elems_per_stick()
        && bcast.iter().any(
            |b| matches!(b, Some(BcastAxis::Y(sp)) if sp.order == crate::emit::SprayOrder::Inner),
        )
    {
        YBody::Inner
    } else {
        YBody::ByColumn
    }
}

/// ⭐ A SPRAY OF A SOURCE ALLOCATED AS ROWS OF ITS ELEMENTS
/// ([`crate::placement::RowOrder::Elements`]), each source row repeated over one contiguous run of
/// the op's rows — an inner spray, or one row over all of them. Such a source's row is one
/// contiguous run of its elements, so it IS the row vector a flat op broadcasts down the run; and a
/// stick column of it is no stick-major plane, so no column-wise body addresses it.
fn sprays_source_rows(
    ins: &[Region],
    bcast: &[Option<BcastAxis>],
    layout: Option<&BundleLayout>,
) -> bool {
    ins.iter().zip(bcast).any(|(x, b)| match b {
        Some(BcastAxis::Y(sp)) => {
            sp.of == SprayOf::Tile
                && (sp.order == crate::emit::SprayOrder::Inner || x.r_len.get() == 1)
                && layout.and_then(|l| l.row_order(x.tid))
                    == Some(crate::placement::RowOrder::Elements)
        }
        _ => false,
    })
}

/// Whether an op's broadcast operands spray a source down the OUTERMOST of its rows
/// ([`crate::emit::SprayOrder::Outer`]).
fn sprays_outermost(bcast: &[Option<BcastAxis>]) -> bool {
    bcast
        .iter()
        .any(|b| matches!(b, Some(BcastAxis::Y(sp)) if sp.order == crate::emit::SprayOrder::Outer))
}

/// ⭐⭐⭐ AN OUTER ROW SPRAY, AS THE CARD'S OWN FLAT OPS — one dense `[rows, stick]` elementwise op
/// per spray and stick column, the source read whole at each, never the one `[y, mb, out]` op.
///
/// The `[y, mb, out]` form is what the card got wrong. MEASURED on granite-3.1-2b's prompt walk:
/// the `[21, 64]` mask sprayed over 32 head blocks wrote 52 of 672 sticks with `mb` split over the
/// cores. With the cores taking whole head blocks instead, it wrote 362: in each block, local row
/// `m` read mask row `2m` and then `2(m − 11) + 1`, and only a growing prefix of each half was
/// written at all. The flat `[mb, out]` op is the form every rmsnorm, residual add and scale runs
/// correctly on the card, so a spray is spent as those:
///
/// * a `Tile` source of one row (`mb == 1`) is the row vector it is: one op per stick column, the
///   source's stick broadcast down all `y` rows ([`In::mb_at`], main's per-block prefix-mask
///   slice);
/// * a `Tile` source of `mb` rows: per spray `j`, the dense operands and the output at rows
///   `j · mb..(j + 1) · mb`, the source's own rows read as a dense operand ([`In::sliced`]);
/// * a `RowScalars` source: per spray `j`, its one stick per row read as a per-row scalar
///   ([`In::col_at`], main's per-head-block reduced scalar);
/// * a `Col` operand — one value per OUTPUT row, every row of the op's: per spray `j`, its own
///   rows `j · mb..(j + 1) · mb`, one stick a row, read as that op's per-row scalars
///   ([`In::col_at`]).
fn elementwise_by_outer_spray<T: crate::collective::Tp>(
    req: BcastReq<'_>,
    (y, rows_e): (u32, Extent),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let rows = rows_e.get();
    let BcastReq {
        name,
        what,
        op_func,
        ins,
        out,
        bcast,
        df,
    } = req;
    let stick = df.elems_per_stick();
    let cols = out.c_len.get();
    // A row is stored at whole sticks (the mint's footprint), its last stick padded when its
    // columns end inside one, and runs at that stored width: the pad lanes compute into the pad.
    let width = cols.next_multiple_of(stick);
    if y < 2 || !rows.is_multiple_of(y) || out.c_start != 0 {
        return err(format!(
            "{what} {name}: an outer spray of {y} over the `[{rows}, {cols}]` output t{} — the \
             spray needs rows == y*mb (whole sprays of rows) from column 0",
            out.tid
        ));
    }
    let mb = rows / y;
    for (i, (x, b)) in ins.iter().zip(bcast).enumerate() {
        let want = match b {
            None => (rows, cols),
            Some(BcastAxis::Y(Spray {
                order: crate::emit::SprayOrder::Outer,
                of: SprayOf::Tile,
                count,
            })) if *count == y => (mb, cols),
            Some(BcastAxis::Y(Spray {
                order: crate::emit::SprayOrder::Outer,
                of: SprayOf::RowScalars,
                count,
            })) if *count == y => (mb, 1),
            Some(BcastAxis::Col) => (rows, 1),
            Some(other) => {
                return err(format!(
                    "{what} {name}: input {i} t{} is a {other:?} operand beside an outer spray of \
                     {y} — the spray's flat ops state dense and `Y` operands only",
                    x.tid
                ));
            }
        };
        if (x.r_len.get(), x.c_len.get()) != want || x.c_start != 0 {
            return err(format!(
                "{what} {name}: input {i} t{} takes `[{}, {}]` at column {} of its view, and its \
                 mode wants `[{}, {}]` from column 0",
                x.tid,
                x.r_len.get(),
                x.c_len.get(),
                x.c_start,
                want.0,
                want.1
            ));
        }
    }
    // ⭐ UNDER A TRIP'S BATCHES, A SPRAY IS ONE OP. Where the scratchpad plan divides the program by
    // a trip's batches ([`crate::work::EwDivision::Batches`]) and the spray's copies are those
    // batches — `y` of them, `mb` rows each — the op runs in the batched contraction's own frame:
    // `[x, mb, out]` over the flat rows, its cores the trip's ([`EwOperand::scale_batched`]):
    // * a `Tile` spray is its source read at its base for every batch (an op that reads nothing
    //   else writes the spray itself, the copy a batch-divided contraction reads);
    // * a `RowScalars` spray is its source's one stick a row read the same way, stride-0 along the
    //   stick ([`In::y_broadcast`] marks it out-broadcast);
    // * a dense operand holding the op's whole rows repeats over the batches as over its rows —
    //   the frame the batched contraction writes its own `[x·mb, out]` result in.
    // An op that also reads a `Col` operand, or a dense one that is a window of its view, takes the
    // flat ops below. (The law's two flags name the default it resolves where no plan divides the
    // program; under a plan's division neither is read.)
    let trip_batches = layout.is_some_and(|l| {
        matches!(
            l.ew_law(true, false),
            crate::work::EwDivision::Batches { batches, rows, .. } if batches == y && rows == mb
        )
    });
    // Each operand's spray, `None` for a dense one, when every operand takes the batched frame.
    let batched: Option<Vec<Option<Spray>>> = ins
        .iter()
        .zip(bcast)
        .map(|(x, b)| match b {
            Some(BcastAxis::Y(sp)) => Some(Some(*sp)),
            None if is_whole_view(x, rows) && x.c_start == 0 => Some(None),
            _ => None,
        })
        .collect();
    if let (true, Some(sprays)) = (trip_batches, batched) {
        // At the stored width, as the flat ops below run: the pad lanes compute into the pad.
        let tile_op = pointwise_tile_op_df(
            rows_e,
            Extent::lit(width),
            Extent::lit(1),
            ins.len() as u32 + 1,
            df,
        );
        let out_h = rb_df(&out.name(), out.v_rows.get(), width, df);
        // Every handle at its stored width, a spray of per-row scalars at its one stick a row.
        let handles: Vec<_> = ins
            .iter()
            .zip(&sprays)
            .map(|(x, sp)| match sp {
                Some(Spray {
                    of: SprayOf::RowScalars,
                    ..
                }) => rb_df(&x.name(), x.v_rows.get(), stick, df),
                _ => rb_df(&x.name(), x.v_rows.get(), width, df),
            })
            .collect();
        let ew: Vec<_> = handles
            .iter()
            .zip(&sprays)
            .map(|(h, sp)| match sp {
                Some(sp) => In::y_broadcast(h, *sp).ew(),
                None => In::full(h).ew(),
            })
            .collect();
        return Ok(vec![assemble_pointwise_broadcast_off_from_tile(
            &format!("{op_func}_o{}", out.tid),
            &tile_op,
            op_func,
            rows,
            width,
            &ew,
            &out_h,
            crate::addr::DevOff::ZERO,
            sym_id_base,
            layout,
        )?]);
    }
    // ⭐ A SPRAY OF ONE ROW'S SCALAR IS ONE VALUE OVER THE WHOLE OUTPUT. A `RowScalars` source of
    // one row (`mb == 1`) holds one value, sprayed down every row and along every lane — the
    // device's scalar operand ([`In::scalar`], the form rmsnorm's epsilon runs in), read at the
    // source's base. So an op whose sprays are all such, beside dense operands holding the op's
    // whole rows and `Col` operands, is ONE flat op over `[rows, width]`.
    let one_value = |x: &Region| x.r_start == 0 && x.c_start == 0;
    let scalar_form: Option<Vec<Option<BcastAxis>>> = (mb == 1 && is_whole_view(out, rows))
        .then(|| {
            ins.iter()
                .zip(bcast)
                .map(|(x, b)| match b {
                    Some(BcastAxis::Y(Spray {
                        of: SprayOf::RowScalars,
                        ..
                    })) if one_value(x) => Some(*b),
                    Some(BcastAxis::Col) => Some(*b),
                    None if is_whole_view(x, rows) && x.c_start == 0 => Some(None),
                    _ => None,
                })
                .collect()
        })
        .flatten();
    if let Some(modes) = scalar_form {
        let tile_op = pointwise_tile_op_df(
            rows_e,
            Extent::lit(width),
            Extent::lit(1),
            ins.len() as u32 + 1,
            df,
        );
        let out_h = rb_df(&out.name(), out.v_rows.get(), width, df);
        // A dense operand at its stored width; a scalar or a per-row value at its one stick a row.
        let handles: Vec<_> = ins
            .iter()
            .zip(&modes)
            .map(|(x, m)| match m {
                None => rb_df(&x.name(), x.v_rows.get(), width, df),
                Some(_) => rb_df(&x.name(), x.v_rows.get(), stick, df),
            })
            .collect();
        let ew: Vec<_> = handles
            .iter()
            .zip(&modes)
            .map(|(h, m)| match m {
                None => In::full(h).ew(),
                Some(BcastAxis::Col) => In::col(h).ew(),
                Some(_) => In::scalar(h).ew(),
            })
            .collect();
        return Ok(vec![assemble_pointwise_broadcast_off_from_tile(
            &format!("{op_func}_o{}", out.tid),
            &tile_op,
            op_func,
            rows,
            width,
            &ew,
            &out_h,
            crate::addr::DevOff::ZERO,
            sym_id_base,
            layout,
        )?]);
    }
    // A stick-major `[v_rows, v_cols]` tensor's stick column `c` is the contiguous block
    // `c · v_rows · stick` in, its row `r` one stick into that.
    let at = |x: &Region, c: u32, row: u32| -> crate::addr::DevOff {
        crate::addr::DevOff::from_view_step(c * x.v_rows.get() * stick + (x.r_start + row) * stick)
    };
    // Every handle at its stored width, at the op's own format: whole sticks (a sub-stick row, and
    // a row reduction's `[rows, 1]` result, one stick a row).
    let out_h = rb_df(
        &out.name(),
        out.v_rows.get(),
        out.v_cols.get().next_multiple_of(stick),
        df,
    );
    let handles: Vec<_> = ins
        .iter()
        .zip(bcast)
        .map(|(x, b)| match b {
            Some(BcastAxis::Y(Spray {
                of: SprayOf::RowScalars,
                ..
            }))
            | Some(BcastAxis::Col) => rb_df(&x.name(), x.v_rows.get(), stick, df),
            _ => rb_df(
                &x.name(),
                x.v_rows.get(),
                x.v_cols.get().next_multiple_of(stick),
                df,
            ),
        })
        .collect();
    let n_in = ins.len() as u32 + 1;
    let columns = width / stick;
    let op_name = |j: u32, c: u32| match columns {
        1 => format!("{op_func}{j}_o{}", out.tid),
        _ => format!("{op_func}{j}_{c}_o{}", out.tid),
    };
    let mut ops = Vec::new();
    let row_vector = mb == 1
        && bcast.iter().all(|b| {
            !matches!(b, Some(BcastAxis::Y(sp)) if sp.of == SprayOf::RowScalars)
                && *b != Some(BcastAxis::Col)
        });
    if row_vector {
        let tile_op = pointwise_tile_op_df(rows_e, Extent::lit(stick), Extent::lit(1), n_in, df);
        for c in 0..columns {
            let ew: Vec<_> = handles
                .iter()
                .zip(ins)
                .zip(bcast)
                .map(|((h, x), b)| match b {
                    Some(BcastAxis::Y(_)) => In::mb_at(h, at(x, c, 0)).ew(),
                    _ => In::sliced(h, at(x, c, 0)).ew(),
                })
                .collect();
            ops.push(assemble_pointwise_broadcast_off_from_tile(
                &op_name(0, c),
                &tile_op,
                op_func,
                rows,
                stick,
                &ew,
                &out_h,
                at(out, c, 0),
                sym_id_base,
                layout,
            )?);
        }
        return Ok(ops);
    }
    let tile_op = pointwise_tile_op_df(
        spray_rows(ins, bcast, mb),
        Extent::lit(stick),
        Extent::lit(1),
        n_in,
        df,
    );
    for j in 0..y {
        for c in 0..columns {
            let ew: Vec<_> = handles
                .iter()
                .zip(ins)
                .zip(bcast)
                .map(|((h, x), b)| match b {
                    Some(BcastAxis::Y(Spray {
                        of: SprayOf::Tile, ..
                    })) => In::sliced(h, at(x, c, 0)).ew(),
                    Some(BcastAxis::Y(Spray {
                        of: SprayOf::RowScalars,
                        ..
                    })) => In::col_at(h, at(x, 0, 0)).ew(),
                    Some(BcastAxis::Col) => In::col_at(h, at(x, 0, j * mb)).ew(),
                    _ => In::sliced(h, at(x, c, j * mb)).ew(),
                })
                .collect();
            ops.push(assemble_pointwise_broadcast_off_from_tile(
                &op_name(j, c),
                &tile_op,
                op_func,
                mb,
                stick,
                &ew,
                &out_h,
                at(out, c, j * mb),
                sym_id_base,
                layout,
            )?);
        }
    }
    Ok(ops)
}

/// A dtype-CONVERT's kind — the device's own convert `OpFunc`s, discriminated by the
/// (operand, result) element pair the KTIR op states. Not a [`Program`] variant: `Program` is
/// matched exhaustively by consumers outside this crate, and a bare convert is reachable only
/// through the whole-function walk, so the kind lives here at the emission door — the same
/// trade [`BcastAxis`] makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertKind {
    /// `arith.extf` f16 → f32. `OpFunc::Dl16ToFp32`, dxp `"dl16tofp32"` — the WIDENING half of
    /// the KSPLIT fp32 island: `dl16tofp32` → same-stick f32 multiply-add → `fp32toint32`.
    /// ⛔ The fp16 operand must STAGE through this convert, never a direct fp16→u32 cast —
    /// `Fp32ToInt32`'s own DDL slice law (`unary_parallel.ddl:59`) refuses that pairing.
    Dl16ToFp32,
    /// `arith.fptosi` f32 → i32. `OpFunc::Fp32ToInt32`, dxp `"fp32toint32"` — the island's exit,
    /// an IEEE fp32 word re-sticked as a SENUINT32 index.
    Fp32ToInt32,
    /// `arith.sitofp` i32 → f32. `OpFunc::Int32ToFp32`, dxp `"int32tofp32"` — the island's
    /// ENTRANCE FROM THE INTEGER SIDE: a SENUINT32 word converted to an IEEE fp32 value, the
    /// exact reverse recipe of [`ConvertKind::Fp32ToInt32`] (both 32-element, wordLength-4
    /// sticks, so the convert carries no slice constraint). Card-proven by leg B1's `i2f_g1`
    /// cell (bit-matched against host `as f32` across full-range u32 patterns). The on-card
    /// Gumbel noise's wrap-fold extraction rides it (front-b-noise): `h·2^8` keeps the low 24
    /// bits as multiples of 2^8 with ≤24 significant bits, so the conversion is EXACT even at
    /// magnitude ~2^31.
    Int32ToFp32,
    /// `arith.truncf` f32 → f16. `OpFunc::Fp32ToDl16`, dxp `"fp32todl16"` — the
    /// NARROW-BACK convert, the exact reverse recipe of [`ConvertKind::Dl16ToFp32`].
    /// ⭐ WHY THE DOOR NEEDS IT (front-b-noise, measured on the card leg): the card's
    /// `log` is an FP16-ONLY bind (`unary_parallel.ddl`:
    /// `operation_bind([%type_fp16], …) {opFuncName="log"}` — FEST-based, like fp16
    /// `tanh`/`gelu`, and unlike them it carries NO fp32 binding), so an f32 value on
    /// its way to a log MUST narrow first or dxp refuses the op mapping ("Scheduler
    /// failed to find a suitable op mapping", SchedulerStages.cpp:40). The Gumbel
    /// draw's fp16-log chain rides this convert.
    Fp32ToDl16,
    /// `arith.truncf` f16 → f8E4M3FN. `OpFunc::Qfp8ch`, dxp `"qfp8ch"` — the float8 narrowing, the
    /// W8A8 activation quantizer's convert ([`assemble_convert`]) and the reverse recipe of the
    /// `fp8todl16` page widen: its output is the QFP8CH in-stick order that widen reads.
    Fp16ToFp8,
    /// `arith.extf` f8E4M3FN → f16. `OpFunc::Fp8ToDl16`, dxp `"fp8todl16"` — the float8 widen,
    /// [`ConvertKind::Fp16ToFp8`]'s inverse: a float8 value read as the 16-bit value it encodes.
    Fp8ToDl16,
}

impl ConvertKind {
    /// The `op_func_from_str` key — a DESCRIPTOR NAME feeding the bundle fingerprint
    /// ([`elementwise_op_func`]'s own law), so it is the exact input key, never the
    /// `OpFunc::name()` dxp spelling.
    pub fn op_func(self) -> &'static str {
        match self {
            ConvertKind::Dl16ToFp32 => "dl16tofp32",
            ConvertKind::Fp32ToInt32 => "fp32toint32",
            ConvertKind::Int32ToFp32 => "int32tofp32",
            ConvertKind::Fp32ToDl16 => "fp32todl16",
            ConvertKind::Fp16ToFp8 => "qfp8ch",
            ConvertKind::Fp8ToDl16 => "fp8todl16",
        }
    }

    /// The TYPED device op this convert is — the ONE key into the device-facts
    /// table (`ktir_core::ddl_binds::DEVICE_OPS`), so the arrangement
    /// propagation reads its row and never a string. A pure vocabulary
    /// mapping: the convert's identity, restated in the table's key type.
    pub fn device_op(self) -> ktir_core::ddl_binds::DeviceOp {
        match self {
            ConvertKind::Dl16ToFp32 => ktir_core::ddl_binds::DeviceOp::Dl16ToFp32,
            ConvertKind::Fp32ToInt32 => ktir_core::ddl_binds::DeviceOp::Fp32ToInt32,
            ConvertKind::Int32ToFp32 => ktir_core::ddl_binds::DeviceOp::Int32ToFp32,
            ConvertKind::Fp32ToDl16 => ktir_core::ddl_binds::DeviceOp::Fp32ToDl16,
            ConvertKind::Fp16ToFp8 => ktir_core::ddl_binds::DeviceOp::Qfp8ch,
            ConvertKind::Fp8ToDl16 => ktir_core::ddl_binds::DeviceOp::Fp8ToDl16,
        }
    }

    /// The WIDER of this convert's two formats — the work-division stick basis
    /// [`convert_opspec`] states: `dl16tofp32` keeps the fp16 input's 64 (fp16 is wider than
    /// fp32's 32), `fp32toint32` takes 32 (fp32 in, u32 out, both 32-element sticks).
    fn stick_df(self) -> Df {
        match self {
            ConvertKind::Dl16ToFp32 => Df::Fp16,
            ConvertKind::Fp32ToInt32 => Df::Fp32,
            // SENUINT32 in, IEEE_FP32 out — both 32-element, wordLength-4 sticks.
            ConvertKind::Int32ToFp32 => Df::Fp32,
            // IEEE_FP32 in, fp16 out — the fp16 output's 64-elem stick is the wider
            // basis, the same law `dl16tofp32` reads from its input side.
            ConvertKind::Fp32ToDl16 => Df::Fp16,
            // fp16 in, float8 out — the float8 output's 128-element stick is the wider basis.
            ConvertKind::Fp16ToFp8 => Df::Fp8,
            // float8 in, fp16 out — the float8 input's 128-element stick, the same basis.
            ConvertKind::Fp8ToDl16 => Df::Fp8,
        }
    }

    /// The (input, output) dtypes intrinsic to this convert — [`crate::emit::convert_dtypes`]
    /// at this kind's own `op_func` key, so the band door can state each side's df without
    /// re-deriving the pair (the pair is a property of the op, never of the operand names).
    fn dtypes(self) -> (Df, Df) {
        crate::emit::convert_dtypes(op_func_from_str(self.op_func()))
    }
}

/// THE CONVERT DOOR: one dtype-convert op, ONE tensor input, ONE output, both the RowBlocked
/// token stream — the same [`assemble_convert`] body the fp8 quantiser's tail and the KSPLIT
/// pair's own device recipe use, so a whole-kernel producer and a per-`Program` one cannot drift
/// about what a convert emits.
///
/// ⭐ THE GUARDS ARE THE ELEMENTWISE DOOR'S OWN, restated for a unary op: the output's row
/// basis is [`pointwise_rows`]' reading, and `cols` must be a whole stick of the WIDER format —
/// a core's slab is cut at that basis ([`convert_opspec`]'s own law), so a sub-stick width is a
/// dxp scheduler refusal at bake, named here one rung earlier.
///
/// ⭐⭐⭐ THE β ADMISSION (auditor ruling 2026-10-27, front-b-noise): a SUB-DEVICE-WIDTH column
/// window — the minted `[B, 1]` intermediate the broadcast-chain walk binds for a crossed
/// convert, the sampler's gate chain — is admitted at WHOLE-VIEW ONLY: both operands corner-0
/// with `c_len == v_cols` and equal column windows, and the sweep widened to
/// [`DeviceWidth::for_convert`] (the 64-element device width; the α cell's base bake measured
/// our own `PlanCorelets` refusing a 32-element tile, so 32 is not a width this ladder can
/// emit). The widened words past the logical column are the reservation's own padding — the
/// mint reserves the device width ([`DeviceWidth::for_convert`], the matmul `dev_dims`
/// precedent) and the consumer's Col window reads row r's FIRST stick alone, so the pad the
/// convert writes is numerically inert. A window that is not whole-view keeps the refusal: a
/// cornered sub-stick convert reads words the caller never staged.
///
/// ⭐⭐⭐ AND ONE DOOR FOR THE BAND (the Convert corner, #1112): a split program's convert —
/// the gelu longhand's per-block `dl16tofp32`, reading block b's `[rows, cols]` band of the
/// 64/96-row parameter while its output is the whole minted piece — has operands in DIFFERENT
/// frames, and the door states each side's own: a WHOLE side (corner-0, the view at the op's
/// own rows) keeps the whole-tensor form above verbatim; a BAND side is a
/// [`crate::addr::RowWindow`] of its taller parent ([`band_corner`], each side at its OWN df
/// from [`ConvertKind::dtypes`] — the two sides of one convert can disagree on stick width,
/// fp16's 64 against fp32's 32), and the op is assembled by [`assemble_convert_band`], which
/// declares the parent's row count on every multi-stick side. The split runs through
/// [`split_regions`], not [`split_out`]: this door is one of the emitters that CAN place a row
/// corner, so which operands are inputs is a fact about the parameter list, not about the
/// addressing.
pub fn convert<T: crate::collective::Tp>(
    name: &str,
    kind: ConvertKind,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (ins, out) = split_regions(name, r, layout, 1, &[])?;
    let rows_e = pointwise_rows(name, &out)?;
    let rows = rows_e.get();
    let mut cols = out.c_len.get();
    let dev_cols = DeviceWidth::for_convert(cols).get();
    // A side is WHOLE when it states the op's own frame — corner-0 and the view at the op's
    // rows; any other side is a row band of a taller parent.
    let whole = |x: &Region| x.r_start == 0 && x.c_start == 0 && x.v_rows.get() == rows;
    let op_func = kind.op_func();
    let op_name = format!("{op_func}_o{}", out.tid);
    // ⭐ EACH SIDE AT ITS OWN FORMAT — the op's one pair ([`ConvertKind::dtypes`], `convert_dtypes`
    // at its own `op_func`), on both paths: the window mint prices a side's bytes at its handle's
    // word length, so a side minted at the other side's format is priced wrong (a float8 output at
    // fp16's two bytes overruns its one-byte-an-element placement).
    let (in_df, out_df) = kind.dtypes();
    if !(whole(&out) && whole(&ins[0])) {
        // ⭐ THE BAND PATH — extents first (the elementwise door's own law: every operand holds
        // the op's sweep as its own window), then the width. A band is admitted only at the
        // DEVICE WIDTH: the β admission's whole-view predicate is a WHOLE-side statement (the
        // widened words past the logical column are the reservation's own padding), and a band
        // of a taller parent has no whole view to widen — a sub-width band would read words of
        // the PARENT's rows the caller never staged. Refused by name, here.
        pointwise_extents_agree(name, "Convert", &[ins[0]], &out, rows)?;
        if cols != dev_cols {
            return err(format!(
                "{name}: Convert t{} sweeps a {cols}-column band of a taller parent, widened \
                 to the {dev_cols}-element device width — the β admission is a WHOLE-VIEW \
                 statement (the widened words are the reservation's own padding), and a band \
                 has no whole view to widen: a sub-width band would read words of the parent's \
                 rows the caller never staged",
                out.tid
            ));
        }
        check_pointwise_cols_df(cols, "Convert", out.tid, kind.stick_df())?;
        // Each side's window at its OWN df, and each side's handle at its own storage: the band
        // side declares the PARENT `[v_rows, v_cols]` (the corner arithmetic addresses within
        // it, and the mint prices the parent's bytes at the side's real word length), the whole
        // side the piece's own `[rows, cols]`.
        let in_w = if whole(&ins[0]) {
            None
        } else {
            Some(band_corner(name, rows, &ins[0], in_df)?)
        };
        let o_w = if whole(&out) {
            None
        } else {
            Some(band_corner(name, rows, &out, out_df)?)
        };
        let in_h = match in_w {
            Some(_) => rb_df(
                &ins[0].name(),
                ins[0].v_rows.get(),
                ins[0].v_cols.get(),
                in_df,
            ),
            None => rb_df(&ins[0].name(), rows, cols, in_df),
        };
        let out_h = match o_w {
            Some(_) => rb_df(&out.name(), out.v_rows.get(), out.v_cols.get(), out_df),
            None => rb_df(&out.name(), rows, cols, out_df),
        };
        return Ok(vec![assemble_convert_band(
            &op_name,
            op_func,
            ConvertBand {
                rows,
                cols,
                in_: ConvertBandSide { h: &in_h, w: in_w },
                o: ConvertBandSide { h: &out_h, w: o_w },
            },
            sym_id_base,
            layout,
        )?]);
    }
    if cols != dev_cols {
        let whole_view = |x: &Region| x.c_start == 0 && x.c_len.get() == x.v_cols.get();
        if !(whole_view(&out) && whole_view(&ins[0]) && ins[0].c_len.get() == out.c_len.get()) {
            return err(format!(
                "{name}: Convert t{} sweeps a {cols}-column window widened to the \
                 {dev_cols}-element device width, but the window is not WHOLE-VIEW (corner-0, \
                 c_len == v_cols, equal on both operands) — a cornered sub-width convert would \
                 read words the caller never staged; the β admission is whole-view or refused",
                out.tid
            ));
        }
        cols = dev_cols;
    }
    check_pointwise_cols_df(cols, "Convert", out.tid, kind.stick_df())?;
    // The descriptor reads only the handles' `.name()` (the dtypes ride the `OpFunc`); the window
    // mint reads their formats, each side's own.
    let in_h = rb_df(&ins[0].name(), rows, cols, in_df);
    let out_h = rb_df(&out.name(), rows, cols, out_df);
    Ok(vec![assemble_convert(
        &op_name,
        op_func,
        Extent::lit(rows),
        Extent::lit(cols),
        &in_h,
        &out_h,
        sym_id_base,
        layout,
    )?])
}

/// main's `lower_silumul_node` (main 8466-8604): `out = silu(gate) · up` DECOMPOSED into two
/// pointwise ops — `silu(gate) → <out>_silu`, then `multiply(<out>_silu, up) → out`.
///
/// ⭐ THIS IS THE ONE BODY THE DEVICE'S OWN OP MAKES NECESSARY. The AIU has `OpFunc::Silu` and
/// KTIR's `math.*` set does not, so the producer writes silu longhand (negate → exp → 1+ → divide);
/// emitting that longhand would be five descriptors where the device has one primitive.
pub fn silumul<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (ins, o) = split_out(name, r, layout, 2)?;
    let (gate_r, up_r) = (ins[0], ins[1]);
    check_pointwise_cols(o.c_len.get(), "SiluMul", o.tid)?;
    let rows_e = node_rows(name, &o)?;
    let rows = rows_e.get();
    let (cols_e, cols) = (o.c_len, o.c_len.get());
    let gate = gate_r.name();
    let up = up_r.name();
    let out = o.name();
    let tmp_id = PlaceId::Act(o.tid).synth(SynthRole::Silu);
    let tmp = syn(layout, tmp_id);
    // ⛔ DECLARE BEFORE USE — `silu(gate) -> tmp` then `multiply(tmp, up) -> out`, so `tmp` is a
    // real intermediate. It was never declared, so it took the bump allocator's shared address
    // alongside rope's.
    //
    // ⛔ AT THE OUTPUT TENSOR'S WIDTH, NOT THIS CHUNK'S. `cols` is the column block this call
    // lowers; `tmp` is the WHOLE intermediate, shared by every chunk exactly as gate/up/out are.
    // See [`BundleLayout::synth_like`] — declaring `[rows, cols]` reserved granite-3.1-8b's first
    // chunk (8192 of 12800) and the second chunk then wrote 9216 B past it.
    if let Some(l) = layout {
        l.synth_like(tmp_id, o.tid, &[rows, cols], Df::Fp16);
    }
    let silu_name = format!("silu_o{}", o.tid);
    let mul_name = format!("mulsilu_o{}", o.tid);
    // COLUMN-BLOCK OFFSETS — the tape splits a wide SiluMul (granite MLP intermediate
    // 12800) into col-blocks that SHARE one output tensor; each chunk's region carries
    // its `cols.start` (`ds_name` collapses to `t{tid}`, so WITHOUT this every chunk
    // writes/reads the whole-tensor base 0 → later blocks' columns left as ZEROS).
    // `gate`/`up`/`out` all share the same chunk offset (verified: the tape aligns their
    // regions). See [`pointwise_chunk_out_offset`] + `silumul_chunks_cover_output`.
    let gate_off = pointwise_chunk_out_offset(gate_r.c_start);
    let up_off = pointwise_chunk_out_offset(up_r.c_start);
    let out_off = pointwise_chunk_out_offset(o.c_start);
    // The FULL tensor width, not this chunk's. `cols` is the chunk extent (the op's view); the
    // gate/up/tmp/out tensors are the whole intermediate, and a column corner must be taken against
    // the storage that actually holds it. Passing `cols` made the second chunk of granite-3.1-8b
    // (start 8192, width 4608 of a 12800-wide intermediate) address column 8192 of a 4608-wide
    // tensor — caught by the footprint guard. This is the same "op's view standing in for the
    // tensor's storage" the address module exists to stop, committed inside that module's own
    // migration.
    let full_cols = o.c_start + o.c_len.get();
    // ⭐ EACH CORNER IS A [`crate::addr::ColWindow`] (#622): the column pieces of one `[rows, full]`
    // stick-major tensor start on whole sticks (the tiler cuts at `nb = 8192`), so each piece is a
    // stick-major tensor of its own and the door presents it rank-2 — the work-division law then reaches
    // the remainder piece too (granite-3.1-8b's `[m, 4608]` at column 8192). Same element offsets as
    // `col_of`; a sub-stick corner is a build error naming the op.
    let window = |c: u32| {
        crate::addr::col_window_of(rows, full_cols, c, Df::Fp16).map_err(|e| Error {
            message: format!("SiluMul {name}: {e}"),
        })
    };
    let (gate_w, up_w, out_w) = (window(gate_off)?, window(up_off)?, window(out_off)?);
    // HANDLE-FLOW: bind gate/up/tmp/out once; `tmp` flows from the silu output INTO the mul input.
    // ⭐ THE HANDLES DECLARE THE **STORAGE**, like the corners above them: each tensor is the WHOLE
    // `[rows, v_cols]` intermediate (the region's own view — `full_cols` is the chunk-relative
    // width the corner arithmetic takes, which for a non-final chunk under-states the view). A
    // handle at the chunk's `[rows, cols]` makes chunk 1's own corner past-the-end, which the
    // operand mint refuses — the dims are annotation-only, so this changes no byte.
    let gate = rb(&gate, rows, gate_r.v_cols.get());
    let up = rb(&up, rows, up_r.v_cols.get());
    let tmp = rb(&tmp, rows, o.v_cols.get());
    let out = rb(&out, rows, o.v_cols.get());
    Ok(vec![
        assemble_pointwise_broadcast_off(
            &silu_name,
            "silu",
            crate::sdsc_abstract::RowCount::of_token_rows(rows_e),
            crate::sdsc_abstract::BlockCols::of_feature_cols(cols_e),
            &[In::col_window(&gate, gate_w).ew()],
            &tmp,
            // The WRITE needs the same nest the READS above go through. A raw `cols_start` is the
            // flat element index; in the stick-blocked output, column `c` of a `[rows, cols]` tensor
            // starts at `(c/64)*(rows*64)`. Equal only at rows == 1, so decode was right and prefill
            // wrote every later column block on top of the first one.
            out_w,
            sym_id_base,
            layout,
        )?,
        assemble_pointwise_broadcast_off(
            &mul_name,
            "multiply",
            crate::sdsc_abstract::RowCount::of_token_rows(rows_e),
            crate::sdsc_abstract::BlockCols::of_feature_cols(cols_e),
            &[
                In::col_window(&tmp, out_w).ew(),
                In::col_window(&up, up_w).ew(),
            ],
            &out,
            out_w,
            sym_id_base,
            layout,
        )?,
    ])
}

/// main's `lower_rmsnorm_node` (main 8604-8666): the RMS sequence IBM's `torch_spyre` decomposes
/// (`decompositions.py:999 spyre_rms_norm`) — assembled by `assemble_rmsnorm` with the device's
/// own fused `exx2` head (5 ops: the vendor's elementary `x·x`+`mean` pair is one reduce).
///
/// Its door: `eps` was an attribute of the node and is now the CARRIED
/// [`KtirNode::rmsnorm_eps_idx`] — its slot in `BundleLayout::scalarmul_scales`, resolved by the
/// producer where the node's value is in scope.
///
/// ⛔ NOT RECOVERED FROM A BOUND PARAMETER. It was, briefly: the program loaded its epsilon from the
/// reserved tid so this body could read the tid off a parameter. That made the PROGRAM's arithmetic
/// differ from `subtile→superdsc`'s — which states the epsilon inline — and the emulator's output
/// moved. The device's constant flow is unchanged either way (the descriptor reads the registry), so
/// the index rides on the node and the program keeps main's immediate.
pub fn rmsnorm<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // x, gamma and the output — the parameters the rmsnorm program mints. Its constants are
    // immediates, so none of them is a parameter.
    let (tensors, out) = split_out(name, r, layout, 2)?;
    // ⭐⭐⭐ THE EPSILON COMES FROM THE PROGRAM. It was `KtirNode::rmsnorm_eps_idx`, a slot the producer
    // resolved and hung on the node, so the value the emulator adds and the value the descriptor reads
    // were two facts with nothing obliging them to agree — and a third-party producer had to hand over
    // an index into a registry it does not own. The program states the epsilon as an immediate
    // (`f32_splat(eps)` into the `mean + eps` add), which is the number the emulator actually uses; the
    // slot is then looked up BY THAT VALUE, exactly as the attention body looks up its multiplier.
    let eps = program_rmsnorm_eps(&k.func).ok_or_else(|| Error {
        message: format!(
            "RmsNorm {name}: the program states no epsilon. The rmsnorm program splats it into the \
             `arith.addf` that feeds its one root op — `math.sqrt` there, `math.rsqrt` in a producer \
             that spells `1/sqrt` as one op (`1/sqrt(mean + eps)`) — and the descriptor's `[1,1]` \
             const is resolved from that value, so a program without it cannot be lowered."
        ),
    })?;
    let eps_idx = scale_slot(layout, eps).ok_or_else(|| Error {
        message: format!(
            "RmsNorm {name}: epsilon {eps}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor adds it as a bound `[1,1]` const, so \
             the value the program uses must have a registry slot (registry desync)"
        ),
    })?;
    check_pointwise_cols(out.c_len.get(), "RmsNorm", out.tid)?;
    let rows_e = node_rows(name, &out)?;
    // ⭐ THE GAIN OFFSET RIDES THE EPSILON'S LAW. `rmsnorm_oneplus_fwd` states the
    // offset as ONE `arith.addf` over the loaded gain row with a constant splat;
    // the door resolves the SAME value's `[1,1]` registry slot by bits (the census
    // collected `GainConvention::OnePlusScale.offset()` for exactly this node) and
    // `assemble_rmsnorm` emits ONE `add` ahead of the gain multiply — the same
    // formula the program runs, op for op. `None` is the Scale program (no addf),
    // and any value other than the convention's own 1.0 is refused by name: it is
    // not a convention `GainConvention::from_offset` admits, so no program may
    // state it.
    let ones_const = match program_gain_offset(&k.func) {
        None => None,
        Some(1.0) => {
            let ones_idx = scale_slot(layout, 1.0).ok_or_else(|| Error {
                message: format!(
                    "RmsNorm {name}: the program states gain offset 1.0 (the OnePlusScale \
                     convention), which is absent from `BundleLayout::scalarmul_scales` — the \
                     descriptor adds it as a bound `[1,1]` const ahead of the gain multiply, so \
                     the value the program uses must have a registry slot (registry desync)"
                ),
            })?;
            Some(crate::place::act_name(scalarmul_scale_tid(ones_idx)))
        }
        Some(other) => {
            return Err(Error {
                message: format!(
                    "RmsNorm {name}: the program states gain offset {other}, which is not a \
                     gain convention — `GainConvention::from_offset` admits 0.0 (Scale) and 1.0 \
                     (OnePlusScale) only, so a program stating any other offset is a producer bug"
                ),
            });
        }
    };
    // rms_norm_eps (config) flows via the scalarmul registry (compute_bundle_layout collected it) —
    // the same reserved `[1,1]` const `subtile→superdsc` adds to the mean-of-squares.
    let eps_const = crate::place::act_name(scalarmul_scale_tid(eps_idx));
    let x = tensors[0].name();
    let gamma = tensors[1].name();
    let t = out.tid;
    let cols_e = out.c_len;
    assemble_rmsnorm(
        &format!("o{t}"),
        rows_e,
        cols_e,
        &x,
        &gamma,
        crate::place::SynthId::Act(t),
        &eps_const,
        ones_const.as_deref(),
        sym_id_base,
        layout,
        &mut crate::placement::LxScope::program(),
    )
    .map_err(Error::from)
}

/// THE POINTWISE DEVICE-WIDTH PAD, CAPPED AT THE WIDTH THE OUTPUT'S PLACEMENT ACTUALLY HOLDS.
///
/// # THE SECOND INSTANCE OF A NAMED CLASS, NOT A ONE-OFF
///
/// [`DeviceWidth::for_pointwise`] pads a ScalarMul's column count to a stick count the gemm can split
/// across cores. That pad is width a SECOND PARTY has to make real: for the lm-head logits it IS real,
/// because the producer matmul emitted the padded width and the bundle layout reserved the padded
/// footprint. For an INTERMEDIATE that a producer mints at its logical 2-D shape, nobody reserved it —
/// so the descriptor addresses past the buffer.
///
/// This is exactly the defect `2c5abe0a5` fixed for the matmul's `out` width
/// ([`super::super::ir::bridge::tiled_op_sdsc_op::matmul::assemble`]'s `out_width_the_weight_holds`),
/// and W1's invented-width audit PREDICTED this site before any config reached it: "`for_pointwise` …
/// INVENTED, and WORSE than the matmul's: it is UNCONDITIONAL — no `macs >= 2^20` gate, so it pads
/// every ScalarMul. NOT REACHABLE TODAY … Same fix shape (cap at the OUTPUT placement's whole-stick
/// width) … the width is chosen at the read-only call site and I cannot construct a config that
/// reaches it, so I did not change it."
///
/// ⚠️ THE CONFIG THAT MEASURED IT IS NOT IN THIS BRANCH, AND THAT IS STATED RATHER THAN ELIDED. The
/// over-run was measured through the multi-op whole-function door, which is staged and lands with its
/// first caller: `decoder_layer_one_flat`'s `qk · QK_SCALE` writes a `[64, 64]` intermediate,
/// `for_pointwise` bumps 64 columns to 512 (eight sticks), and the emission asked for `0B + 65536B` of
/// a buffer declared `8192B` — caught by `resolve_seg_base`'s footprint guard as "would alias the next
/// intermediate". On the per-`Program` path this crate takes today the cap is a PROVEN NO-OP (see the
/// reproduction rule below), which is the whole reason it is safe to land ahead of that door.
///
/// # WHY HERE AND NOT IN THE ASSEMBLER
///
/// W1 named `assemble_pointwise_broadcast_off_from_tile` because the call site was read-only to it.
/// Both are ours now, and the width is CHOSEN here — it is baked into the `TileOp` two lines below, so
/// capping at the point of choice keeps the `TileOp` and the assembler in agreement by construction
/// rather than by two matching adjustments.
///
/// # ⛔ IT ONLY EVER DROPS A PAD IT CAN PROVE IS THIS RULE'S OWN
///
/// The same discipline that makes the matmul's version safe: the reserved width is re-padded and must
/// REPRODUCE the width handed in. So a genuine over-run — an emission wider than the placement for any
/// other reason — still reaches the footprint guard and is refused BY NAME, rather than quietly
/// satisfied by a narrower descriptor that computes fewer columns than the program states. And it is a
/// no-op wherever the layout does reserve the pad, which is the lm-head logits case the rule exists
/// for.
/// Returns the width PAIR a pointwise op over `[rows, ·]` may emit at:
///
/// * **the op width** — the floored device width, dropped to what the placement holds when the
///   excess is provably the floor's own pad (unchanged law); and
/// * **the storage width** — what the placement holds PER ROW (the whole-view width the tensors
///   are stored at, not any one chunk's), which is what the operand handles declare so the
///   operand mint checks every swept window against the storage that actually holds it.
///
/// # ⛔⛔⛔ A PLACEMENT SMALLER THAN THE PROGRAM'S OWN WIDTH IS AN `Err`, NEVER A CAP
///
/// `view_cols` is the program's own width — the region's view, the columns the program
/// states. When the narrowest placement among `names` holds LESS than that, the emission would
/// have to compute fewer columns than the program states to fit — the SILENT wrong answer this
/// function used to produce whenever its reproduction proof passed vacuously (the measured
/// case: a `[512, 512]` whole-view mask add over a validity-shaped `[1, 139776]` reservation —
/// `held = 279552/512` B/row → 273 elems → floor-stick 256, and `for_pointwise(256) == 512`
/// "reproduced" the asked width, so the add baked at `[512, 256]`, half the causal triangle
/// unswept and half the output unwritten while downstream max/sub/exp read all 512). Under the
/// Win ruling that is unreachable: the refusal names the tensor, its placement and the width
/// the program states, and the build fails instead of the descriptor lying.
///
/// The floor-drop band is unchanged and still legal: `view_cols ≤ held < cols` with the
/// reproduction proof (`for_pointwise(held) == cols`) drops only the pad this rule's own floor
/// added. A placement that holds AT LEAST the program's width but not the floor is the
/// measured decoder-intermediate case (a `[64, 64]` score tile whose 64 columns `for_pointwise`
/// bumps to the 8-stick occupancy floor) — the op emits at `held` and every byte is one the
/// program states.
fn pointwise_width_the_output_holds(
    layout: Option<&BundleLayout>,
    names: &[&str],
    rows: u32,
    view_cols: u32,
    cols: u32,
    // The format the op addresses its tensors at: a buffer's bytes are its elements at this word.
    df: Df,
) -> Result<(u32, u32), Error> {
    let Some(l) = layout else {
        // No layout (every unit test; the gate probes): the op keeps its floored width and the
        // storage is the whole view at the same padding law.
        return Ok((cols, DeviceWidth::for_pointwise(view_cols).get()));
    };
    if rows == 0 {
        return Ok((cols, cols));
    }
    // ⭐ EVERY TENSOR THE OP ADDRESSES AT `cols`, NOT JUST THE OUTPUT. `cols` sizes the input view and
    // the output view alike, so the pad is only real if BOTH hold it — and MEASURED, the one that did
    // not was the INPUT: the guard fired on `synth 't32'` (the `qk` intermediate this op reads) while
    // the output `t33` was a separate buffer. Taking the narrowest is what makes the check about the
    // emission rather than about one operand of it.
    //
    // ⛔ AND IT READS THE SYNTH ALLOCATOR AS WELL AS `placements`. An INTERMEDIATE is declared through
    // `BundleLayout::synth`, which records its footprint in `SynthAlloc::sizes` and NOT in
    // `placements` — `resolve_seg_base`'s case 2, "the name is in the synth allocator's map". Reading
    // only `placements` found nothing for exactly the tensors this cap exists for, so the cap silently
    // did not fire; the first version of this function had that bug and a footprint guard caught it.
    let held_of = |name: &str| -> Option<u32> {
        let bytes = match l.id_of(name) {
            Some(crate::place::PlaceId::Act(tid)) => l
                .placements
                .get(&tid)
                .map(|p| p.size)
                .or_else(|| l.minted(name).map(|m| m.bytes))
                .or_else(|| l.lx_full_size(name)),
            _ => l.minted(name).map(|m| m.bytes),
        }?;
        // A footprint is `synth_footprint_bytes`: the INNER (column) axis stick-rounded, the outer
        // multiplied. So one row costs a stick-rounded column count, and the width the buffer holds is
        // its size divided by the rows, in whole pointwise units of the op's own format
        // ([`DeviceWidth::pointwise_unit`]).
        let row_bytes = (bytes / rows as u64).max(1);
        let elems = (row_bytes / u64::from(df.word_length())) as u32;
        let unit = DeviceWidth::pointwise_unit(df);
        Some((elems / unit) * unit)
    };
    let Some(held) = names.iter().filter_map(|n| held_of(n)).min() else {
        return Ok((cols, cols));
    };
    // ⛔⛔⛔ THE PROGRAM'S OWN WIDTH IS THE FLOOR OF THE LEGAL — a placement that cannot hold it is a
    // reservation defect (the prefix-continuation mask's validity-shaped reservation under a
    // whole-view score mask), and satisfying it with a narrower descriptor computes fewer columns
    // than the program states. Refused BY NAME; never capped.
    if held > 0 && held < view_cols {
        let who = names
            .iter()
            .find(|n| held_of(n) == Some(held))
            .copied()
            .unwrap_or(names.first().copied().unwrap_or("the operand"));
        return err(format!(
            "a pointwise op over a [{rows}, {view_cols}] view whose narrowest placement '{who}' \
             holds only {held} columns per row — the placement cannot hold the width the program \
             itself states, so the only descriptor that fits would compute fewer columns than the \
             program. This is a reservation defect, not a pad to drop: reserve '{who}' at the width \
             the program states (or wider), or state the program's true width."
        ));
    }
    // THE PROOF: re-pad what the layout holds and require it to REPRODUCE the width we were about to
    // emit. Only then is the excess demonstrably this rule's own pad; anything else keeps `cols` and
    // the operand mint / the footprint guard refuse the genuine over-run BY NAME.
    if held > 0 && held < cols && DeviceWidth::for_pointwise(held).get() == cols {
        Ok((held, held))
    } else {
        Ok((cols, held.max(cols)))
    }
}

/// THE CONTROL SET FOR [`pointwise_width_the_output_holds`], the pointwise twin of
/// `out_width_the_weight_holds`'s.
///
/// ⛔⛔⛔ SAME DISCIPLINE, SAME REASON: a test that only pins "it narrows" is satisfied by a
/// function that narrows ALWAYS, which is the opposite silent wrong answer. Each case moves exactly
/// one thing:
///
/// | case | `cols` asked | footprint | holds | verdict | what it pins |
/// |---|---|---|---|---|---|
/// | (a) | 512 | 8192 B | 64 | caps to **64** | the measured over-run: the pad was fictional |
/// | (b) | 512 | 65536 B | 512 | keeps **512** | the pad was REAL — the lm-head logits case |
/// | (c) | 1024 | 65536 B | 512 | keeps **1024** | 512 does not re-pad to 1024, so it is a real over-run |
/// | (d) | 512 | out 65536 B / in 8192 B | 64 | caps to **64** | EVERY tensor the op addresses, not just the output |
///
/// (a)→(b) moves only the footprint and must flip the verdict. (c) is the case that pins the
/// reproduction proof specifically: [`DeviceWidth::for_pointwise`] of 512 is 512, which does not
/// reproduce the 1024 handed in, so the shortfall is a genuine over-run and must reach
/// `resolve_seg_base` rather than be quietly satisfied. Note (c) has to be taken at a WIDER `cols`
/// than (a) and (b): below 8 sticks every width re-pads to 512, so at `cols = 512` the reproduction
/// check cannot be made to fail — which is a real asymmetry with the matmul's version and the reason
/// this case looks different from `out_width_caps`' case (c).
///
/// ⭐ (d) IS THE BUG THIS FUNCTION ALREADY HAD ONCE, in two ways at once: the operand that did not
/// hold the pad was the INPUT (`synth 't32'`, the `qk` intermediate the op READS) while the output was
/// a separate, adequately sized buffer — so reading only the output finds nothing; and that input is
/// declared through [`BundleLayout::synth`], which records its footprint in `SynthAlloc::sizes` and
/// NOT in `placements` — so reading only `placements` also finds nothing. (d) fails if either the
/// `.min()` over all names or the synth-allocator fallback is removed.
///
/// ⚠️ WHAT (b) ACTUALLY DISCRIMINATES, MEASURED BY MUTATION RATHER THAN ASSUMED — the same finding
/// as `out_width_caps`'. (b) does NOT catch a cap that narrows unconditionally: at (b) the held width
/// EQUALS `cols`, so both branches return the same answer, and deleting the narrowing condition
/// leaves (b) green (it is (c) that goes red). What (b) catches is a `held` computed WRONG — proven by
/// mutating the two-bytes-per-element divisor to four, which turns (b) red. So (b) guards the
/// FOOTPRINT ARITHMETIC and (c) guards the narrowing CONDITION; neither substitutes for the other.
#[cfg(test)]
mod pointwise_width_caps {
    use super::*;
    use crate::place::{PlaceId, act_name};
    use crate::placement::{SegRole, TensorPlacement};

    /// The measured decoder intermediate: a `[64, 64]` score tile whose 64 columns `for_pointwise`
    /// bumps to the 8-stick occupancy floor.
    const ROWS: u32 = 64;

    /// A layout with one PLACED tensor `t1` of `size` bytes — the ordinary activation case.
    fn placed(size: u64) -> BundleLayout {
        let mut l = BundleLayout::default();
        l.ids.borrow_mut().insert(act_name(1), PlaceId::Act(1));
        l.placements.insert(
            1,
            TensorPlacement {
                tid: 1,
                role: SegRole::Intermediate,
                segment: 0,
                bank: 0,
                offset: crate::placement::FlitOffset::mint(0),
                size,
            },
        );
        l
    }

    /// The OP width the guard returns for a single placed operand of `size` bytes, a program
    /// view of `view` columns and a floored ask of `cols`.
    fn width_for(size: u64, view: u32, cols: u32) -> Result<u32, Error> {
        let l = placed(size);
        pointwise_width_the_output_holds(Some(&l), &[&act_name(1)], ROWS, view, cols, Df::Fp16)
            .map(|(op, _)| op)
    }

    /// ⛔ CASE (a) — THE MEASURED OVER-RUN. `qk · QK_SCALE` writes a `[64, 64]` tile;
    /// `for_pointwise` bumps 64 columns to 512, and the buffer is the 8192 B the logical shape needs.
    /// The emission asked for `0B + 65536B` of it.
    #[test]
    fn an_under_reserved_intermediate_caps_the_pointwise_width() {
        assert_eq!(
            width_for(64 * 64 * 2, 64, 512).expect("the floor pad drops"),
            64,
            "a `[64, 64]` tile holds 64 columns; emitting 512 is the measured \
             `0B + 65536B exceeds footprint 8192B` refusal — the floor's own pad, dropped"
        );
    }

    /// ⭐ CASE (b) — THE CONTROL THAT MAKES (a) NON-VACUOUS, and the case the rule exists FOR: the
    /// padded lm-head logits, where the producer matmul emitted the padded width and the layout
    /// reserved it. The cap must be a no-op.
    #[test]
    fn a_fully_reserved_tensor_keeps_the_padded_width() {
        assert_eq!(
            width_for(u64::from(ROWS) * 512 * 2, 512, 512).expect("the pad is reserved"),
            512,
            "when the layout reserves the padded width the pad is REAL and nothing may move"
        );
    }

    /// ⛔ CASE (c) — A PLACEMENT SMALLER THAN THE PROGRAM'S OWN WIDTH IS REFUSED HERE, BY NAME.
    /// The program states 1024 columns and the placement holds 512: the only descriptor that
    /// fits would compute fewer columns than the program states — the silent wrong answer this
    /// cap used to reach the footprint guard with (and, when the reproduction proof passed
    /// vacuously, to bake — the `[512, 512]` mask add capped to `[512, 256]`). Under the Win
    /// ruling the refusal happens at the width choice itself.
    #[test]
    fn a_shortfall_below_the_programs_own_width_is_refused_by_name() {
        let Err(e) = width_for(u64::from(ROWS) * 512 * 2, 1024, 1024) else {
            panic!(
                "a placement holding 512 of a 1024-column program was ACCEPTED — the only \
                    descriptor that fits computes half the columns the program states"
            )
        };
        assert!(
            e.message.contains("reservation defect") && e.message.contains("[64, 1024]"),
            "the refusal names the defect and the shape: {}",
            e.message
        );
    }

    /// ⭐ CASE (d) — THE NARROWEST OPERAND WINS, AND THE SYNTH ALLOCATOR IS READ. The output `t1` is
    /// adequately sized; the INPUT is a synthetic intermediate declared only to the synth allocator
    /// (`BundleLayout::synth`) and holding one stick. `cols` sizes both views, so the pad is only
    /// real if BOTH hold it.
    #[test]
    fn the_narrowest_operand_wins_including_one_only_the_synth_allocator_knows() {
        let l = placed(u64::from(ROWS) * 512 * 2);
        let narrow_id = PlaceId::Act(32).synth(crate::place::SynthRole::Silu);
        l.synth(narrow_id, &[64, 64]);
        let narrow = narrow_id.to_string();
        let narrow = narrow.as_str();
        let out = act_name(1);
        assert_eq!(
            pointwise_width_the_output_holds(Some(&l), &[&out, narrow], ROWS, 64, 512, Df::Fp16)
                .expect("the narrow input's floor pad drops")
                .0,
            64,
            "the INPUT is the operand that does not hold the pad, and it lives in the synth \
             allocator rather than in `placements` — both halves of the bug this once had"
        );
        assert_eq!(
            pointwise_width_the_output_holds(Some(&l), &[&out], ROWS, 64, 512, Df::Fp16)
                .expect("the output alone holds the pad")
                .0,
            512,
            "reading ONLY the output finds nothing wrong, which is why the minimum is taken over \
             every tensor the op addresses"
        );
    }

    /// ⛔⛔⛔ THE VACUOUS PROOF — the measured silent cap this function's `Err` exists to make
    /// unreachable. A `[512, 512]` whole-view mask add over a validity-shaped `[1, 139776]`
    /// reservation: `held = 279552/512` B/row → 273 elems → floor-stick 256, and
    /// `for_pointwise(256) == 512` "reproduced" the asked width — so the old cap narrowed the add
    /// to `[512, 256]`, sweeping half the causal triangle and leaving half the output unwritten
    /// while downstream max/sub/exp read all 512. The proof passing is EXACTLY what must not
    /// satisfy a placement smaller than the program's own 512-column view.
    #[test]
    fn a_vacuously_reproducing_reservation_is_refused_not_capped() {
        // The pod's own numbers: 279552 B over 512 rows → 273 elems/row → floor-stick 256.
        let l = placed(279552);
        let Err(e) = pointwise_width_the_output_holds(
            Some(&l),
            &[&act_name(1)],
            512,
            512,
            DeviceWidth::for_pointwise(512).get(),
            Df::Fp16,
        ) else {
            panic!(
                "the vacuous reproduction was ACCEPTED — the add bakes at [512, 256] and half \
                    the causal triangle is never swept"
            )
        };
        assert!(
            e.message.contains("reservation defect"),
            "the refusal names the class: {}",
            e.message
        );
    }
}

/// main's `lower_scalarmul_node` (main 10376-10441): an on-device pointwise `mul` by the bound
/// `[1,1]` scale const.
///
/// Its door: the scale was an `f32` on the node and is now the CARRIED
/// [`KtirNode::scalarmul_scale_idx`] — its slot in `BundleLayout::scalarmul_scales`.
///
/// ⛔ NOT A PARAMETER SCAN. It was: the program loaded its scale from the reserved tid so this body
/// could find the tid among the parameters. `subtile→superdsc`'s own KTIR states the value inline
/// (`st.splat(f64::from(scale), dims)`), and a bound load in its place is a `TensorExtract` the
/// emulator's GPU offload cannot treat as a resident tile — MEASURED as 51 of 216 `map window`
/// refusals, every one of them falling back to the interpreter. The device is unaffected either way:
/// the descriptor below still multiplies by the bound `[1,1]` const at this slot.
pub fn scalarmul<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // ⭐⭐⭐ THE MULTIPLIER COMES FROM THE PROGRAM, like the epsilon and the attention scale. It was
    // `KtirNode::scalarmul_scale_idx`, a slot the producer resolved and hung on the node — so the
    // number the emulator multiplies by and the number the descriptor multiplies by were two facts
    // with nothing obliging them to agree, and a third-party producer had to hand over an index into a
    // registry it does not own. The program states the value inline; the slot is looked up by it.
    let scale = program_scalarmul_scale(&k.func).ok_or_else(|| Error {
        message: format!(
            "ScalarMul {name}: the program states no single multiplier. Its scalarmul arm splats the \
             scale and multiplies — once for the region, or once per row block when the region is too \
             wide for the LX — so every `arith.mulf` here must multiply by one splat and all of them \
             by the same value."
        ),
    })?;
    // ⭐ AND WHETHER THE TILE IT MULTIPLIES IS **GATHERED** is the program's statement, not the
    // caller's. `Program::ScalarMul` is the kind of the one COMPUTE op; a Triton embedding is exactly
    // that op over a row tile whose row INDEX is data (`embedding.py`'s
    // `rows = table_desc.gather(ids, 0)` then `rows * EMB_SCALE`), so the gather is addressing that
    // rides on this same node rather than a different node kind.
    //
    // `None` for every program that states no `ktdp.construct_indirect_access_tile`.
    scalarmul_at(name, scale, gather_of(k)?, r, sym_id_base, layout)
}

/// The `[rows, cols]` of the FIRST window the program takes of one parameter's buffer — its access
/// tile's own `Shape`, which is stated whatever its corner is made of.
/// PUBLIC for the door: the geometry mint reads a program's head dim here, the same way rope's
/// head dim is read — the door (`ktir_superdsc_door::attn`) mints `ModelAttnGeometry` off the
/// program's own views because a hybrid model's bundle carries more than one.
pub fn param_first_tile(f: &IRFunction<'static>, ptr: &Ssa) -> Option<(u32, u32)> {
    param_tiles(f, ptr).find_map(shape_2d)
}

/// Every `ktdp.construct_access_tile` over any view of one parameter, in program order.
fn param_tiles<'f>(
    f: &'f IRFunction<'static>,
    ptr: &Ssa,
) -> impl Iterator<Item = &'f Operation<'static>> {
    let views: Vec<Ssa> = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::KtdpConstructMemoryView && o.operands.first() == Some(ptr))
        .filter_map(|o| o.result)
        .collect();
    f.operations.iter().filter(move |o| {
        o.op_type == OpKind::KtdpConstructAccessTile
            && o.operands.first().is_some_and(|v| views.contains(v))
    })
}

/// [`param_tiles`] over `ops_deep()` — REGIONS INCLUDED.
///
/// ⭐ IT EXISTS ONLY TO BE COMPARED WITH `param_tiles`, in [`regions`]. Nothing here reads a nested
/// tile's extents, because a body that spans one descriptor over a time-tiled program would be
/// describing the trip and calling it the node. The comparison turns "no window at the top level"
/// into a refusal that says WHY, instead of the silent whole-view fallback.
fn param_tiles_deep(f: &IRFunction<'static>, ptr: &Ssa) -> usize {
    let views: Vec<Ssa> = f
        .ops_deep()
        .into_iter()
        .filter(|o| o.op_type == OpKind::KtdpConstructMemoryView && o.operands.first() == Some(ptr))
        .filter_map(|o| o.result)
        .collect();
    f.ops_deep()
        .into_iter()
        .filter(|o| {
            o.op_type == OpKind::KtdpConstructAccessTile
                && o.operands.first().is_some_and(|v| views.contains(v))
        })
        .count()
}

/// The attention multiplier the PROGRAM states, as an immediate: the `arith.constant` splatted into
/// the `arith.mulf` that scales a `linalg.matmul`'s scores.
///
/// ⭐ ONE SITE, RECOGNISED BY ITS OPERANDS, not by elimination among the func's float constants —
/// the attention program also states `-1e38` and `0.0`, and telling them apart by value would be a
/// convention rather than a reading.
/// The RMSNORM epsilon THE PROGRAM STATES, read structurally.
///
/// ⭐ RECOGNISED BY ITS SHAPE, NOT ITS VALUE. The rmsnorm program computes `1/sqrt(mean + eps)`, so
/// the epsilon is the splat operand of the `arith.addf` that feeds the one `math.sqrt`. The same body
/// also splats `0.0` (the reduce seed), `1.0` (the reciprocal's numerator) and the reciprocal row
/// count, so picking a float out by value would be a convention rather than a reading — the same
/// discipline [`program_score_scale`] follows.
///
/// `f32_splat` emits `arith.constant` (scalar) then `tensor.splat`, so the value is one hop behind the
/// operand.
///
/// ⭐ AND THE ROOT IS EITHER `math.sqrt` OR `math.rsqrt`, because a third-party producer states
/// `1/sqrt(x)` as ONE op. The builder's `KtirFunc::rms_norm` spells it `math.sqrt` then `arith.divf(1.0, ·)`; a
/// Triton front end spells the same value `math.rsqrt`, which `OpKind::MathRsqrt` already admits and
/// which this crate already emits on card as a first-class pointwise (`Elementwise::Rsqrt =>
/// ("rsqrt", 1)`). The epsilon is the SAME fact under both spellings — the splat into the add that
/// feeds the root — so the reading takes both roots and stays exactly as structural: one root op in
/// the whole program, exactly one splat among the two operands of the add that feeds it.
///
/// ⭐⭐⭐ AND THE DESCRIPTOR THIS PROGRAM LOWERS TO ALREADY SPELLS IT `rsqrt`. Step 4 of
/// [`assemble_rmsnorm`] is
/// `pw1("rmrsqrt_…", "rsqrt", …)`, and its own comment says "ONE native `rsqrt` (torch.rsqrt), NOT
/// sqrt+reciprocal". So a program that states `math.rsqrt` matches what this crate EMITS more
/// closely than the builder's `math.sqrt` + `arith.divf` does, and the reader was the only thing in
/// the path narrower than both. (Step 2 lines up the same way: it is one native `mean` reduce that
/// "folds 1/N into the reduce scale", which is exactly a producer that multiplies by a splatted
/// `1/cols` rather than dividing — see the mean's operand below.)
///
/// ⛔ THE ALTERNATIVE WAS TO NORMALISE `math.rsqrt` AWAY IN THE PRODUCER, AND IT IS UNSOUND HERE.
/// [`elementwise`] takes its kind as an ARGUMENT and never reads the program's op, so rewriting every
/// `math.rsqrt` into `math.sqrt` + a reciprocal would leave an `Elementwise(Rsqrt)` node whose program
/// says "sqrt then divide" while its descriptor computes `rsqrt` — the program/descriptor divergence
/// the epsilon door itself exists to prevent. Rewriting only inside an rmsnorm requires recognising an
/// rmsnorm, which is the pattern-matching this file's readings are written to avoid. So the reader is
/// what widens, and no descriptor changes: a program that spells the root `math.sqrt` takes the
/// identical path and emits the identical bytes.
///
/// ⭐ `pub` BECAUSE THE CALLER HAS TO REGISTER WHAT THIS READS. The value is looked up in
/// [`BundleLayout::scalarmul_scales`] BY BITS (`scale_slot`), so a caller building that registry must
/// put in exactly the float this function returns — and a caller that cannot call it has to restate
/// the reading instead. That is two matchers for one fact, which is the defect family this file's
/// other comments are a record of. The three `program_*` readers are the registry's contract, so they
/// are part of the door.
pub fn program_rmsnorm_eps(f: &IRFunction<'static>) -> Option<f32> {
    let def_of = |s: Ssa| f.operations.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    // ONE root op — `math.sqrt` or `math.rsqrt` — or this is not the shape this reading assumes. Two
    // roots means two rmsnorms in one program (or something that is not one at all), and picking
    // either one's epsilon would be a guess about which node is being lowered.
    let mut sqrts = f
        .operations
        .iter()
        .filter(|o| matches!(o.op_type, OpKind::MathSqrt | OpKind::MathRsqrt));
    let sqrt = sqrts.next()?;
    if sqrts.next().is_some() {
        return None;
    }
    let add = def_of(*sqrt.operands.first()?)?;
    if add.op_type != OpKind::ArithAddf {
        return None;
    }
    // The other operand is the mean — `arith.divf` here, `arith.mulf` by a splatted `1/cols` in a
    // producer that folds the divisor — and NEITHER is a splat, so exactly one of the two is. That is
    // the whole discriminator, and it holds for any spelling of the mean.
    let mut splats = add.operands.iter().filter_map(|&s| splat_value(s));
    let eps = splats.next()?;
    if splats.next().is_some() {
        return None;
    }
    Some(eps as f32)
}

/// The SCALARMUL multiplier the program states, read structurally.
///
/// ⭐ EVERY `arith.mulf` IN THE PROGRAM, AND THEY MUST AGREE. The scalarmul arm splats the
/// scale and multiplies, once for the whole region or once per row block when the region is too wide
/// for the LX — so a program states the same multiplier one or many times, never two different ones.
/// Reading all of them and requiring agreement is what makes the many-block form safe to lower from
/// the program rather than from a record.
/// ⭐ `pub` FOR THE SAME REASON AS [`program_rmsnorm_eps`]: the caller builds the registry this
/// value is looked up in, by bits, so it must be able to read the same value rather than restate the
/// reading.
pub fn program_scalarmul_scale(f: &IRFunction<'static>) -> Option<f32> {
    let def_of = |s: Ssa| f.operations.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    let mut found: Option<f64> = None;
    for m in f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::ArithMulf)
    {
        // Exactly one operand of a scalarmul's multiply is the splat; the other is the loaded tile.
        let mut splats = m.operands.iter().filter_map(|&s| splat_value(s));
        let v = splats.next()?;
        if splats.next().is_some() {
            return None;
        }
        match found {
            None => found = Some(v),
            Some(v0) if v0.to_bits() == v.to_bits() => {}
            Some(_) => return None,
        }
    }
    found.map(|v| v as f32)
}

/// The registry slot holding `value`, found BY VALUE — the same lookup the attention body already does
/// for its multiplier. The program states the constant and the descriptor reads a bound `[1,1]` const,
/// so the slot is the one thing that has to be looked up rather than read.
fn scale_slot(layout: Option<&BundleLayout>, value: f32) -> Option<usize> {
    layout.and_then(|l| {
        // ⭐ EXACT BITS FIRST, THEN THE f16 IMAGE — and the fallback is not a tolerance.
        //
        // `compute_bundle_layout` registers the tape's f32 constant, and the worker binds ONE
        // fp16 per slot (`SCALE_BYTES = 2`), so the value the descriptor reads is the f16 image
        // of the registry entry either way. A Triton producer's program states its epsilon as
        // the f16 image directly: `LegalizeTypes::step_2b_island_constants` ROUNDS the splat
        // value (`f.to_f16()`) when it feeds an op with an f16 operand — MEASURED, the
        // triton-spyre layout docs record `1e-5` arriving as `0.00001001358`. Matching that
        // against the f32 registry by bits alone refused the CORRECT descriptor, so the f16
        // image is the second query — exact equality of the bound value, not an approximation.
        // The builder path's program keeps its f32 constant, so it still matches on the first
        // query and this changes nothing for it.
        l.scalarmul_scales
            .iter()
            .position(|s| s.to_bits() == value.to_bits())
            .or_else(|| {
                let v16 = half::f16::from_f32(value);
                l.scalarmul_scales
                    .iter()
                    .position(|s| half::f16::from_f32(*s) == v16)
            })
    })
}

/// THE NORM'S GAIN OFFSET — the `(1+w)` convention's `+1`, read off the program's
/// gamma leg: the ONE `arith.addf` whose non-splat operand is a `ktdp.load` (the
/// gamma row's rank-1 load), with exactly one constant-splat operand.
///
/// The emulator executes this addition (the program states it, the oneplus kernel's
/// `w = load + GAIN_OFFSET`), and the door now states the SAME addition as a
/// descriptor: the value's `[1,1]` registry slot is resolved by bits and one `add`
/// fills the `Gw` row ahead of the gain multiply — the epsilon's law, one constant,
/// two readers, one value. `None` when there is no such addf (the `Scale`
/// convention: the whole gemma-4 per-head family and the plain Scale rows), and
/// `Some(0.0)` never occurs — the producer omits the addf entirely at offset 0, so
/// a stated zero-offset addf is a producer bug worth seeing.
fn program_gain_offset(f: &IRFunction<'static>) -> Option<f32> {
    let def_of = |s: Ssa| f.operations.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    for add in f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::ArithAddf)
    {
        // The gamma leg's addf: one operand a loaded row, the other the offset splat.
        let has_load = add
            .operands
            .iter()
            .any(|&s| def_of(s).is_some_and(|d| d.op_type == OpKind::KtdpLoad));
        if !has_load {
            continue;
        }
        let mut splats = add.operands.iter().filter_map(|&s| splat_value(s));
        let v = splats.next()?;
        if splats.next().is_some() {
            return None;
        }
        return Some(v as f32);
    }
    None
}

/// THE WINDOWED NORM'S EPSILON — every `math.sqrt`/`math.rsqrt` root's feeding `arith.addf`
/// splat, READ ACROSS ALL ROOTS AND REQUIRED TO AGREE.
///
/// [`program_rmsnorm_eps`] demands exactly ONE root, which is the whole-region norm's law
/// (a second root there means two norms in one program). The fused sandwich is different
/// BY CONSTRUCTION: one independent chain per head, so `H` roots stating the SAME epsilon —
/// the same one-or-many-agree shape [`program_scalarmul_scale`] already established for a
/// program that states one constant once per block. A root with no addf, an addf with no
/// splat, or two roots disagreeing by a single bit are each "this is not a windowed norm"
/// and answer `None`.
///
/// ⭐ `pub` FOR THE SAME REASON AS [`program_rmsnorm_eps`]: the caller builds the registry
/// this value is looked up in, by bits, so it must read the same value rather than restate
/// the reading.
pub fn program_windowed_eps(f: &IRFunction<'static>) -> Option<f32> {
    let def_of = |s: Ssa| f.operations.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    let mut roots = f
        .operations
        .iter()
        .filter(|o| matches!(o.op_type, OpKind::MathSqrt | OpKind::MathRsqrt));
    let _first = roots.next()?;
    if roots.next().is_none() {
        // One root is the whole-region form — `program_rmsnorm_eps`'s own reading, which
        // this reader must agree with so the two norms resolve the same registry slot.
        return program_rmsnorm_eps(f);
    }
    let mut found: Option<f64> = None;
    for root in f
        .operations
        .iter()
        .filter(|o| matches!(o.op_type, OpKind::MathSqrt | OpKind::MathRsqrt))
    {
        let add = def_of(*root.operands.first()?)?;
        if add.op_type != OpKind::ArithAddf {
            return None;
        }
        let mut splats = add.operands.iter().filter_map(|&s| splat_value(s));
        let eps = splats.next()?;
        if splats.next().is_some() {
            return None;
        }
        match found {
            None => found = Some(eps),
            Some(v0) if v0.to_bits() == eps.to_bits() => {}
            Some(_) => return None,
        }
    }
    found.map(|v| v as f32)
}

/// ⭐ `pub` FOR THE SAME REASON AS [`program_rmsnorm_eps`]: the caller builds the registry this
/// value is looked up in, by bits, so it must be able to read the same value rather than restate the
/// reading.
pub fn program_score_scale(f: &IRFunction<'static>) -> Option<f32> {
    let const_of: std::collections::HashMap<Ssa, f64> = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::ArithConstant)
        .filter_map(|o| {
            let v = o.attributes.iter().find_map(|(kk, v)| match (kk, v) {
                (AttrKey::Value, Attr::Float(x)) => Some(*x),
                _ => None,
            })?;
            Some((o.result?, v))
        })
        .collect();
    // `tensor.splat` result -> the scalar it splatted, when that scalar is a float constant.
    let splat_of: std::collections::HashMap<Ssa, f64> = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::TensorSplat)
        .filter_map(|o| Some((o.result?, *const_of.get(o.operands.first()?)?)))
        .collect();
    let is_matmul: std::collections::HashSet<Ssa> = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::LinalgMatmul)
        .filter_map(|o| o.result)
        .collect();
    // A multiply by a splatted constant: its result -> the constant.
    let scaled_by: std::collections::HashMap<Ssa, f64> = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::ArithMulf)
        .filter_map(|o| Some((o.result?, *splat_of.get(o.operands.get(1)?)?)))
        .collect();
    // The SCORES scaled, `(q · kᵀ) * s`: the multiply's left operand is the score matmul.
    let on_scores = f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::ArithMulf)
        .find_map(|o| {
            let l = o.operands.first()?;
            if !is_matmul.contains(l) {
                return None;
            }
            Some(*scaled_by.get(&o.result?)? as f32)
        });
    // ⭐ OR THE QUERY scaled before the score matmul, `(q * s) · kᵀ` — torch-spyre's spelling
    // (decompositions.py:2175 scales Q once, outside its KV loop). `(q·s)·kᵀ = (q·kᵀ)·s`, so it is
    // the same multiplier, read where a matmul takes its LEFT operand from such a multiply.
    on_scores.or_else(|| {
        f.operations
            .iter()
            .filter(|o| o.op_type == OpKind::LinalgMatmul)
            .find_map(|o| Some(*scaled_by.get(o.operands.first()?)? as f32))
    })
}

/// The CAP a [`Program::TanhSoftCap`](crate::ktir_node::Program::TanhSoftCap)
/// program states, read structurally: the ONE `math.tanh` root, then the
/// `arith.divf` that feeds it — whose non-tile operand is the splatted cap.
///
/// ⭐ `pub` FOR THE SAME REASON AS [`program_rmsnorm_eps`]: the caller builds
/// the registry the `[1,1]` const is resolved in BY BITS (`scale_slot`), so a
/// producer-side value and an emit-side reading must be ONE fact, not two
/// matchers that can drift.
///
/// ONE CAP, however many `math.tanh` roots state it. [`KtirFunc::tanhsoftcap`]
/// emits one `divf → tanh → mulf` chain per ROW BLOCK — prefill's vocab-wide
/// logits exceed the emulator's LX budget as one tile, so a prefill program is
/// N blocks of the same softcap, and the reader must resolve the ONE value all
/// of them state. Two roots with DIFFERENT caps is still refused: that is two
/// softcaps in one program (or something that is not one at all), and picking
/// either's cap would be a guess about which node is being lowered. The divisor
/// is pinned to the `arith.divf` FEEDING each root — not "any divf" — so a
/// program that divides by something else first cannot hand this reader the
/// wrong constant.
pub fn program_tanhsoftcap_cap(f: &IRFunction<'static>) -> Option<f32> {
    let def_of = |s: Ssa| f.operations.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(kk, v)| match (kk, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    let mut cap: Option<f64> = None;
    for tanh in f
        .operations
        .iter()
        .filter(|o| o.op_type == OpKind::MathTanh)
    {
        let div = def_of(*tanh.operands.first()?)?;
        if div.op_type != OpKind::ArithDivf {
            return None;
        }
        // Exactly one operand of the divide is the splatted cap; the other is
        // the tile being capped.
        let mut splats = div.operands.iter().filter_map(|&s| splat_value(s));
        let this = splats.next()?;
        if splats.next().is_some() {
            return None;
        }
        match cap {
            None => cap = Some(this),
            Some(c) if c == this => {}
            // Two softcaps in one program — the cap each block states must be
            // the same value or this is not one softcap at all.
            Some(_) => return None,
        }
    }
    Some(cap? as f32)
}

/// main's `lower_rope_node` (main 8696-9528), waiting for its head dim to become a const — the
/// consumer side of `with_config_head_dim`, exactly as main's `LowerRope` was.
///
/// No row kind and no table tid: the rope is one form at every row count, and a lane-factor
/// rotate's P is resolved here from the layout's class registry ([`BundleLayout::rope_p_tid`]),
/// only for the ropes that read one.
pub struct RopeAt<'a> {
    pub name: &'a str,
    /// x, cos, sin, out — main's `inputs[0..3]` and `output`. `sin` is the table the rotate's own
    /// [`SinTable`](crate::sdsc_abstract::SinTable) names: SIGNED for a rotate of stick moves.
    pub x: String,
    pub cos: String,
    pub sin: String,
    pub out: String,
    pub t: u32,
    /// The plane's rows, its width (every head side by side) and the head dim, each the extent of
    /// the `x` region it is read from.
    pub mq: Extent,
    pub total: Extent,
    pub head: Extent,
    pub sym_id_base: &'a mut i64,
    pub layout: Option<&'a BundleLayout>,
}

/// RoPE, `out = x·cos + rotate_half(x)·sin`, at its const head dim: the reference's own form
/// (Hugging Face's `x*cos + cat(-x2, x1)*sin`), lowered op by op from the rotate's factors
/// ([`RotateHalf::of`](crate::sdsc_abstract::RotateHalf::of), read off `rope_p_entry`).
///
/// `rs = rotate_half(x)·sin` lowers by the head's factor:
///
/// * each stick move is one whole-tensor band multiply of the moved sticks by the signed table
///   (`sin' = sign·sin`, `RotateHalf::sin_table`) over pitched stick bands
///   ([`assemble_stick_bands`](crate::ir::bridge::tiled_op_sdsc_op::assemble_stick_bands)); no
///   `rot` tensor;
/// * a lane factor is one matmul of the stream's stick-column rows against P's one-stick block (P
///   carries the sign) into `rot`, then `rs = rot · sin`.
///
/// Around them `xc = x·cos` and `out = xc + rs` over the `[mq, total]` plane. No form is chosen by
/// a count: no line reads `mq`, a row kind or a head count. `HD` is a const generic, reached
/// through the caller's one value-to-const dispatch (`with_config_head_dim`).
pub fn rope_at<T: crate::collective::Tp, const HD: u32>(
    a: RopeAt<'_>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let RopeAt {
        name: _name,
        x,
        cos,
        sin,
        out,
        t,
        mq: rows_e,
        total: total_e,
        head: hd_e,
        sym_id_base,
        layout,
    } = a;
    let (mq, total) = (rows_e.get(), total_e.get());
    // ⭐ THE HEAD WIDTH IS A TYPE — nonzero and a whole number of sticks by construction, so the
    // old `hd == 0` and part-stick cases cannot be written here at all.
    let hdw = crate::sdsc_abstract::HeadWidth::of_whole_sticks(HD);
    let hd = hdw.get();
    if !total.is_multiple_of(hd) {
        return err(format!(
            "RopeRotate t{t}: output cols {total} not a multiple of head_dim {hd}"
        ));
    }
    // ⭐ THE ROPE'S EXTENTS, AS THE PRODUCER DECLARED THEM: its rows, its columns and its head
    // width, and the head count their quotient.
    let heads = total_e.per(hd_e).get();
    // ⭐ THE ROTATE, FACTORED — read off `rope_p_entry` by the ONE derivation, at the rope's fp16
    // lanes. A head whose half straddles a stick has no factored form: a build error, by name.
    let lanes = crate::sdsc_abstract::Lanes::FP16;
    let Some(rotate) = crate::sdsc_abstract::RotateHalf::of(hdw, lanes) else {
        return err(format!(
            "RopeRotate t{t}: head_dim {hd} spans {} stick(s), and at that width rotate-half's \
             pairing (`rope_p_entry`) neither moves whole sticks with their lanes in place nor \
             keeps every column inside its own stick — its half straddles a stick, so it has no \
             factored device form",
            hdw.sticks()
        ));
    };
    use SynthRole as R;
    let out_id = PlaceId::Act(t);
    let xc = syn(layout, out_id.synth(R::Xc)); // x · cos
    let rs = syn(layout, out_id.synth(R::Rs)); // rotate_half(x) · sin
    // ⛔ DECLARE BEFORE USE, AT THE TRUE FULL EXTENT. An undeclared intermediate falls to
    // `resolve_seg_base`'s bump, which can hand several the SAME address; and sized by whichever
    // access declares first, one half-multiply's bands would reserve half the plane — the
    // bump-allocator defect `BundleLayout::synth` exists to kill.
    if let Some(l) = layout {
        for r in [R::Xc, R::Rs] {
            l.synth(out_id.synth(r), &[mq, total]);
        }
    }
    let rows_all = crate::sdsc_abstract::RowCount::of_token_rows(rows_e);
    let cols_all = crate::sdsc_abstract::BlockCols::of_feature_cols(total_e);
    let mut ops: Vec<EmittedOp<T>> = Vec::with_capacity(rotate.stick_moves().len() + 4);
    // cos/sin are the worker's head-TILED `[mq, total]` tables (`tile_one` replicates the hd-wide row
    // across `total/hd` heads), so a whole-tensor read sees, for every head, its position's angles.
    ops.push(pw2(
        &format!("rope_xc_o{t}"),
        "multiply",
        rows_all,
        cols_all,
        In::full(&rb(&x, mq, total)),
        In::full(&rb(&cos, mq, total)),
        &rb(&xc, mq, total),
        sym_id_base,
        layout,
    )?);
    // ── THE STICK FACTOR: one band multiply per move, straight into `rs` ─────────────────────────
    // A move multiplies its sticks of EVERY head of `x` by the signed table at its OWN output
    // sticks and writes them to the same output sticks of `rs`, every row, every lane in place: the
    // heads are the bands, the head width their pitch.
    for m in rotate.stick_moves() {
        ops.push(
            crate::ir::bridge::tiled_op_sdsc_op::assemble_stick_bands(
                &format!("rope_rs_s{}_o{t}", m.dst()),
                op_func_from_str("multiply"),
                &[
                    crate::ir::bridge::tiled_op_sdsc_op::BandAt {
                        name: &x,
                        stick: m.src(),
                    },
                    crate::ir::bridge::tiled_op_sdsc_op::BandAt {
                        name: &sin,
                        stick: m.dst(),
                    },
                ],
                crate::ir::bridge::tiled_op_sdsc_op::BandAt {
                    name: &rs,
                    stick: m.dst(),
                },
                crate::ir::bridge::tiled_op_sdsc_op::StickBands {
                    rows: mq,
                    bands: heads,
                    band_sticks: m.sticks(),
                    pitch_sticks: hdw.sticks(),
                    df: Df::Fp16,
                },
                sym_id_base,
                layout,
            )
            .map_err(|e| Error { message: e })?,
        );
    }
    // The lane factor: every stick permutes its lanes the same way, so P's stick-0 block, one
    // `[lanes, lanes]` kernel, serves every stick-column row; K = N = one stick. P carries the
    // sign, so this rope reads the plain table.
    if let Some(lane) = rotate.lane() {
        let p_tid = layout.and_then(|l| l.rope_p_tid(hd)).ok_or_else(|| Error {
            message: format!(
                "RopeRotate t{t}: head_dim {hd}'s rotate moves lanes inside a stick, so it reads a \
                 staged P table, and BundleLayout.rope_class_hds {:?} holds no class for it \
                 (registry desync — the placement pass and this lowering disagree about which P \
                 table it reads)",
                layout.map(|l| l.rope_class_hds.clone()).unwrap_or_default(),
            ),
        })?;
        let p = crate::place::act_name(p_tid);
        let rot = syn(layout, out_id.synth(R::Rot)); // rotate_half(x)
        if let Some(l) = layout {
            l.synth(out_id.synth(R::Rot), &[mq, total]);
        }
        let width = lane.width().get();
        let m = MatM::of_stick_column_rows(crate::sdsc_abstract::RowCount::of_stick_column_rows(
            heads * hdw.sticks(),
            mq,
        ));
        ops.push(assemble_matmul_off(
            &format!("rope_rot_o{t}"),
            m,
            MatN::one_stick(lanes),
            MatK::one_stick(lanes),
            crate::sdsc_abstract::MatY::unbatched(),
            crate::ir::bridge::tiled_op_sdsc_op::SharedKernelBmmForm::batch_inner_proven(
                bmm_site::TapeLoweringSite::witness(),
            ),
            &rb(&x, m.get(), width),
            crate::addr::DevOff::ZERO,
            &Stk::<KernelTag>::kernel(width as usize, width as usize, &p),
            crate::addr::DevOff::ZERO,
            &rb(&rot, m.get(), width),
            crate::addr::DevOff::ZERO,
            sym_id_base,
            layout,
        )?);
        ops.push(pw2(
            &format!("rope_rs_o{t}"),
            "multiply",
            rows_all,
            cols_all,
            In::full(&rb(&rot, mq, total)),
            In::full(&rb(&sin, mq, total)),
            &rb(&rs, mq, total),
            sym_id_base,
            layout,
        )?);
    }
    // ADD, unconditionally: `rs` carries the rotate's sign (in the table, or in P), so there is no
    // first-half/second-half split left to make this op two.
    ops.push(pw2(
        &format!("rope_out_o{t}"),
        "add",
        rows_all,
        cols_all,
        In::full(&rb(&xc, mq, total)),
        In::full(&rb(&rs, mq, total)),
        &rb(&out, mq, total),
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}

/// main's PREFILL LAST-ROW EXTRACTION — the first half of `lower_prefill_lm_head_at_m1`
/// (main `lower_subtile_tape_to_superdsc.rs:10496-10534`), verbatim below its door.
///
/// `hidden/64` single-stick `[1,64]` identity copies lift row `selector_lastrow_col(mq)` of the
/// `[mq, hidden]` final-norm output into the `[1, hidden]` synthetic
/// [`LAST_HIDDEN_TID`](crate::reserved_tids::LAST_HIDDEN_TID), so the vocab-wide lm-head tail can run
/// at `m=1` over a tensor whose row 0 IS the last prompt token.
///
/// ⛔⛔⛔ THIS IS THE OP THE PORT DROPPED, AND ITS ABSENCE WAS A WRONG FIRST TOKEN ON EVERY PROMPT.
/// The KTIR arm replaced these copies with a one-line row slice on the matmul's activation region,
/// on the reasoning that "a KTIR view STATES its start address … so row `mq-1` of `[mq, hidden]` is an
/// address this target can simply name". The KTIR can name it — the matmul emits the corner as
/// an `arith.constant` — but [`regions`] discarded it and `assemble_matmul_seeded` has nowhere to put
/// it, so the tail read the buffer base. MEASURED against main on the same card, same ladder rung,
/// same `PREFILL_PATH` line (`m_used=14 prefill_m=15 rung=2/21`): ours `yun! How can`, main
/// `Hello! How can`.
///
/// ⭐ WHY A COPY AND NOT A ROW OFFSET, which is the thing worth not re-litigating: `hidden[mq, hidden]`
/// is `RowBlocked`, so logical `(r, c)` sits at `(c/64)·(mq·64) + r·64 + (c%64)` — row `r`'s stick-group
/// `j` is 64 CONTIGUOUS elements at `(j·mq + r)·64`. Read as the tall-narrow `[(hidden/64)·mq, 64]` it
/// physically is, that group is exactly ROW `j·mq + r` of a single-stick tensor, and a row offset there
/// is the ONE coordInfo form fp16 can represent (`StickLayout::group_stride`: a `rows·lanes` stride is
/// not, and a one-hot `sel[1,mq] @ hidden` needs `k = mq` to be a whole 64-stick, which no rung is).
/// So both ends walk at `lanes`, which is why this is `hidden/64` ops and not one.
///
/// ⛔ AND THE COPIES ARE NAMED AFTER THE NODE, NOT AFTER WHAT THEY WRITE. main's name is
/// `lmlast{j}_o{node.output.tensor}` — the logits tid its own tail matmul is named for — while this
/// program's only output is the reserved staging, so naming from `out.tid` gave every model
/// `lmlast{j}_o4294967295`. The node's tensor arrives on [`KtirNode::node_out_tid`], stated by the
/// producer that built both halves; see that field for why the program cannot state it.
pub fn lmlast<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let owner = k.node_out_tid.ok_or_else(|| Error {
        message: format!(
            "{name}: states no `node_out_tid`. The last-row extraction is HALF of an lm-head node's \
             lowering and main names its copies after that node's output tensor \
             (`lmlast{{j}}_o{{tid}}`, the same suffix as the tail's own `matmul_o{{tid}}`), which \
             this program cannot state — it never addresses the logits buffer. The producer that \
             built both halves must state it."
        ),
    })?;
    let outs: Vec<Region> = r.iter().copied().filter(|x| x.is_out).collect();
    let [out] = outs[..] else {
        return err(format!(
            "{name}: {} parameter(s) written by a `ktdp.store` — the extraction writes exactly one",
            outs.len()
        ));
    };
    let ins: Vec<Region> = r.iter().copied().filter(|x| !x.is_out).collect();
    let [src] = ins[..] else {
        return err(format!(
            "{name}: {} tensor input(s) — the extraction reads exactly one",
            ins.len()
        ));
    };
    if out.tid != LAST_HIDDEN_TID {
        return err(format!(
            "{name}: writes t{} — the last-row extraction's destination is the reserved \
             `LAST_HIDDEN_TID` synthetic, which is what the re-lowered lm-head tail reads",
            out.tid
        ));
    }
    // ⭐ THE ROWS COME FROM THE NODE'S OWN STATEMENT — `KtirNode::answer_rows`, minted by the
    // producer from the rung's extent pair. Neither view states the row LAW (which row of each
    // request's window is the answer row), and re-deriving `r·w + (w−1)` here would divide `mq`
    // back apart — the one derivation the extent pair exists to make unnecessary. So the door
    // refuses by name when the producer stated none, and takes each request's row from the ONE
    // statement.
    let answers = k.answer_rows.ok_or_else(|| Error {
        message: format!(
            "{name}: states no `answer_rows`. The extraction takes one answer row per request \
             window — the rung's own `r·w + (w−1)` law — which neither the `[mq, hidden]` source \
             view nor the `[S, hidden]` staging view states. The producer that built the tail must \
             state it, the same way it states `node_out_tid`."
        ),
    })?;
    // `mq` and `hidden` come from the SOURCE's own view: the buffer is `[mq, hidden]` and the
    // program takes one row of it per request window.
    let (mq, hidden) = (src.v_rows.get(), src.v_cols.get());
    let stk = Fp16::ELEMS_PER_STICK;
    if hidden % stk != 0 {
        return err(format!(
            "{name}: hidden={hidden} is not a whole {stk}-fp16 stick, so the last prompt row is not \
             a run of whole stick-groups — the per-stick extraction cannot address it"
        ));
    }
    // ⭐ THE STATEMENT MEETS THE VIEWS HERE — the rows' extent pair must describe THIS program's
    // source (`w·S == mq`) and THIS program's staging (`S` rows), or the producer stated the rows
    // of a different rung than the one the door is emitting. A disagreement is a REFUSAL by name,
    // the same agreement check the splice runs before minting.
    let extent = answers.extent();
    if extent.graph_rows().get() != mq || answers.count() as u32 != out.v_rows.get() {
        return err(format!(
            "{name}: the stated answer rows are {} row(s) of a {}-row source (per-request {} × {} \
             request(s)), but the program takes `[{mq}, {hidden}]` into a `[{}, {}]` staging — the \
             rows do not describe the program they lower",
            answers.count(),
            extent.graph_rows().get(),
            extent.per_request().get(),
            extent.requests().get(),
            out.v_rows.get(),
            out.v_cols.get(),
        ));
    }
    // The WINDOW is one SINGLE STICK — `regions` reports the first access tile, and the extraction's
    // tiles are `[1, stk]` by construction (that is the whole point: one stick-group per op). What must
    // be whole-row is the DESTINATION BUFFER, `[S, hidden]`.
    if src.r_len.get() != 1
        || src.c_len.get() != stk
        || out.r_len.get() != 1
        || out.c_len.get() != stk
    {
        return err(format!(
            "{name}: takes `[{}, {}]` into `[{}, {}]` — each copy is one `[1, {stk}]` stick-group, \
             which is the only form a row offset is representable in",
            src.r_len.get(),
            src.c_len.get(),
            out.r_len.get(),
            out.c_len.get(),
        ));
    }
    if out.v_cols.get() != hidden {
        return err(format!(
            "{name}: destination buffer is `[{}, {}]` — the last-row staging is `[S, hidden]` for \
             the `[{mq}, {hidden}]` source it is extracted from",
            out.v_rows.get(),
            out.v_cols.get(),
        ));
    }
    for (req, row) in answers.rows() {
        if row as u32 >= mq {
            return err(format!(
                "{name}: request {}'s answer row {row} is outside the `[{mq}, {hidden}]` source — \
                 the row is its window's last baked row, `r·w + (w−1)`",
                req.get()
            ));
        }
    }
    let s = out.v_rows.get();
    if let Some(l) = layout {
        l.synth(crate::place::SynthId::Act(out.tid), &[s, hidden]);
    }
    // ⭐ TRUE EXTENTS, not the `[1, stk]`/`rbo` staging annotations: the source IS the `[mq, hidden]`
    // prompt buffer and the destination IS the `[S, hidden]` staging the synth above reserves, so the
    // handles state the buffers the corners below address — the mint's bound. The stick walk's last
    // window ends exactly at `mq*hidden` / `S*hidden` elements respectively.
    let src_name = rb(&src.name(), mq, hidden);
    let dst = rb(&out.name(), s, hidden);
    Ok(answers
        .rows()
        .flat_map(|(req, row)| (0..hidden / stk).map(move |j| (req, row, j)))
        .map(|(req, row, j)| {
            assemble_pointwise_broadcast_off(
                // ⛔ NAMED AFTER THE STICK-PLANE ROW THE COPY WRITES — `j·S + r` of the destination's
                // `[.., stk]` staging, the same row the corner below addresses. At `S = 1` that is
                // `j` alone, so every name is byte-identical to the single-row law's
                // `lmlast{j}_o{owner}`; at `S > 1` the plane row is a bijection over `(j, r)`, so
                // every copy keeps its own name.
                &format!("lmlast{}_o{owner}", (j * s) as usize + req.get()),
                "identity",
                crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(1)),
                crate::sdsc_abstract::BlockCols::of_one_stick(crate::sdsc_abstract::Lanes::FP16),
                &[In::sliced(
                    &src_name,
                    // row `j*mq + row` of a `[.., stk]` staging — a corner, not a product.
                    crate::addr::rc_of(
                        (j + 1) * mq + row as u32 + 1,
                        stk,
                        j * mq + row as u32,
                        0,
                        Df::Fp16,
                    ),
                )
                .ew()],
                &dst,
                // Row `r`, column `j*stk` of the `[S, hidden]` last-hidden staging — a corner on
                // that tensor, not a product. At one request the row term is 0, so this is the
                // same address the single-row law stated; saying it as a coordinate keeps the last
                // hand-built offset in this file from being the one nobody notices.
                crate::addr::rc_of(s, hidden, req.get() as u32, j * stk, Df::Fp16),
                sym_id_base,
                layout,
            )
        })
        .collect::<Result<Vec<_>, _>>()?)
}

/// A BLOCK COPY — `dst[:, off .. off + C_SRC] = src[:, src_off .. src_off + C_SRC]` for a column
/// block of an `[R, C_SRC_TOTAL]` source and an `[R, C_DST]` destination: a collective consume's
/// leg, placing one rank's block at its columns (a reduce-scatter's own leg reads its block out of
/// a wider operand, so the source carries its own window, symmetric with the destination's).
///
/// ⭐ ONE OP, AND WHY ONE IS RIGHT HERE WHEN [`lmlast`] NEEDS `hidden/64`. Stick-major, a run of
/// whole stick columns is contiguous at BOTH ends: the source's `C_SRC/64` stick columns start at
/// `rc_of(R, C_SRC_TOTAL, 0, src_off)` = `(src_off/64)·R·64` and run on unbroken, and the
/// destination's stick columns `off/64 ..` start at `rc_of(R, C_DST, 0, off)` and run on unbroken.
/// Read as the tall-narrow `[(C_SRC/64)·R, 64]` tensor both runs physically are, the copy is ONE
/// identity over a row range — the one coordInfo form fp16 represents. `lmlast` extracts one ROW of
/// many, whose sticks are strided by `mq`, which is what costs it one op per stick.
pub fn block_copy<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let outs: Vec<Region> = r.iter().copied().filter(|x| x.is_out).collect();
    let [out] = outs[..] else {
        return err(format!(
            "{name}: {} parameter(s) written by a `ktdp.store` — a block copy writes exactly one",
            outs.len()
        ));
    };
    let ins: Vec<Region> = r.iter().copied().filter(|x| !x.is_out).collect();
    let [src] = ins[..] else {
        return err(format!(
            "{name}: {} tensor input(s) — a block copy reads exactly one",
            ins.len()
        ));
    };
    let rows = src.v_rows.get();
    // The source is read at row 0 and a stick-aligned column, the destination at row 0 and a
    // stick-aligned column: anything else is not a run of whole stick columns at either end, and
    // no single row range of a tall-narrow view names it.
    if src.r_start != 0 || out.r_start != 0 {
        return err(format!(
            "{name}: reads t{} from row {} and writes t{} from row {} — a block copy moves a \
             column block of the source into a column block of the destination, every row",
            src.tid, src.r_start, out.tid, out.r_start
        ));
    }
    if out.v_rows.get() != rows {
        return err(format!(
            "{name}: copies {rows} rows into a {}-row destination — a column block spans every row",
            out.v_rows.get()
        ));
    }
    // ⭐ THE WHOLE-STICK LAW IS THE TYPES' — the same `StickExtent` and `ColWindow` constructors the
    // splice states the kernel's constexprs through. The door reads the extents off the PROGRAM, not
    // off the splice, so it states them through those constructors rather than restating the law: a
    // partial stick column is not a contiguous run, and has no spelling here.
    let whole = |what: &str, r: Result<u32, String>| {
        r.map_err(|e| Error {
            message: format!("{name}: the block copy's {what}: {e}"),
        })
    };
    let c_src = whole(
        "source width",
        StickExtent::<Fp16>::new(src.c_len.get()).map(|s| s.elems()),
    )?;
    let c_src_total = whole(
        "source storage width",
        StickExtent::<Fp16>::new(src.v_cols.get()).map(|s| s.elems()),
    )?;
    let c_dst = whole(
        "destination width",
        StickExtent::<Fp16>::new(out.v_cols.get()).map(|s| s.elems()),
    )?;
    let src_off = whole(
        "source column",
        crate::addr::col_window_of(rows, c_src_total, src.c_start, Df::Fp16).map(|w| w.column()),
    )?;
    let off = whole(
        "destination column",
        crate::addr::col_window_of(rows, c_dst, out.c_start, Df::Fp16).map(|w| w.column()),
    )?;
    if src_off + c_src > c_src_total {
        return err(format!(
            "{name}: the source block [{src_off}, {}) runs past the source's {c_src_total} columns",
            src_off + c_src
        ));
    }
    if off + c_src > c_dst {
        return err(format!(
            "{name}: the block [{off}, {}) runs past the destination's {c_dst} columns",
            off + c_src
        ));
    }
    let sticks = c_src / Fp16::ELEMS_PER_STICK;
    let src_name = rb(&src.name(), rows, c_src_total);
    let dst = rb(&out.name(), rows, c_dst);
    Ok(vec![assemble_pointwise_broadcast_off(
        name,
        "identity",
        crate::sdsc_abstract::RowCount::of_stick_column_rows(sticks, rows),
        crate::sdsc_abstract::BlockCols::of_one_stick(crate::sdsc_abstract::Lanes::FP16),
        &[In::sliced(
            &src_name,
            crate::addr::rc_of(rows, c_src_total, 0, src_off, Df::Fp16),
        )
        .ew()],
        &dst,
        crate::addr::rc_of(rows, c_dst, 0, off, Df::Fp16),
        sym_id_base,
        layout,
    )?])
}

/// main's `lower_matmul_node` (main 7752-8362).
///
/// Its door: `m`/`k`/`n` came from a `TileOp` built off the node and now come from the program's own
/// tiles — `m`/`n` are the stored output tile's extents and `k` the activation tile's width, which is
/// exactly what `node_to_tile_ops`' MatmulTile arm read (`a.region.cols.len` / `output.region.*`).
///
/// ⭐ ARITY IS THE PRECISION, and the fp8 half of main's body is already ported: three tensor inputs
/// (activation, packed fp8 weight, the checkpoint's per-column `w_scale`) is W8A8 and goes to
/// [`super::ktir_matmul_fp8`], which IS main's arity-3 branch unchanged.
/// ⭐ UNCHANGED FOR EVERY EXISTING CALLER, deliberately. `backends/spyre`'s own
/// `ktir_superdsc_door` is the caller that states the head-major fact; its weights are transpose-B
/// by construction (main's `[k, n]` SubtileIR region viewed as `[n, k]`) — which is exactly the
/// reading the guard inside hardcoded before the orientation became a parameter. So this delegates
/// at `TransposeB` and preserves today's behaviour byte-for-byte; only a producer that CAN prove
/// the orientation is asked to.
pub fn matmul<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
    quantized: &mut super::ktir_matmul_fp8::QuantizedActivations,
    headmajor: Option<HeadmajorOproj>,
    // Where the fp8 chain's own tensors are minted ([`super::whole_function::OpScratch`]).
    scratch: super::whole_function::OpScratch<'_>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    matmul_oriented(
        name,
        r,
        sym_id_base,
        layout,
        quantized,
        MatmulProof {
            b: super::whole_function::BOrient::TransposeB,
            origin: OperandOrigin::Staged,
            headmajor,
        },
        scratch,
    )
}

/// WHO THE OPERANDS OF THIS MATMUL CALL ARE — the typed discriminator the spurious-pad drop in
/// [`matmul_oriented`] reads (issue 201 item 7: a bool cannot say why).
pub enum OperandOrigin {
    /// Staged whole tensors: the per-`Program` door. The staged-buffer contract behind
    /// `DeviceWidth::for_output`'s bump holds — the worker's weight zero-pad makes the pad real.
    Staged,
    /// One WINDOW of the caller's parameters: the whole-function door. The padded weight columns
    /// would be read past the window's end, so [`DeviceWidth::for_matmul`] drops the util-floor
    /// bump when the logical width already meets the floor.
    Windowed,
}

/// ⭐ THE HEAD-MAJOR o_proj HANDOFF, for the matmul door — the caller-side head-major fact,
/// carrying the ONE thing this side keys the B-operand
/// swap on: the o matmul's weight tid, named by the bundle facts (dataflow-found, see that
/// struct's own doc), never by a shape. `None` for every producer whose caller states no
/// handoff — those bake exactly what they baked before this existed.
#[derive(Clone, Copy)]
pub struct HeadmajorOproj {
    /// The o matmul's weight tid, as the bundle's canonical (layer-0) o_proj.
    pub oproj_wtid: u32,
}

/// THE CALLER-PROVEN FACTS a matmul emission keys on — everything the door knows that the
/// program's own tiles cannot state, bundled so the door states each fact exactly once: the weight
/// orientation ([`super::whole_function::BOrient`]), who the operands are ([`OperandOrigin`]), and
/// the head-major o_proj handoff ([`HeadmajorOproj`] — `None` wherever no bundle states one).
pub struct MatmulProof {
    pub b: super::whole_function::BOrient,
    pub origin: OperandOrigin,
    pub headmajor: Option<HeadmajorOproj>,
}

/// [`matmul`] with the weight orientation PROVEN by the caller instead of assumed — see
/// [`super::whole_function::matmul_b_orientation`], which reads it off the op's own `indexing_maps`.
pub fn matmul_oriented<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
    quantized: &mut super::ktir_matmul_fp8::QuantizedActivations,
    proof: MatmulProof,
    // Where the fp8 chain's own tensors are minted ([`super::whole_function::OpScratch`]).
    scratch: super::whole_function::OpScratch<'_>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let outs: Vec<Region> = r.iter().copied().filter(|x| x.is_out).collect();
    let [out] = outs[..] else {
        return err(format!(
            "{name}: {} parameter(s) written by a `ktdp.store` — a matmul writes exactly one",
            outs.len()
        ));
    };
    let ins: Vec<Region> = r
        .iter()
        .copied()
        .filter(|x| !x.is_out && scale_idx_of(layout, x.tid).is_none())
        .collect();
    // ⭐ THE CONTRACTION IS LOWERED AT ITS WEIGHT'S TYPE ([`Region::elem`]): an f16 weight is
    // `[A, W]`, an f8E4M3FN weight `[A, W, w_scale]` — its codes and their per-column scale.
    use ktir_core::dtypes::DType;
    let (a, w, ws) = match ins[..] {
        [a, w] if w.elem == DType::F16 => (a, w, None),
        [a, w, ws] if w.elem == DType::Fp8E4m3 => (a, w, Some(ws)),
        _ => {
            return err(format!(
                "MatmulTile {name}: operands {:?} — an f16 weight contracts as `[A, W]`, an \
                 f8E4M3FN weight as `[A, W, w_scale]`",
                ins.iter().map(|x| (x.tid, x.elem)).collect::<Vec<_>>()
            ));
        }
    };
    // ⛔ THE ACTIVATION IS READ AT THE BASE, so a stated row corner has nowhere to go. This is the
    // exact operand whose corner was discarded: `rb(&a.name(), m, k)` below addresses the tensor, and
    // the mq>1 lm-head tail used to arrive here with `r_start = mq-1`. It now arrives with the row
    // ALREADY MATERIALIZED (`lmlast`), so this refusal is the seal on that, for every arch.
    base_addressed(name, &a, "activation (A)")?;
    // ⛔ THE WEIGHT'S AND OUTPUT'S CORNERS ARE CARRIED, NOT DROPPED — the windowing arm below
    // states each as an `offset_elems` on the operand's own address law, so a corner this emitter
    // cannot carry is the one the LAW cannot address, and each is refused by name below (with the
    // corner computation, where the orientation has said which axis is which):
    //   * W's OUT corner (the kernel steps out in whole sticks — `(n/stk)·(k_phys·stk) + …`) must
    //     be stick-aligned; its IN corner steps `k·stk` and needs no alignment.
    //   * OUT: a row corner is refused exactly as A's (the output group stride derives from the
    //     swept `m`, which IS the tensor's rows); a column corner must be a whole stick.
    //   * A: a column corner must be a whole stick (its row corner is refused outright above).
    base_addressed(name, &out, "output")?;
    let rcol = |r: &Region, role: &str| -> Result<(), Error> {
        if r.c_start != 0 && !r.c_start.is_multiple_of(FP16_ELEMS_PER_STICK) {
            return err(format!(
                "{name}: {role} t{} states column corner {} of its `[{}, {}]` view, which is not \
                 a whole {FP16_ELEMS_PER_STICK}-column stick — the stick-blocked address law steps \
                 whole sticks (`(c/64)·(rows·64) + …`), so a sub-stick column corner has no \
                 address. Pad the blocking so every window corner is stick-aligned.",
                r.tid,
                r.c_start,
                r.v_rows.get(),
                r.v_cols.get(),
            ));
        }
        Ok(())
    };
    rcol(&a, "activation (A)")?;
    rcol(&out, "output")?;
    // m/k/n as the program states them: the stored output tile is `[m, n]` and the activation tile
    // `[m, k]`.
    let (m, n) = (out.r_len.get(), out.c_len.get());
    let k = a.c_len.get();
    // ⭐⭐⭐ THE HEAD-MAJOR o_proj SWAP — the matmul half of the restructure whose finalize half lives
    // in the attention door (`assemble_attn`'s `headmajor_handoff` form). Where the bundle's
    // attention finalize writes `out` SLAB-MAJOR (one op per feature slab of the head dim), the
    // contraction axis of THIS matmul arrives permuted — head-major `s·nqh·64 + h·64 + d` — so its
    // B operand must be the second, k-shuffled o_proj copy staged under `oproj_headmajor_tid`, the
    // copy whose retile walk enumerates exactly that order. The fact and the copy are minted
    // together in `compute_bundle_layout`; this door only NAMES the operand, which is why the key
    // is the WEIGHT TID the bundle facts stated by dataflow (see `HeadmajorOproj`) — never a shape:
    // at `k == n` (granite-3.1-8b's `[4096, 4096]` o_proj) the extents cannot tell the o matmul
    // from any other square projection, and a shape-keyed swap would re-point every square
    // projection at the permuted copy.
    //
    // ⛔ AND THE WIDTH AND PRECISION ARE THE HANDOFF'S OWN. The fact was minted from the bundle's
    // attention-output row count and the fp8 W8A8 o matmul the dataflow walk found; `m` here and
    // `w.elem` here are that same pair stated by the program. A swap at any other width or
    // precision reads slab-major bytes against an unpermuted weight (or the reverse) — half a
    // restructure, fluent and wrong — so a disagreement is refused here rather than baked.
    let w_name = match proof.headmajor {
        Some(h) if h.oproj_wtid == w.tid => {
            if m != 1 || w.elem != DType::Fp8E4m3 {
                return err(format!(
                    "MatmulTile {name}: the bundle states the head-major o_proj handoff for weight \
                     t{}, but this program states m={m} over a {:?} weight — the handoff is minted \
                     for the single-row fp8 W8A8 o matmul (mq == 1 over a multi-slab head dim). \
                     Half a restructure is a slab-major activation read against an unpermuted \
                     weight: fix the bundle's statement, not the emission.",
                    w.tid, w.elem,
                ));
            }
            crate::place::act_name(crate::reserved_tids::oproj_headmajor_tid(w.tid))
        }
        _ => w.name(),
    };
    // ── fp8 W8A8 (arity-3 [act(fp16 [m,k]), W(fp8 [k,n]), w_scale(f16 [n,1] ≡ [1,n])]): per-token quantize
    //    act → fp8, `matmulfp8` (fp8×fp8→fp16), dequant by `a_scale[m]·w_scale[n]`. fp8-ness is TYPED: the
    //    quantized act (`Df::Fp8` via `synth_df` + the qfp8ch convert's output) and the weight/act matmul
    //    operands (`set_df(Df::Fp8)`) carry SEN143_FP8 residency (½ f16) + drive the `matmulfp8` opFunc —
    //    no name suffix.
    if let Some(ws) = ws {
        // ⭐ THE EXTENTS, AS THE PRODUCER DECLARED THEM: the node's rows and columns and its
        // activation's columns.
        let (m_e, n_e, k_e) = (out.r_len, out.c_len, a.c_len);
        return Ok(super::ktir_matmul_fp8::matmul_fp8_descriptors(
            &super::ktir_matmul_fp8::Fp8Facts {
                a_tid: a.tid,
                a_name: a.name(),
                w_name,
                ws_name: ws.name(),
                out_tid: out.tid,
                scratch,
            },
            super::ktir_matmul_fp8::Fp8Dims {
                m: m_e,
                k: k_e,
                n: n_e,
            },
            sym_id_base,
            layout,
            quantized,
        )?);
    }
    // Internal consistency guards — a mismatch is a build error, not garbage.
    //
    // ⛔ THE WEIGHT'S VIEW IS `[n, k]`, WHICH IS THE SAME STATEMENT AS main's `[k, n]` REGION. main
    // checked `w.region.rows.len != k` and `w.region.cols.len != n` against the SubtileIR region;
    // `KtirFunc::matmul` viewed the same buffer as its natural `[n, k]`, so the two checks swap sides
    // and nothing else about them changes.
    // ⛔ WHICH OF W'S TWO EXTENTS IS K IS A PROVEN FACT, NOT A CONVENTION. The check above reads the
    // weight as `[n, k]` (transpose-B). A plain-B weight is `[k, n]`, and at `k == n` — granite's
    // `[4096, 4096]` output projection — the extents alone cannot tell the two framings apart, so a
    // hardcoded reading is a silent wrong contraction on one of them. `proof.b` carries the
    // orientation proved from the op's own `indexing_maps` by `whole_function::matmul_b_orientation`.
    let (w_k, w_n, framing) = match proof.b {
        super::whole_function::BOrient::TransposeB => (w.c_len.get(), w.r_len.get(), "[n, k]"),
        super::whole_function::BOrient::PlainB => (w.r_len.get(), w.c_len.get(), "[k, n]"),
    };
    if w_k != k {
        return err(format!(
            "MatmulTile t{}: W's K extent is {w_k} but A's cols (K) are {k} — W is {} x {} read as \
             {framing}",
            out.tid,
            w.r_len.get(),
            w.c_len.get()
        ));
    }
    if w_n != n {
        return err(format!(
            "MatmulTile t{}: W's N extent is {w_n} but out cols (N) are {n} — W is {} x {} read as \
             {framing}",
            out.tid,
            w.r_len.get(),
            w.c_len.get()
        ));
    }
    if a.r_len.get() != m {
        return err(format!(
            "MatmulTile t{}: A rows {} != out rows (M) {m}",
            out.tid,
            a.r_len.get()
        ));
    }
    // ── Build-time GUARDS (priority-1 rule: a contract violation is a `cargo
    //    build` error, never on-card garbage). assemble_matmul emits NO
    //    coordinateMasking_, so the stick dims (K on INPUT, N on OUTPUT) MUST be
    //    64-fp16-stick-aligned; an unaligned dim would silently corrupt the tile
    //    layout on-card (guard #3). ──
    if !k.is_multiple_of(FP16_ELEMS_PER_STICK) {
        return err(format!(
            "MatmulTile t{}: K={k} not a multiple of the {FP16_ELEMS_PER_STICK}-fp16 stick \
             (assemble_matmul emits no coordinateMasking_) — emit masking or pad K",
            out.tid
        ));
    }
    // The OUTPUT stick dim N must be a whole 64-fp16 stick on-device. Round the LOGICAL width up to a
    // stick (`n64`); then — if this matmul's MACs cross the util floor AND `n64`'s stick count is
    // prime/awkward (would strand the gemm on <8 cores, e.g. granite lm_head 49216/64=769) — bump the
    // stick count to a multiple of 8 (`bump_sticks_to_splittable`, SHARED with the worker's weight
    // zero-pad so the staged buffer matches the emitted device width). The kernel's extra (n_dev − n)
    // columns are ZERO; the SubtileIR/manifest LOGICAL shape stays `n`; the host reads the leading
    // `vocab = n` (contiguous, m=1). ONLY the on-device layout uses `n_dev` (a whole stick by construction).
    // TYPE-SAFE device width (the padding/alignment invariant): `DeviceWidth::for_matmul` is the
    // SOLE rule for this door, SHARED with the intermediate's reservation in the whole-function
    // walk — the same `m, n, k, windowed` facts, so the buffer the mint reserves and the width the
    // emitter writes cannot disagree (issue 201 item 4: they previously over-reserved 8× on
    // granite tiled_k). `windowed_program` carries whether the padded weight columns would be read
    // from the caller's parameter windows — the one fact the staged-buffer contract of
    // `for_output` does not hold here.
    let n_dev =
        DeviceWidth::for_matmul(m, n, k, matches!(proof.origin, OperandOrigin::Windowed)).get();
    let macs = m as u64 * n_dev as u64 * k as u64;
    // ── GUARD #11 (util floor) computed on the PROVEN partition `CoreSplit::plan` (Kani: disjoint +
    //    covering, #50-free) — the SAME split the emit uses (`matmul_split_map` defers to CoreSplit for
    //    batch=1). A FLOP-heavy matmul left on <8 cores is the 1.45× sengraph regression this emitter
    //    exists to fix; the padding above is what fills them for a prime-stick output. ──
    let sp = CoreSplit::plan(m, n_dev);
    let cores = sp.ncores();
    if macs >= (1 << 20) && cores < crate::device_gen::BUILD_UTIL_FLOOR_CORES {
        return err(format!(
            "MatmulTile t{}: {m}×{n_dev}×{k} ({macs} MACs) CoreSplit-divided onto only {cores} \
             core(s) — below the util floor; the OUTPUT stick count is not splittable to ≥8 even \
             after padding.",
            out.tid
        ));
    }
    // ── GUARD (priority-1, from OBSERVED on-card crash 2026-06-25): the per-core STICK extent (N on
    //    OUTPUT/KERNEL) MUST stay a whole 64-fp16 stick — a sub-stick split DtException's the dxp
    //    scheduler (L3DlOpsScheduler.cpp:1040). `CoreSplit` splits `out` by STICK COUNT (whole sticks by
    //    construction) and never splits K, so this holds; kept as a build-time seal. ──
    if !(n_dev / sp.stick_cores).is_multiple_of(FP16_ELEMS_PER_STICK) {
        return err(format!(
            "MatmulTile t{}: CoreSplit stick_cores={} leaves a SUB-STICK per-core N extent \
             (N/core={}) — must be a multiple of {FP16_ELEMS_PER_STICK}.",
            out.tid,
            sp.stick_cores,
            n_dev / sp.stick_cores
        ));
    }
    let op_name = format!("matmul_o{}", out.tid);
    // ⭐⭐⭐⭐⭐ THE WINDOWED EMISSION — every operand's corner and the kernel's physical `in`
    // extent, stated to the one assembler that can carry them.
    //
    // A Triton kernel's K/N-tiled matmul sweeps a WINDOW of each parameter: `[m, k_blk]` of an
    // `[m, k_full]` activation, `[k_blk, n_blk]` of the weight, `[m, n_blk]` of the output — the
    // regions this door is handed carry each load's OWN tile (whole_function::region_for_operand),
    // and this arm turns each corner into the operand's `offset_elems` exactly the way the
    // GQA-group bmm does. MEASURED on the unblocked SwiGLU small twin: without this arm every
    // matmul of every trip read the parameter's FIRST tile, and the card output matched
    // `2·[silu(2·x₀Wg)·(2·x₀Wu)]Wd` to corr 0.999996 — the ×2s being the duplicated no-offset
    // trips summed by the accumulator `arith.addf`s.
    //
    // ⛔ AND THE OFFSETS ALONE ARE NOT THE FIX: the kernel's stick-group stride is derived from the
    // TILE's k (this op's swept `k`), but a windowed weight lives in an allocation whose `in`
    // extent is the TENSOR's own. Reading column-block `k_blk` of a `[k_full, n]` weight with the
    // tile's stride lands every stick group after the first `k_blk`-invented rows away — the same
    // corr 0.983 ceiling the offsets-alone run hit. `w_in_phys` (the tensor's own in-extent) is
    // declared through `TensorArg::device_extent` — the torch-spyre `arg.device_size` law the
    // batched attention already relies on for the same reason.
    //
    // ⛔ THE ACTIVATION AND OUTPUT GROUP STRIDES ARE ALREADY RIGHT: both are RowBlocked sticked on
    // their column axis (a group stride is `rows · stick`), and `m` is not tiled by this door
    // (`base_addressed` above still refuses A's row corner), so the swept `m` IS the tensor's row
    // count and the handle extents the opspec derives are the tensor's own.
    //
    // A FULL-TENSOR program — every region the whole window of its view, corners 0, `k` the
    // tensor's whole extent — emits exactly the offsets-zero, no-device-extent form, which is
    // byte-identical to `assemble_matmul_seeded` (`matmul_opspec_off` at zero offsets IS
    // `matmul_opspec`; `set_device_extent` at `w_in_phys == k` states what the stride derivation
    // already concluded).
    //
    // The corners, per orientation (the kernel's coords are `[in=k, out=n]`, so which of W's two
    // view axes is k_start and which is n_start is decided by the PROVEN `proof.b`, not by
    // convention — at `k == n` the extents cannot tell the two framings apart):
    //   * A (RowBlocked `[rows, cols]`):      `rc_of(a.v_rows.get(), a.v_cols.get(), a.r_start, a.c_start)`
    //   * W (Kernel `[in, out]`):             `rc_of(k_full, n_full, k_start, n_start)`
    //   * O (RowBlocked `[rows, cols]`):      `col_of(m, out_full_cols, out.c_start)`
    // with `out_full_cols = out.v_cols.get()`.
    let a_off = crate::addr::rc_of(
        a.v_rows.get(),
        a.v_cols.get(),
        a.r_start,
        a.c_start,
        Df::Fp16,
    );
    let (k_start, n_start, k_full, n_full) = match proof.b {
        super::whole_function::BOrient::TransposeB => {
            // W's view is `[n, k]`: the ROW axis is out (n), the COLUMN axis is in (k).
            (w.c_start, w.r_start, w.v_cols.get(), w.v_rows.get())
        }
        super::whole_function::BOrient::PlainB => {
            // W's view is `[k, n]`: the ROW axis is in (k), the COLUMN axis is out (n).
            (w.r_start, w.c_start, w.v_rows.get(), w.v_cols.get())
        }
    };
    // ⛔ THE KERNEL'S OUT CORNER STEPS WHOLE STICKS (`(n/stk)·(k_phys·stk) + k·stk + (n%stk)`), so
    // a sub-stick `n_start` has no address on that law — refused by name rather than emitted as a
    // mis-strided read. (The IN corner steps `k·stk` and needs no alignment.)
    if n_start != 0 && !n_start.is_multiple_of(FP16_ELEMS_PER_STICK) {
        return err(format!(
            "{name}: weight (W) t{} states out-corner {} ({} framing), which is not a whole \
             {FP16_ELEMS_PER_STICK}-column stick — the kernel's stick-group stride steps whole \
             sticks, so a sub-stick out corner has no address. Pad the blocking so every window \
             corner is stick-aligned.",
            w.tid, n_start, framing,
        ));
    }
    // ⛔ A WEIGHT IN A ROW-OUTERMOST BUFFER IS READ AS ITS ROWS ARE ALLOCATED. The kernel law above
    // addresses `[k_full, n_full]` stick-blocked on n. Rows of `[k, n]` kernel blocks
    // ([`crate::placement::RowOrder::KernelBlock`]), n whole sticks, ARE that law's bytes over
    // `[k, rows·n]`, so a weight read from them at `k_full == k` lies where the law reads it — a
    // 16-bit row ([`crate::placement::KernelRow::in_place`]; a narrower one is the block only once
    // widened). Rows of elements in order ([`crate::placement::RowOrder::Elements`]) are not
    // kernel bytes at all.
    if let Some(order) = layout.and_then(|l| l.row_order(w.tid)) {
        match order {
            crate::placement::RowOrder::KernelBlock(row)
                if row.in_place().is_some_and(|b| b.rows == k_full as usize) => {}
            other => {
                return err(format!(
                    "{name}: weight (W) t{} is read as a `[{k_full}, {n_full}]` kernel, but its \
                     rows are allocated {other:?} — only rows of `[{k_full}, n]` kernel blocks lie \
                     where a contraction reads its kernel",
                    w.tid
                ));
            }
        }
    }
    let w_off = crate::addr::rc_of(k_full, n_full, k_start, n_start, Df::Fp16);
    let o_off = crate::addr::col_of(m, out.v_cols.get(), out.c_start, Df::Fp16);
    // ⛔⛔⛔ A WHOLE-TENSOR PROGRAM KEEPS THE BASE EMISSION, BYTE-IDENTICAL. Nine fixtures are
    // verified on-card through `assemble_matmul_seeded`, and that call is also the one that
    // applies `out_width_the_weight_holds` — the pad-drop a KTIR producer's UNPADDED caller-owned
    // weight needs (MEASURED as `resolve_seg_base`'s footprint refusal at both SwiGLU blockings).
    // `assemble_matmul_windowed` states offsets and a device extent instead, which is a different
    // (correct) contract for a WINDOWED program and an unneeded risk for a whole-tensor one: a
    // window that is its view entire, corners 0, is exactly the program the base form was built
    // for. Anything else — any corner, any partial window — is the tiled case this arm exists for.
    let whole = |r: &Region| {
        r.r_start == 0
            && r.c_start == 0
            && r.r_len.get() == r.v_rows.get()
            && r.c_len.get() == r.v_cols.get()
    };
    // ⭐ THE TILE'S EXTENTS, AS THE PRODUCER DECLARED THEM: the node's rows, its activation's
    // columns, and its own columns — unless the util floor padded the device width, which is the
    // target's number.
    let (mm, nn, kk) = (
        MatM::of_declared_rows(out.r_len),
        if n_dev == n {
            MatN::of_declared_features(out.c_len)
        } else {
            MatN::of_out_features(n_dev)
        },
        MatK::of_declared_features(a.c_len),
    );
    let op = if whole(&a) && whole(&w) && whole(&out) {
        assemble_matmul_seeded(
            &op_name,
            mm,
            nn,
            kk,
            1,
            &rb(&a.name(), m, k),
            &Stk::<KernelTag>::kernel(k as usize, n_dev as usize, &w_name),
            &rb(&out.name(), m, n_dev),
            sym_id_base,
            layout,
        )?
    } else {
        // ⛔ A PARTIAL WINDOW MAY NOT TAKE THE UTIL-FLOOR PAD. `n_dev > n` invents output columns
        // the program never stated; on a whole-tensor program their write lands in the placement's
        // own pad (the footprint guard's business), but on a WINDOWED program it lands in the
        // NEIGHBOUR WINDOW's columns — silent corruption of a trip this program never names. The
        // weight's pad columns are read through the same neighbour. Refused by name; the blocking
        // must keep every window's stick count splittable on its own.
        if n_dev > n {
            // ⭐ BUT A WINDOW THAT SPANS THE OUTPUT'S WHOLE COLUMN WIDTH AT CORNER 0 MAY TAKE THE
            // PAD. The pad columns land in the row-partial window's OWN placement rows — the same
            // contract the base emission's pad has always carried (the footprint guard's business),
            // not a neighbour's. The prefill lm-head tail is exactly this: the output view is
            // `[rung_rows, vocab]` and the matmul's window is `[1, vocab]` (the tail extraction
            // materializes the last row), full-width, corner 0.
            let cols_entire = |r: &Region| r.c_start == 0 && r.c_len.get() == r.v_cols.get();
            if !cols_entire(&out) {
                return err(format!(
                    "MatmulTile t{}: the output window is partial (n={n} of {}) and the util floor \
                     would pad the device width to {n_dev} — the padded columns would write into the \
                     neighbouring window's output and read its weight columns. Pad the blocking so \
                     each window's stick count is splittable to ≥8 on its own.",
                    out.tid,
                    out.v_cols.get(),
                ));
            }
        }
        assemble_matmul_windowed(
            &op_name,
            mm,
            nn,
            kk,
            &rb(&a.name(), m, k),
            a_off,
            &Stk::<KernelTag>::kernel(k as usize, n_dev as usize, &w_name),
            w_off,
            k_full,
            &rb(&out.name(), m, n_dev),
            o_off,
            sym_id_base,
            layout,
        )?
    };
    // Default path: one f16 matmul.
    Ok(vec![op])
}

/// A WHOLE-TENSOR 2-D TRANSPOSE — `[mb, out]` → `[out, mb]`, one `interslicetranspose_fp16` on the PT
/// unit, via [`super::assemble_transpose`].
///
/// ⭐ THE ASSEMBLER WAS ALREADY WRITTEN; WHAT WAS MISSING WAS A DOOR. `OpFunc::Transpose` is a real
/// device primitive (`superdsc_opspec.rs`, wire name `interslicetranspose_fp16`) and
/// [`super::assemble_transpose`] has carried its 8×8 output-stick override since the SubtileIR path —
/// with no `Program` variant and no entry point, so it had ZERO callers and a KTIR producer could not
/// ask for a transpose at all. This is that entry point, and it is a per-kind body like every other
/// one here: it reads its two operands out of the program's own regions ([`split_out`]) and calls the
/// assembler. Unlike its neighbours it ports no `lower_*_node` body, because `ibm/main` has none —
/// main's Kᵀ is a whole-page re-transpose inside `lower_attn_node`, never a node of its own. So the
/// descriptor name follows THIS file's own `<func>_o<tid>` convention rather than matching a main
/// spelling; there is no main spelling to match.
///
/// ⭐ WHY A PRODUCER NEEDS IT. A `tt.trans` of a value the program LOADED folds into that load's
/// access-tile order and never becomes an op. A `tt.trans` of a value the program COMPUTED — a RoPE'd
/// K — has no access tile to fold into, so the reorder has to be a descriptor.
///
/// ⛔⛔⛔ AND IT IS THE STICK-ALIGNED CASE ONLY, WHICH IS THE ONE CASE THE HISTORY HERE DECIDES. This
/// file's module header records why the generic op walk was deleted: "a `linalg.transpose` of a
/// per-step `[1, 64]` key became a restickify whose stick extent is 1, which is not a whole multiple of
/// the 64-element SEN169_FP16 stick". That is not a builder limitation to route around — the dxp
/// scheduler refuses a sub-stick tile (`L3DlOpsScheduler:1040`), and the on-card ReStickify that was
/// asked for that shape anyway wrote the SECOND Kᵀ stick wrong, which is what garbled decode past 64
/// tokens (`ir/bridge/tiled_op_sdsc_op/attn.rs`'s "ONE restickify PER SUB-BLOCK" note, and the
/// reverted "LX-tile block" commit behind it).
///
/// So a mis-aligned extent is a LOUD REFUSAL naming the extent, the 64 rule and the alternative the
/// shipped attention actually uses — pad the row count to a stick multiple and loop whole 64×64 tiles
/// — and NOT an attempt at the unaligned shape. The unaligned transpose is a shape law of its own: it
/// needs a PADDED destination (so the trailing partial stick has somewhere legal to land) and a typed
/// tile-extent door to carry the padded-vs-logical extents apart, neither of which exists here. It is
/// out of scope of an entry point, deliberately.
///
/// ⛔ THE REFUSAL IS HERE AND NOT ONLY IN THE ASSEMBLER. [`super::assemble_transpose`] `panic!`s on a
/// bad extent (every `assemble_*` in that file does — they are called from a `#[forward]` expansion,
/// where a panic IS the build error). A producer crossing this door gets an `Error` it can report
/// against its own op instead: the stick law is re-stated below so the refusal can name the padding
/// alternative, and the builder's remaining refusals arrive as `Error`s through
/// [`super::try_assemble_transpose`]. The panicking form is never called from here.
///
/// ✅ THE CORE DIVISION IS NO LONGER A NARROWING. This door used to refuse shapes the stick law
/// accepts, because the builder split `mb` alone via `distribute_cores` — only a row extent that is
/// a multiple of `8 · 32 = 256` gave whole 8-blocks, and the vendor golden's own shape (`mb 384`)
/// was refused. That defect is fixed at the division: [`super::transpose_core_split`] cuts BOTH axes
/// at the block, measured against that golden (it reproduces the fixture's
/// `numWkSlicesPerDim_ {"out": 8, "mb": 4}` verbatim), so every pair of whole 64-stick extents now
/// bakes. The stick law below is therefore the ONLY shape this door refuses, deliberately.
/// The registry slot holding `value` — the bound `[1,1]` const every splatted constant reaches the
/// card through (`BundleLayout::scalarmul_scales`).
fn registry_const(name: &str, value: f32, layout: Option<&BundleLayout>) -> Result<String, Error> {
    let idx = scale_slot(layout, value).ok_or_else(|| Error {
        message: format!(
            "{name}: the constant {value}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor reads a bound `[1,1]` const, so the \
             value the program states must have a registry slot (registry desync)"
        ),
    })?;
    Ok(crate::place::act_name(scalarmul_scale_tid(idx)))
}

/// `x <min|max> c` with `c` a splatted constant — the walk's `min(tile_max - scores_max, 0)` clamp.
/// The constant is the registry's bound `[1,1]` const sprayed over the tile, exactly as
/// [`scalarmul_at`] sprays a multiplier.
pub fn scalar_binary<T: crate::collective::Tp>(
    name: &str,
    e: Elementwise,
    value: f32,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (ins, out) = split_out(name, r, layout, 1)?;
    let (op, _) = elementwise_op_func(name, e)?;
    let op_func = op.op_func();
    let x = ins[0];
    if x.c_start != 0 || out.c_start != 0 || x.r_start != 0 || out.r_start != 0 {
        return err(format!(
            "{name}: a constant-operand `{op_func}` over a windowed operand — it reads and writes \
             whole buffers"
        ));
    }
    if (x.r_len.get(), x.c_len.get()) != (out.r_len.get(), out.c_len.get()) {
        return err(format!(
            "{name}: `{op_func}` reads t{} `[{}, {}]` and writes t{} `[{}, {}]` — a pointwise op \
             keeps its shape",
            x.tid,
            x.r_len.get(),
            x.c_len.get(),
            out.tid,
            out.r_len.get(),
            out.c_len.get()
        ));
    }
    let rows = out.r_len.get();
    let (cols, store_cols) = pointwise_width_the_output_holds(
        layout,
        &[&out.name(), &x.name()],
        rows,
        out.v_cols.get(),
        DeviceWidth::for_pointwise(out.c_len.get()).get(),
        Df::Fp16,
    )?;
    let c_name = registry_const(name, value, layout)?;
    let (x_h, out_h, c_h) = (
        rb(&x.name(), rows, store_cols),
        rb(&out.name(), rows, store_cols),
        rbo(&c_name),
    );
    let inputs = [In::full(&x_h).ew(), In::scalar(&c_h).ew()];
    let mut tile_op = pointwise_tile_op(Extent::lit(rows), Extent::lit(cols), Extent::lit(1), 2);
    tile_op.kind = TileOpKind::PointwiseOrReduce { n_operands: 2 };
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &format!("{op_func}_o{}", out.tid),
        &tile_op,
        op_func,
        rows,
        cols,
        &inputs,
        &out_h,
        crate::addr::OutCorner::ZERO,
        sym_id_base,
        layout,
    )?])
}

/// A buffer SEEDED with one value — a walk's carried state at the value the program initialises it
/// to (`tensor.splat` of a constant): the registry's bound `[1,1]` const, sprayed over the whole
/// buffer by an `identity`, at the buffer's own format `df`.
pub fn fill<T: crate::collective::Tp>(
    name: &str,
    value: f32,
    out: &Region,
    df: Df,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let rows = out.r_len.get();
    let (cols, store_cols) = pointwise_width_the_output_holds(
        layout,
        &[&out.name()],
        rows,
        out.v_cols.get(),
        DeviceWidth::for_pointwise(out.c_len.get()).get(),
        df,
    )?;
    let c_name = registry_const(name, value, layout)?;
    let (out_h, c_h) = (rb_df(&out.name(), rows, store_cols, df), rbo(&c_name));
    let inputs = [In::scalar(&c_h).ew()];
    // The width the output holds is the region's own, or the device's where it pads.
    let cols_e = if cols == out.c_len.get() {
        out.c_len
    } else {
        Extent::lit(cols)
    };
    let mut tile_op = pointwise_tile_op(out.r_len, cols_e, Extent::lit(1), 1);
    tile_op.kind = TileOpKind::PointwiseOrReduce { n_operands: 1 };
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &format!("fill_o{}", out.tid),
        &tile_op,
        "identity",
        rows,
        cols,
        &inputs,
        &out_h,
        crate::addr::OutCorner::ZERO,
        sym_id_base,
        layout,
    )?])
}

/// `linalg.batch_matmul` `[b, m, k] × [b, k, n] → [b, m, n]` — ONE 2-D contraction per batch.
///
/// The activation and the output are read in the FLAT FRAME every rank-3 value lives in (`[b·m, k]`
/// and `[b·m, n]`, [`shape_2d`]'s reading), so batch `i` is the row slice `[i·m, (i+1)·m)` of each —
/// addressed at element base `i·m·stick` with the tensor's own row count as its device extent
/// ([`assemble_matmul_rows`](crate::ir::bridge::tiled_op_sdsc_op::assemble_matmul_rows)). A
/// slice of a stick-major tensor is contiguous rows only while the tensor is ONE stick wide; wider,
/// the slice's sticks sit `b·m` rows apart, which is exactly what the device extent states.
///
/// The kernel is batch `i`'s own `[k, n]` block, `i·k·n` elements in: the batched transpose writes its
/// output as those blocks ([`batch_transpose`]), and a one-stick-wide `[b·k, n]` flat frame IS them.
/// The caller proves which of the two its kernel is; the descriptor here reads blocks.
///
/// An activation in [`BatchFrame::Blocks`] is read the same way, batch `i` the standalone stick-major
/// `[m, k]` at `i·m·k`. The walk lays a multi-stick activation so before the contraction: a slice of
/// the flat frame wider than a stick has its sticks `b·m` rows apart, and the card's contraction steps
/// them by its own `m` rows whatever the descriptor states (MEASURED on granite-3.1-8b's score leg,
/// the query's second stick read from the next kv head).
///
/// ⛔ THE BATCH DOES NOT RIDE `y` ON THE KERNEL. A `y`-batched contraction shares ONE kernel across
/// the batch (`SharedKernelBmmForm`'s own law — a 3-D kernel is dxp garbage), and each batch here has
/// its own: the score leg's `Kᵀ` page block and the value leg's `V` page block of its kv head. The
/// query-row-major form's `y` is the GQA GROUP of the ACTIVATION and OUTPUT only — the kernel keeps
/// naming `x` (the kv heads) and is read once per kv head; the group folds into those two operands'
/// flat row (`p·batch + kv·group + g`), never into a kernel axis.
pub fn batch_matmul<T: crate::collective::Tp>(
    name: &str,
    batch_e: Extent,
    activation: BatchFrame,
    contracted: crate::superdsc_opspec::Contracted,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let batch = batch_e.get();
    // The kernel may sit at a row corner — the run of its bank's blocks a walk's trip reads
    // ([`kernel_run`]) — so the operands split with no base-address guard, and each states its
    // own: the activation and the output are whole views, the kernel a run of whole blocks.
    let (ins, out) = split_regions(name, r, layout, 2, &[])?;
    let (a, w) = (ins[0], ins[1]);
    for (x, role) in [(&a, "activation"), (&out, "output")] {
        whole_view(name, role, x)?;
    }
    let stick = Fp16::ELEMS_PER_STICK;
    // The kernel's own block count: under the query-row-major form each KV head's block serves a
    // whole group of query heads, so the kernel holds the fold's kv heads; every other form holds
    // one per batch.
    let kernel_batches = match activation {
        BatchFrame::HeadsInner { fold } => fold.kv_heads(),
        BatchFrame::Flat | BatchFrame::Blocks | BatchFrame::Shared => batch,
    };
    // The activation's own block count: a shared activation is one block every batch reads.
    let shared = activation == BatchFrame::Shared;
    let a_batches = if shared { 1 } else { batch };
    if batch == 0
        || !a.v_rows.get().is_multiple_of(a_batches)
        || !w.r_len.get().is_multiple_of(kernel_batches)
    {
        return err(format!(
            "{name}: a {batch}-batch contraction over t{} `[{}, {}]` and t{} `[{}, {}]` — each \
             operand's flat frame holds whole batches (the kernel's {kernel_batches})",
            a.tid,
            a.v_rows.get(),
            a.v_cols.get(),
            w.tid,
            w.r_len.get(),
            w.v_cols.get()
        ));
    }
    let (m, k, n) = (a.v_rows.get() / a_batches, a.v_cols.get(), w.v_cols.get());
    if w.r_len.get() / kernel_batches != k || (out.v_rows.get(), out.v_cols.get()) != (batch * m, n)
    {
        return err(format!(
            "{name}: the batched contraction does not state `[b, m, k] × [b, k, n] → [b, m, n]` in \
             its flat frames: A t{} `[{}, {}]`, W t{} `[{}, {}]`, O t{} `[{}, {}]` at batch {batch}",
            a.tid,
            a.v_rows.get(),
            a.v_cols.get(),
            w.tid,
            w.r_len.get(),
            w.v_cols.get(),
            out.tid,
            out.v_rows.get(),
            out.v_cols.get()
        ));
    }
    let run = kernel_run(name, &w, k)?;
    // The contraction axis is whole sticks of the operands' own format, and a row of the
    // activation's flat frame starts one of its sticks in.
    contracted.whole_k(a.v_cols).map_err(|message| Error {
        message: format!("{name}: the batched contraction's k: {message}"),
    })?;
    let a_stick = contracted.k_stick();
    if !n.is_multiple_of(stick) {
        return err(format!(
            "{name}: the batched contraction's n = {n} must be whole {stick}-element sticks"
        ));
    }
    let rows = batch * m;
    // The contraction's extents as its producer knows its `[b, m, n]` result, in the forms that
    // contract over that batch (the query-row-major form contracts over every query head), else the
    // numbers its frames state.
    // `[b, m, k] × [b, k, n] → [b, m, n]`, each extent the region's it is read from.
    let dims = crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::BatchDims {
        batch: batch_e,
        m: if shared {
            a.v_rows
        } else {
            a.v_rows.per(batch_e)
        },
        n: out.v_cols,
        k: a.v_cols,
    };
    // ⭐ THE PROMPT TRIP'S FORM, under the plan that holds the walk query-row-major: ONE contraction,
    // the rows split into the plan's chunks and every batch on every core, its kernel the kv head's
    // own block read from HBM at one start — the group of query heads that share a kv head folded
    // into the contraction's own flat row (torch-spyre's prompt QKᵀ and P·V, unexpanded).
    if let BatchFrame::HeadsInner { fold } = activation {
        whole_view(name, "kernel", &w)?;
        if contracted != crate::superdsc_opspec::Contracted::Values {
            return err(format!(
                "{name}: a query-row-major contraction is of values: its form states f16 operands"
            ));
        }
        let Some(crate::placement::WalkDivision::HeadsInner { chunks }) =
            layout.and_then(|l| l.lx_division.get())
        else {
            return err(format!(
                "{name}: a query-row-major contraction outside the plan that holds the walk so"
            ));
        };
        use crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::matmul_opspec_rows_split_grouped;
        let op = matmul_opspec_rows_split_grouped(
            fold,
            (dims.m, dims.n, dims.k),
            chunks,
            (&a.name(), &w.name(), &out.name()),
        )
        .map_err(|message| Error {
            message: format!("{name}: {message}"),
        })?;
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        return Ok(vec![emit_sdsc_tiled(
            &format!("bmm_o{}", out.tid),
            &op,
            &folds,
            sym_id_base,
            layout,
        )?]);
    }
    // ⭐ THE BATCH-DIVIDED FORM, under the scratchpad plan that divides the walk one batch a core
    // group ([`crate::emit::lx_plan`]): ONE contraction, core `(x, mb)` on row run `mb` of batch `x`.
    // - One run a batch is torch-spyre's own decode trip, its kernel in that core's LX. The plan takes
    //   the division only if it keeps the kernel core-local; the probe says the form needs it, and the
    //   real lowering holds the plan to it.
    // - More runs is its grouped expert trip, each batch's kernel the bank's block, read from HBM by
    //   the cores of its rows at the run's own first block.
    // - Its activation is the flat frame, a block of rows a batch: the device's batched contraction
    //   has no operand without the batch, so a Shared activation runs one contraction a batch below,
    //   each reading it in place.
    if let Some(l) = layout
        && let Some(chunks) = l.lx_division.get().and_then(|d| d.batch_runs(batch))
        && activation == BatchFrame::Flat
    {
        let w_name = w.name();
        if chunks.get() == 1 {
            whole_view(name, "kernel", &w)?;
            if l.lx_probe.borrow().is_some() {
                l.note_lx_touch(name, &w_name, crate::placement::LxShare::Required);
            } else if !l.lx_core_local(&w_name) {
                return err(format!(
                    "{name}: the all-heads contraction's kernel t{} is not core-local in LX — the \
                     plan that divides this walk one batch a core keeps it there",
                    w.tid
                ));
            }
        }
        let op = crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::matmul_opspec_x_batched(
            dims,
            contracted,
            chunks,
            run.first,
            (&a.name(), &w_name, &out.name()),
        )
        .map_err(|message| Error {
            message: format!("{name}: {message}"),
        })?;
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        return Ok(vec![emit_sdsc_tiled(
            &format!("bmm_o{}", out.tid),
            &op,
            &folds,
            sym_id_base,
            layout,
        )?]);
    }
    let (a_h, w_h, o_h) = (
        rb(&a.name(), if shared { m } else { rows }, k),
        Stk::<KernelTag>::kernel(k as usize, (run.view_blocks * n) as usize, w.name()),
        rb(&out.name(), rows, n),
    );
    // One contraction per batch, its activation the flat frame's rows, its own block, or the one
    // block every batch shares: the activation's rows and batch `i`'s offset into them.
    let a_at = |i: u32| match activation {
        BatchFrame::Flat => Ok((rows, i * m * a_stick)),
        BatchFrame::Blocks => Ok((m, i * m * k)),
        BatchFrame::Shared => Ok((m, 0)),
        BatchFrame::HeadsInner { .. } => err(format!(
            "{name}: a query-row-major activation has no per-batch rows of its own"
        )),
    };
    let mut ops = Vec::with_capacity(batch as usize);
    for i in 0..batch {
        use crate::ir::bridge::tiled_op_sdsc_op::{RowsOperand, RowsShape, assemble_matmul_rows};
        let (a_rows, a_off) = a_at(i)?;
        ops.push(
            assemble_matmul_rows(
                &format!("bmm{i}_o{}", out.tid),
                RowsShape {
                    m: MatM::of_declared_rows(dims.m),
                    n: MatN::of_declared_features(dims.n),
                    k: MatK::of_declared_features(dims.k),
                    rows,
                    a_rows,
                    contracted,
                },
                RowsOperand {
                    h: &a_h,
                    off: a_off,
                },
                RowsOperand {
                    h: &w_h,
                    off: (run.first + i) * k * n,
                },
                RowsOperand {
                    h: &o_h,
                    off: i * m * stick,
                },
                sym_id_base,
                layout,
            )
            .map_err(|e| Error {
                message: format!("{name}: {}", e.0),
            })?,
        );
    }
    Ok(ops)
}

/// ⭐ THE RUN OF KERNEL BLOCKS A BATCHED CONTRACTION READS — whole `[k, n]` blocks of its kernel's
/// one-stick-wide `[blocks·k, n]` view, one after another: every block of the view (a bank read
/// whole), or the run a window of its rows names (a walk over the bank's blocks, unrolled, reading one
/// trip's). Each block is addressed from the buffer base, block `j` at `j·k·n` elements, so the run is
/// stated by the view's block count and its first block — and a window that cuts a block, or any
/// column window, names no run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KernelRun {
    /// The blocks the kernel's view holds — the extent its handle states.
    view_blocks: u32,
    /// The run's first block.
    first: u32,
}

fn kernel_run(name: &str, w: &Region, k: u32) -> Result<KernelRun, Error> {
    let whole_cols = w.c_start == 0 && w.c_len.get() == w.v_cols.get();
    if !whole_cols
        || k == 0
        || !w.r_start.is_multiple_of(k)
        || !w.r_len.get().is_multiple_of(k)
        || !w.v_rows.get().is_multiple_of(k)
    {
        return err(format!(
            "{name}: the batched contraction's kernel t{} is the `[{}, {}]` window at ({}, {}) of its \
             `[{}, {}]` view — a kernel is a run of whole `[{k}, {}]` blocks of its view",
            w.tid,
            w.r_len.get(),
            w.c_len.get(),
            w.r_start,
            w.c_start,
            w.v_rows.get(),
            w.v_cols.get(),
            w.v_cols.get()
        ));
    }
    Ok(KernelRun {
        view_blocks: w.v_rows.get() / k,
        first: w.r_start / k,
    })
}

/// A batched contraction's operand is its whole view: its per-batch slices are addressed from the
/// buffer base, so a window of the view names no batch.
fn whole_view(name: &str, role: &str, x: &Region) -> Result<(), Error> {
    if x.r_start != 0
        || x.c_start != 0
        || x.r_len.get() != x.v_rows.get()
        || x.c_len.get() != x.v_cols.get()
    {
        return err(format!(
            "{name}: the batched contraction's {role} t{} is a window of its `[{}, {}]` view — \
             its per-batch slices are addressed from the buffer base",
            x.tid,
            x.v_rows.get(),
            x.v_cols.get()
        ));
    }
    Ok(())
}

/// ⭐ A GATHERED KERNEL — the bank of `[k, n]` kernel blocks a gather reads rows of, the index it
/// reads them through and where its run of entries starts: a batched contraction's kernel, read
/// where it lies ([`gathered_matmul`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatheredKernel {
    /// The bank — rows of `[k, n]` kernel blocks ([`crate::placement::RowOrder::KernelBlock`]).
    pub bank_tid: u32,
    /// The index whose entry `i` names batch `i`'s block, [`Filled`](super::padded::Filled): the
    /// contraction computes its kernel's addresses from it.
    pub index: super::padded::Filled,
    /// Where the gather's run of entries starts in the index.
    pub first_entry: crate::superdsc_opspec::EntryBase,
}

/// `[b, 1, k] × gather(bank, idx) → [b, 1, n]` — a batched contraction of ONE ROW AN ENTRY whose
/// kernel is gathered rows of `[k, n]` kernel blocks, on the device's token-plane gathered matmul:
/// row `i` of the `[b, k]` activation against the block entry `i` of the index names, the kernel
/// read through the index (`addr = idx · skip + base`) where it lies in the bank, never copied out.
///
/// The bank holds each block stick-blocked on `n`, the device's own `[k, n]` kernel layout, and the
/// form divides `mb` only, so one entry steps exactly one block (`skip_addr` = the op's per-core
/// `k · n`): an entry is the plain block number the gather's index holds.
pub fn gathered_matmul<T: crate::collective::Tp>(
    name: &str,
    kernel: GatheredKernel,
    contracted: crate::superdsc_opspec::Contracted,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    use crate::superdsc_opspec::{GatherIndex, KernelAxis, PageExtent};
    let (ins, out) = split_out(name, r, layout, 2)?;
    let a = ins[0];
    for (x, role) in [(&a, "activation"), (&out, "output")] {
        whole_view(name, role, x)?;
    }
    contracted.whole_k(a.v_cols).map_err(|message| Error {
        message: format!("{name}: the gathered contraction's k: {message}"),
    })?;
    let mut op = crate::ir::bridge::tiled_op_sdsc_op::matmul::matmul_opspec_off_operands_phys_gathered::<
        Fp16,
    >(
        MatM::of_declared_rows(a.v_rows),
        MatN::of_declared_features(out.v_cols),
        MatK::of_declared_features(a.v_cols),
        crate::sdsc_abstract::MatY::unbatched(),
        crate::ir::bridge::tiled_op_sdsc_op::SharedKernelBmmForm::batch_inner_proven(
            bmm_site::TapeLoweringSite::witness(),
        ),
        &a.name(),
        &crate::place::act_name(kernel.bank_tid),
        &out.name(),
        0,
        0,
        0,
        contracted.operand_df(),
        None,
        Some(GatherIndex {
            name: crate::place::act_name(kernel.index.tid()),
            entry_dim: KernelAxis::Batch,
            page: PageExtent::single_position(),
            per_position: None,
            first_entry: kernel.first_entry,
        }),
    )
    .map_err(|message| Error {
        message: format!("{name}: {message}"),
    })?;
    op.contract(contracted).map_err(|e| Error {
        message: format!("{name}: {}", e.0),
    })?;
    let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
    Ok(vec![emit_sdsc_tiled(
        &format!("gmm_o{}", out.tid),
        &op,
        &folds,
        sym_id_base,
        layout,
    )?])
}

/// Where a batched operand's `[r, c]` batch blocks sit in its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchFrame {
    /// The stick-major flat frame `[b·r, c]`: block `i` is its rows `i·r..`, a contiguous run only
    /// while `c` is one stick — wider, the blocks interleave stick by stick.
    Flat,
    /// The blocks one after another: block `i` the stick-major `[r, c]` run at `i·r·c` (a page read
    /// `[kv, block, 128]`, permuted per kv head).
    Blocks,
    /// ONE stick-major `[r, c]` block every batch reads: a source sprayed down the batch axis
    /// (`[r, c] → [b, r, c]`, [`BcastAxis::Y`] of [`Spray::outer`]`(b)`) — batch `i`'s rows ARE the
    /// source's rows, so each batch reads the source at its base and the spray is never written.
    Shared,
    /// The query-row-major frame of the prompt trip ([`crate::placement::WalkDivision::HeadsInner`]):
    /// the stick-major flat frame `[r·b, c]` with batch `i`'s row `p` at flat row `p·b + i`, every
    /// batch's row `p` together — read and written by the row-split contraction
    /// ([`crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::matmul_opspec_rows_split_grouped`])
    /// against the kernel's own kv-head blocks, the fold's group of query heads to one: the group
    /// folds into the flat row's own `y` place (`p·heads + kv·group + g`), and the kernel is read once
    /// per kv head.
    HeadsInner {
        fold: crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::GqaFold,
    },
}

/// A rank-3 `linalg.transpose` `[b, r, c] → [b, c, r]` — ONE 2-D relayout per batch, through the
/// restickify door at each batch's element base ([`super::try_assemble_restickify_transpose_2d_at`]).
///
/// Its output is written as `b` `[c, r]` stick-major BLOCKS, block `i` at `i·c·r` — the kernels a
/// batched contraction reads ([`batch_matmul`]) — not as the `[b·c, r]` flat frame: the two are the
/// same bytes only at `r` one stick wide, and the score leg's `Kᵀ` page is `[hd, page]`.
///
/// ⛔ A [`BatchFrame::Flat`] INPUT'S BATCH BLOCKS ARE ITS FLAT FRAME'S ROWS, which is a contiguous
/// `[r, c]` block only while `c` is one stick: wider, a batch's rows are interleaved stick by stick
/// with every other batch's, and no base offset names them. Refused by name above one stick; an input
/// in [`BatchFrame::Blocks`] is read block by block at any width.
pub fn batch_transpose<T: crate::collective::Tp>(
    name: &str,
    batch_e: Extent,
    input: BatchFrame,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let batch = batch_e.get();
    let (ins, out) = split_out(name, r, layout, 1)?;
    let a = ins[0];
    let stick = Fp16::ELEMS_PER_STICK;
    if batch == 0 || !a.v_rows.get().is_multiple_of(batch) {
        return err(format!(
            "{name}: a {batch}-batch transpose over t{} `[{}, {}]` — the flat frame holds whole \
             batches",
            a.tid,
            a.v_rows.get(),
            a.v_cols.get()
        ));
    }
    // `[b, r, c] → [b, c, r]`, each extent the input region's.
    let (rows_e, cols_e) = (a.v_rows.per(batch_e), a.v_cols);
    let (rows, cols) = (rows_e.get(), cols_e.get());
    if (out.v_rows.get(), out.v_cols.get()) != (batch * cols, rows) {
        return err(format!(
            "{name}: transposes `[{batch}, {rows}, {cols}]` into t{} `[{}, {}]` — a batched \
             transpose's flat output is `[{}, {rows}]`",
            out.tid,
            out.v_rows.get(),
            out.v_cols.get(),
            batch * cols
        ));
    }
    if cols != stick && input == BatchFrame::Flat {
        return err(format!(
            "{name}: a batched transpose of `[{batch}, {rows}, {cols}]` — a batch's `[{rows}, \
             {cols}]` block is a contiguous run of the flat frame only at one {stick}-element stick \
             wide; at {cols} its sticks interleave with the other batches' and need a relayout \
             first"
        ));
    }
    for (x, role) in [(&a, "input"), (&out, "output")] {
        if x.r_start != 0
            || x.c_start != 0
            || x.r_len.get() != x.v_rows.get()
            || x.c_len.get() != x.v_cols.get()
        {
            return err(format!(
                "{name}: the batched transpose's {role} t{} is a window of its view — it moves whole \
                 buffers",
                x.tid
            ));
        }
    }
    let (a_h, o_h) = (
        rb(&a.name(), a.v_rows.get(), cols),
        rb(&out.name(), out.v_rows.get(), rows),
    );
    // ⭐ THE ALL-HEADS FORM, under the plan that divides the walk one batch a core: ONE relayout, core
    // `i` on batch `i` (torch-spyre's decode trip), so each core's block lands where the all-heads
    // contraction on that core reads its kernel. The arm is gated on the form's own divisibility
    // law ([`super::restickify_batched_serves`]); a batch it cannot serve (the batch-1 transpose
    // under the prompt trip) takes the per-batch loop, one op at one batch.
    if super::restickify_batched_serves(batch)
        && layout.is_some_and(|l| l.lx_division.get().is_some_and(|d| d.one_op_over(batch)))
    {
        return Ok(vec![
            super::try_assemble_restickify_transpose_batched(
                &format!("transpose_o{}", out.tid),
                batch_e,
                (rows_e, cols_e),
                (&a_h, &o_h),
                sym_id_base,
                layout,
            )
            .map_err(|message| Error {
                message: format!("{name}: {message}"),
            })?,
        ]);
    }
    let mut ops = Vec::with_capacity(batch as usize);
    for i in 0..batch {
        ops.push(
            super::try_assemble_restickify_transpose_2d_at(
                &format!("transpose{i}_o{}", out.tid),
                rows_e,
                cols_e,
                super::RestickifySide {
                    h: &a_h,
                    off: i * rows * cols,
                },
                super::RestickifySide {
                    h: &o_h,
                    off: i * cols * rows,
                },
                sym_id_base,
                layout,
            )
            .map_err(|message| Error {
                message: format!("{name}: {message}"),
            })?,
        );
    }
    Ok(ops)
}

/// ⭐ A CHAINED INDEX'S FIRST GATHER — the run of `g`'s index words for one position, copied into
/// the one-stick scratch `run` through entry `chain.via_entry` of the position table: the index table
/// (`g.index`, one stick per position on the card) is the gathered value, the position its
/// index. The gather proper then reads its index words from `run` ([`ChainedIndex`]). The words are
/// int32, so the copy is `zero + run` against the one-stick `zero`
/// ([`GatheredWords::SenUint32`](crate::ir::bridge::tiled_op_sdsc_op::GatheredWords::SenUint32)).
pub fn index_run_gather<T: crate::collective::Tp>(
    name: &str,
    g: &Gather,
    chain: ChainedIndex,
    (run, zero): (u32, u32),
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    use crate::ir::bridge::tiled_op_sdsc_op::{
        GatheredWords, PageGatherRows, assemble_page_gather_copy,
    };
    let stick = <SenUint32 as DataFormat>::ELEMS_PER_STICK;
    if g.entries > chain.scale || chain.scale > stick {
        return err(format!(
            "{name}: a chained gather takes {} index words of a {}-word run — a run is at most \
             the one {stick}-word index stick its gather reads",
            g.entries, chain.scale
        ));
    }
    let sticks = INDEX_RUN_WORDS / stick;
    let gather = crate::superdsc_opspec::GatherIndex::of_scratch_rows(
        crate::place::act_name(chain.via.tid()),
        crate::superdsc_opspec::PageExtent::of_positions(sticks),
        chain.via_entry,
    );
    let op = assemble_page_gather_copy(
        &format!("gather_run_o{run}"),
        &crate::place::act_name(g.index.tid()),
        &crate::place::act_name(run),
        gather,
        PageGatherRows {
            rows: sticks,
            words: GatheredWords::SenUint32 {
                zero: &crate::place::act_name(zero),
            },
            src_elems: 0,
            dst_elems: 0,
        },
        sym_id_base,
        layout,
    )
    .map_err(|message| Error {
        message: format!("{name}: {message}"),
    })?;
    Ok(vec![op])
}

pub fn transpose<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (ins, out) = split_out(name, r, layout, 1)?;
    let a = ins[0];
    // The INPUT's view IS the op's `[rows, cols]`: the builder iterates the input shape and the
    // output is its transpose. Read from the input so the two cannot be read from the same place and
    // agree vacuously.
    let (mb, cols) = (a.v_rows.get(), a.v_cols.get());
    // ⛔⛔⛔ THE STICK LAW, FIRST, so the historically fatal shape can never fall past it into a
    // shape complaint about something else.
    let stk = Fp16::ELEMS_PER_STICK;
    if mb == 0 || cols == 0 || !mb.is_multiple_of(stk) || !cols.is_multiple_of(stk) {
        return err(format!(
            "{name}: transposing t{} `[{mb}, {cols}]` into t{} `[{cols}, {mb}]` — BOTH extents must \
             be whole multiples of the {stk}-element SEN169_FP16 stick and {} is not. This relayout \
             sticks its INPUT on the column extent and its OUTPUT on the row extent — the two axes \
             swap, which is the transposition — so each extent is a stick extent of one side; \
             a sub-stick tile is refused by the dxp scheduler (L3DlOpsScheduler:1040), and the on-card \
             ReStickify that was asked for the per-step `[1, {stk}]` key anyway wrote the SECOND \
             transposed stick wrong and garbled decode past {stk} tokens. Pad the offending extent up \
             to a multiple of {stk} and loop whole {stk}x{stk} tiles, which is what the shipped \
             attention does (it pads its row count and emits one single-stick transpose per \
             sub-block). A padded destination for the unaligned extent is a separate shape law with \
             its own typed tile extents; this entry point does not guess one.",
            a.tid,
            out.tid,
            match (
                mb.is_multiple_of(stk) && mb != 0,
                cols.is_multiple_of(stk) && cols != 0
            ) {
                (false, false) => format!("neither ({mb} rows, {cols} columns)"),
                (false, true) => format!("the row extent {mb}"),
                _ => format!("the column extent {cols}"),
            },
        ));
    }
    // The input's access tiles must cover it from row 0 — `Region::r_len` is block 0's height alone —
    // and the rows they cover are the rows transposed. The descriptor sweeps the VIEW's rows, so the
    // view may exceed the covered rows only by the stick pad (`whole_function`'s padded transpose
    // hands over a `⌈rows⌉`-row copy covering its `rows`); for every other input the cover IS the
    // view.
    let held = a.r_cover.1;
    if a.r_cover.0 != 0 || held == 0 || held.next_multiple_of(stk) != mb {
        return err(format!(
            "{name}: the program's access tiles over its input t{} cover rows {}..{} of a {mb}-row \
             view — one descriptor transposes all of it, so the windows must tile `0..{mb}`, or \
             `0..rows` of a view that is those rows padded to the {stk}-element stick.",
            a.tid, a.r_cover.0, a.r_cover.1,
        ));
    }
    // The OUTPUT's own view must BE the transpose of the covered rows. Otherwise the descriptor would
    // write a shape the program never declared — and the two extents would still be stick-aligned,
    // so nothing above catches it.
    if (out.v_rows.get(), out.v_cols.get()) != (cols, held) {
        return err(format!(
            "{name}: reads t{} `[{held}, {cols}]` and writes t{} `[{}, {}]` — a transpose's output \
             view is its input's, swapped (`[{cols}, {held}]`). The descriptor iterates the INPUT \
             shape and carries the reorder on the output's own stick order, so it cannot reshape as \
             well.",
            a.tid,
            out.tid,
            out.v_rows.get(),
            out.v_cols.get(),
        ));
    }
    // WHOLE VIEWS, BOTH SIDES: `assemble_transpose` takes two NAMES and two extents, no corner and no
    // window — the same base-addressing fact [`base_addressed`] states for rows, in the column
    // direction too. A windowed transpose is a different descriptor, so a stated window is refused
    // rather than silently widened to the buffer.
    for (x, role) in [(a, "input"), (out, "output")] {
        if x.c_start != 0 || x.c_len.get() != x.v_cols.get() {
            return err(format!(
                "{name}: the {role} t{} takes columns {}..{} of its `[{}, {}]` view — \
                 the relayout builder names a tensor and its two extents, with no column corner and \
                 no window, so it transposes the WHOLE buffer. Materialize the window first.",
                x.tid,
                x.c_start,
                x.c_start + x.c_len.get(),
                x.v_rows.get(),
                x.v_cols.get(),
            ));
        }
    }
    // The store windows must TILE the output, exactly as they must for every pointwise body: one
    // descriptor spans all of it, so a program whose windows do not cover it would leave rows holding
    // whatever the buffer held. `node_rows` is the shared guard; it answers the output's row extent,
    // which is the input's column extent by the check above.
    if node_rows(name, &out)?.get() != cols {
        return err(format!(
            "{name}: the output's store windows do not cover its `[{cols}, {held}]` view"
        ));
    }
    // ⛔⛔⛔ THE RELAYOUT GOES OUT ON THE **RESTICKIFY** DOOR, NOT ON `OpFunc::Transpose`.
    //
    // `interslicetranspose_fp16` is the op named for this job and it CANNOT BE TRANSLATED at the
    // default RCUDD1A arch, at any shape. Its output stick is the 8×8 inter-slice block over
    // (`out`, `mb`) — TWO dims — and `Ddc::transformForInterSliceRestickify` turns a relayout's output
    // stick into a dynamic mask over the innermost loop carrying `outputStickDimOrder[0]`, which for a
    // 2-D tile is the FUSED `loop_dsX_dsY_out_mb`; `SNComputeLowering::constructDynamicMasking` accepts
    // one loop carrying ONE dim (`SNComputeLowering.cpp:74`). Measured through `dxp_standalone`: every
    // shape refuses there, including shapes whose core division splits both axes like the golden
    // `sdsc_interslicetranspose.json` — which is what ruled the core division out as the cause.
    // `OpFunc::Restickify` does the SAME transposition with a one-dim output stick and is accepted.
    // See `super::restickify_transpose_opspec_2d`, which states the addressing argument in full, and
    // `tests/zz_the_transpose_door_carries_a_two_dim_output_stick.rs`, which pins both doors' output sticks.
    //
    // ⛔ THE FALLIBLE FORM, because the builder makes a refusal this body cannot pre-check: the
    // per-core tile must fit LX and this door cannot time-tile, and what the per-core tile IS depends
    // on `distribute_cores`' answer for this shape. Restating that here would mean duplicating the
    // divider; a panicking assembler would abort the build with a bare panic where a producer needs an
    // error against its own op.
    // ⭐ THE HANDLES STATE THE VIEWS THE CHECKS ABOVE ALREADY PROVED: `[mb, cols]` in, `[cols, mb]`
    // out — whole buffers, both sides, by this body's own whole-view law. The mint's new fact is the
    // PLACEMENT half: a view can be whole while the reservation behind its name is smaller, which
    // bakes clean and overruns into the next tensor's bytes.
    super::try_assemble_restickify_transpose_2d(
        &format!("transpose_o{}", out.tid),
        a.v_rows,
        a.v_cols,
        &rb(&a.name(), mb, cols),
        &rb(&out.name(), cols, mb),
        sym_id_base,
        layout,
    )
    .map(|op| vec![op])
    .map_err(|message| Error {
        message: format!("{name}: {message}"),
    })
}

/// The scratch a row top-k lowers through, minted by the walk: the rows at whole sticks
/// (`[Rpad, N]`), the candidates on the device's token stick (`[N, Rpad]`), the `k` slots the pair
/// writes (`[k, Rpad]`), those slots in the first rows of a whole-stick landing (`[S, Rpad]`, `S`
/// the slot count at whole sticks) and the slots per row (`[Rpad, S]`, read at `[Rpad, k]`). Each
/// is a [`Buf`]: what its writer leaves unwritten is the [`Padded`] that writer returns.
#[derive(Clone, Copy, Debug)]
pub struct TopkScratch {
    pub rows_in: Buf,
    pub scan: Buf,
    pub slots: Buf,
    pub landing: Buf,
    pub rows_out: Buf,
}

/// ⭐ A ROW TOP-K — `ktdp.topk_values` / `ktdp.topk_indices` over `x [R, N]`, written to `out
/// [R, K]` — ON THE DEVICE PAIR (`topk.ddl`), which scans a candidate axis that is NOT the stick
/// and writes `[slots, tokens]` with the tokens on the stick. So the rows go there and back:
///
/// ```text
///   x [R, N] ─copy→ [Rpad, N] ─transpose→ [N, Rpad] ─pair→ [k, Rpad] ─copy→ [S, Rpad]
///            ─transpose→ [Rpad, S] ─copy of the [R, k] window→ out
/// ```
///
/// The pad rows are tokens no reader reads; each token's slots are its own. The pair runs at the
/// `k` slots themselves, one a core ([`ktir_core::ddl_binds::TOPK_SLOTS_PER_CORE`]), and the
/// landing copy gives the transpose back its whole sticks of rows.
/// ⭐ ROWS ONTO THE DEVICE'S TOKEN STICK — `x [R, W]` copied into the first `R` rows of
/// `rows_in [Rpad, W]` (the rows at whole sticks, the `Rpad - R` past them unwritten), then
/// transposed into `scan [W, Rpad]` (its view the `R` covered tokens), where those unwritten rows
/// are unwritten token lanes: the frame the top-k family reads, its candidates on a non-stick axis
/// and its tokens on the stick.
fn onto_token_stick<T: crate::collective::Tp>(
    name: &str,
    x: Region,
    rows_in: Buf,
    scan: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> super::padded::Written<T, Padded<super::padded::Lanes>> {
    let (mut ops, rows) = super::padded::rows_into(
        &format!("{name}: the rows at whole sticks"),
        x,
        x.r_len.get(),
        rows_in,
        sym_id_base,
        layout,
    )?;
    let (onto, scan) = super::padded::transposed(name, rows, scan, sym_id_base, layout)?;
    ops.extend(onto);
    Ok((ops, scan))
}

/// ⭐ ROWS OFF THE DEVICE'S TOKEN STICK — `src [W', Rpad]` (`W'` whole sticks of rows) transposed
/// into `rows_out [Rpad, W']`, read at `[Rpad, W]`, and its written rows copied into `out`: the
/// inverse of [`onto_token_stick`]. `W'` is `W` at whole sticks, so `rows_out` IS a `[Rpad, W]`
/// tensor's stick-padded storage, and the copy sweeps it and `out` at the one padded width — the
/// lanes past `W` land in `out`'s own pad.
fn off_token_stick<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    rows_out: Buf,
    out: Region,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let w = out.c_len.get();
    let (mut ops, rows) = super::padded::transposed(name, src, rows_out, sym_id_base, layout)?;
    ops.extend(super::padded::written_rows_onto_value(
        &format!("{name}: the first {w} lanes"),
        rows,
        out,
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}

pub fn topk<T: crate::collective::Tp>(
    name: &str,
    member: crate::superdsc_opspec::OpFunc,
    // The rows `x` and the slots `out`, as the windowed split ([`split_regions`]) hands them: they
    // are read and written only by the copies onto and off the token stick — the windowed
    // pointwise arm, which places a row corner (an unrolled loop's row of a batch).
    (x, out): (Region, Region),
    s: TopkScratch,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (mut ops, scan) = onto_token_stick(name, x, s.rows_in, s.scan, sym_id_base, layout)?;
    let (pair, slots) = super::padded::topk_pair(
        name,
        &format!("topk_o{}", out.tid),
        member,
        scan,
        s.slots,
        sym_id_base,
        layout,
    )?;
    ops.push(pair);
    let (landing, landed) = super::padded::written_rows_into(
        &format!("{name}: the slots at whole sticks"),
        slots,
        s.landing,
        sym_id_base,
        layout,
    )?;
    ops.extend(landing);
    ops.extend(off_token_stick(
        name,
        landed,
        s.rows_out,
        out,
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}

/// The scratch a keep-by-index lowers through, minted by the walk: the values onto the token stick
/// (`rows_in [Rpad, N]`, `scan [N, Rpad]`), the lanes onto it (`[Rpad, S]`, `[S, Rpad]`, `S` the
/// slot count at whole sticks) and their `[k, Rpad]` slots, the kept values (`[N, Rpad]`), and the
/// values per row again (`[Rpad, N]`). Each is a [`Buf`], as a [`TopkScratch`]'s.
#[derive(Clone, Copy, Debug)]
pub struct KeepScratch {
    pub rows_in: Buf,
    pub scan: Buf,
    pub lane_rows: Buf,
    pub lane_scan: Buf,
    pub lanes: Buf,
    pub kept: Buf,
    pub rows_out: Buf,
}

/// ⭐ A KEEP BY INDEX — `ktdp.keep_by_index(v [R, N], i [R, k])`, written to `out [R, N]` — ON THE
/// DEVICE'S `keepbyindex`, which reads values `[N, tokens]` and the pair's `[k, tokens]` lanes with
/// the tokens on the stick, and writes `[N, tokens]`. Both go onto the token stick
/// ([`onto_token_stick`]) — the lanes then cut to their `k` slots — and the kept values come back
/// off it ([`off_token_stick`]):
///
/// ```text
///   v [R, N] ─→ [N, Rpad] ┐
///   i [R, k] ─→ [S, Rpad] ─copy of the k slots→ [k, Rpad] ┴keepbyindex→ [N, Rpad] ─→ out [R, N]
/// ```
pub fn keep_by_index<T: crate::collective::Tp>(
    name: &str,
    // The values `v`, the lanes `i` and the result `out`, as the windowed split hands them, as
    // [`topk`]'s: they move only by the copies onto and off the token stick.
    (v, i, out): (Region, Region, Region),
    fill: f32,
    s: KeepScratch,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (rows, k) = (i.r_len.get(), i.c_len.get());
    let (mut ops, values) = onto_token_stick(name, v, s.rows_in, s.scan, sym_id_base, layout)?;
    // The lanes, `k` of a whole-stick row: copied at their own width into the padded rows, whose
    // `[Rpad, S]` storage the transpose reads whole, and cut back to their `k` slots.
    let (window, lane_rows) = super::padded::window_into(
        &format!("{name}: the lanes at whole sticks"),
        i,
        [rows, k],
        s.lane_rows,
        sym_id_base,
        layout,
    )?;
    ops.extend(window);
    let (onto, lane_scan) =
        super::padded::transposed(name, lane_rows, s.lane_scan, sym_id_base, layout)?;
    ops.extend(onto);
    let (cut, lanes) = super::padded::written_rows_onto(
        &format!("{name}: the {k} slots"),
        lane_scan,
        s.lanes,
        sym_id_base,
        layout,
    )?;
    ops.extend(cut);
    let (keep, kept) = super::padded::keep_by_index(
        name,
        &format!("keep_o{}", out.tid),
        (values, lanes),
        s.kept,
        fill,
        sym_id_base,
        layout,
    )?;
    ops.push(keep);
    ops.extend(off_token_stick(
        name,
        kept,
        s.rows_out,
        out,
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}

// ─────────────────────────────────────────────────────────────────────────────
// ⭐⭐⭐⭐⭐ THE CHAINED HEAD'S W>1 RELAYOUT (#603, 3b-3).
//
// THE FINDING THIS COMMENT IS THE PERMANENT RECORD OF: the chained head's out replaces the
// EmbeddedHidden source, and the emission reads the m>1 residual stream rank-2 STICK-MAJOR
// (`spyre_forward.rs:228-235`: "element (r,c) lands at (c/64)*(mq*64) + r*64 + (c%64)"), so at
// width > 1 sub-row j of request r must sit at flat stick `j·W + r` — the requests INTERLEAVED
// per column block. The per-request row gather lands REQUEST-MAJOR bytes instead (one
// contiguous dest window per entry — the gather's own law, `gather_copy_opspec`), which is the
// body's layout only while `row_major_is_stick_major` holds (width == 1, or hidden == one
// stick). Past that, NO cut of the three-leg chain lands the stick-major activation: the
// interleaved-dest cut needs a transposed l index no card-proven u32 producer writes, and
// forcing the gather's dest to Flat is card-refuted (the recorded `RAS::PCI::BusFence` 0xa35e
// measurement, `emit::mod`'s (a) note at the gather cut). So the door's leg 4 is a
// pointwise-IDENTITY RELAYOUT — a Flat `[width, hidden]` read of the request-major scratch, a
// RowBlocked `[width, hidden]` write of the activation — through `pw1`, whose per-operand walk
// law (each operand's walk from ITS OWN allocation's `layoutDimOrder_`/`maxDimSizes_`) makes
// the mixed walk a per-operand fact. Leg 4 exists exactly when `row_major_is_stick_major(width,
// hidden)` is FALSE — a derived layout fact, never a width branch.
//
// ⛔ THE RECORD OF THE FALSE CLAIM THIS DOOR ONCE CARRIED (deleted 2026-10-27, auditor order):
// a `#[cfg(kani)]` module here (`embed_row_relayout_proofs`) claimed — in comments, never run —
// that the composed chain "lands what the body reads" ("GREEN where the 3b-2 direct cut was
// RED"). That claim was FALSE about the emission it described: the pointwise family presented
// BOTH of leg 4's operands at the op's own rank-2 stick-major walk, so the identity was a
// MEMCPY — the gather's request-major bytes reached the OUT unchanged and the body's
// stick-major read scrambled every row (measured on card, granite-3.1-2b fp8 b2: the full
// two-row row-major embedding found byte-exact in BOTH the ChainRow synth and the OUT;
// nothing anywhere scattered). The fix lives in `pointwise_broadcast_opspec_from_tile`: a
// FLAT-DECLARED input keeps its own flat walk in a stick-major op. The law is pinned where a
// claim must be earned — the emitted wire:
// `tests/zz_the_chain_out_is_minted_stick_blocked.rs` (per-core pairing of the flat read and
// the row_blocked write at W = 2 and W = 4, the elision at W = 1).
// ─────────────────────────────────────────────────────────────────────────────

/// ⭐⭐⭐⭐⭐ THE CHAINED HEAD'S ROW PRODUCTION (#603) — `table[pick]` off the lm-head's own TIED
/// weight, read IN PLACE, as THREE door-assembled legs. See [`crate::ktir_node::Program::EmbedRowGather`]
/// for why this is a Program kind and not a Triton kernel (the column read is not
/// kernel-expressible: a descriptor gather requires contiguous rows, and the token's row in the
/// kernel slot is lane `pick % 64` across `hidden` sticks — the slab-major law, `dev_off_stk`).
///
/// THE THREE LEGS, each an existing card-proven door:
///
/// 1. **THE SLAB GATHER** — `gather_copy_opspec`, the MoE expert-bank precedent
///    (`stage_weight`: "one gather entry = one expert's whole packed slab"). The kernel slot's
///    device layout is slab-major `[vocab/64, hidden, 64]`, so slab `s = pick >> 6` is ONE
///    CONTIGUOUS `[hidden, 64]` range, and the payload's `k` entries tile it — one
///    `[page, 64]` chunk per entry, `page = hidden/k` positions, `cols` = one 64-element fp16
///    stick — into the per-step scratch. `skip_addr = page × out = (hidden/k) · 64` — one
///    index step moves exactly one chunk; the FLAT-ADDRESS LAW (stated at the leg) keeps the
///    split's bytes and addresses identical to the one-entry splat's, at one entry's per-core
///    LX charge instead of the slab's.
/// 2. **THE TRANSPOSE** — [`super::try_assemble_restickify_transpose_2d`], the `#128` door:
///    `[hidden, 64] → [64, hidden]`, both extents whole 64-sticks (checked below, and `hidden`
///    is a 64-multiple in every model this crate serves). The transposed slab's rows are
///    SCATTERED at a 64-stick stride — the door's own stick law `[rows/64, cols, 64]` puts
///    row `r`'s elements at sticks `{64·j + r}`, element `(out, y)` at stick `64·⌊y/64⌋ +
///    out` — which is what makes the third leg a RAMP-ADDRESSED row gather: the entry that
///    reads sub-row `i` must name stick `64·i + l`, never a flat `i`.
/// 3. **THE ROW GATHER** — the same copy door over the transposed slab: `hidden/64`
///    ONE-STICK entries (`page` = 1 position, `cols` = one stick, `skip_addr = 64`
///    elements), lane `i` of the l stick carrying the ramp `64·i + l` — row `l = pick & 63`'s
///    `i`-th source stick — landing each as stick `i` of the `[1, hidden]` output, which at
///    one stick of `out` is row-major by the `GatherScratch::sub_rows` law, i.e. exactly the
///    `[1, hidden]` row-major activation every entry op of the body reads.
///
/// ⛔ THE WEIGHT IS READ IN PLACE — the one source this op names. The `[hidden, 64]` slab
/// scratch and the `[64, hidden]` transposed placement plus the sentinel's reserved zero
/// tail (the unwritten sticks `[hidden, hidden + hidden/64)`, never written by any op —
/// [`HeldRole::ChainSlabT`](crate::place::HeldRole)) are sized at expansion and minted through
/// the placement's own identities (`t{out}_cslab` a synth in the scratch, `t{out}_cslabt` a
/// held placement in the session's own segment — the one lawful join, never a
/// `format!`-spelled name matched at another site); a second staging of the embedding
/// matrix anywhere in this realization is the dead hack, and the geometry below refuses
/// to state one (nothing here names any weight-sized destination).
///
/// ⛔ THE INDICES ARE READ, NOT DERIVED. `s` and `l` arrive as SENUINT32 sticks
/// (`[1, 32]` — one u32 stick, the class the chain's own index carrying is: a staged
/// table's gathered destination must be exactly one stick of its format, and a u32 stick
/// is 32 lanes) whatever produced them — the `ChainStage` node or the host's one-time
/// seed. The s stick carries the LANE PATTERN `k·s + (i mod k)` (lane `i` names entry
/// `i mod k` of slab `s`; the extra lanes repeat the first `k`, so whatever word
/// discipline the IBR takes, the entry named stays inside the picked slab). The sentinel
/// law is therefore the PRODUCER's: `s`'s clamp is bus safety (the past-`pad_vocab`
/// rows stage the s=0 pattern `i mod k` — every entry a chunk of slab 0, never past the
/// weight's region), and `idx ≥ vocab` must yield
/// the zero row (the producer maps the sentinel range to the SENTINEL RAMP — lanes naming
/// the transposed placement's unwritten zero tail `[hidden, hidden + hidden/64)`, word 0 =
/// `hidden`), with the loud host refusal at the readback unchanged —
/// both legs, `E-1c` note 1.
///
/// ⛔ THE TWO-CEILING LAW, STATED AT THE GATHERS IT GOVERNS: the slab gather's
/// entry count must clear the LIVE-ENTRY ceiling (`k ≤ CopyDims::ENTRIES_PER_OP` = 32,
/// the IBR stick cap — enforced at the raw door, whose wrap refusal is rung 8's) and the
/// PER-CORE CHARGE ceiling (`4 × one entry's bytes = 512·(hidden/k) ≤
/// [`VENDOR_LX_SCHED_BYTES`](crate::superdsc_opspec::VENDOR_LX_SCHED_BYTES) — dxp charges a
/// gathered op two double-buffered pairs at its minimum chunk candidate). The row gather
/// (leg 3) runs `hidden/64` one-stick entries — its own charge is `4 ×` one stick's `128`
/// B per core, far under the budget at every admitted hidden — and its entry count is the
/// THIRD ceiling, `hidden/64 ≤ CopyDims::ENTRIES_PER_OP` (refused by name below: a row
/// wider than one index stick cannot be named at all). The door's own `rows % page == 0`
/// check holds exactly (the entry count divides the hidden), and the payload's count is
/// checked against the geometry below.
pub fn embed_row_gather<T: crate::collective::Tp>(
    name: &str,
    k: &crate::ktir_node::KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // The payload's own stated entry count — the mint's one computation of it
    // (the same read chain_stage makes of `table_rows`): the door does NOT
    // re-derive the count from hidden (the divisor-window search is the mint's
    // law, and this leaf crate carries none of it); it reads the stated count
    // and refuses a geometry the count cannot name. The binding is `entries`,
    // never `k` — the node parameter is `k` (the door's node-as-`k` idiom), and
    // a same-named pattern field would shadow it.
    let entries = match k.program {
        crate::ktir_node::Program::EmbedRowGather { k: entries, .. } => entries,
        other => {
            return err(format!(
                "{name}: embed_row_gather rode a {other:?} — the door arm and the body disagree \
                 on the program kind"
            ));
        }
    };
    let (ins, out) = split_out(name, r, layout, 3)?;
    let (s_idx, l_idx, weight) = match ins.as_slice() {
        [s, l, w] => (s, l, w),
        _ => {
            return err(format!(
                "{name}: an embedding-row program states {} tensor input(s); the chained head's \
                 shape is exactly three (the slab index stick, the lane index stick, the weight)",
                ins.len()
            ));
        }
    };
    let stk = Fp16::ELEMS_PER_STICK;
    let ustk = crate::superdsc_opspec::Df::SenUint32.elems_per_stick();
    // ⭐⭐⭐ THE REQUEST WIDTH — the out's own row count, the one fact every leg
    // of this door cuts over. W = 1 is the solo decode rung (byte-identity:
    // every per-row base below degenerates to ZERO and every name to the
    // one-row spelling); W > 1 is the batched rung, where the mint states the
    // sticks per request and the legs run once per (row, stick).
    let width = out.v_rows.get();
    if width == 0 {
        return err(format!(
            "{name}: the row out t{} states [0, {}] — a chained head with no request rows",
            out.tid,
            out.v_cols.get()
        ));
    }
    // ⛔ THE IDX-STICK CLASS, THE SLAB INDEX: [W, 32] SENUINT32 — one u32 stick
    // PER REQUEST, the class `ChainStage`'s table gathers write and the host's
    // seed stages (row r's pattern in stick r). The LANE index is checked
    // beside the row gather's own law below: its class is [W·l_sticks, 32] —
    // one stick per op of the per-stick cut, every entry of every row named.
    if (s_idx.v_rows.get(), s_idx.v_cols.get()) != (width, ustk) {
        return err(format!(
            "{name}: the slab index t{} states [{}, {}] — the chained head reads the \
             u32 index-stick class, [{}, {ustk}] SENUINT32 (one stick per request: the pick's \
             decompose is patterned across the stick's lanes by the table gather that wrote it)",
            s_idx.tid,
            s_idx.v_rows.get(),
            s_idx.v_cols.get(),
            width
        ));
    }
    // ⭐ THE TIE'S OWN SHAPE, cross-checked the way the mint asserted it: the weight is
    // `[hidden, vocab]` and the rows out are `[W, hidden]` — the same hidden on both sides.
    let hidden = out.v_cols.get();
    let vocab = weight.v_cols.get();
    if out.v_cols.get() != weight.v_rows.get() {
        return err(format!(
            "{name}: the row out t{} states [{}, {}] against a weight t{} of [{}, {}] — the \
             chained head's rows are [width, hidden] with hidden = the weight's own row count \
             (the tied-embedding shape the mint asserted at insertion)",
            out.tid,
            out.v_rows.get(),
            out.v_cols.get(),
            weight.tid,
            weight.v_rows.get(),
            weight.v_cols.get()
        ));
    }
    // ⛔ THE STICK LAWS BOTH EXTENTS MUST CARRY: `vocab` a whole number of 64-element sticks
    // (the kernel slot's slab axis — a partial slab is an address), `hidden` a 64-multiple (the
    // transpose door's own law, restated here so the refusal names the chain and not only the
    // leg).
    if vocab == 0 || !vocab.is_multiple_of(stk) {
        return err(format!(
            "{name}: the weight t{} carries vocab {vocab}, not a whole multiple of the \
             {stk}-element fp16 stick — the kernel slot's slab axis is vocab/{stk}, and a \
             partial slab is an address",
            weight.tid
        ));
    }
    if hidden == 0 || !hidden.is_multiple_of(stk) {
        return err(format!(
            "{name}: hidden {hidden} is not a whole multiple of the {stk}-element fp16 stick — \
             the transpose leg [{hidden}, {stk}] → [{stk}, {hidden}] requires both extents \
             stick-aligned (the transpose door's own law)",
        ));
    }
    // WHOLE VIEWS, EVERY OPERAND: the gathers and the transpose name buffers, not windows —
    // the same whole-view law [`transpose`] states, applied to all four.
    for (x, role) in [
        (s_idx, "slab index"),
        (l_idx, "lane index"),
        (weight, "weight"),
        (&out, "row out"),
    ] {
        if x.c_start != 0 || x.c_len.get() != x.v_cols.get() {
            return err(format!(
                "{name}: the {role} t{} takes columns {}..{} of its [{}, {}] view — the chain's \
                 legs name whole buffers (the gather and transpose doors take a name and \
                 extents, no corner), so a stated window is refused rather than widened",
                x.tid,
                x.c_start,
                x.c_start + x.c_len.get(),
                x.v_rows.get(),
                x.v_cols.get()
            ));
        }
    }
    // ⛔ THE ENTRY-COUNT LAW, STATED AT THE SLAB GATHER IT GOVERNS: the payload's
    // `k` must DIVIDE the hidden (a partial page is an address — the same law the
    // stick checks above state), and the split it names must clear BOTH ceilings:
    // the LIVE-ENTRY ceiling — `k` entries against the 32-entry IBR stick cap
    // (`CopyDims::ENTRIES_PER_OP`), enforced at the raw door, whose wrap refusal
    // fires on any payload past it — and the PER-CORE CHARGE ceiling: dxp's
    // `allocAllMem` charges a gathered op `2 buffers × value-capacity + 2 buffers
    // × output-capacity` at its minimum chunk candidate, i.e. 4 × one entry's
    // bytes, against the vendor LX scheduler budget
    // ([`VENDOR_LX_SCHED_BYTES`](crate::superdsc_opspec::VENDOR_LX_SCHED_BYTES),
    // the frontend fence's complement). The mint's entry-count law answers the
    // smallest divisor that clears both at expansion; these checks are the door's
    // backstop, so a stale payload is a named refusal at bake — never the card's
    // `Expect valid chunk size that fits in LX`.
    if entries == 0 || hidden % entries != 0 {
        return err(format!(
            "{name}: the payload states {entries} slab entries against hidden {hidden} — the \
             entry count must DIVIDE the hidden (a partial page is an address); the mint's \
             entry-count law answers only divisors of the hidden"
        ));
    }
    let page = hidden / entries;
    let charge = 4 * u64::from(page) * u64::from(stk) * crate::superdsc_opspec::FP16_BYTES;
    if charge > crate::superdsc_opspec::VENDOR_LX_SCHED_BYTES {
        return err(format!(
            "{name}: the slab gather's {entries} entries of {page} positions each charge one \
             core {charge} B of LX (4 × one entry's {} B), over the vendor LX scheduler budget \
             (VENDOR_LX_SCHED_BYTES = {} B) — the mint's entry-count law answers the smallest \
             divisor that fits; a payload stating fewer entries is stale",
            charge / 4,
            crate::superdsc_opspec::VENDOR_LX_SCHED_BYTES
        ));
    }
    // ⭐⭐⭐⭐⭐ THE ROW GATHER'S OWN WIDTH — the entry-count law's THIRD check, now a
    // SHAPE law instead of a ceiling. Leg 3 runs `hidden/stk` ONE-STICK entries, one per
    // word of the lane index, and the IBR is loaded ONE 32-word stick at a time with each
    // core's read offset inside it taken MODULO that stick (rung 8's corruption law,
    // `CopyDims::ENTRIES_PER_OP`) — so the pass is ONE OP PER INDEX STICK, the KV fold's
    // own cut (`GatherScratch::copies`), and the lane index carries EVERY entry of EVERY
    // request: `[width·l_sticks, ustk]` — row r's `l_sticks` sticks, then row r+1's, so op
    // (r, b) reads its index at stick `r·l_sticks + b`. A `[width, ustk·l_sticks]`
    // spelling is stick-scattered on the device (the stick-scatter law: element (r, c)
    // lands at stick `(c/64)·width + r`), so row r's stick b would sit at flat stick
    // `b·width + r` — a different buffer than this door reads; one stick wide, row-major
    // and stick-major coincide and the address cannot be ambiguous. At l_sticks = 1 the
    // two spellings are identical. The MINT states the count; this is the door's
    // cross-check of the stated shape against the geometry it derives.
    let row_entries = hidden / stk;
    let cap = crate::sdsc_abstract::CopyDims::ENTRIES_PER_OP;
    let l_sticks = row_entries.div_ceil(cap);
    if (l_idx.v_rows.get(), l_idx.v_cols.get()) != (width * l_sticks, ustk) {
        return err(format!(
            "{name}: the lane index t{} states [{}, {}] — the row gather runs {row_entries} \
             one-stick entries per request against an IBR loaded {cap} words per stick, so the \
             lane index is [{}, {ustk}] SENUINT32: row r's {l_sticks} sticks then row r+1's, one \
             stick per op of the per-stick cut, every entry of every row named (the mint states \
             this count; a stale payload is refused here, never half-gathered on the card)",
            l_idx.tid,
            l_idx.v_rows.get(),
            l_idx.v_cols.get(),
            width * l_sticks
        ));
    }
    // ⭐ THE SCRATCH IDENTITIES, minted through the placement's own synth join — the same
    // one-call mint-and-register every door here takes (`syn` + `BundleLayout::synth`), so
    // `resolve_seg_base` recovers the identity by LOOKUP and the footprint is reserved up
    // front at the TRUE extents. ONE WIDENED LAYOUT, REQUEST-MAJOR, not per-request
    // scratch: the slab is `[W·hidden, stk]` (request r's block at rows
    // `[r·hidden, (r+1)·hidden)`), and the transposed placement is `[W·(stk + 1), hidden]`
    // — request r's window at rows `[r·(stk+1), (r+1)·(stk+1))`, each carrying ONE EXTRA
    // ROW for the sentinel: the real transpose writes exactly `[0, hidden)` of its window
    // (element `(out, y)` at stick `64·⌊y/64⌋ + out` tops out at `hidden − 1`), and the
    // leg-3 SENTINEL ramp names the unwritten zero tail `[hidden, hidden + hidden/stk)` —
    // `l_tab`'s past-`pad_vocab` mapping, never written by any op, the same bytes the old
    // flat read reached. At W = 1 these are the tip's own `[hidden, stk]` / `[stk+1, hidden]`.
    //
    // ⛔ THE TRANSPOSED PLACEMENT IS HELD, NOT SCRATCH. Its sentinel rows are bytes no op writes,
    // so it cannot lie in the scratch every session of a world runs its forwards out of — there,
    // the sentinel reads whatever the last forward of any session left, and a rank that does not
    // hold the token adds that into the all-reduce. Its id is a `HeldId`, which only
    // `BundleLayout::held` takes, and that door places it in the session's own `HELD_SEGMENT`.
    let out_id = crate::place::PlaceId::Act(out.tid);
    let slab_id = out_id.synth(crate::place::SynthRole::ChainSlab);
    let slabt_id = out_id.held(crate::place::HeldRole::ChainSlabT);
    let slab_name = crate::placement::syn(layout, slab_id);
    let slabt_name = slabt_id.to_string();
    if let Some(l) = layout {
        l.synth(slab_id, &[width * hidden, stk]);
        l.held(slabt_id, &[width * (stk + 1), hidden]);
    }
    // ⭐⭐⭐⭐⭐ THE LEG-4 ELISION — the row gather's request-major scratch IS the
    // `[W, hidden]` activation, byte for byte, exactly while
    // `row_major_is_stick_major(W, hidden)` holds (one row, or one stick's worth of
    // columns — nothing to interleave); the relayout leg exists exactly when it does
    // not. A WIDTH BRANCH IS NOT PERMITTED HERE: the elision is that derived layout
    // fact, never `if width == 1`. While it holds, leg 3 writes the OUT's own name;
    // when it does not, leg 3 writes the `[W, hidden]` ChainRow synth AT THE SCATTER
    // LAW (its stick-blocked residency, `GatherDest::Scatter`) and a pointwise-identity
    // memcpy carries it into the out's RowBlocked placement.
    let rows_coincide =
        crate::sdsc_abstract::row_major_is_stick_major(width as usize, hidden as usize);
    let rowg_dest_name = if rows_coincide {
        out.name()
    } else {
        let row_id = out_id.synth(crate::place::SynthRole::ChainRow);
        let row_name = crate::placement::syn(layout, row_id);
        if let Some(l) = layout {
            l.synth(row_id, &[width, hidden]);
        }
        row_name
    };
    // ── LEGS 1 AND 2, PER REQUEST ROW. Leg 1 (the slab gather): the payload's `k`
    // entries tile row r's `[hidden, 64]` slab patch — `page = hidden/k` positions per
    // entry, `skip_addr = page × out = (hidden/k) · 64` — and the s stick's pattern
    // word `q` (value `k·s + (q mod k)`) names entry `k·s + (q mod k)`: source offset
    // `(k·s+q)·(page·64) = s·(hidden·64) + q·(page·64)`, dest offset `q·(page·64)` —
    // the SAME BYTES AT THE SAME ADDRESSES the one-entry splat produced (the
    // FLAT-ADDRESS LAW; the k=1 degenerate is the one-row descriptor
    // byte-for-byte, `i mod 1 = 0`), at one entry's per-core LX charge instead of the
    // slab's. The run's `rows = hidden` is `k` entries by construction (the
    // entry-count law above). Row r's index is its OWN stick of the `[W, 32]` s
    // buffer (`EntryBase::of_scattered_row(r, W)` — flat stick r, ZERO at r = 0) and its
    // destination is its
    // own patch of the one widened slab (`DestEntry::of_entries(r·hidden)` — ZERO at
    // r = 0: the W=1 descriptors are byte-identical). Leg 2 (the transpose): the
    // per-request `_at` form, row r's windows at element bases `r·hidden·stk` (slab)
    // and `r·(stk+1)·hidden` (slabt) — both ZERO at r = 0.
    // ⭐⭐⭐ THE PER-REQUEST BASE of request r's window in the widened slabt — the ONE
    // spelling leg 2's transpose WRITES at and leg 3's row gather READS from, so the
    // write and the read cannot disagree. `(stk + 1)` rows of `hidden` elements: the
    // transpose's own window, sentinel row included. ZERO at r = 0, so the W = 1
    // descriptors stay byte-identical.
    //
    // ⛔ THE ROW GATHER'S SOURCE BASE IS THIS, NOT ZERO — the 3b-2 ruling's
    // expert-bank shape (`GatherRun::split`'s src_elems). The l-ramp's index values
    // are window-RELATIVE absolute sticks (`64·j + l`, max `hidden − 1` at l_sticks
    // = 1), so a run that reads slabt from element 0 at every r gathers REQUEST 0's
    // window for every row: W = 1 stays exact (r = 0, base 0) while every batched
    // rung hands request r ≥ 1 request 0's slab at row lᵣ — MEASURED on the card,
    // granite-3.1-2b fp8 b2, row 1's gathered bytes exactly the embedding row of
    // token `s₀·64 + l₁` at every step (row 0 exact, row 1 wrong, clean bake).
    const fn slabt_request_base(r: u32, stk: u32, hidden: u32) -> u32 {
        r * (stk + 1) * hidden
    }
    let mut legs: Vec<(String, crate::superdsc_opspec::OpSpec)> = Vec::new();
    let mut xposes: Vec<super::EmittedOp<T>> = Vec::with_capacity(width as usize);
    for r in 0..width {
        let slab_op = crate::ir::bridge::tiled_op_sdsc_op::gather_copy_opspec(
            &weight.name(),
            &slab_name,
            crate::superdsc_opspec::GatherIndex {
                name: s_idx.name(),
                entry_dim: crate::superdsc_opspec::KernelAxis::Batch,
                page: crate::superdsc_opspec::PageExtent::of_positions(page),
                per_position: None,
                // Row r's stick of the one-stick-wide `[width, ustk]` s buffer,
                // at the scatter law's own spelling (flat stick r; ZERO at
                // r = 0, the W=1 byte-identity).
                first_entry: crate::superdsc_opspec::EntryBase::of_scattered_row(r, width),
            },
            crate::sdsc_abstract::GatherCopySpec {
                rows: hidden,
                cols: stk,
                df: crate::superdsc_opspec::Df::Fp16,
                run: crate::superdsc_opspec::GatherRun::split(
                    // ⭐ IN ENTRIES, NOT ROWS: `DestEntry::of_entries` counts this
                    // gather's OWN entries (each `page × cols` elements), and row
                    // r's patch is `hidden·stk` elements = `entries` whole entries
                    // (an entry is `hidden/entries` rows) — so the base is
                    // `r·entries`, ZERO at r = 0 (the W=1 byte-identity). A
                    // `r·hidden` here is a 2^26-element offset that the raw door's
                    // window bound refuses at bake.
                    crate::superdsc_opspec::DestEntry::of_entries(r * entries),
                    0,
                ),
                dest: crate::sdsc_abstract::GatherDest::Scratch {
                    rows: width * hidden,
                    cols: stk,
                },
            },
        )
        .map_err(|m| Error {
            message: format!("{name}: the slab gather: {m}"),
        })?;
        let slab_leg = if width == 1 {
            format!("{name}_slabg")
        } else {
            format!("{name}_slabg{r}")
        };
        legs.push((slab_leg, slab_op));
        let xpose = super::try_assemble_restickify_transpose_2d_at(
            &format!("{name}_xpose"),
            out.v_cols,
            Extent::lit(stk),
            super::RestickifySide {
                h: &rb(&slab_name, width * hidden, stk),
                off: r * hidden * stk,
            },
            super::RestickifySide {
                h: &rb(&slabt_name, width * (stk + 1), hidden),
                off: slabt_request_base(r, stk, hidden),
            },
            sym_id_base,
            layout,
        )
        .map_err(|message| Error {
            message: format!("{name}: the slab transpose: {message}"),
        })?;
        xposes.push(xpose);
    }
    // ── LEG 3: the row gather, ONE OP PER (REQUEST, INDEX STICK) — the cut. `hidden/stk`
    // ONE-STICK entries per request: the l index's ramp word `j` (value
    // `64·(j mod entries) + l`, the seed and table laws' own spelling — the words
    // continue the SAME ramp between the ops of the cut, never wrapping there) names
    // the SOURCE STICK of the transposed row's `j`-th sub-row — the restickify writes
    // row `l`'s elements at sticks `{64·j + l}` (its slab-major output law), so entry
    // `j` reads exactly stick `64·j + l` (`skip_addr = page × out = 64` elements, one
    // stick) and lands it as dest stick `j·W + r` of the ChainRow's scatter at the
    // non-coincident widths (`j` of the request's own `[1, hidden]` row at W = 1, where
    // the elision writes the OUT directly). A FLAT
    // entry — the old one-entry read, `page = hidden/stk` — walks the `hidden/stk`
    // consecutive sticks `[l·(hidden/stk), …)`, a patch of raw weight bytes, not the
    // row. The per-core charge is 4 × one stick's bytes = 512 B, far under the vendor
    // budget at every admitted hidden — only the slab gather splits.
    //
    // ⛔ WHY `l_sticks` OPS AND NOT ONE WIDER OP: the IBR is loaded ONE 32-word stick at
    // a time and each core's read offset inside it is taken MODULO that stick (rung 8's
    // law, the same one the raw door's cap refusal states), so entries past the first 32
    // of one op WRAP — another core's pages gathered with a clean bake. The KV fold's own
    // remedy (`GatherScratch::copies`), verbatim: op `(r, b)` runs
    // `min(cap, row_entries − cap·b)` entries, reads the index at
    // `EntryBase::of_scattered_row(r·l_sticks + b, width·l_sticks)` (row r's stick b of the
    // one-stick-wide lane buffer, at the scatter law's own spelling) and lands at the DEST's
    // OWN LAW — `DestEntry::of_entries(r·row_entries + cap·b)` at coincidence (the OUT, entries
    // consecutive), `DestEntry::of_entries(cap·b·W + r)` at the ChainRow's scatter — the
    // dest entry and the index base in the WINDOW-GRANULAR LOCKSTEP, stated at both
    // sites rather than derived so their agreement is visible. The index VALUES carry no
    // source base — they are sticks RELATIVE TO THE REQUEST'S OWN slabt window, and the
    // run's `src_elems` carries that window's base (`slabt_request_base`, the one
    // spelling leg 2 wrote it at) — and a short tail (a partial last stick, the 65th
    // entry of a 4160 hidden) spends part of its last loaded stick, the vendor's own
    // gather tests' shape.
    for r in 0..width {
        for b in 0..l_sticks {
            let first_entry = b * cap;
            let rows = row_entries.saturating_sub(first_entry).min(cap);
            let leg_name = if width == 1 && l_sticks == 1 {
                format!("{name}_rowg")
            } else if width == 1 {
                format!("{name}_rowg{b}")
            } else {
                format!("{name}_rowg{r}x{b}")
            };
            legs.push((
                leg_name,
                crate::ir::bridge::tiled_op_sdsc_op::gather_copy_opspec(
                    &slabt_name,
                    &rowg_dest_name,
                    crate::superdsc_opspec::GatherIndex {
                        name: l_idx.name(),
                        entry_dim: crate::superdsc_opspec::KernelAxis::Batch,
                        page: crate::superdsc_opspec::PageExtent::of_positions(1),
                        per_position: None,
                        // Row (r, b)'s stick of the one-stick-wide
                        // `[width·l_sticks, ustk]` lane buffer, at the scatter
                        // law's own spelling (flat stick r·l_sticks + b).
                        first_entry: crate::superdsc_opspec::EntryBase::of_scattered_row(
                            r * l_sticks + b,
                            width * l_sticks,
                        ),
                    },
                    crate::sdsc_abstract::GatherCopySpec {
                        rows,
                        cols: stk,
                        df: crate::superdsc_opspec::Df::Fp16,
                        // ⭐ THE SOURCE BASE IS THE REQUEST'S OWN SLABT WINDOW —
                        // the same `slabt_request_base` leg 2's transpose wrote
                        // the window at, so the read cannot name a window the
                        // write did not fill. ZERO at r = 0 (the W = 1
                        // byte-identity); at r ≥ 1 the l-ramp's window-relative
                        // sticks resolve inside request r's own window.
                        run: crate::superdsc_opspec::GatherRun::split(
                            // ⭐ THE DEST ENTRY, IN THE DEST'S OWN LAW. At coincidence
                            // (`rows_coincide` — the elision, W=1 and one-stick rows) the
                            // destination is the OUT itself, entries consecutive: `r·row_entries
                            // + first_entry`, ZERO at r=0 (the W=1 byte-identity). Otherwise the
                            // destination is the ChainRow's SCATTER — entry `j` of request `r`
                            // at stick `j·W + r` — so the run's first entry `first_entry` of
                            // request `r` is `first_entry·W + r`, also ZERO at r=0 with W=1
                            // (`first_entry·1 + 0 = first_entry`, the SAME descriptor the
                            // elision's own arm takes — but the elision already took r=0 out of
                            // this arm, so the W=1 emission never reaches it).
                            crate::superdsc_opspec::DestEntry::of_entries(if rows_coincide {
                                r * row_entries + first_entry
                            } else {
                                first_entry * width + r
                            }),
                            slabt_request_base(r, stk, hidden),
                        ),
                        dest: if rows_coincide {
                            crate::sdsc_abstract::GatherDest::Scratch {
                                rows: width * hidden,
                                cols: stk,
                            }
                        } else {
                            // ⭐⭐⭐ THE SCATTER-LAW DESTINATION — the `[W, hidden]` ChainRow at
                            // its own stick-blocked residency: entry `j` of request `r` lands at
                            // element `(j·W + r)·lanes`, the SAME bytes
                            // `StickLayout::row_blocked(W, hidden)` places, which is why leg 4
                            // reads the buffer under that layout and the body behind it needs no
                            // relayout of its own. The row pitch `W·lanes` rides the OUTPUT
                            // ARG's physical `y` extent (the scatter view), never a stride
                            // literal — see `GatherDest::Scatter` and the mint it takes.
                            crate::sdsc_abstract::GatherDest::Scatter {
                                rows: width,
                                cols: hidden,
                            }
                        },
                    },
                )
                .map_err(|m| Error {
                    message: format!("{name}: the row gather: {m}"),
                })?,
            ));
        }
    }
    // ⭐⭐⭐ LEG 4 — THE MEMCPY, exactly when the layouts do NOT coincide (the elision's own
    // derived fact, never a width branch): a POINTWISE IDENTITY through the existing `pw1`
    // door (the C1 ruling — zero new emitter surface), the ChainRow's OWN RowBlocked handle in
    // (the scatter IS `StickLayout::row_blocked(W, hidden)`'s bytes — leg 3 wrote them at that
    // law, so the copy presents both sides under the same walk), the OUT's own RowBlocked
    // handle out: the homogeneous stick-major copy. While they coincide this leg mints NOTHING
    // and leg 3 wrote the out's name directly — the W=1 (and one-stick-wide) byte-identity
    // claim rides that elision.
    let relayout: Option<super::EmittedOp<T>> = if rows_coincide {
        None
    } else {
        Some(super::pw1(
            &format!("{name}_rowflat"),
            "identity",
            crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(width)),
            crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(hidden)),
            super::In::full(&rb(&rowg_dest_name, width, hidden)),
            &rb(&out.name(), width, hidden),
            sym_id_base,
            layout,
        )?)
    };
    // ── THE EMISSION, in chain order: per request the slab gather then the transpose
    // (the transpose reads what the gather wrote), then the row gather's ops (request
    // major, op b after op b−1, the cut's own row order), then the relayout if it
    // exists. Each gather goes out through `emit_sdsc_tiled` — the same emission every
    // `gather_copy_opspec` caller takes (the fold's and the tests'), so the descriptor
    // the card sees is the same construction the MoE slab copy and the KV fold already
    // proved. The leg names SAY THE CUT OUT LOUD (the KV fold's own law): the W=1
    // spellings are byte-for-byte the one-row door's.
    let mut ops = Vec::with_capacity(legs.len() + xposes.len() + usize::from(!rows_coincide));
    for (i, (leg_name, op)) in legs.into_iter().enumerate() {
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        ops.push(
            super::emit_sdsc_tiled(&leg_name, &op, &folds, sym_id_base, layout).map_err(|e| {
                Error {
                    message: format!("{name}: {leg_name}: {e}"),
                }
            })?,
        );
        // The transpose for request `i` follows its slab gather — at W = 1 this
        // is the one-row door's `ops.insert(1, xpose)` order exactly.
        if (i as u32) < width {
            ops.push(xposes[i].clone());
        }
    }
    if let Some(relayout) = relayout {
        ops.push(relayout);
    }
    Ok(ops)
}

/// ⭐⭐⭐⭐⭐ THE CHAINED HEAD'S PICK DECOMPOSE (#603) — the pick staged into the persistent
/// s/l placements as THREE one-entry u32 table gathers, the ruled shape. See
/// [`crate::ktir_node::Program::ChainStage`] for the decompose's arithmetic (why tables and
/// not fp16 compute; why one level and not two) and the sentinel laws.
///
/// THE THREE LEGS, each the SAME copy door [`embed_row_gather`]'s gathers takes
/// (`gather_copy_opspec`, ONE entry, the index the pick's own stick):
///
/// 1. **THE S GATHER, PERSISTENT** — `stab[pick] → s_stick`: the destination is the
///    persistent s placement's OWN NAME (the KV-pool law — a placement the device owns
///    across steps; the gather destination is the one u32 carrier the doors provide).
///    `page` = one 32-lane u32 stick, `skip_addr` = one s-table row.
/// 2. **THE S GATHER, FRESH** — the same table, the same index, onto the node's own output
///    region: the s-value stick the host reference states, so the two ends agree on what
///    the node produced.
/// 3. **THE L GATHER, PERSISTENT** — `ltab[pick] → l_stick`: the l placement's own name,
///    ONE entry at the ROW'S OWN WIDTH — the l table's rows are WHOLE l indices
///    (`[table_rows, ustk·l_sticks]`, one full multi-stick index per answerable pick), so
///    the gather runs `l_sticks` one-stick sub-rows under `page = l_sticks` and
///    `skip_addr` = one FULL l-table row, landing the whole index in one op.
///
/// ⭐ THE TABLES ARE ORDINARY GRAPH SOURCES — the argmax nine's own idiom: the mint inserts
/// `stab`/`ltab` below the `SourceBinding` layer and the worker stages their bytes ONCE at
/// load through the load-const registry (the `ChainStageTable` kind names the one shared
/// table derivation), never a per-step push, never a second staging of the matrix. The door
/// cross-checks each table's stated extent against the payload's own `table_rows` — stated
/// ONCE at the mint, which is the only site that computes it — so a mismatched pair cannot
/// gather past the staged bytes, and the door never re-derives the extent from `pad_vocab`
/// (a leaf crate carries no sentinel arithmetic). Their cost is the decompose's own:
/// ~67.6 MB per table at `pad_vocab` 524288, ~135 MB for the pair — named at the mint's
/// emission, not hidden here.
///
/// ⛔ THE ONE-ENTRY LAW, STATED AT EACH GATHER: `rows / page == 1` — one live entry against
/// the 32-entry IBR stick cap. The s destinations are exactly one u32 stick (the
/// full-window law, `[1, 32]`); the l destination is the l index's OWN width
/// `[l_sticks, 32]` — one whole multi-stick index, the pair law below tying the table's
/// row width to it — and its gather's ONE entry covers all of it (`page = l_sticks`
/// sub-rows). The s side never widens: `k ≤ 32` always, one stick names every slab entry.
pub fn chain_stage<T: crate::collective::Tp>(
    name: &str,
    k: &crate::ktir_node::KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // The payload's own stated table extent — the mint's one computation of
    // it. The door does NOT know `pad_vocab` (the group law that makes the
    // extent safe is asserted at the mint, where `pad_vocab` lives; this
    // leaf crate re-derives nothing).
    let table_rows = match k.program {
        crate::ktir_node::Program::ChainStage { table_rows, .. } => table_rows,
        other => {
            return err(format!(
                "{name}: chain_stage rode a {other:?} — the door arm and the body disagree on \
                 the program kind"
            ));
        }
    };
    let (ins, out) = split_out(name, r, layout, 5)?;
    let (pick, s_stick, l_stick, s_tab, l_tab) = match ins.as_slice() {
        [p, s, l, st, lt] => (p, s, l, st, lt),
        _ => {
            return err(format!(
                "{name}: a chain-stage program states {} tensor input(s); the chained head's \
                 producer shape is exactly five (the pick stick, the persistent s stick, the \
                 persistent l stick, the s decompose table, the l decompose table)",
                ins.len()
            ));
        }
    };
    let ustk = crate::superdsc_opspec::Df::SenUint32.elems_per_stick();
    // ⭐⭐⭐ THE REQUEST WIDTH — the pick's own row count, the one fact this
    // door's gathers cut over (W = 1 is the solo rung: every per-row base
    // below degenerates to ZERO and every name to the one-row spelling,
    // byte-identical to the tip's descriptors).
    let width = pick.v_rows.get();
    if width == 0 {
        return err(format!(
            "{name}: the pick stick t{} states [0, {}] — a chain stage with no request rows",
            pick.tid,
            pick.v_cols.get()
        ));
    }
    // ⛔ THE PICK-STICK CLASS: [W, 64] — the sampler idx stick's own shape (i32
    // lanes, every lane of row r equal to pick_r, the value below 2^24 so the
    // u32 read is the same number). Each gather spends ONE entry of row r's
    // first u32 stick — flat stick `r` under the scatter law (a `[rows, cols]`
    // device tensor lays element `(r, c)` at stick `(c/32)·width + r`, so row
    // r's first stick is `r` and its second `width + r`; a 64-word row is never
    // contiguous), reached through `EntryBase::of_scattered_row` below.
    if pick.v_cols.get() != 64 {
        return err(format!(
            "{name}: the pick stick t{} states [{}, {}] — the chain stage reads the sampler \
             idx-stick class, [width, 64] (one live entry per row; the pick is splatted across \
             the stick's lanes by the kernel that wrote it)",
            pick.tid,
            pick.v_rows.get(),
            pick.v_cols.get()
        ));
    }
    // ⛔ THE U32-STICK CLASS, THE S DESTINATIONS: [W, 32] SENUINT32 — the
    // full-window law's own shape at the request width (a staged table's
    // gathered destination is exactly one stick of its format per request,
    // and a u32 stick is 32 lanes).
    for (x, role) in [(s_stick, "persistent s stick"), (&out, "s-value output")] {
        if (x.v_rows.get(), x.v_cols.get()) != (width, ustk) {
            return err(format!(
                "{name}: the {role} t{} states [{}, {}] — the chain stage writes the \
                 u32 index-stick class, [{}, {ustk}] SENUINT32 (one whole stick per request, \
                 the gather destination's full-window law)",
                x.tid,
                x.v_rows.get(),
                x.v_cols.get(),
                width
            ));
        }
    }
    // ⛔ THE L DESTINATION'S OWN CLASS: whole u32 sticks, one per op of the row
    // gather's per-stick cut, row r's l_sticks then row r+1's — read off the
    // operand the mint stated (`[W·l_sticks, 32]`; this door knows no `hidden`
    // and re-derives nothing). The PAIR LAW below ties the l table's row width
    // to it, and the row-gather door cross-checks the same placement against
    // the hidden it derives — two doors, one stated fact, no second derivation.
    if l_stick.v_cols.get() != ustk
        || l_stick.v_rows.get() == 0
        || l_stick.v_rows.get() % width != 0
    {
        return err(format!(
            "{name}: the persistent l stick t{} states [{}, {}] — the chain stage writes \
             the l index's OWN width, [width·l_sticks, {ustk}] SENUINT32 (whole u32 sticks, \
             row r's l_sticks then row r+1's, one per op of the row gather's per-stick cut)",
            l_stick.tid,
            l_stick.v_rows.get(),
            l_stick.v_cols.get()
        ));
    }
    let l_n = l_stick.v_rows.get() / width;
    // ⛔ THE TABLE OPERANDS' OWN EXTENT — the extent the PAYLOAD states (the mint's one
    // computation, the sentinel's row included), cross-checked against the tables the
    // graph actually carries so a mismatched pair (a table staged at another model's
    // vocab, a truncated splice) cannot gather past the staged bytes. The s table is
    // `[table_rows, 32]` — one splatted row per answerable pick; the l table is
    // `[table_rows, 32·l_sticks]` — one WHOLE l index per pick, the pair law stated as
    // the extent itself so the table and the placement it fills cannot drift. The door
    // checks the stated extents and NOTHING else: the arithmetic that derives them is
    // the mint's, asserted there, never re-stated here.
    if (s_tab.v_rows.get(), s_tab.v_cols.get()) != (table_rows, ustk) {
        return err(format!(
            "{name}: the s decompose table t{} states [{}, {}] — the chained head reads \
             [{table_rows}, {ustk}] SENUINT32, the payload's own stated extent (one \
             splatted row per answerable pick)",
            s_tab.tid,
            s_tab.v_rows.get(),
            s_tab.v_cols.get()
        ));
    }
    if (l_tab.v_rows.get(), l_tab.v_cols.get()) != (table_rows, l_n * ustk) {
        return err(format!(
            "{name}: the l decompose table t{} states [{}, {}] — the chained head reads \
             [{table_rows}, {}] SENUINT32, the payload's own stated extent PAIRED to the l \
             stick's own per-request [{l_n}, {ustk}] (one WHOLE l index per answerable pick — \
             the pair law, so the table's rows and the placement they fill cannot drift)",
            l_tab.tid,
            l_tab.v_rows.get(),
            l_tab.v_cols.get(),
            l_n * ustk
        ));
    }
    // WHOLE VIEWS, EVERY OPERAND: the gathers name buffers, not windows.
    for (x, role) in [
        (pick, "pick stick"),
        (s_stick, "persistent s stick"),
        (l_stick, "persistent l stick"),
        (s_tab, "s decompose table"),
        (l_tab, "l decompose table"),
        (&out, "s-value output"),
    ] {
        if x.c_start != 0 || x.c_len.get() != x.v_cols.get() {
            return err(format!(
                "{name}: the {role} t{} takes columns {}..{} of its [{}, {}] view — the \
                 chain's legs name whole buffers (the gather doors take a name and extents, \
                 no corner), so a stated window is refused rather than widened",
                x.tid,
                x.c_start,
                x.c_start + x.c_len.get(),
                x.v_rows.get(),
                x.v_cols.get()
            ));
        }
    }
    // ── THE GATHERS, PER REQUEST ROW. The s legs are ONE entry each per row:
    // `page = of_positions(1)` (one u32 stick per page, `skip_addr` = one
    // s-table row per index step), `rows = 1`, `cols = ustk` — the u32
    // one-stick law — and the index is the pick's own name at row r's first
    // u32 stick (`EntryBase::of_scattered_row(r, width)` — flat stick r under
    // the scatter law; ZERO at r = 0),
    // landing at `DestEntry::of_entries(r)` of the `[width, ustk]` destination
    // (ZERO at r = 0: the W=1 descriptors are byte-identical). The tables are
    // the graph's own sources, named by their regions. The l leg is ONE entry
    // at the ROW'S OWN WIDTH per request: the l table's row `t` is pick `t`'s
    // WHOLE l index (`l_n` one-stick sub-rows), so the gather runs `rows =
    // l_n` sub-rows under `page = l_n` — still ONE entry per request
    // (`rows / page == 1`, the one-entry law restated at the row's own
    // width), `skip_addr` = one FULL l-table row per index step, `entry_elems
    // = l_n·ustk` = the whole index — landing it at
    // `DestEntry::of_entries(r·l_n)` of the persistent `[width·l_n, ustk]`
    // placement, the full-window law at the placement's own extents. The s
    // side never needs the width: `k ≤ 32` always, one stick names every slab
    // entry.
    let mut ops = Vec::with_capacity(3 * width as usize);
    let s_name = s_stick.name();
    let stab_name = s_tab.name();
    let out_name = out.name();
    let ltab_name = l_tab.name();
    let lname = l_stick.name();
    for r in 0..width {
        // ⭐ ROW r'S PICK, AT THE SCATTER LAW'S OWN SPELLING — the pick stick is a
        // `[width, 64]` i32 tensor, and a `[rows, cols]` device tensor is
        // STICK-SCATTERED: element `(r, c)` lands at stick `(c/32)·width + r`, so
        // row r's FIRST u32 stick is flat stick `r` and its second sits at
        // `width + r` — a 64-word row is never contiguous on the device. The old
        // `of_sticks(2·r)` assumed row-major-contiguous rows: at width 1 the two
        // spellings coincide (2r = r = 0), and at every wider width row 1 read
        // ROW 0's lanes 32..63 — which hold pick_0 (the sampler splats the pick
        // across all 64 lanes), so both rows staged row 0's decompose with a
        // clean bake. `of_scattered_row` takes the row and the tensor's own row
        // count, so the row-major stride cannot be expressed.
        let pick_base = crate::superdsc_opspec::EntryBase::of_scattered_row(r, width);
        let s_table_gather = |table: &str, dest: &str| {
            crate::ir::bridge::tiled_op_sdsc_op::gather_copy_opspec(
                table,
                dest,
                crate::superdsc_opspec::GatherIndex {
                    name: pick.name(),
                    entry_dim: crate::superdsc_opspec::KernelAxis::Batch,
                    page: crate::superdsc_opspec::PageExtent::of_positions(1),
                    per_position: None,
                    first_entry: pick_base,
                },
                crate::sdsc_abstract::GatherCopySpec {
                    rows: 1,
                    cols: ustk,
                    df: crate::superdsc_opspec::Df::SenUint32,
                    run: crate::superdsc_opspec::GatherRun::split(
                        crate::superdsc_opspec::DestEntry::of_entries(r),
                        0,
                    ),
                    dest: crate::sdsc_abstract::GatherDest::Scratch {
                        rows: width,
                        cols: ustk,
                    },
                },
            )
        };
        let l_table_gather = crate::ir::bridge::tiled_op_sdsc_op::gather_copy_opspec(
            ltab_name.as_str(),
            lname.as_str(),
            crate::superdsc_opspec::GatherIndex {
                name: pick.name(),
                entry_dim: crate::superdsc_opspec::KernelAxis::Batch,
                page: crate::superdsc_opspec::PageExtent::of_positions(l_n),
                per_position: None,
                first_entry: pick_base,
            },
            crate::sdsc_abstract::GatherCopySpec {
                rows: l_n,
                cols: ustk,
                df: crate::superdsc_opspec::Df::SenUint32,
                run: crate::superdsc_opspec::GatherRun::split(
                    // ⭐ IN ENTRIES, NOT ROWS: this gather's entry is `l_n` whole
                    // u32 sticks (`page × cols` elements), and row r's l block is
                    // exactly one entry — so the base is `r`, ZERO at r = 0 (the
                    // W=1 byte-identity). The ELEMENT base of row r's block is
                    // `r·l_n·ustk`; the entry count and the element offset advance
                    // together at `l_n·ustk` per step, never one-for-one.
                    crate::superdsc_opspec::DestEntry::of_entries(r),
                    0,
                ),
                dest: crate::sdsc_abstract::GatherDest::Scratch {
                    rows: width * l_n,
                    cols: ustk,
                },
            },
        );
        // The leg names SAY THE ROW out loud at W > 1 (the KV fold's own
        // law); at W = 1 they are the one-row door's byte-for-byte.
        let (sg, so, lg) = if width == 1 {
            (
                format!("{name}_sg"),
                format!("{name}_so"),
                format!("{name}_lg"),
            )
        } else {
            (
                format!("{name}_sg{r}"),
                format!("{name}_so{r}"),
                format!("{name}_lg{r}"),
            )
        };
        for (leg_name, op) in [
            (sg, s_table_gather(stab_name.as_str(), s_name.as_str())),
            (so, s_table_gather(stab_name.as_str(), out_name.as_str())),
            (lg, l_table_gather),
        ] {
            let op = op.map_err(|m| Error {
                message: format!("{name}: {leg_name}: {m}"),
            })?;
            let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
            ops.push(
                super::emit_sdsc_tiled(&leg_name, &op, &folds, sym_id_base, layout).map_err(
                    |e| Error {
                        message: format!("{name}: {leg_name}: {e}"),
                    },
                )?,
            );
        }
    }
    Ok(ops)
}

/// A program's TENSOR inputs (in parameter order) and its output.
///
/// ⛔ THE OUTPUT IS THE ONE A `ktdp.store` WRITES, and the model constants are the parameters at a
/// reserved ScalarMul-scale tid. Neither is a position: parameters are minted in first-use order, so
/// a constant first read after the output's view sits behind it.
pub fn split_out(
    name: &str,
    r: &[Region],
    layout: Option<&BundleLayout>,
    arity: usize,
) -> Result<(Vec<Region>, Region), Error> {
    split_out_excluding(name, r, layout, arity, &[])
}

/// [`split_out`] WITH THE INDEX PARAMETERS LEFT OUT — the door a gathering program needs.
///
/// ⛔ IT IS NOT A LOOSENED ARITY. A gather's index vector is a parameter and a tensor, and the counting
/// here treats every non-output parameter as one of the op's compute inputs — which is exact for every
/// affinely-addressed program and WRONG for a gathering one by precisely one operand. Triton's
/// `embedding_fwd` is the measured case: `desc_ids`, `desc_table`, `desc_o`, one `arith.mulf`, and so
/// "2 tensor input(s) for an op that reads 1" — a true statement about the parameter list and a false
/// one about the op. The index is an ADDRESSING operand (`computeOp_.indirectAccessIndexLabeledDs`,
/// never `inputLabeledDs`), so it is excluded HERE and re-attached by
/// [`OpSpec::attach_indirect_index`](crate::superdsc_opspec::OpSpec::attach_indirect_index) at the
/// position the descriptor needs. The arity a body states is unchanged, which is the point: the count
/// still has to be right.
///
/// `skip_tids` comes from [`gather_of`], i.e. from the program, never from a caller's assumption about
/// which parameter is an index.
///
/// ⛔ EVERY OPERAND THESE BODIES EMIT IS BASE-ADDRESSED, so a stated row corner cannot ride one
/// ([`base_addressed`]'s own argument). The windowed pointwise arm is the one emitter that CAN place a
/// row corner, and it splits through [`split_regions`] directly — this guard is what keeps every other
/// body from silently reading row 0 of a cornered operand.
pub fn split_out_excluding(
    name: &str,
    r: &[Region],
    layout: Option<&BundleLayout>,
    arity: usize,
    skip_tids: &[u32],
) -> Result<(Vec<Region>, Region), Error> {
    let (ins, out) = split_regions(name, r, layout, arity, skip_tids)?;
    base_addressed(name, &out, "output")?;
    for (i, x) in ins.iter().enumerate() {
        base_addressed(name, x, &format!("input {i}"))?;
    }
    Ok((ins, out))
}

/// [`split_out_excluding`]'s SPLIT — the is_out/scale/skip filter and the arity check, with NO
/// addressing guard. The door the windowed pointwise arm needs: its operands carry row corners the
/// per-operand window emission places, so which operands are inputs is a fact about the parameter
/// list, not about how any one body addresses them.
pub(crate) fn split_regions(
    name: &str,
    r: &[Region],
    layout: Option<&BundleLayout>,
    arity: usize,
    skip_tids: &[u32],
) -> Result<(Vec<Region>, Region), Error> {
    let outs: Vec<Region> = r.iter().copied().filter(|x| x.is_out).collect();
    let [out] = outs[..] else {
        return err(format!(
            "{name}: {} parameter(s) written by a `ktdp.store` — a node writes exactly one",
            outs.len()
        ));
    };
    let ins: Vec<Region> = r
        .iter()
        .copied()
        .filter(|x| {
            !x.is_out && scale_idx_of(layout, x.tid).is_none() && !skip_tids.contains(&x.tid)
        })
        .collect();
    if ins.len() != arity {
        return err(format!(
            "{name}: {} tensor input(s) for an op that reads {arity}",
            ins.len()
        ));
    }
    Ok((ins, out))
}

/// The consumer door for `Program::Elementwise` — the op table, and the extent guard that used to be
/// absent. Every operand shape below is a SHAPE THE PRODUCER ACTUALLY BUILDS, cited to it.
#[cfg(test)]
mod elementwise_tests {
    use super::*;
    use crate::superdsc_opspec::Scale;
    use crate::wire::Dim;
    use crate::work::EwDivision;

    /// One whole-buffer operand: the view IS the window, and the store windows tile it — the shape
    /// `regions()` reports for a parameter whose `construct_access_tile` takes all of its view.
    pub(super) fn reg(tid: u32, rows: u32, cols: u32, is_out: bool) -> Region {
        Region {
            tid,
            v_rows: crate::extent::Extent::lit(rows),
            v_cols: crate::extent::Extent::lit(cols),
            r_start: 0,
            c_start: 0,
            r_len: crate::extent::Extent::lit(rows),
            c_len: crate::extent::Extent::lit(cols),
            r_cover: (0, rows),
            c_cover: (0, cols),
            is_out,
            elem: ktir_core::dtypes::DType::F16,
            band: None,
        }
    }

    /// A row-split tile: the window `[r_start, r_start+r_len)` of a taller `[v_rows, ·]` view,
    /// the view itself as the cover — the fold LEADER's load shape (the family's proven hull as
    /// evidence), and the cover every parameter tile carried before #1112's own-window law
    /// (`whole_function`'s `at_own_extent`) stated a tile's extent as its own window. The
    /// gelu longhand's head block `[0,42)` and tail `[42,64)` of one `[64, ·]` parameter are
    /// the measured shapes.
    fn split(tid: u32, v_rows: u32, r_start: u32, r_len: u32, cols: u32) -> Region {
        Region {
            tid,
            v_rows: crate::extent::Extent::lit(v_rows),
            v_cols: crate::extent::Extent::lit(cols),
            r_start,
            c_start: 0,
            r_len: crate::extent::Extent::lit(r_len),
            c_len: crate::extent::Extent::lit(cols),
            r_cover: (0, v_rows),
            c_cover: (0, cols),
            is_out: false,
            elem: ktir_core::dtypes::DType::F16,
            band: None,
        }
    }

    /// A binary node's parameter list in producer order: `[in0, in1, out]`.
    fn node(a: Region, b: Region, o: Region) -> Vec<Region> {
        vec![a, b, o]
    }

    // ── (ii) REFUSAL + A CONTROL THAT STILL LOWERS ────────────────────────────────────────────

    /// ⛔ THE SHAPE THAT MOTIVATED THE GUARD, AND IT IS LIVE. `SubOp::Elementwise(EwKind::BiasAdd)`
    /// lowers to this `add`, and its bias is rank-1 `[D]` (`crates/compiler/macros/src/shape.rs`,
    /// `sig_bias_add`); `BiasAdd` is ABSENT from `lower_region`'s `elementwise` column-tiling list
    /// (`crates/compiler/subtile/src/subtile_ir.rs`), so its operands are taken WHOLE — a
    /// `[1, D]` region against a `[m, D]` output. The emitter gave it the output's dims and said
    /// nothing.
    #[test]
    fn a_row_broadcast_operand_is_refused_by_name() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 1, 128, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        // `EmittedOp` is not `Debug`, so `expect_err` is unavailable — bind the refusal directly.
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "add_s3",
            Elementwise::Add,
            &r,
            &[],
            &mut sym,
            None,
        ) else {
            panic!("a [1,128] operand under a [4,128] output cannot be addressed here");
        };
        assert!(e.message.contains("t6"), "names the operand: {}", e.message);
        assert!(
            e.message.contains("`[1, 128]`") && e.message.contains("`[4, 128]`"),
            "states BOTH extents: {}",
            e.message
        );
        assert!(
            e.message.contains("device_dims"),
            "states WHY — one device_dims for every operand: {}",
            e.message
        );
    }

    /// THE CONTROL: identical extents on every operand, and it still lowers to exactly one op. If
    /// this ever fails, the guard has stopped being a guard and become a refusal of the ordinary
    /// case.
    #[test]
    fn matching_extents_still_lower_to_one_op() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 128, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "add_s3",
            Elementwise::Add,
            &r,
            &[],
            &mut sym,
            None,
        )
        .expect("agreeing extents are the ordinary case");
        assert_eq!(ops.len(), 1, "one pointwise op, not a decomposition");
    }

    /// NEGATIVE CONTROL: a DIFFERENT mismatch — the per-row `[m, 1]` scalar, which is the LayerNorm
    /// mean-centering operand (`EwKind::Sub`'s own doc in `subtile_ir.rs`) — STILL refuses. Admitting
    /// `Sub` to the op table did not admit its broadcast: the reference evaluator genuinely
    /// broadcasts `bc == 1`, and this seeded path still cannot state it.
    #[test]
    fn a_per_row_scalar_operand_is_still_refused() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 1, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[],
            &mut sym,
            None,
        ) else {
            panic!("a [4,1] per-row scalar is a broadcast this path cannot state");
        };
        assert!(e.message.contains("t6"), "names the operand: {}", e.message);
        assert!(
            e.message.contains("In::col"),
            "points at the builder that CAN state it: {}",
            e.message
        );
    }

    /// A UNARY's single input is guarded too — the builder hands it the output's dims just the same.
    #[test]
    fn a_unary_input_of_the_wrong_extent_is_refused() {
        let r = vec![reg(5, 1, 128, false), reg(7, 4, 128, true)];
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "silu_s3",
            Elementwise::Silu,
            &r,
            &[],
            &mut sym,
            None,
        ) else {
            panic!("a unary's input extent must match its output too");
        };
        assert!(e.message.contains("t5"), "names the operand: {}", e.message);
    }

    /// ⭐ THE UNLOCK: a NON-broadcasting subtract — both operands at the output's extent — now
    /// lowers, where the blanket `Elementwise::Sub` refusal used to reject it. Its descriptor name
    /// is `sub_o*`, so `OpFunc::Subtract` is what the bake sees.
    #[test]
    fn a_non_broadcasting_sub_now_lowers() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 128, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[],
            &mut sym,
            None,
        )
        .expect("a same-extent subtract is structurally an add");
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].op_name, "sub_o7");
    }

    // ── THE BROADCAST ARM, AND EVERY REFUSAL AROUND IT ────────────────────────────────────────
    //
    // ⭐⭐⭐ THE SOFTMAX IS WHY THIS ARM EXISTS. `decoder_layer_one_flat`'s `Elementwise(Sub)` takes the
    // per-row max as a `[64, 1]` operand and its `Elementwise(RealDiv)` takes the per-row sum the same
    // way; both were REFUSED by `pointwise_extents_agree`, correctly, because the seeded whole-tensor
    // builder addresses every operand at the OUTPUT's extent. `In::col` states the broadcast instead,
    // which is the builder that refusal has always named. MEASURED on card once this landed (with the
    // transpose rerouted and the ScalarMul scales bound): `decoder_layer_one_flat` max|err| 0.0306 =
    // 0.783 % of full scale over a 52-op chain, within_2pct_strict (floor 1e-3) 0.8937;
    // `decoder_two_layers_flat` 0.0343 = 0.800 % FS over 104 ops, 0.8458 strict. The STRICT figure is
    // quoted because it is the one that reproduces: the max errors reproduce exactly, a looser
    // denominator did not.

    /// ⭐ THE PER-ROW SCALAR NOW EMITS — one op, still named `sub_o7`, when the caller STATES the axis.
    /// Its twin above (`a_per_row_scalar_operand_is_still_refused`) is the control: the SAME regions
    /// with NO flag still refuse, so the flag is what admits it and not a loosened extent law.
    #[test]
    fn a_stated_col_broadcast_operand_emits_one_op() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 1, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        )
        .expect("a [m, 1] per-row scalar IS expressible once the axis is stated");
        assert_eq!(ops.len(), 1, "an operand mode is not a decomposition");
        assert_eq!(
            ops[0].op_name, "sub_o7",
            "the descriptor NAME must not change with the operand mode — it feeds the bundle \
             fingerprint, and the broadcast arm is the same op",
        );
    }

    /// ⭐ AND THE ROW VECTOR TOO, through the OTHER builder. `Mb` is why [`BcastAxis`] is a variant
    /// rather than a bool: an rmsnorm gain is `[1, n]` and reading it as `[m, 1]` would take one column
    /// and spray it.
    #[test]
    fn a_stated_mb_broadcast_operand_emits_one_op() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 1, 128, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s3",
            Elementwise::Mul,
            &r,
            &[None, Some(BcastAxis::Mb)],
            &mut sym,
            None,
        )
        .expect("a [1, n] row vector is the mb-broadcast operand mode");
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].op_name, "multiply_o7");
    }

    /// The offset op `op` binds `buf` at.
    fn bound_at(op: &EmittedOp<crate::collective::TpWorld<1>>, buf: &str) -> u32 {
        op.arg_bindings
            .iter()
            .find(|b| b.buffer == buf)
            .unwrap_or_else(|| panic!("{} binds {buf}", op.op_name))
            .offset_elems
    }

    /// ⭐⭐⭐ AN OUTER SPRAY IS ONE FLAT OP PER SPRAY — the J-slot merge's subtract at its
    /// production geometry: the `[256, 4]` score tile (dense) and the `[64, 4]` merged max (one
    /// spray's worth of rows) under a `[256, 4]` output, the regions the batched paged-decode
    /// kernel's broadcast chain resolves to. It was one `[y, mb, out]` op, the form the card
    /// mis-addressed (see [`elementwise_by_outer_spray`]); it is now four flat `[64, 64]` ops, spray
    /// `j`'s score and output rows `j · 64` in and the merged max read whole each time.
    #[test]
    fn a_stated_y_broadcast_operand_emits_one_flat_op_per_spray() {
        let r = node(
            reg(5, 256, 4, false),
            reg(6, 64, 4, false),
            reg(7, 256, 4, true),
        );
        let mut sym = 0i64;
        let ops = elementwise(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(4)))],
            &mut sym,
            None,
        )
        .expect("the J-slot merge's subtract lowers");
        assert_eq!(ops.len(), 4, "one flat op per spray");
        for (j, op) in ops.iter().enumerate() {
            let j = j as u32;
            assert_eq!(op.op_name, format!("sub{j}_o7"));
            assert_eq!(
                bound_at(op, "t7"),
                j * 64 * 64,
                "spray {j}: the output's rows"
            );
            assert_eq!(bound_at(op, "t5"), j * 64 * 64, "spray {j}: the dense rows");
            assert_eq!(bound_at(op, "t6"), 0, "spray {j}: the source, read whole");
        }
    }

    /// ⭐⭐ A HEAD-DIM-128 CONTRACTION READS ITS QUERY AS BATCH BLOCKS — granite-3.1-8b's score leg:
    /// 8 kv heads, each an `[84, 128]` query block contracted against its `[128, 64]` Kᵀ block. As a
    /// slice of the `[672, 128]` flat frame, the card stepped the slice's second stick by the op's 84
    /// rows (MEASURED: the card's scores match that read at rel-rms 0.0012, pinned walk or not), so
    /// the walk hands the contraction standalone blocks: kv head `i`'s activation `i·84·128` elements
    /// in, walked as its own `[84, 128]` (`-1`), its scores still rows `i·84..` of the output.
    #[test]
    fn a_multi_stick_batch_reads_its_activation_as_blocks() {
        let r = node(
            reg(5, 672, 128, false),
            reg(6, 8 * 128, 64, false),
            reg(7, 672, 64, true),
        );
        let mut sym = 0i64;
        let ops = batch_matmul(
            "bmm_s3",
            Extent::lit(8),
            BatchFrame::Blocks,
            crate::superdsc_opspec::Contracted::Values,
            &r,
            &mut sym,
            None,
        )
        .expect("the score leg lowers");
        assert_eq!(ops.len(), 8, "one contraction per kv head");
        for (i, op) in ops.iter().enumerate() {
            let i = i as u32;
            assert_eq!(
                bound_at(op, "t5"),
                i * 84 * 128,
                "kv head {i}: its own query block"
            );
            assert_eq!(
                bound_at(op, "t7"),
                i * 84 * 64,
                "kv head {i}: its rows of the scores"
            );
        }
        let sdsc = ops[1].op.as_ref().expect("an emitted descriptor");
        let dsc = sdsc.dscs_.dsc();
        assert_eq!(
            serde_json::to_value(&dsc.scheduleTree_[0].maxDimSizes_).expect("the walk serializes"),
            serde_json::json!([-1, -1]),
            "a standalone block: dxp rebuilds its own [84, 128]"
        );
    }

    /// A flat-frame batched contraction states its frame as a pitch: the prefill P·V form `[8, m,
    /// k] x [8, k, 128]`, batch `i` at rows `i·m`. Activation and output state the frame's rows as
    /// their `mb` pitch (back gap `8·m − m`); no walk is pinned to the frame (card-measured: a
    /// pinned walk lost rows past the first stick group). The kernel states none.
    #[test]
    fn a_flat_frame_batch_states_its_frame_as_a_pitch() {
        for (m, k) in [(68u32, 64u32), (124, 128)] {
            let r = node(
                reg(5, 8 * m, k, false),
                reg(6, 8 * k, 128, false),
                reg(7, 8 * m, 128, true),
            );
            let mut sym = 0i64;
            let ops = batch_matmul::<crate::collective::TpWorld<1>>(
                "bmm_s9",
                Extent::lit(8),
                BatchFrame::Flat,
                crate::superdsc_opspec::Contracted::Values,
                &r,
                &mut sym,
                None,
            )
            .unwrap_or_else(|e| panic!("the flat-frame contraction lowers: {}", e.message));
            assert_eq!(ops.len(), 8, "one contraction per batch");
            let frame_gap = serde_json::json!({"mb": {"-1": (7 * m).to_string()}});
            for op in &ops {
                for lds in 0..3u32 {
                    let what = format!("m {m} k {k} {}: operand {lds}", op.op_name);
                    let walk = walk_of(op, lds);
                    assert!(
                        walk.as_array().is_some_and(|w| w
                            .iter()
                            .all(|e| e.as_i64() != Some(i64::from(8 * m)))),
                        "{what}: no walk is pinned to the frame's rows: {walk}"
                    );
                    let (gap, swept) = gap_of(op, lds);
                    assert_eq!(
                        swept,
                        i64::from(m),
                        "{what}: the batch sweeps its own {m} rows"
                    );
                    if lds == 1 {
                        assert_eq!(
                            gap,
                            serde_json::Value::Null,
                            "{what}: the kernel block states no gap"
                        );
                    } else {
                        assert_eq!(
                            gap, frame_gap,
                            "{what}: the frame's pitch past the batch's {m} rows"
                        );
                    }
                }
            }
        }
    }

    /// ⭐⭐ AN INNER SPRAY IS ONE ROW-VECTOR BROADCAST — a decode batch's mask over its query-head
    /// group at granite-3.1-2b's 32-request rung: the walk's first `[256, 64]` chunk tile of a
    /// `[1024, 64]` mask stack, each row repeated 4 times down a `[1024, 64]` score tile. One flat
    /// op over the buffers read as stick-major `[4, 256 · 64]`, the tile a row vector, all from
    /// each buffer's first byte.
    #[test]
    fn an_inner_spray_is_one_row_vector_broadcast() {
        let mut tile = reg(6, 1024, 64, false);
        tile.r_len = crate::extent::Extent::lit(256);
        tile.r_cover = (0, 256);
        let r = node(reg(5, 1024, 64, false), tile, reg(7, 1024, 64, true));
        let mut sym = 0i64;
        let ops = elementwise(
            "add_s3",
            Elementwise::Add,
            &r,
            &[None, Some(BcastAxis::Y(Spray::inner(4)))],
            &mut sym,
            None,
        )
        .expect("the group mask add lowers");
        assert_eq!(ops.len(), 1, "one row-vector broadcast");
        for buf in ["t5", "t6", "t7"] {
            assert_eq!(bound_at(&ops[0], buf), 0, "{buf} read from its first byte");
        }
    }

    /// ⭐⭐ THE PROMPT WALK'S MASK ADD — granite-3.1-2b's 21-row rung adds its `[21, 64]` mask over
    /// 32 head blocks of scores. The card wrote 52, then 362, of its 672 sticks as one `[y, mb, out]`
    /// op; it is now 32 flat `[21, 64]` adds, head block `j`'s scores and output `j · 21` rows in,
    /// the mask read whole.
    #[test]
    fn the_prompt_mask_add_is_one_flat_add_per_head_block() {
        let r = node(
            reg(5, 672, 64, false),
            reg(6, 21, 64, false),
            reg(7, 672, 64, true),
        );
        let mut sym = 0i64;
        let ops = elementwise(
            "add_s3",
            Elementwise::Add,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(32)))],
            &mut sym,
            None,
        )
        .expect("the prompt mask add lowers");
        assert_eq!(ops.len(), 32, "one flat add per head block");
        for (j, op) in ops.iter().enumerate() {
            let j = j as u32;
            assert_eq!(
                bound_at(op, "t7"),
                j * 21 * 64,
                "block {j}: the output's rows"
            );
            assert_eq!(
                bound_at(op, "t5"),
                j * 21 * 64,
                "block {j}: the scores' rows"
            );
            assert_eq!(bound_at(op, "t6"), 0, "block {j}: the mask, read whole");
        }
    }

    /// ⭐ AND THE DESCRIPTOR STATES THE Y-MAJOR FRAME — the same op built directly at the
    /// `OpSpec` door, pinning what the bake actually receives: the plan walks `mb=64` (one
    /// spray's worth of rows), `out=64` (the ONE stick the frame law allows), `y=4` (the spray
    /// count); every tensor's layout is `["y", "mb", "out"]`; and the merged source's scale is
    /// `RedNonStick` on the `y` slot — the vendor's reduced-dim law, the stride-0 read that
    /// addresses `source[b, c]` at `result[j, b, c]` byte for byte.
    #[test]
    fn the_row_split_op_states_the_y_major_frame() {
        use crate::superdsc_opspec::Scale;
        let dense_h = rb("t5", 256, 64);
        let merged_h = rb("t6", 64, 64);
        let dense = In::full(&dense_h).ew();
        let merged = In::y_broadcast(&merged_h, Spray::outer(4)).ew();
        let op = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(64), Extent::lit(64), Extent::lit(4), 3),
            256,
            64,
            op_func_from_str("sub"),
            &[dense, merged],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        )
        .expect("the row-split op emits");
        assert_eq!(
            op.iter.extent(crate::wire::Dim::Mb),
            64,
            "mb is one spray's worth of rows"
        );
        assert_eq!(
            op.iter.extent(crate::wire::Dim::Out),
            64,
            "out is the ONE stick the frame law allows"
        );
        assert_eq!(
            op.iter.extent(crate::wire::Dim::Y),
            4,
            "y is the spray count"
        );
        for a in op.args() {
            assert_eq!(
                a.view().layout,
                &["y", "mb", "out"] as &[&'static str],
                "every tensor presents y-major in the row-split mode: {}",
                a.view().name
            );
        }
        let merged_view = op
            .args()
            .iter()
            .find(|a| a.view().name == "t6")
            .expect("the merged source's arg")
            .view();
        assert_eq!(
            merged_view.scale,
            &[Scale::RedNonStick, Scale::Active, Scale::Active] as &[Scale],
            "the spray dim is the stride-0 read — the vendor's reduced-dim law"
        );
    }

    /// ⭐ AND A `[y, mb, out]` OP'S CORES TAKE WHOLE SPRAYS at this door, at the prompt mask add's
    /// shape (`[21, 64]` over `[y = 32, mb = 21]`): the elementwise law split `mb` under all 32
    /// sprays, which the card measured as row-mixing (52 of 672 sticks). The elementwise lowering
    /// no longer sends an outer spray here (it runs as flat ops,
    /// `the_prompt_mask_add_is_one_flat_add_per_head_block`); this pins the door's own division.
    #[test]
    fn a_y_major_op_takes_one_spray_per_core() {
        let scores_h = rb("t5", 672, 64);
        let mask_h = rb("t6", 21, 64);
        let op = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(21), Extent::lit(64), Extent::lit(32), 3),
            672,
            64,
            op_func_from_str("add"),
            &[
                In::full(&scores_h).ew(),
                In::y_broadcast(&mask_h, Spray::outer(32)).ew(),
            ],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        )
        .expect("the prompt walk's mask add emits");
        assert_eq!(
            (
                op.iter.split_of(crate::wire::Dim::Y),
                op.iter.split_of(crate::wire::Dim::Mb)
            ),
            (32, 1),
            "one spray per core, the rows whole"
        );
        // ⭐ AND dxp IS TOLD THE FRAME INNERMOST FIRST: rows innermost, `["mb", "y", "out"]`, the
        // walk `[21, 32, 64]` and the sprayed mask's broadcast `y` at position 1. As written
        // (`["y", "mb", "out"]`) the card walked `y` innermost and wrote sticks `21c + 32m`.
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        let sdsc = crate::emit::emit_sdsc("add_o7", &op, &folds, None).expect("it emits");
        let dsc = &sdsc.dscs_["add_o7"];
        for n in dsc.scheduleTree_.iter() {
            assert_eq!(
                n.layoutDimOrder_,
                vec![Dim::Mb, Dim::Y, Dim::Out],
                "{}",
                n.name()
            );
            assert_eq!(
                serde_json::to_value(&n.maxDimSizes_).expect("the walk serializes"),
                serde_json::json!([21, 32, 64]),
                "{}",
                n.name()
            );
        }
        assert_eq!(
            dsc.labeledDs_[1].scale_,
            vec![Scale::Active, Scale::RedNonStick, Scale::Active],
            "the mask's broadcast `y`, in dxp's order"
        );
    }

    /// ⭐ THE INNER SPRAY'S DESCRIPTOR STATES THE `[mb, y, out]` FRAME — the same op as the outer
    /// spray's above, every tensor laid out `["mb", "y", "out"]` so flat row `b·y + j` is
    /// `(b, j)`: the sprayed source `[mb, out]` reads `source[b, c]` at `result[b·4 + j, c]` —
    /// each of its 64 rows repeated 4 times in a row (a decode batch's mask over its group). The
    /// source's scale is the same stride-0 read, in the frame's own order.
    #[test]
    fn the_inner_row_spray_op_states_the_mb_y_out_frame() {
        use crate::superdsc_opspec::Scale;
        let dense_h = rb("t5", 256, 64);
        let mask_h = rb("t6", 64, 64);
        let dense = In::full(&dense_h).ew();
        let mask = In::y_broadcast(&mask_h, Spray::inner(4)).ew();
        let op = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(64), Extent::lit(64), Extent::lit(4), 3),
            256,
            64,
            op_func_from_str("add"),
            &[dense, mask],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        )
        .expect("the inner row-spray op emits");
        assert_eq!(
            op.iter.extent(crate::wire::Dim::Mb),
            64,
            "mb is the source's rows"
        );
        assert_eq!(
            op.iter.extent(crate::wire::Dim::Y),
            4,
            "y is the spray count"
        );
        for a in op.args() {
            assert_eq!(
                a.view().layout,
                &["mb", "y", "out"] as &[&'static str],
                "every tensor presents the inner frame: {}",
                a.view().name
            );
        }
        let mask_view = op
            .args()
            .iter()
            .find(|a| a.view().name == "t6")
            .expect("the sprayed source's arg")
            .view();
        assert_eq!(
            mask_view.scale,
            &[Scale::Active, Scale::RedNonStick, Scale::Active] as &[Scale],
            "the spray dim is the stride-0 read, in the `[mb, y, out]` order"
        );
    }

    /// ⛔ ONE OP SPRAYS AT ONE ORDER — an outer and an inner spray of the same count under one op
    /// would lay its tensors out two ways at once. Refused by name.
    #[test]
    fn an_op_mixing_spray_orders_is_refused() {
        let a_h = rb("t5", 64, 64);
        let b_h = rb("t6", 64, 64);
        let err = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(64), Extent::lit(64), Extent::lit(4), 3),
            256,
            64,
            op_func_from_str("add"),
            &[
                In::y_broadcast(&a_h, Spray::outer(4)).ew(),
                In::y_broadcast(&b_h, Spray::inner(4)).ew(),
            ],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        )
        .expect_err("two orders under one op");
        assert!(err.contains("one order"), "{err}");
    }

    /// ⛔ THE TILE AND THE OPERANDS MUST AGREE ON THE SPRAY COUNT — a `TileOp` whose `y` dim
    /// states a different count than the y-broadcast operands spray is a caller that built its
    /// tile from a different shape than its operands, and the tiler's iteration space and the
    /// operands' addressing would read different bytes. Refused by name.
    #[test]
    fn a_tile_that_disagrees_with_the_spray_count_is_refused() {
        let dense_h = rb("t5", 256, 64);
        let merged_h = rb("t6", 64, 64);
        let dense = In::full(&dense_h).ew();
        let merged = In::y_broadcast(&merged_h, Spray::outer(4)).ew();
        let Err(m) = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(64), Extent::lit(64), Extent::lit(2), 3),
            256,
            64,
            op_func_from_str("sub"),
            &[dense, merged],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        ) else {
            panic!("a tile stating y=2 over operands that spray 4 must not emit");
        };
        assert!(
            m.contains("the TileOp's `y` dim states") && m.contains("spray 4"),
            "states both counts: {m}"
        );
    }

    /// ⛔ THE SINGLE-STICK LAW AT THE OPSPEC DOOR — a row-split op wider than one stick did not
    /// come through the Y admission (the spray's source is single-stick by the frame law), and
    /// emitting it would address a wide op in a frame built for one stick. Refused by name.
    #[test]
    fn a_row_split_op_wider_than_one_stick_is_refused() {
        let dense_h = rb("t5", 256, 128);
        let merged_h = rb("t6", 64, 128);
        let dense = In::full(&dense_h).ew();
        let merged = In::y_broadcast(&merged_h, Spray::outer(4)).ew();
        let Err(m) = crate::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
            &pointwise_tile_op(Extent::lit(64), Extent::lit(128), Extent::lit(4), 3),
            256,
            128,
            op_func_from_str("sub"),
            &[dense, merged],
            "t7",
            crate::addr::OutCorner::ZERO,
            false,
            None,
            crate::work::CoreDivision::Ew(EwDivision::Law),
        ) else {
            panic!("a row-split op at cols=128 must not emit");
        };
        assert!(
            m.contains("a row-split (y-broadcast) op at cols=128"),
            "names the width and the law: {m}"
        );
    }

    /// ⛔ THE FRAME LAW AT THE CONSUMER DOOR — an output whose rows do not split into exactly
    /// `y` sprays of the source's rows (`250` into 4 sprays of 62 — 248, two short) is refused
    /// by the frame law BEFORE any want check or operand is built: the split the bytes do not
    /// support is a build failure, not a wrong-byte bake.
    #[test]
    fn an_output_whose_rows_do_not_split_is_refused_by_the_frame_law() {
        let r = node(
            reg(5, 250, 4, false),
            reg(6, 62, 4, false),
            reg(7, 250, 4, true),
        );
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(4)))],
            &mut sym,
            None,
        ) else {
            panic!("250 rows do not split into 4 sprays of 62 — the frame law must refuse");
        };
        assert!(
            e.message.contains("rows == y*mb"),
            "names the frame law's own arithmetic: {}",
            e.message
        );
    }

    /// ⭐ AND THE MULTI-STICK OUTPUT — a `[256, 128]` output under an outer spray of 4 goes ONE
    /// STICK COLUMN AT A TIME as well as one spray at a time: a stick-major tensor's column `c` is
    /// the contiguous `[rows, stick]` block `c·rows·stick` in, so spray `j`'s op on column `c`
    /// reads and writes `c·256·64 + j·64·64` in, and the `[64, 128]` source's column `c·64·64` in.
    /// The offsets are the whole claim, so they are what is pinned.
    #[test]
    fn a_multi_stick_output_under_a_row_split_goes_one_stick_column_at_a_time() {
        let r = node(
            reg(5, 256, 128, false),
            reg(6, 64, 128, false),
            reg(7, 256, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(4)))],
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the column-wise spray lowers: {}", e.message));
        assert_eq!(
            ops.len(),
            4 * 2,
            "one descriptor per spray and stick column of `out`"
        );
        for (k, op) in ops.iter().enumerate() {
            let (j, c) = (k as u32 / 2, k as u32 % 2);
            let rows = c * 256 * 64 + j * 64 * 64;
            assert_eq!(
                bound_at(op, "t7"),
                rows,
                "spray {j} column {c}: the output's rows"
            );
            assert_eq!(
                bound_at(op, "t5"),
                rows,
                "spray {j} column {c}: the dense rows"
            );
            assert_eq!(
                bound_at(op, "t6"),
                c * 64 * 64,
                "spray {j} column {c}: the source's column, read whole"
            );
        }
    }

    /// A layout holding `t{tid}` as `rows` rows of `cols` fp16 elements, allocated row-outermost
    /// ([`BundleLayout::allocate_row_outermost`]) — a bank's per-channel scales, one expert a row —
    /// beside the op's dense operand `t5` and output `t7`, the `dense` intermediates they are.
    fn rows_of_elements(tid: u32, rows: u32, cols: u32, dense: [u32; 2]) -> BundleLayout {
        let mut l = BundleLayout::default();
        for t in [5, 7] {
            l.synth(crate::place::SynthId::Act(t), &dense);
        }
        l.ids
            .borrow_mut()
            .insert(crate::place::act_name(tid), crate::place::PlaceId::Act(tid));
        l.placements.insert(
            tid,
            crate::placement::TensorPlacement {
                tid,
                role: crate::placement::SegRole::Weight,
                segment: crate::placement::SegRole::Weight.segment(),
                bank: 0,
                offset: crate::placement::FlitOffset::mint(0),
                size: u64::from(rows) * u64::from(cols) * 2,
            },
        );
        l.allocate_row_outermost::<crate::superdsc_opspec::Fp16>(tid)
            .expect("whole fp16 sticks");
        l
    }

    /// ⭐ A SPRAY OF A SOURCE ALLOCATED AS ROWS OF ITS ELEMENTS IS ONE ROW-VECTOR OP PER SOURCE ROW
    /// — four experts' `[64, 128]` contraction outputs scaled by their `[4, 128]` per-channel scale
    /// rows, the source inner-sprayed 64 times. Op `b` reads source row `b` as the contiguous run
    /// at element `b · 128` and scales the row band `b · 64..(b + 1) · 64` of the dense operand and
    /// the output, every column at once: four ops, where the column-wise body takes one per stick
    /// column. The offsets are the whole claim, so they are what is pinned.
    #[test]
    fn a_spray_of_rows_of_elements_is_one_row_vector_op_per_source_row() {
        let r = node(
            reg(5, 256, 128, false),
            reg(6, 4, 128, false),
            reg(7, 256, 128, true),
        );
        let l = rows_of_elements(6, 4, 128, [256, 128]);
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s3",
            Elementwise::Mul,
            &r,
            &[None, Some(BcastAxis::Y(Spray::inner(64)))],
            &mut sym,
            Some(&l),
        )
        .unwrap_or_else(|e| panic!("the spray of the source's rows lowers: {}", e.message));
        assert_eq!(ops.len(), 4, "one descriptor per source row");
        for (b, op) in ops.iter().enumerate() {
            let b = b as u32;
            assert_eq!(op.op_name, format!("multiplyr{b}_o7"));
            assert_eq!(
                bound_at(op, "t6"),
                b * 128,
                "row {b}: the source's own row, whole"
            );
            assert_eq!(bound_at(op, "t5"), b * 64 * 64, "row {b}: the dense band");
            assert_eq!(bound_at(op, "t7"), b * 64 * 64, "row {b}: the output band");
        }
        // ⭐ AND ONE SOURCE ROW OVER EVERY ROW — the `[1, 128]` source sprayed down all 256 rows is
        // the one op, every operand read whole.
        let r = node(
            reg(5, 256, 128, false),
            reg(6, 1, 128, false),
            reg(7, 256, 128, true),
        );
        let l = rows_of_elements(6, 1, 128, [256, 128]);
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s3",
            Elementwise::Mul,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(256)))],
            &mut sym,
            Some(&l),
        )
        .unwrap_or_else(|e| panic!("one source row over every row lowers: {}", e.message));
        assert_eq!(ops.len(), 1, "one source row, one op");
        assert_eq!(ops[0].op_name, "multiply_o7");
        assert_eq!(
            (
                bound_at(&ops[0], "t5"),
                bound_at(&ops[0], "t6"),
                bound_at(&ops[0], "t7")
            ),
            (0, 0, 0)
        );
    }

    /// ⛔ THE NEIGHBOURS IT MUST NOT STEAL FROM, AND ITS NEAR-MISS — the same multiply over a
    /// source no allocation states as rows of its elements is a stick-major tensor, and stays the
    /// column-wise body (one op per stick column); and a source view that is not its buffer's whole
    /// row is no run of the allocation's elements, refused by name.
    #[test]
    fn a_spray_of_a_source_not_held_as_rows_of_elements_keeps_its_body() {
        let r = node(
            reg(5, 256, 128, false),
            reg(6, 4, 128, false),
            reg(7, 256, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s3",
            Elementwise::Mul,
            &r,
            &[None, Some(BcastAxis::Y(Spray::inner(64)))],
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the column-wise spray lowers: {}", e.message));
        assert_eq!(ops.len(), 2, "one descriptor per stick column of `out`");
        assert!(ops.iter().all(|op| !op.op_name.starts_with("multiplyr")));
        let narrow = Region {
            v_cols: crate::extent::Extent::lit(256),
            c_cover: (0, 256),
            ..reg(6, 4, 128, false)
        };
        let r = node(reg(5, 256, 128, false), narrow, reg(7, 256, 128, true));
        let l = rows_of_elements(6, 4, 256, [256, 128]);
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s3",
            Elementwise::Mul,
            &r,
            &[None, Some(BcastAxis::Y(Spray::inner(64)))],
            &mut sym,
            Some(&l),
        ) else {
            panic!("half of each source row is no row of the allocation");
        };
        assert!(e.message.contains("t6"), "names the source: {}", e.message);
    }

    /// ⭐ A PER-ROW `Col` OPERAND BESIDE A MULTI-STICK OUTER SPRAY — one value per OUTPUT row,
    /// stored one stick a row — is read by spray `j` at its own rows `j·64..(j + 1)·64`, the
    /// stick at `j·64·64` in, as that op's per-row scalars, on every stick column of `out`; the
    /// `[64, 128]` source and the output go one stick column at a time as in the dense case. The
    /// offsets are the whole claim, so they are what is pinned.
    #[test]
    fn a_col_operand_beside_a_multi_stick_outer_spray_reads_each_sprays_own_rows() {
        let r = node(
            reg(5, 256, 1, false),
            reg(6, 64, 128, false),
            reg(7, 256, 128, true),
        );
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[Some(BcastAxis::Col), Some(BcastAxis::Y(Spray::outer(4)))],
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the outer spray lowers a Col operand: {}", e.message));
        assert_eq!(
            ops.len(),
            4 * 2,
            "one descriptor per spray and stick column of `out`"
        );
        for (k, op) in ops.iter().enumerate() {
            let (j, c) = (k as u32 / 2, k as u32 % 2);
            assert_eq!(
                bound_at(op, "t7"),
                c * 256 * 64 + j * 64 * 64,
                "spray {j} column {c}: the output's rows"
            );
            assert_eq!(
                bound_at(op, "t5"),
                j * 64 * 64,
                "spray {j} column {c}: the Col operand's own rows, one stick a row"
            );
            assert_eq!(
                bound_at(op, "t6"),
                c * 64 * 64,
                "spray {j} column {c}: the source's column, read whole"
            );
        }
    }

    /// ⛔⛔⛔ THE AXIS AND THE EXTENT MUST AGREE, and this is the refusal that makes the flag a
    /// STATEMENT rather than a licence. A `Col` flag over an operand that is really the whole tile
    /// would address one lane per row and spray it over 128 columns — a silently wrong answer with no
    /// shape error anywhere, which is exactly what the seeded path's own refusal exists to prevent.
    #[test]
    fn a_col_flag_over_a_full_tile_is_refused_by_name() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 128, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        ) else {
            panic!(
                "a Col flag over a [4, 128] operand was ACCEPTED — the descriptor now reads one lane \
                 per row and sprays it, and nothing downstream can tell"
            );
        };
        assert!(e.message.contains("t6"), "names the operand: {}", e.message);
        assert!(
            e.message.contains("Col") && e.message.contains("[4, 1]"),
            "states the mode AND the extent it requires: {}",
            e.message
        );
    }

    /// ⛔ AND THE FLAGS ARE POSITIONAL, so a length that does not match the inputs is refused rather
    /// than zip-truncated onto some other operand.
    #[test]
    fn a_flag_slice_of_the_wrong_length_is_refused() {
        let r = node(
            reg(5, 4, 128, false),
            reg(6, 4, 1, false),
            reg(7, 4, 128, true),
        );
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &r,
            &[Some(BcastAxis::Col)],
            &mut sym,
            None,
        ) else {
            panic!("one flag for two inputs must refuse — zip would silently flag input 0 instead")
        };
        assert!(
            e.message.contains("POSITIONAL"),
            "says why the length matters: {}",
            e.message
        );
    }

    /// ⛔ A UNARY WHOSE ONLY INPUT IS THE BROADCAST is a materialization, not a pointwise op.
    #[test]
    fn a_unary_broadcast_input_is_refused_by_name() {
        let r = vec![reg(5, 4, 1, false), reg(7, 4, 128, true)];
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "silu_s3",
            Elementwise::Silu,
            &r,
            &[Some(BcastAxis::Col)],
            &mut sym,
            None,
        ) else {
            panic!("f(vector) -> tile is a spray, not a pointwise op")
        };
        assert!(
            e.message.contains("SPRAY") || e.message.contains("spray"),
            "names what it would be: {}",
            e.message
        );
    }

    // ── THE INTEGER BROADCAST ADMISSION (front-b-noise, auditor order 2026-10-26) ───────────────
    //
    // ⭐⭐⭐ THE PROBE'S OWN SHAPE. The sampler's hash adds its per-row seed words against the
    // `[rows, PAD_V]` hash tile: `h = h*C2 + shi + stp` spells three `Col`-broadcast
    // `addi32toi32` ops over SENUINT32 (the row word is gone from the key — the P3
    // localization ruling, 2026-10-27), the form this door refused until the int-bcast card leg
    // (a single `[1, 512]` dense i32 + a `[1, 1]` Col-broadcast i32, host-compared bit for bit
    // on nickm2) measures it. The admission routes through the SAME `elementwise_broadcast`
    // body the fp doors reach — the want loop, the `In::col`/`In::mb` operand modes, the TileOp
    // at the op's own df — so the probe measures the emission the door keeps. These tests pin
    // the ROUTING and the refusals; the card leg owns the measurement.

    /// ⭐ THE DENSE CONTROL, B1's own measured form: no flags, agreeing extents, one op named
    /// `addi32toi32_o*` — the descriptor name that feeds the bundle fingerprint.
    #[test]
    fn an_int_dense_pair_still_lowers() {
        let r = node(
            reg(5, 1, 512, false),
            reg(6, 1, 512, false),
            reg(7, 1, 512, true),
        );
        let mut sym = 0i64;
        let ops = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[],
            &mut sym,
            None,
        )
        .expect("B1's own dense form");
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].op_name, "addi32toi32_o7");
    }

    /// ⭐ THE ADMISSION, at the probe's exact shape: `[1, 512]` dense + `[1, 1]` Col-broadcast
    /// under a `[1, 512]` output — one op, still named `addi32toi32_o7` (the operand mode is
    /// addressing, not a different op).
    #[test]
    fn an_int_col_broadcast_now_emits_one_op() {
        let r = node(
            reg(5, 1, 512, false),
            reg(6, 1, 1, false),
            reg(7, 1, 512, true),
        );
        let mut sym = 0i64;
        let ops = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        )
        .expect("the [1, 1] per-row word IS expressible once the axis is stated");
        assert_eq!(ops.len(), 1, "an operand mode is not a decomposition");
        assert_eq!(
            ops[0].op_name, "addi32toi32_o7",
            "the descriptor NAME must not change with the operand mode — it feeds the bundle \
             fingerprint, and the broadcast arm is the same op",
        );
    }

    /// ⭐ `Mb` IS ADMITTED AND CARD-PROVEN FOR THE INTEGER (wall 10, intmb
    /// scatter-harness leg, nickm2, 2026-10-27 — the same stick-scatter law as
    /// the intmr re-leg; verdict banked at
    /// `.claude/fb-noise-probe/verdicts/intmb-scatter-verdict-20261027T042835Z.json`): the
    /// batched sampler's hash mixes the whole-row `lane` table (`[1, cols]`
    /// i32, the no-arange law) with the band-typed `[B, cols]` tile —
    /// `sample_fwd.py`'s `h = lane * hc1 + slo` at every rung above one row.
    /// The row count does not change the emission: one op, the same
    /// descriptor name as the dense form.
    #[test]
    fn an_int_mb_flag_lowers_as_one_op() {
        let r = node(
            reg(5, 1, 512, false),
            reg(6, 1, 512, false),
            reg(7, 1, 512, true),
        );
        let mut sym = 0i64;
        let ops = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[None, Some(BcastAxis::Mb)],
            &mut sym,
            None,
        )
        .expect("the [1, cols] row vector IS the batched hash's own form");
        assert_eq!(ops.len(), 1, "an operand mode is not a decomposition");
        assert_eq!(
            ops[0].op_name, "addi32toi32_o7",
            "the descriptor NAME must not change with the operand mode — it feeds the bundle \
             fingerprint, and the broadcast arm is the same op",
        );
    }

    /// ⭐ THE MULTI-ROW `Col` IS ADMITTED AND CARD-PROVEN (scatter-harness re-leg,
    /// nickm2, 2026-10-27T03:30Z, verdict banked at
    /// `.claude/fb-noise-probe/verdicts/intmr-scatter-verdict-20261027T0330Z.json`):
    /// the batched decode seat's band-typed rung hands this door `[2, 1]` against
    /// `[2, 512]` — the per-request seed words of a two-row decode rung. It lowers
    /// through the SAME broadcast body as the one-row form, one op, the same
    /// descriptor name. The first intmr legs measured the form WRONG with an
    /// `s mod rows` signature that was the device's own STICK-MAJOR layout
    /// (forward_tape.rs:299) seen through a row-major harness; the corrected
    /// harness (every multi-row input staged through `stick_scatter`, every
    /// output un-scattered) measured five cells bit-for-bit at rows=2 — the
    /// dense add/mul controls, the fp32 `Col` at [2,512] and [2,65536], and the
    /// reduce-chain twin with distinct per-row maxima.
    #[test]
    fn an_int_multi_row_col_broadcast_lowers_as_one_op() {
        let r = node(
            reg(5, 2, 512, false),
            reg(6, 2, 1, false),
            reg(7, 2, 512, true),
        );
        let mut sym = 0i64;
        let ops = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        )
        .expect("the two-row Col form is the batched seat's own shape");
        assert_eq!(ops.len(), 1, "an operand mode is not a decomposition");
        assert_eq!(
            ops[0].op_name, "addi32toi32_o7",
            "the descriptor NAME must not change with the row count — it feeds the bundle \
             fingerprint, and the broadcast arm is the same op",
        );
    }

    /// ⛔ THE ROW-SPLIT MODE STAYS REFUSED FOR THE INTEGER — not measured (the int-bcast leg
    /// measures the one-row `Col` form only), not ordered, and no integer producer states it.
    /// The `Col` admission must not slide `Y` in on its coattails.
    #[test]
    fn an_int_y_flag_is_refused_by_name() {
        let r = node(
            reg(5, 256, 128, false),
            reg(6, 64, 128, false),
            reg(7, 256, 128, true),
        );
        let mut sym = 0i64;
        let Err(e) = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[None, Some(BcastAxis::Y(Spray::outer(4)))],
            &mut sym,
            None,
        ) else {
            panic!("a row-split integer broadcast was ACCEPTED — Y is unmeasured and unordered")
        };
        assert!(
            e.message.contains("row-split") && e.message.contains("no leg has measured"),
            "names the mode and why it stays refused: {}",
            e.message
        );
    }

    /// ⛔ AND THE AXIS/EXTENT AGREEMENT STILL HOLDS AT THE INTEGER DOOR — a `Col` flag over a
    /// full `[1, 512]` tile would read one lane and spray it, the same silent wrong answer the
    /// elementwise twin above refuses. The shared body's want loop owns it.
    #[test]
    fn an_int_col_flag_over_a_full_tile_is_refused_by_name() {
        let r = node(
            reg(5, 1, 512, false),
            reg(6, 1, 512, false),
            reg(7, 1, 512, true),
        );
        let mut sym = 0i64;
        let Err(e) = int_binary::<crate::collective::TpWorld<1>>(
            "add_s3",
            IntBinary::Add,
            &r,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        ) else {
            panic!(
                "a Col flag over a [1, 512] operand was ACCEPTED — the descriptor now reads one \
                 lane per row and sprays it, and nothing downstream can tell"
            )
        };
        assert!(e.message.contains("t6"), "names the operand: {}", e.message);
        assert!(
            e.message.contains("IntBinary(Add)"),
            "the integer door's own tag, not the elementwise one: {}",
            e.message
        );
    }

    // ── (iii) EXHAUSTIVE DECLARED-SET ASSERTIONS ──────────────────────────────────────────────

    /// ⛔ NO `_` ARM: a new [`Elementwise`] variant is an E0004 HERE, which is what makes
    /// [`Elementwise::ALL`] provably complete rather than a list someone forgot to extend — the
    /// sweep below then fails unless the new variant is in `ALL` too.
    fn declared_index(k: Elementwise) -> usize {
        match k {
            Elementwise::Silu => 0,
            Elementwise::Gelu => 1,
            Elementwise::Mul => 2,
            Elementwise::Add => 3,
            Elementwise::QuickGelu => 4,
            Elementwise::GeluErf => 5,
            Elementwise::Sub => 6,
            Elementwise::Exp => 7,
            Elementwise::Log => 8,
            Elementwise::Neg => 9,
            Elementwise::Rsqrt => 10,
            Elementwise::Sqrt => 11,
            Elementwise::Abs => 12,
            Elementwise::Reciprocal => 13,
            Elementwise::Sigmoid => 14,
            Elementwise::Tanh => 15,
            Elementwise::Mish => 16,
            Elementwise::RealDiv => 17,
            Elementwise::Maximum => 18,
            Elementwise::Minimum => 19,
            Elementwise::Equal => 20,
            Elementwise::Where => 21,
            Elementwise::Identity => 22,
        }
    }

    const DECLARED: usize = 23;

    #[test]
    fn all_declares_every_variant_exactly_once() {
        assert_eq!(
            Elementwise::ALL.len(),
            DECLARED,
            "a variant is missing from ALL"
        );
        let mut seen = [false; DECLARED];
        for k in Elementwise::ALL {
            let i = declared_index(*k);
            assert!(!seen[i], "{k:?} is declared twice in ALL");
            seen[i] = true;
        }
        assert!(
            seen.iter().all(|s| *s),
            "a variant `declared_index` knows is absent from ALL"
        );
    }

    /// EVERY variant either maps to a key + arity or refuses BY NAME. No variant may fall through
    /// silently, and a refusal that does not name the kind is not a refusal anyone can act on.
    #[test]
    fn every_variant_maps_to_a_key_and_arity_or_refuses_by_name() {
        for k in Elementwise::ALL {
            match elementwise_op_func("probe", *k) {
                Ok((key, arity)) => {
                    assert!(
                        !key.op_func().is_empty(),
                        "{k:?} mapped to an empty op-func key"
                    );
                    assert!(
                        arity == 1 || arity == 2 || (arity == 3 && key == DeviceOp::Where3),
                        "{k:?} has arity {arity}; this emitter builds unary and binary pointwise \
                         ops, and the one ternary — the select, `where3`"
                    );
                }
                Err(e) => {
                    assert!(
                        e.message.contains(&format!("{k:?}")),
                        "the refusal for {k:?} does not name it: {}",
                        e.message
                    );
                }
            }
        }
    }

    /// Exactly the two kinds with NO `OpFunc` are refused — quick-gelu and exact-erf gelu. Any other
    /// refusal is a primitive we have and declined, which is what this pass removed.
    #[test]
    fn exactly_quickgelu_and_geluerf_are_refused() {
        let refused: Vec<Elementwise> = Elementwise::ALL
            .iter()
            .copied()
            .filter(|k| elementwise_op_func("probe", *k).is_err())
            .collect();
        assert_eq!(refused, vec![Elementwise::QuickGelu, Elementwise::GeluErf]);
    }

    // ── THE BYTE-IDENTITY GUARD ───────────────────────────────────────────────────────────────

    /// ⛔⛔⛔ THESE FOUR STRINGS ARE DESCRIPTOR NAMES AND THEY FEED THE BUNDLE FINGERPRINT.
    /// `elementwise` renders `format!("{op_func}_o{tid}")`, so changing `multiply` to `mul` or `gelu`
    /// to `gelufwd` — both of which are the `OpFunc::name()` dxp spellings, and therefore the
    /// plausible "fix" — renames every descriptor these four ever emitted. Nothing would fail to
    /// compile and the only visible trace would be the fingerprint.
    #[test]
    fn the_four_original_kinds_keep_their_op_func_keys() {
        assert_eq!(
            elementwise_op_func("p", Elementwise::Silu).unwrap(),
            (DeviceOp::Silu, 1)
        );
        assert_eq!(
            elementwise_op_func("p", Elementwise::Gelu).unwrap(),
            (DeviceOp::Gelu, 1)
        );
        assert_eq!(
            elementwise_op_func("p", Elementwise::Mul).unwrap(),
            (DeviceOp::Multiply, 2)
        );
        assert_eq!(
            elementwise_op_func("p", Elementwise::Add).unwrap(),
            (DeviceOp::Add, 2)
        );
        // And the STRINGS those ops spell — the fingerprint's own bytes.
        assert_eq!(DeviceOp::Silu.op_func(), "silu");
        assert_eq!(DeviceOp::Gelu.op_func(), "gelu");
        assert_eq!(DeviceOp::Multiply.op_func(), "multiply");
        assert_eq!(DeviceOp::Add.op_func(), "add");
    }

    /// Every key in the table is a key `op_func_from_str` ACCEPTS — it panics on an unknown name, so
    /// a typo here would be a panic at the first emission rather than a compile error. This walks the
    /// whole set so the panic is impossible.
    #[test]
    fn every_key_resolves_through_op_func_from_str() {
        for k in Elementwise::ALL {
            if let Ok((key, _)) = elementwise_op_func("probe", *k) {
                // Panics on an unrecognized key; reaching the assert means the key is in the table.
                let f = crate::emit::op_func_from_str(key.op_func());
                assert!(
                    !f.name().is_empty(),
                    "{k:?} → {key:?} has no dxp opFuncName"
                );
            }
        }
    }

    /// ⭐ THE KEY IS NOT THE dxp SPELLING, and the two that differ are pinned here so the distinction
    /// cannot be "tidied away". `multiply` → `OpFunc::Multiply` → dxp `"mul"`; `gelu` →
    /// `OpFunc::Gelu` → dxp `"gelufwd"`. The descriptor's `opFuncName` comes from `OpFunc::name()`;
    /// the key above is the INPUT to `op_func_from_str` and names the descriptor.
    #[test]
    fn the_two_keys_that_differ_from_their_dxp_spelling_still_differ() {
        use crate::emit::op_func_from_str;
        assert_eq!(op_func_from_str("multiply").name(), "mul");
        assert_eq!(op_func_from_str("gelu").name(), "gelufwd");
        // And the ones that agree, agree — including `sub`, the key this pass admitted.
        assert_eq!(op_func_from_str("sub").name(), "sub");
        assert_eq!(op_func_from_str("add").name(), "add");
        assert_eq!(op_func_from_str("silu").name(), "silu");
    }

    /// ⛔ THE GUARD AS A PROPERTY, SWEPT — because the Kani proofs below CANNOT RUN TODAY. Kani
    /// 0.67.0 ships rustc 1.93.0-nightly and `ktir-core` declares `rust-version = 1.94`, so
    /// `cargo kani` fails before it compiles anything ("Found 0 compilation errors") — which is true
    /// of this crate's PRE-EXISTING proofs too, not just these. So the property gets a concrete grid
    /// as well: over every `(rows, cols)` pair for the output and each input, the guard admits the
    /// set IFF every input matches the output exactly. 81 binary cases and 9 unary ones.
    #[test]
    fn the_extent_guard_admits_exactly_the_agreeing_operand_sets_over_a_grid() {
        const EXTENTS: [(u32, u32); 9] = [
            (1, 1),
            (1, 64),
            (1, 128),
            (2, 1),
            (2, 64),
            (2, 128),
            (4, 1),
            (4, 64),
            (4, 128),
        ];
        for o in EXTENTS {
            let out = reg(7, o.0, o.1, true);
            // UNARY: one input, so the quantifier is exercised at arity 1. The basis is the
            // output's own rows — `reg` mints a whole-view region, the shape `pointwise_rows`
            // reads `v_rows` off.
            for a in EXTENTS {
                let ins = [reg(5, a.0, a.1, false)];
                assert_eq!(
                    pointwise_extents_agree("p", "Elementwise(Silu)", &ins, &out, o.0).is_ok(),
                    a == o,
                    "unary out={o:?} in={a:?}"
                );
            }
            // BINARY: admitted only when BOTH inputs match — neither operand may be the broadcast.
            for a in EXTENTS {
                for b in EXTENTS {
                    let ins = [reg(5, a.0, a.1, false), reg(6, b.0, b.1, false)];
                    assert_eq!(
                        pointwise_extents_agree("p", "Elementwise(Add)", &ins, &out, o.0).is_ok(),
                        a == o && b == o,
                        "binary out={o:?} in0={a:?} in1={b:?}"
                    );
                }
            }
        }
    }

    /// ⛔ THE TWO FORMS OF #1112 — the row-split view leak, at the guard that refused it. A
    /// row-split program (the gelu longhand at m=64, c=4096: `EW_LX_ELEMS` blocks of 42 rows)
    /// spells one chain per block over ONE value: the head block's ops sweep `[0,42)` of a
    /// 64-row view, the tail's `[42,64)`. A pointwise op's tiles state their OWN windows as
    /// their extents (`whole_function`'s `at_own_extent`), and its intermediates are minted
    /// at the PIECE the sweep states — so the guard admits TWO forms: the operand's OWN
    /// window (`r_len` rows inside a taller view — the split chain's loads and minted pieces)
    /// and, as evidence only the folded family leader states, the view itself (cover
    /// `(0, v_rows)` spanning every member's load, the family's proven hull). These fixtures
    /// pin the matrix: every green form above stays admitted, and the near-misses — a window
    /// at a basis that is neither its own height nor its view, a tail window read at the node
    /// basis, a whole-view input at the wrong height — stay refused.
    #[test]
    fn the_extent_guard_admits_the_row_split_forms_and_refuses_the_near_misses() {
        // THE measured geometry: m=64 rows split at 42 (`EW_LX_ELEMS`), so the head window is
        // `[0,42)` and the tail `[42,64)` of one `[64, ·]` value; 4096 columns throughout.
        let cols = 4096u32;
        let v = 64u32;
        let head = split(5, v, 0, 42, cols);
        let tail = split(5, v, 42, 22, cols);
        let out = reg(7, 42, cols, true);
        // THE HEAD, at its own window basis — the form the old guard refused (#1112's
        // MISSING-LOWERING): the input states a plain window of a taller view.
        assert!(pointwise_extents_agree("p", "Elementwise(Mul)", &[head], &out, 42).is_ok());
        // THE TAIL, at its own window basis — the form that could not even be STATED before
        // (the old mint shrank the view to the piece, so `[42,64)` fit nothing).
        let tail_out = reg(7, 22, cols, true);
        assert!(pointwise_extents_agree("p", "Elementwise(Mul)", &[tail], &tail_out, 22).is_ok());
        // THE FOLDED FAMILY LEADER, at the node basis — one descriptor sweeping the whole
        // view while the member loads state their own blocks: admitted by the VIEW form,
        // cover `(0, v_rows)` as evidence.
        let node_out = reg(7, v, cols, true);
        assert!(pointwise_extents_agree("p", "Elementwise(Mul)", &[head], &node_out, v).is_ok());
        assert!(
            pointwise_extents_agree(
                "p",
                "Elementwise(Mul)",
                &[reg(5, v, cols, false)],
                &node_out,
                v
            )
            .is_ok()
        );
        // ⛔ THE NEAR-MISSES stay refused. A window at a basis that is neither its own height
        // nor its view (the head read as if the node swept 50 rows — no descriptor states
        // this sweep):
        let mid = reg(7, 50, cols, true);
        assert!(pointwise_extents_agree("p", "Elementwise(Mul)", &[head], &mid, 50).is_err());
        // The TAIL at the node basis — the honest store-side refusal: a node-basis
        // descriptor would read the value's unwritten head rows (the store side's own
        // ruling, unchanged here):
        assert!(pointwise_extents_agree("p", "Elementwise(Mul)", &[tail], &node_out, v).is_err());
        // A whole-view input at the wrong height (the guard's original law, kept):
        let wrong = reg(7, 32, cols, true);
        assert!(
            pointwise_extents_agree(
                "p",
                "Elementwise(Mul)",
                &[reg(5, v, cols, false)],
                &wrong,
                32
            )
            .is_err()
        );
        // A window past its view (`r_start + r_len > v_rows` — nothing places this):
        let past = split(5, v, 42, 42, cols);
        assert!(
            pointwise_extents_agree(
                "p",
                "Elementwise(Mul)",
                &[past],
                &reg(7, 42, cols, true),
                42
            )
            .is_err()
        );
    }

    // ── THE CONVERT CORNER — the m64/m96 gelu_longhand MISSING-LOWERING, closed ────────────────
    //
    // ⛔⛔⛔ THE MOVED REFUSAL. At 8ba2f8aa71 the m64/m96 cells still refused, at the WALK:
    // "`ArithMulf`'s swept operands state one window (rows [0, 42)) over DIFFERENT views (42
    // and 64 rows)". The 42 is the split piece of one operand (the minted intermediate, its
    // own value at the piece's height), the other is the unsplit 64-row parameter — TWO VALUES
    // each stating the sweep in their own frame, which the view-equality clause read as one
    // value behind two views. The walk's law now refuses only ONE VALUE over two views
    // (`swept_window_agrees`), and this door places each frame: the piece WHOLE, the
    // parameter's load a ROW BAND of its parent (`RowWindow`), the parent's row count stated as
    // the `mb` PITCH so the walk strides the parent's column planes at the parent's pitch — the
    // walk's back gap, past the band's WHOLE sweep.

    /// The `maxDimSizes_` of one operand's allocate node — the wire's own statement of the
    /// walk (a reconstructing walk is all `-1`; a row-major one pins its swept extents and a
    /// window's). `ldsIdx_` is the arg's own index.
    fn walk_of(op: &EmittedOp<crate::collective::TpWorld<1>>, lds: u32) -> serde_json::Value {
        let dsc = op.op.as_ref().expect("a descriptor").dscs_.dsc();
        serde_json::to_value(
            &dsc.scheduleTree_
                .iter()
                .find(|n| n.nodeType_ == "allocate" && n.ldsIdx_ == lds)
                .expect("an allocate node per operand")
                .maxDimSizes_,
        )
        .expect("the walk serializes")
    }

    /// The `backGapCore_` of one operand's allocate node (`null` when it states none) and the op's
    /// WHOLE `mb` sweep (`N_.mb_`) — the two numbers the back-gap law relates.
    fn gap_of(op: &EmittedOp<crate::collective::TpWorld<1>>, lds: u32) -> (serde_json::Value, i64) {
        let dsc = op.op.as_ref().expect("a descriptor").dscs_.dsc();
        let node = dsc
            .scheduleTree_
            .iter()
            .find(|n| n.nodeType_ == "allocate" && n.ldsIdx_ == lds)
            .expect("an allocate node per operand");
        (
            serde_json::to_value(node.backGapCore_).expect("the gap serializes"),
            i64::from(
                dsc.space
                    .n()
                    .get(crate::wire::Dim::Mb)
                    .expect("an mb sweep"),
            ),
        )
    }

    /// A band of a `parent`-row tensor swept `rows`: the walk reconstructs, the op sweeps the
    /// band's whole `rows`, and the operand carries `backGapCore_ {mb: {"-1": "<parent − rows>"}}`,
    /// the gap past the whole sweep.
    fn assert_band_pitch(
        op: &EmittedOp<crate::collective::TpWorld<1>>,
        lds: u32,
        parent: u32,
        rows: u32,
        what: &str,
    ) {
        let walk = walk_of(op, lds);
        assert!(
            walk.as_array()
                .is_some_and(|w| !w.is_empty() && w.iter().all(|e| e.as_i64() == Some(-1))),
            "{what}: the walk reconstructs — never pinned to the parent's rows: {walk}"
        );
        let (gap, swept) = gap_of(op, lds);
        assert_eq!(
            swept,
            i64::from(rows),
            "{what}: the op sweeps the band's {rows} rows"
        );
        assert_eq!(
            gap,
            serde_json::json!({"mb": {"-1": (parent - rows).to_string()}}),
            "{what}: the parent's {parent}-row pitch is the back gap past the band's {rows} rows"
        );
    }

    /// ⭐⭐⭐ THE LEAD'S OWN FIXTURE — the Mulf the moved refusal named: one operand the
    /// converted 42-row PIECE (a whole `[42, 2048]` value), the other the whole 64-row VALUE's
    /// load of the same window `[0, 42)`. One window, two frames, TWO VALUES — the door places
    /// each: the piece whole, the load a row band stating the parent's 64-row pitch as its back gap
    /// (`64 − 42`); the tail block's load sits at the band's corner (2688 elements in, gap `64 −
    /// 22`). `cols = 2048` is one stick a core; at 4096 the same pitch carries
    /// (`a_band_wider_than_one_stick_a_core_lowers_through_its_back_gap`).
    #[test]
    fn a_split_piece_beside_its_parent_load_states_one_window_two_frames() {
        let cols = 2048u32;
        // HEAD: piece `[0,42)` of its own 42-row value, load `[0,42)` of the 64-row parameter.
        let head = node(
            reg(6, 42, cols, false),
            split(5, 64, 0, 42, cols),
            reg(7, 42, cols, true),
        );
        let mut sym = 0i64;
        let ops = elementwise("mulf_s9", Elementwise::Mul, &head, &[], &mut sym, None)
            .expect("two values each state the sweep in their own frame");
        assert_eq!(ops.len(), 1, "one pointwise op, not a decomposition");
        // The load (arg 1) states the parent's pitch as its back gap, its walk reconstructing
        // (`maxDimSizes_` is a size cap only); the piece (arg 0) and output (arg 2) state no gap.
        assert_band_pitch(&ops[0], 1, 64, 42, "the head load");
        assert_eq!(
            gap_of(&ops[0], 0).0,
            serde_json::Value::Null,
            "the whole piece states no gap"
        );
        assert_eq!(
            gap_of(&ops[0], 2).0,
            serde_json::Value::Null,
            "the whole output states no gap"
        );
        assert_eq!(
            walk_of(&ops[0], 0),
            serde_json::json!([-1, -1]),
            "the piece is its own value"
        );
        assert_eq!(
            walk_of(&ops[0], 2),
            serde_json::json!([-1, -1]),
            "the output piece is its own value"
        );
        assert_eq!(bound_at(&ops[0], "t5"), 0, "the head band's corner is 0");
        // TAIL: piece `[0,22)` of its own 22-row value, load `[42,64)` of the same parameter.
        let tail = node(
            reg(6, 22, cols, false),
            split(5, 64, 42, 22, cols),
            reg(7, 22, cols, true),
        );
        let ops = elementwise("mulf_s10", Elementwise::Mul, &tail, &[], &mut sym, None)
            .expect("the tail pairing lowers the same way");
        assert_band_pitch(&ops[0], 1, 64, 22, "the tail load");
        assert_eq!(
            bound_at(&ops[0], "t5"),
            42 * 64,
            "the tail band's corner is the parent's own `rc_of` nest: 42·64 = {}",
            42 * 64
        );
    }

    /// ⭐ THE BAND CONVERT — the chain's per-block `dl16tofp32`: the input a `[rows, cols]`
    /// band of the 64-row parameter, the output the whole minted fp32 piece. The input arg
    /// states the parent's row count as its `mb` PITCH (the back gap `64 − rows` past the band's
    /// whole sweep — the rank-3 row-blocked form the narrowing fp32 convert keeps), the output
    /// piece reconstructs, and each side sits at its own corner: the head at 0, the tail at 2688.
    #[test]
    fn a_band_convert_declares_the_parent_and_places_the_corner() {
        let cols = 4096u32;
        let head = vec![split(5, 64, 0, 42, cols), reg(6, 42, cols, true)];
        let mut sym = 0i64;
        let ops = convert("cvt_s1", ConvertKind::Dl16ToFp32, &head, &mut sym, None)
            .expect("the head convert lowers as a band");
        assert_eq!(ops.len(), 1);
        assert_band_pitch(&ops[0], 0, 64, 42, "the head band input");
        assert_eq!(
            walk_of(&ops[0], 1),
            serde_json::json!([-1, -1, -1]),
            "the output piece is its own value"
        );
        assert_eq!(bound_at(&ops[0], "t5"), 0, "the head band's corner is 0");
        assert_eq!(bound_at(&ops[0], "t6"), 0, "the piece's corner is 0");
        let tail = vec![split(5, 64, 42, 22, cols), reg(6, 22, cols, true)];
        let ops = convert("cvt_s2", ConvertKind::Dl16ToFp32, &tail, &mut sym, None)
            .expect("the tail convert lowers as a band");
        assert_band_pitch(&ops[0], 0, 64, 22, "the tail band input");
        assert_eq!(
            bound_at(&ops[0], "t5"),
            42 * 64,
            "the tail band's corner is the parent's own nest: 42·64 = {}",
            42 * 64
        );
    }

    /// The one-stick band states the same pitch: it keeps the flat corner, and its input states the
    /// parent's 64-row pitch past the 22 swept rows (`64 − 22`).
    #[test]
    fn a_one_stick_band_convert_states_the_parent_pitch_too() {
        let band = vec![split(5, 64, 42, 22, 64), reg(6, 22, 64, true)];
        let mut sym = 0i64;
        let ops = convert("cvt_s3", ConvertKind::Dl16ToFp32, &band, &mut sym, None)
            .expect("a one-stick band lowers by the band law");
        assert_eq!(ops.len(), 1);
        assert_band_pitch(&ops[0], 0, 64, 22, "the one-stick band input");
        assert_eq!(
            walk_of(&ops[0], 1),
            serde_json::json!([-1, -1, -1]),
            "the output piece is its own value"
        );
        assert_eq!(
            gap_of(&ops[0], 1).0,
            serde_json::Value::Null,
            "the whole output piece states no gap"
        );
        assert_eq!(
            bound_at(&ops[0], "t5"),
            42 * 64,
            "the flat corner the rotate-half form addresses"
        );
    }

    /// ⛔ THE NEAR-MISSES. A band whose `r_len` is not the op's rows is a different computation
    /// wearing the op's name; a band at a sub-stick column corner sits mid-plane and no
    /// stick-major presentation of the parent reaches its bytes; a band narrower than the
    /// device width has no whole view to widen (the β admission is a whole-view statement), so
    /// it would read words of the parent's rows the caller never staged.
    #[test]
    fn the_band_near_misses_refuse_by_name() {
        // `r_len` ≠ rows — refused at the band's own law, naming the sweep.
        let Err(e) = band_corner("p", 42, &split(5, 64, 0, 21, 4096), Df::Fp16) else {
            panic!("a band must state the op's whole row sweep");
        };
        assert!(
            e.message.contains("sweeps 42 rows"),
            "names the sweep: {}",
            e.message
        );
        // A band past its parent's last row.
        let Err(e) = band_corner("p", 42, &split(5, 64, 42, 42, 4096), Df::Fp16) else {
            panic!("a band past the parent's last row addresses bytes it does not have");
        };
        assert!(
            e.message.contains("passes the parent's last row"),
            "names the parent: {}",
            e.message
        );
        // A sub-stick column corner — mid-plane, refused by `row_window_of`'s own law.
        let mid_plane = Region {
            c_start: 32,
            ..split(5, 64, 42, 22, 4096)
        };
        let Err(e) = band_corner("p", 22, &mid_plane, Df::Fp16) else {
            panic!("a sub-stick corner sits mid-plane");
        };
        assert!(
            e.message.contains("not a whole 64-lane stick"),
            "names the stick law: {}",
            e.message
        );
        // A sub-device-width BAND — the β admission is whole-view or refused, and a band has
        // no whole view.
        let narrow = vec![split(5, 64, 0, 42, 32), reg(6, 42, 32, true)];
        let mut sym = 0i64;
        let Err(e) = convert::<crate::collective::TpWorld<1>>(
            "cvt_s4",
            ConvertKind::Dl16ToFp32,
            &narrow,
            &mut sym,
            None,
        ) else {
            panic!("a sub-width band would read words the caller never staged");
        };
        assert!(
            e.message.contains("no whole view to widen"),
            "names the β law: {}",
            e.message
        );
    }

    /// ⭐ THE WHOLE FAMILY STILL SEEDS — the seeded form's gate now also demands every
    /// operand's VIEW at the op's own rows (a split piece's head block has every corner 0 but
    /// a taller view, and seeding it would declare the parent a piece-sized tensor of its
    /// own). The control: an all-whole family keeps the seeded form — one op, every walk
    /// reconstructing, no parent declaration crept in.
    #[test]
    fn a_whole_family_still_seeds_with_no_declaration() {
        let cols = 4096u32;
        let r = node(
            reg(5, 42, cols, false),
            reg(6, 42, cols, false),
            reg(7, 42, cols, true),
        );
        let mut sym = 0i64;
        let ops = elementwise("mulf_s11", Elementwise::Mul, &r, &[], &mut sym, None)
            .expect("the whole family is the ordinary case");
        assert_eq!(ops.len(), 1);
        for lds in 0..3u32 {
            assert_eq!(
                walk_of(&ops[0], lds),
                serde_json::json!([-1, -1]),
                "arg {lds}: a whole value reconstructs"
            );
        }
    }

    /// The arity of every key, against the arithmetic the op IS. Unary functions take one operand and
    /// binary ones take two; getting this wrong makes `split_out` accept the wrong parameter count
    /// and `pointwise_tile_op` declare the wrong operand count to the LX budget.
    #[test]
    fn the_declared_arities_are_the_arithmetic() {
        for (k, want) in [
            (Elementwise::Exp, 1usize),
            (Elementwise::Rsqrt, 1),
            (Elementwise::Sqrt, 1),
            (Elementwise::Abs, 1),
            (Elementwise::Reciprocal, 1),
            (Elementwise::Sigmoid, 1),
            (Elementwise::Tanh, 1),
            (Elementwise::Mish, 1),
            (Elementwise::RealDiv, 2),
            (Elementwise::Maximum, 2),
            (Elementwise::Minimum, 2),
            (Elementwise::Sub, 2),
            (Elementwise::Equal, 2),
            (Elementwise::Where, 3),
            (Elementwise::Identity, 1),
        ] {
            assert_eq!(elementwise_op_func("p", k).unwrap().1, want, "{k:?} arity");
        }
    }

    // ── THE COLUMN-BLOCKED CHUNK — the 12b gemma-4 garbage class ─────────────────────────────
    //
    // ⛔⛔⛔ THE MEASURED DEFECT. `subtile_ir.rs` column-tiles a wide `EwKind::Mul` (and `Add`/
    // `Silu`/`ScalarMul`) into nb-blocks sharing ONE output tensor; this door emitted every
    // chunk at offset 0, so chunk 1 re-computed chunk 0's columns at base 0 and the columns past
    // the first block were NEVER WRITTEN. On the 12b card run the gated-act product
    // `t1121[8192..15360]` was ALL ZERO at every one of 48 layers and the down-GEMM contracted a
    // half-zero activation into garbage. The tiny fixture never split (one block), which is why
    // the class was invisible at small geometry. `silumul` already carried its
    // corners; these tests pin the DENSE door doing the same.

    /// A region whose window is the column block `[c_start, c_start+c_len)` of a wider
    /// `[rows, v_cols]` view — the shape `regions()` reports for a column-chunked node's
    /// parameters (`load_region`/`store_region` put the corner on the access tile).
    fn chunked(tid: u32, rows: u32, c_start: u32, c_len: u32, v_cols: u32, is_out: bool) -> Region {
        Region {
            tid,
            v_rows: crate::extent::Extent::lit(rows),
            v_cols: crate::extent::Extent::lit(v_cols),
            r_start: 0,
            c_start,
            r_len: crate::extent::Extent::lit(rows),
            c_len: crate::extent::Extent::lit(c_len),
            r_cover: (0, rows),
            c_cover: (c_start, c_start + c_len),
            is_out,
            elem: ktir_core::dtypes::DType::F16,
            band: None,
        }
    }

    /// The second chunk of a `[25, 15360]` MLP intermediate — THE measured node: the 12b gemma-4
    /// gated-act product, blocked at nb=8192 into `[0,8192)` + `[8192,15360)`. Descriptor 594
    /// (`594_multiply_o1121`, out=7168) was field-identical to descriptor 593 except width — no
    /// offset anywhere — and `t1121[:, 8192:15360]` read back zero.
    fn mlp_chunks() -> (Vec<Region>, u32, u32, u32) {
        let rows = 25u32;
        let c0 = 8192u32;
        let c1 = 7168u32;
        let r = vec![
            chunked(5, rows, c0, c1, 15360, false),
            chunked(6, rows, c0, c1, 15360, false),
            chunked(7, rows, c0, c1, 15360, true),
        ];
        (r, rows, c0, c1)
    }

    /// ⛔ THE OUTPUT'S PER-CORE START SITS AT THE CHUNK'S STICK-BLOCK CORNER, NOT AT BASE 0.
    /// Column `c` of a `[rows, full_cols]` stick-blocked tensor starts at
    /// `(c/64)·(rows·64)` elements — NOT `c` (the flat index), which is equal only at `rows==1`.
    /// This is the number the card's `startAddressCoreCorelet_` carries, so it is the number the
    /// 12b dump measured zero against.
    #[test]
    fn a_column_blocked_chunk_writes_at_its_stick_block_corner() {
        let (r, rows, c0, c1) = mlp_chunks();
        let mut sym = 0i64;
        let ops = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s23",
            Elementwise::Mul,
            &r,
            &[],
            &mut sym,
            None,
        )
        .expect("a dense column-blocked chunk is exactly the arm that exists for it");
        assert_eq!(ops.len(), 1);
        let sdsc = ops[0]
            .op
            .as_ref()
            .expect("a dense elementwise op carries a descriptor");
        // The output operand is the LAST allocate node (inputs first, output last).
        let out_node = sdsc
            .placed()
            .rfind(|n| n.nodeType_ == "allocate")
            .expect("an allocate node per operand, the output last");
        let start: u64 = out_node.base();
        // The intra-tensor element offset: `(8192/64)·(25·64)` = 128·1600 = 204800 elements = 409600 B.
        // The per-core start folds the (single-core) work-slice offset onto the segment base, so the
        // DELTA from the segment base is the corner — computed here as the difference against the
        // chunk-0 twin's start, which cancels every segment/arg term both share.
        let (r0, ..) = mlp_chunks_at_zero();
        let mut sym0 = 0i64;
        let ops0 = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s22",
            Elementwise::Mul,
            &r0,
            &[],
            &mut sym0,
            None,
        )
        .expect("chunk 0 lowers identically");
        let out0 = ops0[0]
            .op
            .as_ref()
            .expect("descriptor")
            .placed()
            .rfind(|n| n.nodeType_ == "allocate")
            .expect("output allocate");
        let start0: u64 = out0.base();
        let expect = ((c0 / FP16_ELEMS_PER_STICK) as u64)
            * (rows as u64)
            * (FP16_ELEMS_PER_STICK as u64)
            * 2;
        assert_eq!(
            start - start0,
            expect,
            "chunk 1's output start must sit {expect} B past chunk 0's — the stick-block corner \
             `(c/64)·(rows·64)` of the [25, 15360] intermediate, not the flat {c0}·2 = {} B",
            c0 * 2
        );
        let _ = c1;
    }

    /// Chunk 0 of the same pair — whole-tensor-shaped windows at corner 0 (the control the
    /// delta above cancels against).
    fn mlp_chunks_at_zero() -> (Vec<Region>, u32, u32, u32) {
        let rows = 25u32;
        let r = vec![
            chunked(5, rows, 0, 8192, 15360, false),
            chunked(6, rows, 0, 8192, 15360, false),
            chunked(7, rows, 0, 8192, 15360, true),
        ];
        (r, rows, 0, 8192)
    }

    /// ⛔ AND THE INPUTS READ AT THE SAME CORNER — a multiply whose operands sit at base 0 while
    /// its output writes the corner would recompute chunk 0's values into chunk 1's columns.
    #[test]
    fn a_column_blocked_chunk_reads_its_inputs_at_the_same_corner() {
        let (r, rows, c0, _c1) = mlp_chunks();
        let mut sym = 0i64;
        let ops = elementwise("mul_s23", Elementwise::Mul, &r, &[], &mut sym, None)
            .expect("the chunk lowers");
        let (r0, ..) = mlp_chunks_at_zero();
        let mut sym0 = 0i64;
        let ops0 = elementwise("mul_s22", Elementwise::Mul, &r0, &[], &mut sym0, None)
            .expect("chunk 0 lowers");
        let starts = |ops: &Vec<EmittedOp<crate::collective::TpWorld<1>>>| -> Vec<u64> {
            ops[0]
                .op
                .as_ref()
                .expect("descriptor")
                .placed()
                .filter(|n| n.nodeType_ == "allocate")
                .map(|n| n.base())
                .collect()
        };
        let s1 = starts(&ops);
        let s0 = starts(&ops0);
        assert_eq!(s1.len(), s0.len(), "same operand count");
        let expect = ((c0 / FP16_ELEMS_PER_STICK) as u64)
            * (rows as u64)
            * (FP16_ELEMS_PER_STICK as u64)
            * 2;
        for (a, b) in s1.iter().zip(s0.iter()) {
            assert_eq!(
                a - b,
                expect,
                "every operand — inputs and output alike — moves by the corner"
            );
        }
    }

    /// ⭐ UNEQUAL CORNERS ARE CARRIED PER-OPERAND, not refused: a rotate-half rope pairs the
    /// halves' windows over ONE view (`x1` at columns `[0, 64)` against `x2` at `[64, 128)` of the
    /// same tensor), and each product's operands sit at their OWN corners — no single shared
    /// corner states that. The law here used to refuse every unequal pair, because the tiling
    /// front end mints one window per operand set and nothing else was known to reach the arm;
    /// the per-operand window emission makes the corner an operand fact, and the class law
    /// ([`column_windows_are_honoured`]) is what holds each binding to its own region's corner.
    #[test]
    fn unequal_input_corners_are_carried_per_operand() {
        let rows = 25u32;
        let r = vec![
            chunked(5, rows, 8192, 7168, 15360, false),
            chunked(6, rows, 0, 7168, 15360, false),
            chunked(7, rows, 8192, 7168, 15360, true),
        ];
        let mut sym = 0i64;
        let ops = elementwise("mul_s23", Elementwise::Mul, &r, &[], &mut sym, None)
            .expect("operands at different corners lower, each at its own");
        // The class law holds every binding to its OWN region's corner — t6 at 0, t5 and the
        // output at the stick-block corner of column 8192.
        column_windows_are_honoured("mul_s23", &r, &ops)
            .expect("each operand is addressed at its own corner");
        let off = |ops: &Vec<EmittedOp<crate::collective::TpWorld<1>>>, buf: String| {
            ops[0]
                .arg_bindings
                .iter()
                .find(|b| b.buffer == buf)
                .unwrap_or_else(|| panic!("a binding for {buf}"))
                .offset_elems
        };
        assert_eq!(off(&ops, r[1].name()), 0, "t6 reads at its own corner 0");
        let corner = (8192 / FP16_ELEMS_PER_STICK) * rows * FP16_ELEMS_PER_STICK;
        assert_eq!(off(&ops, r[0].name()), corner, "t5 reads at its own corner");
        assert_eq!(
            off(&ops, r[2].name()),
            corner,
            "the output writes its own corner"
        );
    }

    /// ⛔ THE BROADCAST/PER-ROW ARMS CANNOT CARRY A CORNER — refused by name, the same contract
    /// `base_addressed` states for a row corner.
    #[test]
    fn a_column_corner_on_a_broadcast_or_per_row_operand_is_refused() {
        let rows = 25u32;
        // A broadcast operand at a corner (the Col flag shape, input 1 `[25,1]`).
        let rb = vec![
            chunked(5, rows, 8192, 7168, 15360, false),
            chunked(6, rows, 8192, 1, 15360, false),
            chunked(7, rows, 8192, 7168, 15360, true),
        ];
        let mut sym = 0i64;
        let Err(e) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &rb,
            &[None, Some(BcastAxis::Col)],
            &mut sym,
            None,
        ) else {
            panic!("a broadcast arm at a column corner must refuse")
        };
        assert!(
            e.message.contains("column corner"),
            "names the corner and the arm: {}",
            e.message
        );
        // The per-row chain: a `[rows, 1]` output at a corner (a binary Sub, the softmax's
        // running-subtract shape).
        let pr = vec![
            chunked(5, rows, 8192, 8192, 15360, false),
            chunked(6, rows, 8192, 8192, 15360, false),
            chunked(7, rows, 8192, 1, 15360, true),
        ];
        let Err(e2) = elementwise::<crate::collective::TpWorld<1>>(
            "sub_s3",
            Elementwise::Sub,
            &pr,
            &[],
            &mut sym,
            None,
        ) else {
            panic!("the per-row arm at a column corner must refuse")
        };
        assert!(
            e2.message.contains("column corner"),
            "names the corner and the arm: {}",
            e2.message
        );
    }

    /// The lowest per-core start address of each operand's allocate node, in operand order.
    fn operand_bases(ops: &[EmittedOp<crate::collective::TpWorld<1>>]) -> Vec<u64> {
        ops[0]
            .op
            .as_ref()
            .expect("descriptor")
            .placed()
            .filter(|n| n.nodeType_ == "allocate")
            .map(|n| n.base())
            .collect()
    }

    /// ⛔⛔⛔ A COLUMN-CHUNKED SCALARMUL's PIECES TILE ITS ROW EXACTLY ONCE — the granite logits.
    ///
    /// `subtile_ir.rs` column-tiles granite's `logits_scaling` multiply over the lm_head's 49155
    /// columns into `n_blocks(49155, 8192)`: six 8192-wide pieces and a 3-wide tail, sharing one
    /// input and one output tensor. MEASURED on the card's baked suffix (granite-3.1-2b, every
    /// granite suffix dump on the pod): all seven pieces are the SAME descriptor, field for field,
    /// reading and writing columns `[0, 8192)` at one base. So logits `8192..49155` were never
    /// written, and the card never emitted a token id at or above 8192 that a stale byte did not
    /// happen to favour (0.60% of 130,572 emitted ids, against 25.9% of the fp32 references').
    ///
    /// Each piece's input and output must move by its own stick-block corner `(c/64)·(rows·64)`
    /// from piece 0's, the scale must not move, and the corners must cover `[0, 49155)` once, at
    /// the decode row count and at a prompt chunk's.
    #[test]
    fn a_column_chunked_scalarmul_pieces_tile_the_logits_row_once() {
        const VOCAB: u32 = 49155;
        const NB: u32 = 8192;
        for rows in [1u32, 4] {
            let mut pieces = Vec::new();
            let mut c = 0;
            while c < VOCAB {
                let len = NB.min(VOCAB - c);
                let r = vec![
                    chunked(5, rows, c, len, VOCAB, false),
                    chunked(7, rows, c, len, VOCAB, true),
                ];
                let mut sym = 0i64;
                let ops = scalarmul_scaled(
                    "scalarmul_s1",
                    &ScaleSource::Bound { tid: 99 },
                    None,
                    &r,
                    &mut sym,
                    None,
                )
                .unwrap_or_else(|e| panic!("piece at column {c} lowers: {}", e.message));
                assert_eq!(ops.len(), 1, "one descriptor per piece");
                pieces.push((c, len, operand_bases(&ops)));
                c += len;
            }
            assert_eq!(pieces.len(), 7, "six 8192-wide pieces and the 3-wide tail");
            let (_, _, base0) = &pieces[0];
            let bytes_per_col = u64::from(rows) * 2;
            let mut covered = 0u32;
            for (c, len, bases) in &pieces {
                let [x, scale, out] = bases[..] else {
                    panic!("operands [x, scale, out], got {bases:?}")
                };
                let corner = u64::from(*c) * bytes_per_col;
                assert_eq!(
                    x - base0[0],
                    corner,
                    "rows {rows}: the piece at column {c} reads its own columns"
                );
                assert_eq!(scale, base0[1], "rows {rows}: the scale does not move");
                assert_eq!(
                    out - base0[2],
                    corner,
                    "rows {rows}: the piece at column {c} writes its own columns"
                );
                assert_eq!(
                    ((out - base0[2]) / bytes_per_col) as u32,
                    covered,
                    "rows {rows}: each piece starts where the previous one ended"
                );
                covered += len;
            }
            assert_eq!(covered, VOCAB, "rows {rows}: the pieces cover the row once");
        }
    }

    /// ⛔ THE CLASS GUARD SEES THE EMISSION. Every column-tiled body that honours its corner passes
    /// `column_windows_are_honoured` (elementwise, silumul and scalarmul at the MLP chunk, scalarmul at
    /// a logits piece), and the SAME ops with one operand moved back to the buffer base — the shape both
    /// measured defects emitted — are refused naming the op and the tensor.
    #[test]
    fn the_column_window_guard_passes_honoured_pieces_and_refuses_a_piece_at_the_base() {
        let (r, ..) = mlp_chunks();
        let mut sym = 0i64;
        let ew = elementwise::<crate::collective::TpWorld<1>>(
            "mul_s23",
            Elementwise::Mul,
            &r,
            &[],
            &mut sym,
            None,
        )
        .unwrap();
        column_windows_are_honoured("mul_s23", &r, &ew).expect("elementwise honours its window");
        let sm = silumul::<crate::collective::TpWorld<1>>("silumul_s23", &r, &mut sym, None)
            .unwrap_or_else(|e| panic!("{}", e.message));
        column_windows_are_honoured("silumul_s23", &r, &sm).expect("silumul honours its window");
        let logits = vec![
            chunked(5, 1, 8192, 8192, 49155, false),
            chunked(7, 1, 8192, 8192, 49155, true),
        ];
        let mut ops = scalarmul_scaled::<crate::collective::TpWorld<1>>(
            "scalarmul_s1",
            &ScaleSource::Bound { tid: 99 },
            None,
            &logits,
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        column_windows_are_honoured("scalarmul_s1", &logits, &ops)
            .expect("the logits piece honours its window");
        // The old emission: the output written at the base.
        let out = ops[0]
            .arg_bindings
            .iter_mut()
            .find(|b| b.buffer == logits[1].name())
            .expect("the output's binding");
        out.offset_elems = 0;
        let Err(e) = column_windows_are_honoured("scalarmul_s1", &logits, &ops) else {
            panic!("a piece written at the buffer base must be refused")
        };
        assert!(
            e.message.contains("t7") && e.message.contains("columns 8192..16384"),
            "names the tensor and its window: {}",
            e.message
        );
    }

    // ── THE SCALARMUL'S OWN TWO FORMS — the #1112 row-split view leak, restated at the
    // multiply-by-a-scalar ────────────────────────────────────────────────────────────────────
    //
    // ⛔ THE SAME LAW THE ELEMENTWISE DOOR STATES, AT THE OP WHOSE SECOND OPERAND IS A SCALAR. A
    // row-split chain's ScalarMul sweeps a row band of a taller value — the head block `[0,42)`
    // of a 64-row view, the tail `[42,64)` — and the door's input is now TWO FORMS picked by the
    // input's frame: the whole view a column window (the bytes every whole-tensor program has
    // always baked), the band a `RowWindow` through `band_corner` CARRYING the parent's row
    // count. These fixtures pin the matrix: both bands declare the parent and sit at their own
    // corners, the whole input keeps the column-window form, and a band that is not the op's
    // whole row sweep is refused by name.

    /// ⭐ THE HEAD BAND — a split piece's head block, `[0,42)` of a `[64, ·]` value, under a
    /// whole `[42, ·]` output: the input declares the parent, its pitch the back gap past the swept
    /// walk, at corner 0. A row-0 window of a taller parent must never take the column-window form,
    /// whose corner math strides at the op's own rows.
    #[test]
    fn a_head_band_scalarmul_declares_the_parent() {
        let cols = 2048u32;
        let r = vec![split(5, 64, 0, 42, cols), reg(7, 42, cols, true)];
        let mut sym = 0i64;
        let ops = scalarmul_scaled(
            "scalarmul_s2",
            &ScaleSource::Bound { tid: 99 },
            None,
            &r,
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the head band lowers: {}", e.message));
        assert_eq!(ops.len(), 1, "one descriptor, not a decomposition");
        assert_eq!(ops[0].op_name, "scalarmul_o7");
        assert_band_pitch(&ops[0], 0, 64, 42, "the head band input");
        assert_eq!(bound_at(&ops[0], "t5"), 0, "the head band's corner is 0");
        assert_eq!(
            bound_at(&ops[0], "t7"),
            0,
            "the output piece writes its base"
        );
    }

    /// ⭐ THE TAIL BAND — `[42,64)` of the same `[64, ·]` value under a whole `[22, ·]` output:
    /// the same parent declaration, and the corner at the parent's OWN nest — `rc_of(64, ·, 42,
    /// 0)` = 42·64 — never the op-rows pitch, which would read the head's rows as the tail's.
    /// `cols = 2048` is the one-stick-a-core geometry.
    #[test]
    fn a_tail_band_scalarmul_sits_at_the_parent_s_own_corner() {
        let cols = 2048u32;
        let r = vec![split(5, 64, 42, 22, cols), reg(7, 22, cols, true)];
        let mut sym = 0i64;
        let ops = scalarmul_scaled(
            "scalarmul_s3",
            &ScaleSource::Bound { tid: 99 },
            None,
            &r,
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the tail band lowers: {}", e.message));
        assert_eq!(ops.len(), 1, "one descriptor, not a decomposition");
        assert_band_pitch(&ops[0], 0, 64, 22, "the tail band input");
        assert_eq!(
            bound_at(&ops[0], "t5"),
            42 * 64,
            "the tail band's corner is the parent's own `rc_of` nest: 42·64 = {}",
            42 * 64
        );
    }

    /// A band wider than one stick a core lowers through its back gap: a `[42, ·]` band of a `[64,
    /// 4096]` parent (multi-stick cores) states `backGapCore_[mb] = 64 − 42`, its walk the swept
    /// one; the output reconstructs.
    #[test]
    fn a_band_wider_than_one_stick_a_core_lowers_through_its_back_gap() {
        let cols = 4096u32;
        let r = vec![split(5, 64, 0, 42, cols), reg(7, 42, cols, true)];
        let mut sym = 0i64;
        let ops = scalarmul_scaled::<crate::collective::TpWorld<1>>(
            "scalarmul_s5",
            &ScaleSource::Bound { tid: 99 },
            None,
            &r,
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("a 64-stick band lowers through its back gap: {}", e.message));
        assert_eq!(ops.len(), 1, "one descriptor, not a decomposition");
        assert_band_pitch(&ops[0], 0, 64, 42, "the banded input");
        assert_eq!(
            walk_of(&ops[0], 1),
            serde_json::json!([-1, -1]),
            "the whole output reconstructs"
        );
        assert_eq!(
            gap_of(&ops[0], 1).0,
            serde_json::Value::Null,
            "the whole output states no gap"
        );
    }

    /// ⭐ THE WHOLE INPUT KEEPS THE COLUMN-WINDOW FORM — the control: a whole-view input under a
    /// same-rows output reconstructs (no parent declaration crept in) and sits at corner 0, the
    /// bytes every whole-tensor ScalarMul has always baked.
    #[test]
    fn a_whole_scalarmul_input_keeps_the_column_window_form() {
        let cols = 4096u32;
        let r = vec![reg(5, 42, cols, false), reg(7, 42, cols, true)];
        let mut sym = 0i64;
        let ops = scalarmul_scaled(
            "scalarmul_s4",
            &ScaleSource::Bound { tid: 99 },
            None,
            &r,
            &mut sym,
            None,
        )
        .unwrap_or_else(|e| panic!("the whole family lowers: {}", e.message));
        assert_eq!(ops.len(), 1, "one descriptor, not a decomposition");
        assert_eq!(
            walk_of(&ops[0], 0),
            serde_json::json!([-1, -1]),
            "a whole value reconstructs — no parent declaration"
        );
        assert_eq!(
            bound_at(&ops[0], "t5"),
            0,
            "the whole input sits at its base"
        );
    }

    /// ⛔ THE NEAR-MISS — a band that sweeps fewer rows than the op is a different computation
    /// wearing the op's name: refused at `band_corner`'s own law, naming the tensor and the
    /// sweep.
    #[test]
    fn a_scalarmul_band_must_state_the_op_s_whole_row_sweep() {
        let cols = 4096u32;
        let r = vec![split(5, 64, 0, 21, cols), reg(7, 42, cols, true)];
        let mut sym = 0i64;
        let Err(e) = scalarmul_scaled::<crate::collective::TpWorld<1>>(
            "scalarmul_s5",
            &ScaleSource::Bound { tid: 99 },
            None,
            &r,
            &mut sym,
            None,
        ) else {
            panic!("a band must state the op's whole row sweep");
        };
        assert!(e.message.contains("t5"), "names the tensor: {}", e.message);
        assert!(
            e.message.contains("sweeps 42 rows"),
            "names the sweep: {}",
            e.message
        );
    }

    /// The one gather a program states: an `[entries, cols]` indirect tile of the table bound to
    /// `table` through the ids bound to `ids`, at entry 0, and its one load.
    fn gather_of_program(table: u32, ids: u32, entries: i64, cols: i64) -> Gather {
        use ktir_core::affine::{AffineExpr, AffineMap};
        use ktir_core::arena::Arena;
        use ktir_core::dtypes::DType;
        use ktir_core::irtype::IrType;
        let a: &'static Arena = Arena::global();
        let shaped = |op: Operation<'static>, dims: Vec<i64>, dt: DType| {
            op.with_attr(a, AttrKey::Shape, Attr::IntList(a.ints(dims)))
                .with_attr(a, AttrKey::Dtype, Attr::Dtype(dt))
        };
        let (p_t, p_i, zero, v_t, v_i, tile, load) =
            (Ssa(0), Ssa(1), Ssa(2), Ssa(3), Ssa(4), Ssa(5), Ssa(6));
        let sub = a.expr(AffineExpr::Add(
            a.expr(AffineExpr::Sym(1)),
            a.expr(AffineExpr::Dim(0)),
        ));
        let ops = vec![
            Operation::new(a, Some(zero), OpKind::ArithConstant, &[]).with_attr(
                a,
                AttrKey::Value,
                Attr::Int(0),
            ),
            shaped(
                Operation::new(a, Some(v_t), OpKind::KtdpConstructMemoryView, &[p_t]),
                vec![entries, cols],
                DType::F16,
            ),
            shaped(
                Operation::new(a, Some(v_i), OpKind::KtdpConstructMemoryView, &[p_i]),
                vec![entries],
                DType::I32,
            ),
            shaped(
                Operation::new(
                    a,
                    Some(tile),
                    OpKind::KtdpConstructIndirectAccessTile,
                    &[v_t, v_i],
                ),
                vec![entries, cols],
                DType::F16,
            )
            .with_attr(
                a,
                AttrKey::DimKinds,
                Attr::StrList(a.names(vec!["indirect", "direct_sub"])),
            )
            .with_attr(a, AttrKey::DimData, Attr::IntList(a.ints(vec![0, 0])))
            .with_attr(
                a,
                AttrKey::IntermediateVars,
                Attr::Ssas(a.ssa(vec![zero, zero])),
            )
            .with_attr(
                a,
                AttrKey::DimSubs,
                Attr::AffineMapList(a.maps(vec![
                    AffineMap {
                        num_dims: 2,
                        num_syms: 2,
                        exprs: std::slice::from_ref(sub),
                    },
                    AffineMap {
                        num_dims: 2,
                        num_syms: 2,
                        exprs: a.exprs(vec![AffineExpr::Dim(1)]),
                    },
                ])),
            ),
            shaped(
                Operation::new(a, Some(load), OpKind::KtdpLoad, &[tile]),
                vec![entries, cols],
                DType::F16,
            ),
        ];
        let k = KtirNode {
            func: IRFunction {
                name: "gather_fixture",
                arguments: a.args(vec![(p_t, IrType::Index), (p_i, IrType::Index)]),
                operations: a.ops(ops),
                grid: (1, 1, 1),
                return_type: None,
            },
            program: crate::ktir_node::Program::Matmul,
            bindings: vec![
                crate::ktir_node::BufferId::new(table),
                crate::ktir_node::BufferId::new(ids),
            ],
            mask: None,
            node_out_tid: None,
            answer_rows: None,
            values: None,
            minted: Default::default(),
            lx_plan: Default::default(),
        };
        let gathers =
            gathers_of(&k).unwrap_or_else(|e| panic!("the fixture gathers: {}", e.message));
        let [g] = gathers[..] else {
            panic!(
                "the fixture states one gather, and {} were read",
                gathers.len()
            );
        };
        g
    }

    /// ⛔ THE GATHERED TABLE IS NOT A BAND — the near-miss on the MOVED guard. The split above is
    /// guard-free now (the dense arms place the input's row corner per-operand), so the row-corner
    /// refusal the split used to carry travels WITH the arm that needs it: the gathered table is
    /// read at the BUFFER BASE (`In::full`, the idx→address program walking its rows from the
    /// base), and a band table there would gather the HEAD's rows as the band's — silently, with a
    /// clean bake. Refused by name, the same `base_addressed` text the split's guard stated before
    /// the two-form door existed, so nothing the old door refused is admitted by the new one.
    #[test]
    fn a_gathered_scalarmul_table_must_be_a_whole_tensor() {
        let cols = 4096u32;
        let r = vec![
            split(5, 64, 42, 22, cols),
            reg(7, 22, cols, true),
            reg(9, 22, 1, false),
        ];
        // The door's own contract — index, table, entry count — as a program states it, read by
        // [`gathers_of`], the one reader that mints a gather's index.
        let g = gather_of_program(5, 9, 22, i64::from(cols));
        let mut sym = 0i64;
        let Err(e) = scalarmul_scaled::<crate::collective::TpWorld<1>>(
            "scalarmul_s6",
            &ScaleSource::Bound { tid: 99 },
            Some(g),
            &r,
            &mut sym,
            None,
        ) else {
            panic!("a gathered table must be a whole tensor — In::full reads the buffer base");
        };
        assert!(
            e.message.contains("input 0 t5") && e.message.contains("row corner 42"),
            "names the operand and its corner: {}",
            e.message
        );
    }

    /// ⭐ THE CONTROL: chunk 0 — corner 0 on every operand — still takes the SEEDED emission,
    /// byte-identical to every whole-tensor program this crate has ever baked. The offset is the
    /// only thing the chunked arm adds, so a corner-free program must not change form: the seeded
    /// path's `rows > 1` op takes the rank-2 stick-major form (no `y` in any allocate's
    /// `layoutDimOrder_`).
    ///
    /// ⭐ AND SINCE #622 THE CHUNKED PIECE IS RANK-2 TOO. Its corner (column 8192 of 15360) is not a
    /// whole-BLOCK shift, which used to present it rank-3 flat (`y` present) and leave the
    /// work-division law out of reach. It is a whole-STICK column window of a same-rows stick-major
    /// tensor — a stick-major tensor of its own (`tests/zz_a_whole_stick_column_window_is_stick_major.rs`)
    /// — and `elementwise` states it as a `ColWindow`, so it is presented rank-2 as well. What still
    /// tells the two pieces apart is the corner every binding carries, pinned by
    /// `a_column_blocked_chunk_reads_its_inputs_at_the_same_corner`.
    #[test]
    fn a_chunk_at_corner_zero_keeps_the_seeded_emission() {
        let orders = |ops: &Vec<EmittedOp<crate::collective::TpWorld<1>>>| -> Vec<Vec<Dim>> {
            let dsc = ops[0].op.as_ref().expect("descriptor").dscs_.dsc();
            dsc.scheduleTree_
                .iter()
                .filter(|n| n.nodeType_ == "allocate")
                .map(|n| n.layoutDimOrder_.to_vec())
                .collect()
        };
        let (r0, ..) = mlp_chunks_at_zero();
        let mut sym = 0i64;
        let ops = elementwise("mul_s22", Elementwise::Mul, &r0, &[], &mut sym, None)
            .expect("chunk 0 lowers");
        assert_eq!(ops.len(), 1);
        for o in orders(&ops) {
            assert!(
                !o.contains(&Dim::Y),
                "a corner-free chunk keeps the seeded rank-2 stick-major form (got {o:?})"
            );
        }
        // And the chunked op — the SAME regions at corner 8192 — is a whole-stick column window, so it
        // is presented rank-2 stick-major too (#622), at its own corner.
        let (r1, ..) = mlp_chunks();
        let mut sym1 = 0i64;
        let ops1 = elementwise("mul_s23", Elementwise::Mul, &r1, &[], &mut sym1, None)
            .expect("chunk 1 lowers");
        for o in orders(&ops1) {
            assert_eq!(
                o,
                vec![Dim::Mb, Dim::Out],
                "a whole-stick column window presents rank-2 stick-major (got {o:?})"
            );
        }
        assert!(
            ops1[0].arg_bindings.iter().all(|b| b.offset_elems != 0),
            "every binding of the chunked piece sits at its window's corner"
        );
    }
}

#[cfg(test)]
mod batch_transpose_tests {
    use super::elementwise_tests::reg;
    use super::*;

    /// `[8, 64, 128] → [8, 128, 64]`, the score leg's `Kᵀ` pages at a head two sticks wide.
    fn pages() -> Vec<Region> {
        vec![reg(5, 8 * 64, 128, false), reg(6, 8 * 128, 64, true)]
    }

    /// In the flat frame a batch's `[64, 128]` block is not a contiguous run: refused by name.
    #[test]
    fn a_flat_input_two_sticks_wide_is_refused() {
        let mut sym = 0i64;
        let Err(e) = batch_transpose::<crate::collective::TpWorld<1>>(
            "t",
            Extent::lit(8),
            BatchFrame::Flat,
            &pages(),
            &mut sym,
            None,
        ) else {
            panic!("a flat [8, 64, 128] transposed per batch");
        };
        assert!(e.message.contains("interleave"), "{}", e.message);
    }

    /// In blocks, batch `i` is read at `i · 64 · 128` and written at `i · 128 · 64`.
    #[test]
    fn an_input_in_blocks_is_read_block_by_block() {
        let mut sym = 0i64;
        let ops = match batch_transpose::<crate::collective::TpWorld<1>>(
            "t",
            Extent::lit(8),
            BatchFrame::Blocks,
            &pages(),
            &mut sym,
            None,
        ) {
            Ok(ops) => ops,
            Err(e) => panic!("{}", e.message),
        };
        assert_eq!(ops.len(), 8);
        for (i, e) in ops.iter().enumerate() {
            let offs: Vec<u32> = e.arg_bindings.iter().map(|a| a.offset_elems).collect();
            assert_eq!(offs, [i as u32 * 64 * 128; 2], "{}", e.op_name);
        }
    }

    /// A batch-1 rank-3 transpose under the prompt trip's division must not reach the all-heads
    /// restickify (its law refuses a batch of 1, which dropped every windowed attention's
    /// HeadsInner candidates). Gated on [`super::restickify_batched_serves`], it takes the
    /// per-batch loop: one op, zero offsets, no refusal.
    #[test]
    fn a_batch_of_one_under_the_prompt_plan_is_one_restickify_not_a_refusal() {
        let layout = BundleLayout::default();
        layout
            .lx_division
            .set(Some(crate::placement::WalkDivision::HeadsInner {
                chunks: 4,
            }));
        // Both sides declared to the layout — the 2-D door mints the whole-buffer window.
        layout.synth(crate::place::SynthId::Act(5), &[64, 128]);
        layout.synth(crate::place::SynthId::Act(6), &[128, 64]);
        let mut sym = 0i64;
        // `[1, 64, 128] → [1, 128, 64]` — a window function's relayout over its block-laid
        // source, the exact shape the capture shows refusing.
        let rs = vec![reg(5, 64, 128, false), reg(6, 128, 64, true)];
        let ops = match batch_transpose::<crate::collective::TpWorld<1>>(
            "t",
            Extent::lit(1),
            BatchFrame::Blocks,
            &rs,
            &mut sym,
            Some(&layout),
        ) {
            Ok(ops) => ops,
            Err(e) => panic!("{}", e.message),
        };
        assert_eq!(
            ops.len(),
            1,
            "one batch, one 2-D restickify — the one op the division promises"
        );
        let offs: Vec<u32> = ops[0].arg_bindings.iter().map(|a| a.offset_elems).collect();
        assert_eq!(offs, [0, 0], "{}", ops[0].op_name);
    }
}

/// ⛔ THE EXTENT GUARD AS A PROPERTY, over SYMBOLIC extents rather than the four examples the test
/// module pins — the guard is the ONE thing standing between a narrow operand and a descriptor that
/// addresses it at the output's width, so "admits exactly the agreeing operand sets" is proved, not
/// sampled.
#[cfg(kani)]
mod proofs {
    use super::*;

    fn reg(tid: u32, rows: u32, cols: u32, is_out: bool) -> Region {
        Region {
            tid,
            v_rows: rows,
            v_cols: cols,
            r_start: 0,
            c_start: 0,
            r_len: rows,
            c_len: cols,
            r_cover: (0, rows),
            c_cover: (0, cols),
            is_out,
            elem: ktir_core::dtypes::DType::F16,
            band: None,
        }
    }

    #[kani::proof]
    fn the_extent_guard_admits_exactly_the_agreeing_operand_sets() {
        let orow: u32 = kani::any();
        let ocol: u32 = kani::any();
        let arow: u32 = kani::any();
        let acol: u32 = kani::any();
        let brow: u32 = kani::any();
        let bcol: u32 = kani::any();
        kani::assume(orow >= 1 && orow <= 64 && arow >= 1 && arow <= 64 && brow >= 1 && brow <= 64);
        kani::assume(ocol >= 1 && ocol <= 256);
        kani::assume(acol >= 1 && acol <= 256 && bcol >= 1 && bcol <= 256);

        let out = reg(7, orow, ocol, true);
        let ins = [reg(5, arow, acol, false), reg(6, brow, bcol, false)];
        // The sweep basis is the OUTPUT's own row count here (a whole-view output's
        // `pointwise_rows`), so the admission law the proof states is unchanged.
        let admitted = pointwise_extents_agree("p", "Elementwise(Add)", &ins, &out, orow).is_ok();
        assert_eq!(
            admitted,
            (arow, acol) == (orow, ocol) && (brow, bcol) == (orow, ocol)
        );
    }

    /// A unary set, so the "every input" quantifier is proved at arity 1 as well as 2.
    #[kani::proof]
    fn the_extent_guard_admits_exactly_the_agreeing_unary_input() {
        let orow: u32 = kani::any();
        let ocol: u32 = kani::any();
        let arow: u32 = kani::any();
        let acol: u32 = kani::any();
        kani::assume(orow >= 1 && orow <= 64 && arow >= 1 && arow <= 64);
        kani::assume(ocol >= 1 && ocol <= 256 && acol >= 1 && acol <= 256);

        let out = reg(7, orow, ocol, true);
        let ins = [reg(5, arow, acol, false)];
        // Same sweep basis as the binary proof: the whole-view output's own row count.
        let admitted = pointwise_extents_agree("p", "Elementwise(Silu)", &ins, &out, orow).is_ok();
        assert_eq!(admitted, (arow, acol) == (orow, ocol));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PER-OP ENTRY POINTS THE WHOLE-FUNCTION WALK DISPATCHES TO.
//
// Each is the `_at` form of an existing program: same lowering, but reading its own
// constants off the op it is given rather than off a node that states one program for
// the whole function. `reduce` is the bare `linalg.reduce` case, which had no door.
// ─────────────────────────────────────────────────────────────────────────────

/// [`rmsnorm`] with the epsilon SUPPLIED rather than read off the whole function.
///
/// ⭐ WHY THE SPLIT EXISTS — the same reason as [`scalarmul_at`]'s. [`program_rmsnorm_eps`] enforces
/// ONE root `math.sqrt`/`math.rsqrt` in the function, which is exact for a function that IS one
/// rmsnorm node and returns `None` for any whole kernel with two of them. `decoder_layer_fwd` has
/// exactly two rmsnorms, so its epsilons can only be read PER CHAIN — which is what
/// [`super::whole_function::program_rmsnorm_chains`] does, at the `arith.addf` each chain owns.
///
/// The body below is shared, so the two doors cannot drift about what an rmsnorm EMITS.
pub fn rmsnorm_at<T: crate::collective::Tp>(
    name: &str,
    chain: NormChain,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
    lx_scope: &mut crate::placement::LxScope,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let NormChain { eps, ones } = chain;
    // x, gamma and the output — the parameters the rmsnorm program mints. Its constants are
    // immediates, so none of them is a parameter.
    let (tensors, out) = split_out(name, r, layout, 2)?;
    let eps_idx = scale_slot(layout, eps).ok_or_else(|| Error {
        message: format!(
            "RmsNorm {name}: epsilon {eps}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor adds it as a bound `[1,1]` const, so \
             the value the program uses must have a registry slot (registry desync)"
        ),
    })?;
    check_pointwise_cols(out.c_len.get(), "RmsNorm", out.tid)?;
    let rows_e = node_rows(name, &out)?;
    // rms_norm_eps (config) flows via the scalarmul registry (compute_bundle_layout collected it) —
    // the same reserved `[1,1]` const `subtile→superdsc` adds to the mean-of-squares.
    let eps_const = crate::place::act_name(scalarmul_scale_tid(eps_idx));
    // ⭐ THE GAIN OFFSET, THREADED FROM THE CHAIN READER — the arm this door's own comment once
    // demanded: `program_rmsnorm_chains` now reads each chain's gamma leg the way it reads its
    // epsilon, so a whole kernel with a OnePlusScale rmsnorm hands this door the offset. The
    // value is the chain reader's (already refused everything but the convention's own 1.0), the
    // slot is resolved BY THAT VALUE exactly as the epsilon's is, and the emission is the SAME
    // `assemble_rmsnorm` one-plus row the per-`Program` door emits — ONE `add` ahead of the gain
    // multiply, the formula the program runs, op for op.
    let ones_const = match ones {
        None => None,
        Some(1.0) => {
            let ones_idx = scale_slot(layout, 1.0).ok_or_else(|| Error {
                message: format!(
                    "RmsNorm {name}: the program states gain offset 1.0 (the OnePlusScale \
                     convention), which is absent from `BundleLayout::scalarmul_scales` — the \
                     descriptor adds it as a bound `[1,1]` const ahead of the gain multiply, so \
                     the value the program uses must have a registry slot (registry desync)"
                ),
            })?;
            Some(crate::place::act_name(scalarmul_scale_tid(ones_idx)))
        }
        Some(other) => {
            return Err(Error {
                message: format!(
                    "RmsNorm {name}: the program states gain offset {other}, which is not a \
                     gain convention — `GainConvention::from_offset` admits 0.0 (Scale) and 1.0 \
                     (OnePlusScale) only, so a program stating any other offset is a producer bug"
                ),
            });
        }
    };
    let x = tensors[0].name();
    let gamma = tensors[1].name();
    let t = out.tid;
    let cols_e = out.c_len;
    assemble_rmsnorm(
        &format!("o{t}"),
        rows_e,
        cols_e,
        &x,
        &gamma,
        crate::place::SynthId::Act(t),
        &eps_const,
        ones_const.as_deref(),
        sym_id_base,
        layout,
        lx_scope,
    )
    .map_err(Error::from)
}

/// The per-`Program` door for [`crate::ktir_node::Program::RmsNormUnit`] —
/// `out = x · rsqrt(mean(x²) + eps)`, no gain.
///
/// Same shape as [`rmsnorm`]: the epsilon is read off the program (the value the
/// emulator adds), resolved to its registry slot by that value, and the body is
/// [`assemble_rmsnorm_unit`] — the first five steps of the gained form with the
/// normalising multiply writing `out` directly. ONE tensor parameter where
/// `rmsnorm` splits two, which is the only structural difference.
pub fn rmsnorm_unit<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let eps = program_rmsnorm_eps(&k.func).ok_or_else(|| Error {
        message: format!(
            "RmsNormUnit {name}: the program states no epsilon. `KtirFunc::rmsnorm_unit` splats \
             it into the `arith.addf` that feeds its one root op, and the descriptor's `[1,1]` \
             const is resolved from that value, so a program without it cannot be lowered."
        ),
    })?;
    rmsnorm_unit_at(name, eps, r, sym_id_base, layout)
}

/// The whole-function walk's door for the GAINLESS rmsnorm chain — the chain whose gain leg
/// closed as the identity (`GainLeg::Identity`, see [`crate::emit::whole_function`]'s chain
/// reader). The
/// SAME body the per-`Program` door above emits, so the two doors cannot state different
/// formulas for one norm; the only difference is where the epsilon comes from — the chain's
/// own `arith.addf`, threaded here, rather than the program's single root.
pub fn rmsnorm_unit_at<T: crate::collective::Tp>(
    name: &str,
    eps: f32,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // x and the output — the parameters the chain's fused op mints.
    let (tensors, out) = split_out(name, r, layout, 1)?;
    let eps_idx = scale_slot(layout, eps).ok_or_else(|| Error {
        message: format!(
            "RmsNormUnit {name}: epsilon {eps}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor adds it as a bound `[1,1]` const, so \
             the value the program uses must have a registry slot (registry desync)"
        )
    })?;
    check_pointwise_cols(out.c_len.get(), "RmsNormUnit", out.tid)?;
    let rows_e = node_rows(name, &out)?;
    let eps_const = crate::place::act_name(scalarmul_scale_tid(eps_idx));
    let x = tensors[0].name();
    let t = out.tid;
    let cols_e = out.c_len;
    assemble_rmsnorm_unit(
        &format!("o{t}"),
        rows_e,
        cols_e,
        &x,
        crate::place::SynthId::Act(t),
        &eps_const,
        sym_id_base,
        layout,
    )
    .map_err(Error::from)
}

/// The per-`Program` door for [`crate::ktir_node::Program::WindowedRmsNorm`] — the
/// FUSED per-head norm sandwich (`Reshape{Times(H)} → norm → Reshape{Times(1)}`).
///
/// `assemble_rmsnorm`'s chain applied per head: the square once over the whole `[m, H·D]`
/// tensor, then for each head `h` the rest of the chain over the `[m, D]` window at base
/// offset `h·D·m` of it —
/// which the head-window/block-alignment law (see the `Program` variant's docs) places
/// at exactly the elements the deleted split+flatten computed. The door derives every
/// extent from the program's own views, the way the attention door derives its geometry:
/// `m` and `H·D` off the output's view, `D` off the output's FIRST ACCESS TILE (one
/// head's window — the tile `KtirFunc::windowed_rmsnorm` states), `H = (H·D)/D`.
///
/// ⭐ THE SYNTHETICS ARE DECLARED ONCE, AT THE FULL RE-LAID FOOTPRINTS — `Sq16`/`Xn` at
/// `[H·m, D]`, `Mean`/`Meps`/`Rinv` at `[H·m, stick]` — and addressed per head at
/// `h·m·D` / `h·m·stick` base offsets: the writer and the reader of each synthetic use
/// the SAME per-head offset, so the layout they agree on is H consecutive per-head
/// blocks (the same nesting the un-fused form's one `[H·m, D]` norm used, which is why
/// the memory plan is comparable rather than larger).
///
/// ⭐ THE EPSILON comes from [`program_windowed_eps`] — the read-all-roots-agree form —
/// because this program states one root per head; the whole-region reader would refuse
/// it. Resolved to the registry slot by bits, exactly as every other norm constant.
///
/// ⭐ THE GAIN OFFSET RIDES THE EPSILON'S LAW: the OnePlusScale program states it
/// as ONE `arith.addf` over the loaded gamma row (`windowedrmsnorm_oneplus_fwd`'s
/// `w = load + GAIN_OFFSET`), the door resolves the SAME value's `[1,1]` registry
/// slot by bits, and ONE shared `add` ahead of the head loop fills the `[1, D]`
/// `Gw` row every per-head gain multiply reads — the gamma row is shared by all
/// heads, so the offset is applied once, not per head. Gemma-4's per-head q/k
/// norms are the `Scale` convention (measured: the bake's `rmsnorm_s8` states no
/// gain-offset addf), so they lower with no add at all — byte-identical to the
/// form before this row existed.
pub fn windowed_rmsnorm<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    use crate::emit::op_func_from_str;
    use crate::ir::bridge::tiled_op_sdsc_op::{
        ReduceDivision, ReduceSplit, assemble_reduce_off, assemble_reduce_split, win_reduce_accum,
        win_reduce_data,
    };
    let unit = matches!(
        k.program,
        crate::ktir_node::Program::WindowedRmsNorm { unit: true }
    );
    // x (+ gamma in the gained form) and the output — the parameters
    // `KtirFunc::windowed_rmsnorm` mints, in first-use order.
    let arity = if unit { 1 } else { 2 };
    let (tensors, out) = split_out(name, r, layout, arity)?;
    let eps = program_windowed_eps(&k.func).ok_or_else(|| Error {
        message: format!(
            "WindowedRmsNorm {name}: the program states no epsilon. `KtirFunc::windowed_rmsnorm` \
             splats it into the `arith.addf` feeding each head's `math.sqrt` root — one root per \
             head, all agreeing — and the descriptor's `[1,1]` const is resolved from that value, \
             so a program without it cannot be lowered."
        ),
    })?;
    let eps_idx = scale_slot(layout, eps).ok_or_else(|| Error {
        message: format!(
            "WindowedRmsNorm {name}: epsilon {eps}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor adds it as a bound `[1,1]` const, so \
             the value the program uses must have a registry slot (registry desync)"
        ),
    })?;
    // The door's own geometry, off the program's views: the output view states `[m, H·D]`
    // and its first access tile is ONE head's `[m, D]` window.
    let m = node_rows(name, &out)?.get();
    let full = out.v_cols.get();
    let d = out.c_len.get();
    if d == 0 || full % d != 0 {
        return err(format!(
            "{name}: the output t{}'s view states [{m}, {full}] but its first access tile is \
             [{}, {d}] — a windowed norm's tile is one head's width and must divide the view's",
            out.tid,
            out.r_len.get(),
        ));
    }
    let heads = full / d;
    // ⭐ THE GAIN OFFSET, OFF THE PROGRAM — the plain door's own match, stated here
    // so the two doors cannot drift about what an offset IS. `None` is the Scale
    // program (no addf), `Some(1.0)` is the OnePlusScale convention (the census
    // collected that exact value for this node), and any other value is refused by
    // name — not a convention `GainConvention::from_offset` admits.
    let gw_ones = if unit {
        None
    } else {
        match program_gain_offset(&k.func) {
            None => None,
            Some(1.0) => {
                let ones_idx = scale_slot(layout, 1.0).ok_or_else(|| Error {
                    message: format!(
                        "WindowedRmsNorm {name}: the program states gain offset 1.0 (the \
                         OnePlusScale convention), which is absent from \
                         `BundleLayout::scalarmul_scales` — the descriptor adds it as a bound \
                         `[1,1]` const ahead of the gain multiply, so the value the program \
                         uses must have a registry slot (registry desync)"
                    ),
                })?;
                Some(crate::place::act_name(scalarmul_scale_tid(ones_idx)))
            }
            Some(other) => {
                return err(format!(
                    "{name}: the program states gain offset {other}, which is not a gain \
                     convention — `GainConvention::from_offset` admits 0.0 (Scale) and 1.0 \
                     (OnePlusScale) only, so a program stating any other offset is a producer bug"
                ));
            }
        }
    };
    check_pointwise_cols(d, "WindowedRmsNorm", out.tid)?;
    let stk = crate::superdsc_opspec::Fp16::ELEMS_PER_STICK;
    let eps_const = crate::place::act_name(scalarmul_scale_tid(eps_idx));
    let x = tensors[0].name();
    let t = out.tid;
    let out_id = crate::place::SynthId::Act(t);
    use crate::place::SynthRole as R;
    let syn = |role: R| crate::placement::syn(layout, out_id.synth(role));
    // ── THE SYNTHETICS ──
    //
    // `Sq16` (and `Xn` in the gained form) are ONE `[m, H·D]` buffer each — the same
    // footprint the un-fused form's `[H·m, D]` re-laid intermediate had. `Sq16` is written
    // whole by one square and read per head at the window offset; `Xn` is written and read
    // per head there. The block-alignment law keeps each window on the stick-major rank-2
    // path at prefill.
    //
    // ⭐ THE REDUCED SCALARS ARE PER-HEAD BUFFERS AT OFFSET ZERO (`HeadMean`/`HeadMeps`/
    // `HeadRinv`, the fp8 amax-partial precedent): a reduce's accum must sit at a
    // whole-block shift of its own slab for rank-2, and a shared `[H·m, stick]` buffer's
    // `h·m·stick` offsets are not block-aligned at the reduce's `[m, D]` block — the flat
    // rank-3 fallback would then read the stick-major `sq16` write scrambled. One buffer
    // per head makes every scalar-chain op offset-free.
    let sq16 = syn(R::Sq16);
    let xn = syn(R::Xn);
    let gw = syn(R::Gw); // γ+1   [1, d]  — OnePlusScale only
    if let Some(l) = layout {
        l.synth(out_id.synth(R::Sq16), &[m, full]);
        if !unit {
            l.synth(out_id.synth(R::Xn), &[m, full]);
        }
        if gw_ones.is_some() {
            l.synth(out_id.synth(R::Gw), &[1, d]);
        }
        for h in 0..heads {
            l.synth(out_id.synth(R::HeadMean(h)), &[m, stk]);
            l.synth(out_id.synth(R::HeadMeps(h)), &[m, stk]);
            l.synth(out_id.synth(R::HeadRinv(h)), &[m, stk]);
        }
    }
    // Handle kinds: `x`/`out`/`sq16`/`xn` are the residual stream's RowBlocked; the
    // reduced scalars are one-stick-wide. `assemble_rmsnorm`'s comment carries the law.
    let x_h = rb(&x, m, full);
    let out_h = rb(&out.name(), m, full);
    let sq16_h = rb(&sq16, m, full);
    let xn_h = rb(&xn, m, full);
    let eps_h = rb(&eps_const, 1, stk);
    let gamma_h = if unit {
        None
    } else {
        Some(rb(&tensors[1].name(), 1, d))
    };
    // The OnePlusScale gain row: `gw = gamma + 1` filled ONCE, ahead of the head
    // loop — the gamma row is shared by every head, and so is its offset sum. The
    // add reads the `[1,1]`-broadcast offset (the eps operand mode) into the
    // `[1, d]` `Gw` row the per-head gain multiplies read.
    let gw_h = gw_ones.as_ref().map(|_| rb(&gw, 1, d));
    let ones_h = gw_ones.as_ref().map(|c| rb(c, 1, stk));
    let t_rows = crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(m));
    let f_cols = crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(d));
    let s_cols = crate::sdsc_abstract::BlockCols::of_one_stick(crate::sdsc_abstract::Lanes::FP16);
    let mut ops: Vec<EmittedOp<T>> = Vec::new();
    if let (Some(g), Some(ones), Some(gw)) = (&gamma_h, &ones_h, &gw_h) {
        ops.push(pw2(
            &format!("rmga_o{t}"),
            "add",
            crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(1)),
            f_cols,
            In::mb(g),
            In::scalar(ones),
            gw,
            sym_id_base,
            layout,
        )?); // gw = γ + 1, shared by every head
    }
    // 1. sq16 = x², ONCE over the whole `[m, H·D]` tensor. A pointwise op decides each lane from
    //    that lane alone, and the H head windows tile the tensor, so the per-head squares ARE this
    //    one op's lanes: the same op at the view's own width, as every norm's square runs.
    ops.push(pw2(
        &format!("rmsq_o{t}"),
        "mul",
        t_rows,
        crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(full)),
        In::full(&x_h),
        In::full(&x_h),
        &sq16_h,
        sym_id_base,
        layout,
    )?);
    for h in 0..heads {
        // The head window's base offset in the `[m, H·D]` buffers — a whole-block shift of
        // this op's own `[m, D]` block (the block-alignment law).
        let win = crate::addr::col_of(m, full, h * d, crate::superdsc_opspec::Df::Fp16);
        // The per-head reduced scalars — their OWN buffers, addressed at ZERO.
        let mean_h = rb(&syn(R::HeadMean(h)), m, stk);
        let meps_h = rb(&syn(R::HeadMeps(h)), m, stk);
        let rinv_h = rb(&syn(R::HeadRinv(h)), m, stk);
        let prefix = format!("wh{h}_o{t}");
        // 2. mean(x²) — the per-head reduce: data at the window (block-aligned), accum at
        //    its own head's buffer at ZERO (the fp8 amax-partial shape). THE ONE PROBE-AND-SPLIT
        //    BODY owns the long form: a head window too wide for one LX pass splits into
        //    single-shot slices and their running combine, and a fitting one is this single
        //    descriptor unchanged.
        let rmmean_op = format!("rmmean_{prefix}");
        let split = assemble_reduce_split(
            ReduceSplit::new(
                &rmmean_op,
                ReduceGeometry::new(
                    op_func_from_str("mean"),
                    t_rows.get(),
                    d,
                    crate::superdsc_opspec::Df::Fp16,
                    ReduceDivision::Rows,
                )
                .map_err(|e| Error { message: e })?,
                ReduceDataLeg::at_column(&sq16_h, h * d),
                ReduceAccumLeg::new(&mean_h, crate::addr::DevOff::ZERO),
                out_id,
            )
            .map_err(|e| Error { message: e })?,
            sym_id_base,
            layout,
        )
        .map_err(Error::from)?;
        if let Some(split) = split {
            ops.extend(split);
        } else {
            ops.push(assemble_reduce_off(
                &rmmean_op,
                "mean",
                t_rows,
                f_cols,
                // The data window is head `h`'s `[m, d]` slab of the `[m, full]` square — `col_of`'s
                // whole-block shift, minted against the buffer's own handle.
                win_reduce_data(
                    layout,
                    &sq16_h,
                    win,
                    t_rows,
                    f_cols,
                    crate::superdsc_opspec::Df::Fp16,
                    &format!("{rmmean_op}: squares"),
                )
                .map_err(|e| Error { message: e })?,
                win_reduce_accum(
                    layout,
                    &mean_h,
                    crate::addr::DevOff::ZERO,
                    t_rows,
                    crate::superdsc_opspec::Df::Fp16,
                    &format!("{rmmean_op}: mean"),
                )
                .map_err(|e| Error { message: e })?,
                crate::superdsc_opspec::Df::Fp16,
                sym_id_base,
                layout,
            )?);
        }
        // 3. mean + eps.
        ops.push(pw2(
            &format!("rmeps_{prefix}"),
            "add",
            t_rows,
            s_cols,
            In::full(&mean_h),
            In::scalar(&eps_h),
            &meps_h,
            sym_id_base,
            layout,
        )?);
        // 4. rinv = rsqrt(mean+eps).
        ops.push(pw1(
            &format!("rmrsqrt_{prefix}"),
            "rsqrt",
            t_rows,
            s_cols,
            In::full(&meps_h),
            &rinv_h,
            sym_id_base,
            layout,
        )?);
        // 5. xn = x·rinv (r per-row of the head's block, out-broadcast over D) — the
        //    unit form's TERMINAL multiply writes `out` directly here instead.
        // 6. out = xn·gamma (the `[1, D]` row, mb-broadcast) — the Gw row (γ+1)
        //    when the convention states an offset, the stored row when it does not.
        if let Some(g) = &gamma_h {
            ops.push(assemble_pointwise_broadcast_off(
                &format!("rmxn_{prefix}"),
                "multiply",
                t_rows,
                f_cols,
                &[In::sliced(&x_h, win).ew(), In::col(&rinv_h).ew()],
                &xn_h,
                win,
                sym_id_base,
                layout,
            )?);
            let gain = gw_h.as_ref().unwrap_or(g);
            ops.push(assemble_pointwise_broadcast_off(
                &format!("rmg_{prefix}"),
                "multiply",
                t_rows,
                f_cols,
                &[In::sliced(&xn_h, win).ew(), In::mb(gain).ew()],
                &out_h,
                win,
                sym_id_base,
                layout,
            )?);
        } else {
            ops.push(assemble_pointwise_broadcast_off(
                &format!("rmxn_{prefix}"),
                "multiply",
                t_rows,
                f_cols,
                &[In::sliced(&x_h, win).ew(), In::col(&rinv_h).ew()],
                &out_h,
                win,
                sym_id_base,
                layout,
            )?);
        }
    }
    Ok(ops)
}

/// The per-`Program` door for [`crate::ktir_node::Program::TanhSoftCap`] —
/// `out = cap · tanh(x / cap)`, Gemma's final-logit soft cap.
///
/// Same shape as [`rmsnorm_unit`]: the cap is read off the program (the value
/// the emulator divides and multiplies by), resolved to its registry slot by
/// that value, and the body is [`assemble_tanhsoftcap`] — ONE `realdiv` by the
/// bound `[1,1]` cap const, ONE `tanh`, ONE `multiply` by the same const.
/// ONE tensor parameter, exactly like the unit norm.
pub fn tanhsoftcap<T: crate::collective::Tp>(
    name: &str,
    k: &KtirNode,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // x and the output — the parameters `KtirFunc::tanhsoftcap` mints.
    let (tensors, out) = split_out(name, r, layout, 1)?;
    let cap = program_tanhsoftcap_cap(&k.func).ok_or_else(|| Error {
        message: format!(
            "TanhSoftCap {name}: the program states no cap. `KtirFunc::tanhsoftcap` splats \
             it as the divisor of the `arith.divf` that feeds its one `math.tanh` root, and \
             the descriptor's `[1,1]` const is resolved from that value, so a program \
             without it cannot be lowered."
        ),
    })?;
    let cap_idx = scale_slot(layout, cap).ok_or_else(|| Error {
        message: format!(
            "TanhSoftCap {name}: cap {cap}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor divides and multiplies by a \
             bound `[1,1]` const, so the value the program uses must have a registry slot \
             (registry desync)"
        ),
    })?;
    check_pointwise_cols(out.c_len.get(), "TanhSoftCap", out.tid)?;
    let rows_e = node_rows(name, &out)?;
    let rows = rows_e.get();
    let cols = out.c_len.get();
    let cap_const = crate::place::act_name(scalarmul_scale_tid(cap_idx));
    let x = tensors[0].name();
    let t = out.tid;
    Ok(assemble_tanhsoftcap(
        &format!("o{t}"),
        Extent::lit(rows),
        Extent::lit(cols),
        &x,
        crate::place::SynthId::Act(t),
        &cap_const,
        sym_id_base,
        layout,
    )?)
}

/// The per-`Program` door for [`crate::ktir_node::Program::ScalarWeightMul`] —
/// `out = x · w`, `w` a host-staged `[1]`-shaped weight (gemma4
/// `layer_scalar[layer]`).
///
/// ONE pointwise `multiply` whose second operand is the weight buffer read in
/// the SCALAR broadcast mode (`In::scalar`) — exactly the operand mode
/// [`scalarmul_at`] gives its registry const and `assemble_rmsnorm` gives its
/// epsilon, over a weight the WORKER stages from the checkpoint instead of a
/// const the bake binds. The weight's placement pads its `[1]` extent to a
/// whole stick (`nbytes` → `[1, 64]` f16 = 128 B), so the one-stick scalar
/// read is in bounds by construction.
pub fn scalarweightmul<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // x, the weight, and the output — the parameters `KtirFunc::scalar_weight_mul` mints.
    let (tensors, out) = split_out(name, r, layout, 2)?;
    let rows_e = node_rows(name, &out)?;
    let rows = rows_e.get();
    pointwise_extents_agree(name, "Elementwise(Mul)", &tensors[0..1], &out, rows)?;
    check_pointwise_cols(out.c_len.get(), "ScalarWeightMul", out.tid)?;
    let cols = out.c_len.get();
    let x = tensors[0].name();
    let w = tensors[1].name();
    let t = out.tid;
    // ⭐ TRUE EXTENTS, not `rbo`'s `1×64` annotation: the op sweeps `[rows, cols]` (the extents the
    // `RowCount`/`BlockCols` slots below state), so x and the output declare exactly that — the
    // mint's bound. The builder reads name + kind only.
    let x_h = rb(&x, rows, cols);
    // The weight is `[1]` on disk and `[1, stick]` in its placement — the same
    // one-stick shape the rmsnorm's `[1,1]` epsilon const takes, read in the
    // same `In::scalar` broadcast mode (lane 0 sprayed over rows and cols).
    let w_h = rb(&w, 1, crate::work::FP16_ELEMS_PER_STICK);
    let out_h = rb(&out.name(), rows, cols);
    let op_name = format!("scalarmul_o{t}");
    Ok(vec![pw2(
        &op_name,
        "multiply",
        crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(rows)),
        crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(cols)),
        In::full(&x_h),
        In::scalar(&w_h),
        &out_h,
        sym_id_base,
        layout,
    )?])
}

/// The per-`Program` door for [`crate::ktir_node::Program::Reshape`] — a RE-LAYING COPY that
/// re-sticks a whole buffer from `[r_in, c_in]` to `[r_out, c_out]` preserving the flat element
/// sequence.
///
/// ⛔⛔⛔ THE VIEW CANNOT BE AN ALIAS, AND THE LAW IS ARITHMETIC, NOT A PREFERENCE. A device
/// tensor is stick-blocked: logical `(i, j)` sits at `dev_off([rows, cols], ·) =
/// (j/stk)·(rows·stk) + i·stk + (j%stk)` (see [`crate::sdsc_abstract`]), where `rows` is the
/// tensor's own ROW COUNT. Two views over one buffer with different extents therefore disagree
/// about where EVERY element lives — and `declare_arrangement` cannot catch the alias, because
/// it keys on tensor NAME and an alias gives the two views two names. So the reshape is a real
/// copy, and this door is the only spelling of it.
///
/// ⭐⭐ THE DECOMPOSITION IS SINGLE-STICK IDENTITY COPIES — the proven `lmlast` mechanism, and
/// for the same reason its own comment gives: a whole stick is the one rectangle whose address is
/// a corner a rank-2 view can name. Walk the flat sequence a stick at a time. Stick `q` covers
/// flat elements `64q..64q+64`; on the input those are `r = 64q / c_in`, `j = 64q % c_in`
/// (one or two adjacent column sticks — a stick never straddles three, because a column stick
/// IS 64 elements), and on the output `ρ = 64q / c_out`, `d = 64q % c_out`. Every address is an
/// [`rc_of`] corner of that side's OWN view, so the emitter never writes a hand-derived
/// multiplier: the nest law IS the address. At `m=1` (decode) the input is one flat row and
/// this degenerates to a row-blocked re-blocking — exactly the shape gemma4's per-head
/// `[1, H·D] → [H, D]` views and their flatten-backs take.
///
/// ⛔ THE STICK LAWS, BOTH SIDES, BECAUSE A PARTIAL STICK IS AN ADDRESS A VIEW CANNOT NAME.
/// `c_in` and `c_out` must each be whole 64-stick multiples (the producer's column widths are
/// feature widths, which are); the element counts must agree exactly (the SubOp's own contract,
/// re-stated here because a descriptor pair that moved a different number of elements than the
/// program claims would be silently-wrong on both ends); and the windows must be whole views
/// (`split_out` refuses a corner). A violated law is a build `Err` naming it.
pub fn reshape<T: crate::collective::Tp>(
    name: &str,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // The source and the destination — the parameters `KtirFunc::reshape` mints.
    let (tensors, out) = split_out(name, r, layout, 1)?;
    let src = &tensors[0];
    let stk = crate::work::FP16_ELEMS_PER_STICK;
    let (r_in, c_in) = (src.v_rows.get(), src.v_cols.get());
    let (r_out, c_out) = (out.v_rows.get(), out.v_cols.get());
    // WHOLE VIEWS ON BOTH AXES, STATED AS COVERS: a re-laying copy moves a whole buffer, and the
    // program may state that whole view as ONE tile (the builder's `load_region`/`store_region`
    // form, where the first tile IS the view) or as the stick walk this door itself emits (one
    // `[1, 64]` tile per stick, where the first tile understates the view on both axes). The
    // COVERS are the form-independent statement — `r_cover == (0, v_rows)` and
    // `c_cover == (0, v_cols)` — and they are STRICTER than the first-tile equality they replace:
    // a windowed program (a chunk at `8192..12800` of a wider view) answers a cover that is not
    // the whole view, exactly as it answered a first tile that was not. A windowed reshape is a
    // different op the producer must materialize first (the same law [`transpose`] states for its
    // two sides).
    for (x, role) in [(src, "input"), (&out, "output")] {
        if x.r_cover != (0, x.v_rows.get()) || x.c_cover != (0, x.v_cols.get()) {
            return err(format!(
                "{name}: the {role} t{}'s windows cover rows {}..{} and columns {}..{} of its \
                 `[{}, {}]` view — a reshape re-sticks a WHOLE buffer, and the relayout builder \
                 names a tensor and its two extents with no corner and no window. Materialize the \
                 window first.",
                x.tid,
                x.r_cover.0,
                x.r_cover.1,
                x.c_cover.0,
                x.c_cover.1,
                x.v_rows.get(),
                x.v_cols.get(),
            ));
        }
    }
    if !c_in.is_multiple_of(stk) {
        return err(format!(
            "{name}: the input t{}'s column extent {c_in} is not a whole {stk}-element fp16 stick. \
             The copies below read whole input column sticks, so a partial one is an address no \
             rank-2 view can name. Pad the producer's width to a stick multiple.",
            src.tid,
        ));
    }
    if !c_out.is_multiple_of(stk) {
        return err(format!(
            "{name}: the output t{}'s column extent {c_out} is not a whole {stk}-element fp16 \
             stick. The copies below write whole output column sticks, so a partial one is an \
             address no rank-2 view can name. Pad the destination's width to a stick multiple.",
            out.tid,
        ));
    }
    // THE COUNT LAW: a reshape preserves the element count (the SubOp's host oracle asserts the
    // same). Stated here because these descriptors move exactly that many — a mismatch would be a
    // build error in the producer's graph, not something this door can repair.
    if u64::from(r_in) * u64::from(c_in) != u64::from(r_out) * u64::from(c_out) {
        return err(format!(
            "{name}: re-sticking t{} `[{r_in}, {c_in}]` into t{} `[{r_out}, {c_out}]` does not \
             preserve the element count — a reshape moves the same elements to new coordinates, so \
             these extents do not describe one.",
            src.tid, out.tid,
        ));
    }
    let total = u64::from(r_out) * u64::from(c_out);
    // The store windows must tile the output (`node_rows` is that guard, and it returns the row
    // count the walk below uses). The input's coverage is the whole-view loop above — it states
    // `r_cover`/`c_cover` on BOTH sides once, which is what replaced this arm's own first-tile
    // equality AND the input row-cover check that stood here separately.
    node_rows(name, &out)?;
    // ⭐ ONE `identity` COPY PER STICK — the `lmlast` mechanism over a two-sided coordinate
    // walk. Each op is `[1, stk]` on the card (the one representable row offset, per `lmlast`'s
    // own addressing note) and the addresses below are corners of each side's OWN view, so the
    // nest law carries the stick-block arithmetic rather than a hand-derived multiplier.
    //
    // A STICK NEVER STRADDLES A ROW ON EITHER SIDE: `base`, `c_in` and `c_out` are all
    // multiples of `stk`, so `base % c_in` (and `base % c_out`) is a multiple of `stk` at most
    // `c − stk` — the 64-element run lies inside ONE row's column stick on both the input and
    // the output, one copy covers it, and no partial-stick address is ever formed.
    // ⭐ TRUE EXTENTS on both sides, not the `[1, stk]`/`rbo` staging annotations: the corners below
    // are `rc_of` corners of each side's OWN `[r, c]` view, so the handles declare those views —
    // the mint's bound. The stick walk's last window ends exactly at `total` elements on each side.
    let src_name = rb(&src.name(), r_in, c_in);
    let dst = rb(&out.name(), r_out, c_out);
    let n_sticks = total / u64::from(stk);
    let mut ops = Vec::with_capacity(n_sticks as usize);
    for q in 0..n_sticks {
        let base = q * u64::from(stk);
        ops.push(assemble_pointwise_broadcast_off(
            &format!("reshape{q}_o{}", out.tid),
            "identity",
            crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(1)),
            crate::sdsc_abstract::BlockCols::of_one_stick(crate::sdsc_abstract::Lanes::FP16),
            &[In::sliced(
                &src_name,
                crate::addr::rc_of(
                    r_in,
                    c_in,
                    (base / u64::from(c_in)) as u32,
                    (base % u64::from(c_in)) as u32,
                    Df::Fp16,
                ),
            )
            .ew()],
            &dst,
            crate::addr::rc_of(
                r_out,
                c_out,
                (base / u64::from(c_out)) as u32,
                (base % u64::from(c_out)) as u32,
                Df::Fp16,
            ),
            sym_id_base,
            layout,
        )?);
    }
    Ok(ops)
}

/// [`scalarmul`] with the multiplier SUPPLIED rather than read off the whole function.
///
/// ⭐ WHY THE SPLIT EXISTS. [`program_scalarmul_scale`] reads EVERY `arith.mulf` in the function and
/// requires them all to agree — exact for a function that IS one scalarmul node, which is what
/// the producer emits. A whole-kernel function is a different shape: one decoder layer holds 21
/// `arith.mulf`, most with no splat at all and the splatted ones carrying FOUR different constants
/// (`INV_D`, `QK_SCALE`, and `RM` twice). The whole-function reader necessarily returns `None` there,
/// so a per-op caller must state the scale it PROVED for THAT op. The proving stays with the caller
/// ([`super::whole_function::splat_scale_of`]), which is where the op is; this body's job is the
/// descriptor.
///
/// ⭐ AND THIS IS THE ONLY BODY. [`scalarmul`] DELEGATES here, so the two doors cannot drift about
/// what a scalarmul emits — only about where its number came from. It used to be a COPY with that
/// same sentence on it, and the copy drifted in the one arm nothing could reach; see the operand-order
/// note below for what that cost.
pub fn scalarmul_at<T: crate::collective::Tp>(
    name: &str,
    scale: f32,
    // The gather this node's tile is read through, when it is read through one — [`gather_of`]'s
    // answer, so the whole-function door and the per-`Program` door cannot disagree about whether a
    // node gathers.
    gather: Option<Gather>,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let idx = scale_slot(layout, scale).ok_or_else(|| Error {
        message: format!(
            "ScalarMul {name}: multiplier {scale}, read off the program, is absent from \
             `BundleLayout::scalarmul_scales` — the descriptor multiplies by a bound `[1,1]` const, so \
             the value the program uses must have a registry slot (registry desync)"
        ),
    })?;
    scalarmul_scaled(
        name,
        &ScaleSource::Registry {
            slot: scalarmul_scale_tid(idx),
        },
        gather,
        r,
        sym_id_base,
        layout,
    )
}

/// ⭐ THE RUNG-3 BODY: a scalar multiply whose multiplier is a LAUNCH BINDING, not a baked value.
///
/// Same emission as [`scalarmul_at`] — the descriptor is identical, `In::scalar` over the bound
/// `[1,1]` const — with the ONE difference that matters: the scale's operand NAME is the
/// parameter's own binding tid (`In::scalar(&rbo(&act_name(tid)))`), so the value the card
/// multiplies by is whatever the launch bound at `const:t<tid>`, read at RUN TIME.
///
/// ⛔ THE SLOT IS THE TID, NOT A REGISTRY INDEX. `scalarmul_at` looks its multiplier up in
/// `BundleLayout::scalarmul_scales` BY BITS (`scale_slot`), which is exact for a baked constant
/// and wrong for a bound one: nothing at bake time knows the launch's value, and the registry is
/// empty on this path (`scales_for_program_shape` registers only constant-backed splats). The
/// scale's ADDRESS is the parameter's placement — 2 B, `SegRole::Activation`, placed by the
/// `[1,1]`-region arm in `triton-ktir-superdsc`'s `for_regions` — and the runner's `const:t<id>`
/// bind fills it.
///
/// ⛔ AND THE `[1,1]` REGION MUST NOT COUNT AS ARITY. `split_out_excluding` drops scale regions
/// by RESERVED tid (`scale_idx_of`); a positional binding is not one, so the bound scale's tid
/// travels in the skip list explicitly — one filter, the same mechanism, keyed by the fact the
/// source owns.
pub fn scalarmul_bound<T: crate::collective::Tp>(
    name: &str,
    bound: &crate::emit::whole_function::BoundScale,
    // The gather this node's tile is read through, when it is read through one — [`gather_of`]'s
    // answer, so the whole-function door and the per-`Program` door cannot disagree about whether a
    // node gathers.
    gather: Option<Gather>,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    scalarmul_scaled(
        name,
        &ScaleSource::Bound { tid: bound.tid },
        gather,
        r,
        sym_id_base,
        layout,
    )
}

/// WHERE A SCALARMUL'S MULTIPLIER COMES FROM — the one axis on which [`scalarmul_at`] (a baked
/// constant, in a registry slot) and [`scalarmul_bound`] (a launch binding, at its own parameter
/// placement) differ. Everything else about the emission is one body (issue 201 item 6): the skip
/// list, the split, the width rule, the tile op, the gathered arm, the guards.
enum ScaleSource {
    /// A baked constant: the operand name is the registry slot's scale tid, already excluded from
    /// arity by `split_out_excluding`'s reserved-tid filter — no extra skip needed.
    Registry { slot: u32 },
    /// A launch binding: the operand name is the parameter's own binding tid, which is NOT a
    /// reserved slot and so must travel in the skip list explicitly.
    Bound { tid: u32 },
}

fn scalarmul_scaled<T: crate::collective::Tp>(
    name: &str,
    scale: &ScaleSource,
    gather: Option<Gather>,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    // The index parameter is an ADDRESSING operand, so it is not one of the op's tensor inputs — the
    // arity stated below is still 1 (the tile), which is the whole point of excluding it by tid rather
    // than by relaxing the count. See [`split_regions`]. A BOUND scale joins the skip list for
    // the same reason (its `[1,1]` region is not tensor arity either); a registry slot needs no skip
    // because the split already drops reserved scale tids.
    let mut skip: Vec<u32> = gather.iter().map(|g| g.index.tid()).collect();
    if let ScaleSource::Bound { tid } = scale {
        skip.push(*tid);
    }
    // ⭐ SPLIT WITHOUT THE BASE-ADDRESS GUARD — `elementwise`'s own route (its own comment at the
    // `split_regions` call): the dense arms below place the input's row corner per-operand (the
    // two-form door), so which operands are inputs is a fact about the parameter list, not about
    // how any one arm addresses them. The arms that CANNOT carry a row corner keep the guard, by
    // name, where they are taken — the OUTPUT (its corner is `chunk_window`'s column window, and
    // the out handle `rb` names the buffer base) and the GATHERED TABLE (`In::full`, the gather
    // walking rows of it from the base) — so nothing that would have been refused before is
    // silently mis-addressed now. Every other body keeps `split_out_excluding`'s guard.
    let (ins, out) = split_regions(name, r, layout, 1, &skip)?;
    base_addressed(name, &out, "output")?;
    let scale_tid = match scale {
        ScaleSource::Registry { slot } => *slot,
        ScaleSource::Bound { tid } => *tid,
    };
    let x = ins[0].name();
    let out_name = out.name();
    // ⭐ THE ROW BASIS THE POINTWISE ARMS STATE ([`pointwise_rows`]), not the folded-only one.
    // A scalarmul's out is a STORE tile or an INTERMEDIATE the walk minted, and both state
    // their extents the same two ways: a whole-view tile (cover `(0, v_rows)`, `r_len ==
    // v_rows`) takes the WINDOW form at its own height — the bytes exactly what they were —
    // and the row-fold LEADER's store takes the VIEW form (the family's proven hull, the one
    // case `node_rows`' fold exists for). A row-split chain's pieces — a store tile at its
    // own window (`whole_function`'s `at_own_extent`), an intermediate minted at the sweep's
    // piece — take the window basis this body sweeps, and every whole-view case keeps it
    // byte-identical.
    let rows_e = pointwise_rows(name, &out)?;
    let rows = rows_e.get();
    // ⛔⛔⛔ A COLUMN-BLOCKED PIECE READS AND WRITES ITS OWN COLUMNS — the granite logits. The front end
    // column-tiles a wide ScalarMul (`subtile_ir.rs`'s tiling set) into pieces that share one input and
    // one output tensor, and this body emitted every piece at the tensors' bases. MEASURED on the card's
    // granite suffix: `logits_scaling` over the 49155-wide lm_head output is seven pieces, all one
    // descriptor writing columns `[0, 8192)`, so logits `8192..` were never written and the card almost
    // never sampled an id above 8191. The corner is `elementwise`'s, through the same helper.
    if ins[0].c_start != out.c_start {
        return err(format!(
            "{name}: the output t{}'s window starts at column {} but its input t{} sits at {} — a \
             column-blocked piece reads and writes ONE window, so unequal corners would scale one \
             operand's columns into another's.",
            out.tid, out.c_start, ins[0].tid, ins[0].c_start,
        ));
    }
    // A [`crate::addr::ColWindow`], `elementwise`'s corner: a column-blocked piece is presented stick-major
    // (#622).
    let corner = chunk_window(name, rows, &out)?;
    // DEVICE width (the padding invariant): a ScalarMul on the padded logits `[.,49159]` must use the SAME
    // device width its producer matmul emitted (49664), not the logical 49159 (whose sub-stick 7 the dxp
    // scheduler rejects). `for_pointwise` == the producer's `for_output` for macs≥2^20 producers. A no-op
    // for 64-aligned tensors (residual/embedding [.,4096]).
    //
    // ⛔ AND THE PAD IS ONLY REAL IF SOMETHING RESERVED IT — the width pair: `cols` is what the op
    // sweeps (the floored width, floor-dropped to what the placement holds), `store_cols` is what
    // the placement holds per row (the whole-view storage the handles declare). A placement that
    // cannot hold the program's own view width is an `Err` here — never a narrower descriptor.
    // See [`pointwise_width_the_output_holds`].
    let (cols, store_cols) = pointwise_width_the_output_holds(
        layout,
        &[&out_name, &x],
        rows,
        out.v_cols.get(),
        DeviceWidth::for_pointwise(out.c_len.get()).get(),
        Df::Fp16,
    )?;
    let scale_name = crate::place::act_name(scale_tid);
    let op_name = format!("scalarmul_o{}", out.tid);
    // ⭐ TRUE SHAPES, not `rbo` lies: the tile and output are declared at the `[rows, store_cols]`
    // the placement actually holds per row (the whole-view storage — a chunked piece's corner sits
    // past a piece-width declaration), and the op sweeps `cols` within it. The `[1,1]` scale keeps
    // `rbo`: one RedStick IS its whole swept window.
    let x_h = rb(&x, rows, store_cols);
    let out_h = rb(&out_name, rows, store_cols);
    let scale_h = rbo(&scale_name);
    // ⭐ TWO FORMS, ONE OP, PICKED BY THE INPUT'S FRAME — `elementwise`'s own law (the #1112
    // row-split view leak, restated at the multiply-by-a-scalar). A WHOLE input — row corner 0
    // and the view at the op's own row count — is a whole-stick COLUMN window of a same-rows
    // stick-major parent: `In::col_window` at the shared column corner, which at corner 0 is
    // field for field `In::full` (a whole-block shift, stick-major either way), so a
    // whole-tensor ScalarMul (piece 0, and every node narrower than one tiling block) emits
    // the bytes it always did. Any other input is a BAND — a row band of a taller view, at
    // row 0 of a taller parent (a split piece's head block) or at a nonzero row corner (the
    // tail) — and is an `In::row_window` through `band_corner`: the same rectangle at
    // `(r_start, c_start)` of the parent, CARRYING the parent's row count so the door declares
    // it (`device_extent`) and strides the parent's column planes at the parent's pitch, never
    // at the op's own rows. The `v_rows == rows` clause is what keeps the head-block
    // mis-stride unreachable: a row-0 window of a TALLER parent can never take the column
    // window form here.
    //
    // ⭐ AND THE BAND HANDLE DECLARES THE PARENT'S OWN VIEW, `[v_rows, v_cols]` — the storage
    // the corner arithmetic (`band_corner` over `rc_of`'s nest) addresses within — never the
    // op's `[rows, store_cols]`: a piece-rows declaration makes the band's own corner
    // past-the-end, which the operand mint refuses. The WHOLE form keeps the store-width
    // handle it always had (the padded-logits law above), so the ordinary case's bytes do not
    // move.
    let x_whole = is_whole_view(&ins[0], rows);
    let x_band_h = rb(&x, ins[0].v_rows.get(), ins[0].v_cols.get());
    let x_in = if x_whole {
        In::col_window(&x_h, corner).ew()
    } else {
        In::row_window(&x_band_h, band_corner(name, rows, &ins[0], Df::Fp16)?).ew()
    };
    let inputs = [x_in, In::scalar(&scale_h).ew()];
    // ⭐ THE SAME `TileOp` `node_to_tile_ops`' ScalarMul arm declares: `out` at the DEVICE width
    // computed above, `n_operands: 2` (the scalar rides in the op, not as a tiled operand). The
    // device width is the node's columns unless the door padded it to a width the cores split,
    // which is the target's number.
    let mb = rows_e;
    let out_ext = if cols == out.c_len.get() {
        out.c_len
    } else {
        Extent::lit(cols)
    };
    let mut tile_op = pointwise_tile_op(mb, out_ext, Extent::lit(1), 2);
    tile_op.kind = TileOpKind::PointwiseOrReduce { n_operands: 2 };
    // ⭐⭐⭐ THE GATHERED FORM IS THE SAME OP WITH AN INDEX OPERAND ON ITS FIRST INPUT — not a different
    // `opFuncName`. The shipped `dxp/test/test_gather_1core/sdsc_1.json` is an ordinary `identity`
    // carrying one extra `labeledDs_` and one extra `computeOp_` field, so nothing about the multiply
    // changes; `assemble_pointwise_broadcast_gather` adds the index and forces the single-core plan the
    // gather's base-address rule requires.
    //
    // ⛔ AND THE PROGRAM'S OWN ENTRY COUNT IS CHECKED AGAINST THE DESCRIPTOR'S ROW COUNT, because the
    // two are the same fact stated twice: one index per gathered row. The index vector is described
    // rank-1 over the op's `mb`, so a program whose indirect tile takes a different number of entries
    // than the node has rows would be described with an index vector of the WRONG LENGTH — and the
    // length is what the idx→address program iterates.
    if let Some(g) = gather {
        // A gathered operand is addressed through its index from the table's BASE — the whole-buffer
        // `In::full` below — so neither a column window nor a row corner has any place on it. The
        // column refusal is this arm's own; the row one is `base_addressed`'s, kept here by name
        // because the split above no longer carries it (the dense arms place the corner; this arm
        // cannot).
        base_addressed(name, &ins[0], "input 0")?;
        if out.c_start != 0 {
            return err(format!(
                "{name}: a gathered ScalarMul at column corner {} of its output t{} — the gather \
                 addresses its table from the base, so a column-blocked piece cannot be gathered. \
                 Give the gathered node a whole-tensor region.",
                out.c_start, out.tid,
            ));
        }
        if g.value_tid != ins[0].tid {
            return err(format!(
                "{name}: the program gathers t{} but this node's tile operand is t{} — the index \
                 operand must sit immediately after the tensor it indexes, so a gather of a tensor this \
                 op does not read has no position in the descriptor.",
                g.value_tid, ins[0].tid,
            ));
        }
        // ⛔⛔⛔ THE GATHER'S ENTRIES MUST **TILE** THE NODE, AND THE INDEX BUFFER MUST HOLD ONE INDEX
        // PER NODE ROW. Two separate facts, and neither is the other.
        //
        // The program states ONE work item: `embedding.py` reads `start_m = tl.program_id(0)` and takes a
        // `[BLOCK_M, D_MODEL]` tile, so its indirect access tile says BLOCK_M entries. [`node_rows`]
        // meanwhile reports the OUTPUT VIEW's full row extent, because that is what the emitted
        // descriptor spans — the same fold every other body here performs (a row-blocked program states
        // `ceil(m/blk)` windows and one descriptor computes all of them). So the two numbers differ by
        // exactly the grid, and requiring them EQUAL would refuse the fold rather than check it.
        //
        // What has to hold instead is that the work items TILE the node (`rows % entries == 0`), exactly
        // as `node_rows` requires of the store windows — and, because the index operand is described
        // rank-1 over the op's `mb`, that the INDEX BUFFER really holds `rows` indices. That second one
        // is the load-bearing check: the descriptor makes the idx→address program iterate `mb`
        // addresses, so an id buffer shorter than the node's rows would convert past its own end and
        // gather from whatever follows it. It is read off the index parameter's OWN view, which is the
        // only statement of that buffer's length anywhere in the program.
        if g.entries == 0 || !rows.is_multiple_of(g.entries) {
            return err(format!(
                "{name}: the indirect access tile takes {} entries and the node writes {rows} row(s), \
                 which {} does not divide. The emitted descriptor spans the whole node, so the work \
                 items have to TILE it — the same obligation `node_rows` puts on the store windows.",
                g.entries, g.entries,
            ));
        }
        let idx_r = r.iter().find(|x| x.tid == g.index.tid()).ok_or_else(|| Error {
            message: format!(
                "{name}: the program gathers through t{}, which is not one of this node's parameters — \
                 an index buffer with no binding has no placement and no stated length",
                g.index.tid()
            ),
        })?;
        let idx_len = (idx_r.v_rows.get() as u64) * (idx_r.v_cols.get() as u64);
        if idx_len != rows as u64 {
            return err(format!(
                "{name}: the index buffer t{} states a `[{}, {}]` view — {idx_len} index(es) — while \
                 this descriptor gathers {rows} row(s). The index operand is described rank-1 over the \
                 op's `mb`, so dbo's idx→address program converts exactly {rows} entries: a shorter \
                 buffer is read past its end and the surplus rows gather from whatever is placed next. \
                 Emit one node per work item, or bind an index buffer covering the node.",
                g.index.tid(),
                idx_r.v_rows.get(),
                idx_r.v_cols.get(),
            ));
        }
        // ⛔⛔⛔ THE TABLE GOES **LAST**, AND THE SWAP IS THE ONE THING THIS BRANCH DOES TO ITS OPERANDS.
        //
        // Two placement laws have to hold at once and they coincide at exactly one position. The index
        // is inserted immediately BEFORE THE OUTPUT (`attach_gather_index`, which is the vendor's
        // `[input, index, output]` order and what keeps the output last however many operands are
        // added); dbo separately needs the index to sit NEXT TO the tensor it indexes, or the gathered
        // operand's use precedes the idx→address program's definition and
        // `DSC2ToDataflowIR.cpp:51` reports `operand #1 does not dominate this use`. Both hold only
        // when the gathered tensor is the LAST input.
        //
        // The ungathered order above is `[table, scalar]`, which would emit `[table, scalar, idx, out]`
        // — index at 2, table at 0, non-adjacent. Swapping to `[scalar, table]` emits
        // `[scalar, table, idx, out]`: adjacent AND output-last.
        //
        // ⭐ AND IT IS FREE HERE BECAUSE THE OP IS `multiply`, which is commutative — the SAME two
        // operands and the same `opFuncName`, in the other order. This is not a general licence: a
        // non-commutative pointwise gathering a non-last operand has no such swap, which is why
        // `assemble_pointwise_broadcast_gather` REFUSES that rather than reordering on the caller's
        // behalf.
        //
        // ⛔⛔⛔ AND THIS ARM HELD `inputs` / `gathered_input: 0` UNTIL THE WHOLE-FUNCTION DOOR REACHED
        // IT. `scalarmul_at`'s header said "everything below is unchanged and shared, so the two doors
        // cannot drift about what a scalarmul EMITS" — but the body was COPIED, not shared, and the
        // swap above was added to ONE copy. The other was unreachable (`region_for_operand` refused an
        // indirect access tile before any op was built), so nothing ran it, and the first program that
        // did got `assemble_pointwise_broadcast_gather`'s own refusal: "input 0 of 2 is named as the
        // gathered operand ... those are the same slot only for the LAST input". MEASURED, the moment
        // that refusal was lifted: `KTIR_WHOLE=1 bake_py embedding_granite`. `scalarmul` now DELEGATES
        // here, so there is one body and the drift class is gone rather than repaired.
        let gathered_inputs = [In::scalar(&scale_h).ew(), In::full(&x_h).ew()];
        // ⭐ THE RUN, BUILT WHERE THE NODE'S ROWS ARE KNOWN — the program's stick-checked anchor
        // plus the whole sticks this node's entries span ([`StickRun::covering`]). The constructor
        // re-states the anchor check `gathers_of` already made, which is the point: the run is
        // refused at the FIRST door that can see a mid-stick start, and a hand-built one cannot
        // get behind it.
        let run = crate::superdsc_opspec::StickRun::covering(g.first_entry.entries(), rows)
            .map_err(|msg| Error {
                message: format!("{name}: {msg}"),
            })?;
        return crate::emit::assemble_pointwise_broadcast_gather(
            crate::emit::PointwiseGather {
                op_name: &op_name,
                tile_op: &tile_op,
                op_func: "multiply",
                rows,
                cols,
                inputs: &gathered_inputs,
                gathered_input: 1,
                index_name: &crate::place::act_name(g.index.tid()),
                run,
                o: &out_h,
            },
            sym_id_base,
            layout,
        )
        // ⭐ MANY OPS, ONE PER INDEX STICK. The index reaches the IBR as ONE stick transfer, so a node
        // with more entries than that is a leg per stick — each writing its own row window of the
        // output in place. `assemble_pointwise_broadcast_gather` owns that cut, and the node's own
        // 32-entry ceiling with it, so nothing here counts entries.
        .map_err(Error::from);
    }
    Ok(vec![assemble_pointwise_broadcast_off_from_tile(
        &op_name,
        &tile_op,
        "multiply",
        rows,
        cols,
        &inputs,
        &out_h,
        corner,
        sym_id_base,
        layout,
    )?])
}

/// A BARE ROW REDUCTION — `[rows, cols]` → `[rows, 1]`, one `sfp` op along the stick axis.
///
/// ⭐ THE ASSEMBLER WAS ALREADY WRITTEN; WHAT WAS MISSING WAS A DOOR — the same story as
/// [`transpose`]. `assemble_reduce` / `assemble_reduce_seeded` have carried the `sum`/`max`/`mean`
/// reduce since the SubtileIR path, and `assemble_rmsnorm` calls them, but only from INSIDE a fused
/// kind. A producer whose program states a bare `linalg.reduce` — every Triton `tl.sum(x, 1)` or
/// `tl.max(x, 1)` that is not part of a recognised rmsnorm — had no entry point at all.
///
/// # ⭐ THE WIDE MULTI-ROW MAX LOWERS — THE REFUSAL THAT USED TO LIVE HERE MISREAD ITS ONE DIAGNOSTIC
///
/// This door used to REFUSE `Max` at `rows > 1 && cols > 64` by name, on the reading that the
/// on-card reduce-MAX "mis-combines the per-stick partial maxima and hands back the seed" inside
/// exactly that cell. The template's own DDL refutes both halves of that sentence:
///
/// * `summeanmaxexx2.ddl` seeds the identity ITSELF — `negInf`/`posInf`/`zero`/`one`
///   `ddl.define_constant`s (`:69-72`) that the PE accumulator LRFs are initialized from (negInf
///   for max at `:209`/`:235`, zero for sum), with the accumulator's HBM content read only on
///   second-and-later reduce-dim chunk trips (`:159-196`, `:583-585`). The seed is not the
///   accumulator's launch content, and a seed-win would read −65504, not 0.
/// * The one diagnostic that ever measured the defect — `mxp = 0` over `[nqh, cap]`, 2026-07-28 —
///   is the ZEROS-READ signature: `max(−65504, 0, x) = 0` for non-positive `x`, i.e. the reduced
///   width walked its stick PADDING and the padding read a fresh buffer's zeros. And it predates
///   the row-mixing fixes — `wire.rs`'s `group_stride` law records the same-era signature for a
///   SUM ("summed a single stick across 32 consecutive rows (+ zero padding) instead of one
///   row's 32 sticks → Σx²≈0 → amax≈0"), and that fix landed 2026-09-16 (`d878aceae`), with the
///   `head_major` fix in the same window. The measured cell carried OUR addressing defect and
///   OUR unmasked padding together; it could not have attributed itself to the reduce.
///
/// Both causes are closed in the emission: the addressing by the `group_stride`/`head_major`
/// fixes — sum at `[rows>1, cols>64]` has been card-proven since (the rmsnorm prefill parity
/// runs), and the template's sum and max paths differ only in compute type and internal seed —
/// and the pad lanes by the SAMV coordinate masking
/// ([`crate::superdsc_opspec::SamvCoordinateMask`], the vendor's own `_get_coordinate_mask`).
/// torch-spyre lowers the wide multi-row max as ONE descriptor in ordinary production (SDPA's
/// `torch.amax(scores, dim=-1)` over 512-wide = 8-stick tiles, pinned against CPU in their own
/// test suite), so the shape is template-supported. The door lowers it.
///
/// ⛔ THE ARBITER IS THE CARD, NOT THE COMPILE PATH: `dxp_standalone` executes no arithmetic, so
/// no gate here can see numerics. The wide multi-row max is validated by the card gate — `[4,
/// W>64]` max AND sum against the host reference, the `attn_bmax`-form and `fq_amax`-form
/// no-regression runs, and the GQA-shared paged-attention twin flipping green.
///
/// `attention_flash.py` and `swiglu_mlp.py` still pin `BLOCK_N = 64` — that is those kernels'
/// own work-division choice (and the fixtures' correctness constraint), not a door law.
pub fn reduce<T: crate::collective::Tp>(
    name: &str,
    kind: crate::ktir_node::ReduceKind,
    df: Df,
    r: &[Region],
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (ins, out) = split_out(name, r, layout, 1)?;
    let data = ins[0];
    // The REDUCED extent is the data's column span and the result is one column per row. Read the
    // shape off the DATA rather than the output, so `rows` and `cols` cannot both come from the same
    // region and agree vacuously.
    let (rows, cols) = (data.r_len.get(), data.c_len.get());
    if rows == 0 || cols == 0 {
        return err(format!(
            "{name}: reducing t{} `[{rows}, {cols}]` — a reduce needs a non-empty tile",
            data.tid
        ));
    }
    // ⭐ THE WIDE MULTI-ROW MAX PASSES THROUGH — the guard that used to refuse it here was built
    // on a misread diagnostic and is deleted; the corrected law (with the DDL citations and the
    // card gate that arbitrates) is this function's own doc above. The shape checks below are
    // unchanged and still refuse everything that is not a well-formed row reduction.
    // A `[rows, 1]` accumulator: the reduce writes one value per row.
    if out.c_len.get() != 1 {
        return err(format!(
            "{name}: the reduce's output t{} is `[{}, {}]`, but a row reduction along the stick axis \
             writes ONE value per row — `[{rows}, 1]`. An output wider than one column would leave \
             every column but the first holding whatever the buffer held.",
            out.tid,
            out.r_len.get(),
            out.c_len.get()
        ));
    }
    if out.r_len.get() != rows {
        return err(format!(
            "{name}: the reduce reads {rows} row(s) of t{} and writes {} row(s) of t{} — a row \
             reduction writes exactly one value per row it reads",
            data.tid,
            out.r_len.get(),
            out.tid
        ));
    }
    let op_name = format!("{}_o{}", kind.op_func(), out.tid);
    // ⭐ THE REDUCE'S OWN DF, from the op's result type (the same `result_df_of` authority the
    // pointwise arm reads) — a reduce whose data was computed in the fp32 island is an FP32
    // reduce at wordLength 4 / IEEE_FP32 / the 32-element stick, on the vendor's own fp32
    // template (`summeanmaxexx2_fp32.ddl`: "Sum Mean Max AbsMax Min Exx2", every op bound at
    // %type_fp32, max at :45; its seeds are the template's own — negInf 0xFF7FFFFF at :71,
    // posInf 0x7F7FFFFF at :72 — never the fp16 template's 0xFFFE). Emitting an fp32-scored
    // reduce through the fp16 assembler reads the placement's bytes as fp16 lanes at half the
    // width — the constant-garbage accum that made `(score == mm)` false on every lane. Fp16
    // stays byte-identical; every other df is a build-time refusal by name, never a silent
    // nearest-format downgrade.
    match df {
        Df::Fp16 => {
            // ⭐ THE LONG-REDUCE SPLIT — the same probe-and-split body the rmsnorm chain's own
            // reduces take, on this door's own facts: the probe states THIS op's single-shot
            // opspec (the same op, rows, cols, df and the same core division the single shot
            // below derives), so `Ok(None)` — the reduce fits one LX pass, or the cores split
            // the reduced axis — falls through to the single shot BYTE-IDENTICAL: the handles
            // state the buffers' TRUE device shapes (the data at its stick-padded width, the
            // accum at one stick per row — what the placement already reserves), and the single
            // shot reads only their names and kind tags. The placement itself is untouched —
            // `compute_bundle_layout` sizes it from the tape, never from a door's handles.
            let data_h = reduce_data_handle::<crate::sdsc_abstract::RowBlockedTag>(
                &data.name(),
                rows,
                cols,
                Df::Fp16,
            )
            .map_err(|e| Error {
                message: format!("{name}: {e}"),
            })?;
            let accum_h = partial_accum_handle::<crate::sdsc_abstract::RowBlockedTag>(
                &out.name(),
                rows,
                <Fp16 as DataFormat>::ELEMS_PER_STICK,
                Df::Fp16,
            )
            .map_err(|e| Error {
                message: format!("{name}: {e}"),
            })?;
            let split = assemble_reduce_split(
                ReduceSplit::new(
                    &op_name,
                    ReduceGeometry::new(
                        op_func_from_str(kind.op_func()),
                        rows,
                        cols,
                        Df::Fp16,
                        layout.map_or(ReduceDivision::Rows, BundleLayout::reduce_rows),
                    )
                    .map_err(|e| Error {
                        message: format!("{name}: {e}"),
                    })?,
                    ReduceDataLeg::whole(&data_h),
                    ReduceAccumLeg::new(&accum_h, crate::addr::DevOff::ZERO),
                    crate::place::SynthId::Act(out.tid),
                )
                .map_err(|e| Error {
                    message: format!("{name}: {e}"),
                })?,
                sym_id_base,
                layout,
            )
            .map_err(|e| Error {
                message: format!("{name}: {}", e.0),
            })?;
            if let Some(ops) = split {
                return Ok(ops);
            }
            Ok(vec![
                crate::ir::bridge::tiled_op_sdsc_op::reduce::assemble_reduce_seeded(
                    &op_name,
                    kind.op_func(),
                    data.r_len,
                    data.c_len,
                    &rb(&data.name(), rows, cols),
                    &rb(&out.name(), rows, 1),
                    sym_id_base,
                    layout,
                )?,
            ])
        }
        Df::Fp32 => {
            // ⭐ THE SAME SPLIT at fp32 — the probe asks the tiler the question this arm's
            // single shot asks (`head_major = true`, the flat rank-3 form the card-proven fp32
            // reduce states, so the data handle is Flat and the probe derives the same
            // `head_major` from its kind). An fp32 reduced width that is not a whole 32-elem
            // stick propagates the probe's `Err` — the same pad-mask refusal the single shot's
            // own builder raises, stated once.
            let data_h = reduce_data_handle::<crate::sdsc_abstract::FlatTag>(
                &data.name(),
                rows,
                cols,
                Df::Fp32,
            )
            .map_err(|e| Error {
                message: format!("{name}: {e}"),
            })?;
            let accum_h = partial_accum_handle::<crate::sdsc_abstract::FlatTag>(
                &out.name(),
                rows,
                <Fp32 as DataFormat>::ELEMS_PER_STICK,
                Df::Fp32,
            )
            .map_err(|e| Error {
                message: format!("{name}: {e}"),
            })?;
            let split = assemble_reduce_split(
                ReduceSplit::new(
                    &op_name,
                    ReduceGeometry::new(
                        op_func_from_str(kind.op_func()),
                        rows,
                        cols,
                        Df::Fp32,
                        ReduceDivision::Rows,
                    )
                    .map_err(|e| Error {
                        message: format!("{name}: {e}"),
                    })?,
                    ReduceDataLeg::whole(&data_h),
                    ReduceAccumLeg::new(&accum_h, crate::addr::DevOff::ZERO),
                    crate::place::SynthId::Act(out.tid),
                )
                .map_err(|e| Error {
                    message: format!("{name}: {e}"),
                })?,
                sym_id_base,
                layout,
            )
            .map_err(|e| Error {
                message: format!("{name}: {}", e.0),
            })?;
            if let Some(ops) = split {
                return Ok(ops);
            }
            // `head_major = true` — the flat rank-3 form the card-proven fp32 reduce
            // (`assemble_reduce_df`, torch-spyre's rmsnorm mean(x²)) already states.
            let op = crate::ir::bridge::tiled_op_sdsc_op::reduce::reduce_opspec_df(
                op_func_from_str(kind.op_func()),
                rows,
                cols,
                &data.name(),
                &out.name(),
                true,
                Df::Fp32,
            )
            .map_err(|e| Error { message: e })?;
            let folds = SdscFoldSet::new(op.iter.cores_used());
            let emitted = emit_sdsc_tiled(&op_name, &op, &folds, sym_id_base, layout)?;
            Ok(vec![emitted])
        }
        other => err(format!(
            "{name}: a reduce at df {other:?} has no lowering — the device's reduce templates \
             state fp16 (`summeanmaxexx2.ddl`) and fp32 (`summeanmaxexx2_fp32.ddl`) exclusively, \
             so any other format on a reduce is a producer form this door refuses by name rather \
             than lowering at the nearest format"
        )),
    }
}

/// [`reduce`] at a stated [`Df`] — the same law [`elementwise_df`] states for the pointwise arms:
/// a reduce whose DATA is fp32 (the fp32 island's `max`/`sum` over an f32 intermediate) must state
/// the stick basis and `dataFormat_` at the actual dtype, and [`assemble_reduce_seeded`]'s
/// fp16-basis descriptor over an fp32 buffer mis-sticks every read. `Df::Fp16` keeps the proven
/// [`assemble_reduce_seeded`] path verbatim; every other format rides
/// [`tiled_op_sdsc_op::reduce::assemble_reduce_df`] (the torch-spyre fp32-rmsnorm precedent's own
/// body, head-major flat) and is refused there for any format it does not state.
pub fn reduce_df<T: crate::collective::Tp>(
    name: &str,
    kind: crate::ktir_node::ReduceKind,
    r: &[Region],
    df: Df,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    if df == Df::Fp16 {
        return reduce(name, kind, df, r, sym_id_base, layout);
    }
    let (ins, out) = split_out(name, r, layout, 1)?;
    let data = ins[0];
    let (rows, cols) = (data.r_len.get(), data.c_len.get());
    if rows == 0 || cols == 0 {
        return err(format!(
            "{name}: reducing t{} `[{rows}, {cols}]` — a reduce needs a non-empty tile",
            data.tid
        ));
    }
    if out.c_len.get() != 1 {
        return err(format!(
            "{name}: the reduce's output t{} is `[{}, {}]`, but a row reduction along the stick axis \
             writes ONE value per row — `[{rows}, 1]`. An output wider than one column would leave \
             every column but the first holding whatever the buffer held.",
            out.tid,
            out.r_len.get(),
            out.c_len.get()
        ));
    }
    if out.r_len.get() != rows {
        return err(format!(
            "{name}: the reduce reads {rows} row(s) of t{} and writes {} row(s) of t{} — a row \
             reduction writes exactly one value per row it reads",
            data.tid,
            out.r_len.get(),
            out.tid
        ));
    }
    let op_name = format!("{}_o{}", kind.op_func(), out.tid);
    // ⭐ THE LONG-REDUCE SPLIT, the same probe-and-split body [`reduce`]'s arms take: the probe
    // states this arm's own single-shot question ([`assemble_reduce_df`]'s flat head-major form,
    // at the stated df), so `Ok(None)` falls through to the single shot byte-identical.
    let data_h = reduce_data_handle::<crate::sdsc_abstract::FlatTag>(&data.name(), rows, cols, df)
        .map_err(|e| Error {
            message: format!("{name}: {e}"),
        })?;
    let accum_h = partial_accum_handle::<crate::sdsc_abstract::FlatTag>(
        &out.name(),
        rows,
        df.elems_per_stick(),
        df,
    )
    .map_err(|e| Error {
        message: format!("{name}: {e}"),
    })?;
    let split = assemble_reduce_split(
        ReduceSplit::new(
            &op_name,
            ReduceGeometry::new(
                op_func_from_str(kind.op_func()),
                rows,
                cols,
                df,
                ReduceDivision::Rows,
            )
            .map_err(|e| Error {
                message: format!("{name}: {e}"),
            })?,
            ReduceDataLeg::whole(&data_h),
            ReduceAccumLeg::new(&accum_h, crate::addr::DevOff::ZERO),
            crate::place::SynthId::Act(out.tid),
        )
        .map_err(|e| Error {
            message: format!("{name}: {e}"),
        })?,
        sym_id_base,
        layout,
    )
    .map_err(|e| Error {
        message: format!("{name}: {}", e.0),
    })?;
    if let Some(ops) = split {
        return Ok(ops);
    }
    Ok(vec![
        crate::ir::bridge::tiled_op_sdsc_op::reduce::assemble_reduce_df(
            &op_name,
            kind.op_func(),
            rows,
            cols,
            &data.name(),
            &out.name(),
            df,
            sym_id_base,
            layout,
        )?,
    ])
}

#[cfg(test)]
mod block_copy_tests {
    use super::elementwise_tests::reg;
    use super::*;

    /// ⛔ THE DOOR STATES THE PROGRAM'S EXTENTS THROUGH THE SPLICE'S OWN CONSTRUCTORS. A program
    /// whose source width, destination width or destination column is not whole sticks is refused by
    /// `StickExtent` / `ColWindow`, naming which, and a whole-stick block still lowers to one op.
    #[test]
    fn a_sub_stick_extent_is_refused_by_its_constructor_naming_which() {
        let lower = |src: Region, out: Region| {
            let mut sym = 0i64;
            block_copy::<crate::collective::TpWorld<1>>("bc", &[src, out], &mut sym, None)
        };
        // The destination's window at column `c`: its corner moves, its extent is the source's.
        let at = |r: Region, c: u32| Region {
            c_start: c,
            c_len: crate::extent::Extent::lit(128),
            c_cover: (c, c + 128),
            ..r
        };
        let ok = lower(reg(1, 4, 128, false), at(reg(2, 4, 512, true), 256))
            .expect("a whole-stick column block lowers");
        assert_eq!(ok.len(), 1, "one identity");
        for (src, out, what) in [
            (reg(1, 4, 96, false), reg(2, 4, 512, true), "source width"),
            (
                reg(1, 4, 128, false),
                reg(2, 4, 520, true),
                "destination width",
            ),
            (
                reg(1, 4, 128, false),
                at(reg(2, 4, 512, true), 32),
                "destination column",
            ),
        ] {
            let Err(e) = lower(src, out) else {
                panic!("{what}: a sub-stick block copy lowered");
            };
            assert!(
                e.message.contains(&format!("the block copy's {what}")),
                "names its {what}: {}",
                e.message
            );
        }
    }
}
