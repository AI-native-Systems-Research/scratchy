//! Matmul family: the PRIMITIVE (one `TileOp`/tiling call in, one `OpSpec` out, no internal
//! decomposition) opspec builders. See `super`'s module doc.

use super::dims::{matmul_dims, matmul_split_map, matmul_split_map_for};
use super::walk::{
    InAxis, MatmulWrapperSite, MbAxis, OutAxis, RungRegime, SharedKernelBmmForm,
    SharedKernelBmmRegime, Walk2, Walk3, WalkAxis, YAxis,
};
use crate::ir::island::tile_op::TileOp;
use crate::sdsc_abstract::{MatK, MatM, MatN, MatY, PhysM};
use crate::superdsc_opspec::{
    Allocation, AnyTensorArg, DataFormat, Df, Fp16, KernelSpan, OpFunc, OpSpec, Role, Scale,
    StickExtent, TensorArg, WorkPlan,
};
use std::num::NonZeroU32;

/// Build the typed [`OpSpec`] for ONE matmul `A[m,k]·W[k,n]→O[m,n]` (batch `b`).
/// N (output stick) and K (reduction stick) are wrapped in [`StickExtent`] so a
/// sub-stick extent is a `cargo`-surfaced `Err` (witness (a)); the cost-model
/// split is wrapped in a validated `WorkPlan` (witnesses (b)(f)); the three
/// `TensorArg`s carry rank-pinned scale/dim/layout arrays (witness (d)) whose
/// `IterSym`s come only from the plan (witness (e)).
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec(
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_name: &str,
    w_name: &str,
    o_name: &str,
) -> Result<OpSpec, String> {
    // The untyped wrapper boundary: this signature predates the typed run, and its callers are the
    // dense-projection lowerings whose dims are unambiguous token rows / feature widths — none of
    // them a batch of requests, so the proven form is stated here, not defaulted below.
    matmul_opspec_off::<Fp16>(
        MatM::of_token_rows(m),
        MatN::of_out_features(n),
        MatK::of_in_features(k),
        MatY::of_batch(batch),
        SharedKernelBmmForm::batch_inner_proven(MatmulWrapperSite::witness()),
        a_name,
        w_name,
        o_name,
        0,
        0,
        0,
    )
}

/// [`matmul_opspec`] with per-operand ELEMENT start-offsets (`*_off`), bumping each
/// arg's base by `off·wordLength` (the [`TensorArg::with_offset`] slice). The ONLY
/// caller that needs this is the per-GQA-group attention bmm: the AIU `batchmatmul`
/// KERNEL is SHARED across the batch (a 3-D kernel is dxp-"garbage"), so a single
/// `batch=nqh` bmm makes ALL query heads attend with head-0's K/V — WRONG for
/// GQA/MHA. The fix emits one bmm PER kv-head group (`batch=gqa`, the group's q-heads
/// legitimately SHARE their kv-head's K/V), each sliced to the group via `*_off`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_off<DF: DataFormat>(
    m: MatM,
    n: MatN,
    k: MatK,
    batch: MatY,
    // WHICH shared-kernel batched form this op takes (walk order + split policy) — threaded from
    // the caller that knows the bundle's row kind; see [`SharedKernelBmmForm`].
    form: SharedKernelBmmForm,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
) -> Result<OpSpec, String> {
    // Default work-division = the monolith cost-model split. The Kani-verified tower drives its OWN
    // (`CoreSplit`) via `matmul_opspec_split`, reusing everything below the split.
    matmul_opspec_off_operands::<DF>(
        m,
        n,
        k,
        batch,
        form,
        a_name,
        w_name,
        o_name,
        a_off,
        w_off,
        o_off,
        DF::DF,
    )
}

/// [`matmul_opspec_off`] with an EXPLICIT operand residency, decoupled from the `DF` stick geometry.
/// Only fp8 W8A8 needs this: its geometry is `::<Fp16>` while its operands are 1 byte.
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_off_operands<DF: DataFormat>(
    m: MatM,
    n: MatN,
    k: MatK,
    batch: MatY,
    form: SharedKernelBmmForm,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
    operand_df: Df,
) -> Result<OpSpec, String> {
    matmul_opspec_off_operands_phys::<DF>(
        m, n, k, batch, form, a_name, w_name, o_name, a_off, w_off, o_off, operand_df, None,
    )
}

/// [`matmul_opspec_off_operands`] for an op that sweeps only PART of the activation's rows — see
/// `phys_mb` on [`matmul_opspec_split`].
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_off_operands_phys<DF: DataFormat>(
    m: MatM,
    n: MatN,
    k: MatK,
    batch: MatY,
    form: SharedKernelBmmForm,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
    operand_df: Df,
    phys_mb: Option<PhysM>,
) -> Result<OpSpec, String> {
    // The floor of the typed run: `matmul_opspec_split` is the raw-extent seam the Kani tower also
    // drives, so the quantities give up their names here — after the slots have been filled. The
    // form picks the LIVE splitter in the same breath as it will pick the walks below, so the
    // split policy and the declared order come from one value.
    matmul_opspec_split::<DF, _>(
        m.extent(),
        n.extent(),
        k.extent(),
        MatmulRows::at_depth(batch.get(), phys_mb.map(PhysM::get)),
        a_name,
        w_name,
        o_name,
        a_off,
        w_off,
        o_off,
        operand_df,
        form,
        // The strides ride ON the batch axis, so they arrive here already paired with the `y` extent
        // they describe — there is no slot for a caller to fill one without the other.
        batch.batch_strides(),
        matmul_split_map_for(form),
    )
}

/// THE KERNEL'S OPERAND POSITION in every matmul this module builds — `[a, w, o]`, so 1.
///
/// ⭐ NAMED HERE, IN THE MODULE THAT ORDERS THE OPERANDS, so nobody downstream re-derives it. The
/// gathered assembler used to pass a literal `1` from two files away; a reordering of `[a, w, o]`
/// would have made that literal point at the ACTIVATION, gathering the query stream through the KV
/// page table — a clean bake and complete nonsense.
const KERNEL_OPERAND: usize = 1;

/// [`matmul_opspec_off_operands_phys`] WITH ITS KERNEL READ THROUGH AN INDEX — the hardware gather.
///
/// ⭐ THE GATHER IS ATTACHED BY THE BUILDER THAT ORDERED THE OPERANDS, which is what makes this
/// total-by-construction rather than checked: `matmul_opspec_split` has just produced `[a, w, o]`, so
/// [`KERNEL_OPERAND`] exists and is not the output, and [`KernelAxis`] is closed over the kernel's own
/// two dims. The one remaining failure — a shortfall in the operand list — joins the `Result` the
/// caller ALREADY unwraps, so the gathered path adds no second failure channel and no `panic!` of its
/// own.
///
/// `None` builds byte-for-byte what the ungathered builder does.
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_off_operands_phys_gathered<DF: DataFormat>(
    m: MatM,
    n: MatN,
    k: MatK,
    batch: MatY,
    form: SharedKernelBmmForm,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
    operand_df: Df,
    phys_mb: Option<PhysM>,
    gather: Option<crate::superdsc_opspec::GatherIndex>,
) -> Result<OpSpec, String> {
    let mut op = matmul_opspec_off_operands_phys::<DF>(
        m, n, k, batch, form, a_name, w_name, o_name, a_off, w_off, o_off, operand_df, phys_mb,
    )?;
    if let Some(g) = gather {
        // ⭐⭐⭐⭐⭐ A BATCH-PAGED GATHER NEEDS THE KERNEL TO **DECLARE** `mb`, so re-declare it rank-3
        // before the pins are resolved against its layout.
        //
        // `matmul_opspec_split` builds the kernel as the bare 2-D shared weight `["in","out"]` — right
        // for every ungathered matmul, and the comment there records why: "a 3-D kernel makes dxp treat
        // the weight as per-batch → garbage". That is a statement about a DIRECTLY ADDRESSED weight,
        // whose per-batch base would be a stride dxp DERIVES from the declared extents — a stride the
        // paged KV pool does not have, hence garbage. Under `isStartAddrSymbolic_` there is no derived
        // base at all: every batch row's address comes from its own index entry. Per-batch is then
        // exactly the semantics wanted, and IBM's own gathered value tensor is rank-4 WITH `mb`.
        //
        // ⛔ SO THE RANK-3 KERNEL IS SOUND ONLY *WITH* THE GATHER, and that pairing is why this lives
        // here — inside the gathered builder, reachable only when a gather is being attached — rather
        // than as a flag on the 2-D builder that something could set on its own.
        if g.per_position == Some(crate::superdsc_opspec::KernelAxis::Batch) {
            let stick = crate::superdsc_opspec::KernelAxis::Slot.dim();
            let layout = [
                crate::superdsc_opspec::KernelAxis::Feature.dim(),
                stick,
                crate::superdsc_opspec::KernelAxis::Batch.dim(),
            ];
            // ⭐ THE `["in","out"]` PREFIX IS PRESERVED, so the ungathered walk's dim order is the
            // rank-3 walk's prefix and only the appended `mb` is new. A reordering here would move
            // every stride on the operand, which is not what declaring one more axis should do.
            let kernel = TensorArg::<3>::new(
                true,
                w_name.to_string(),
                Role::Kernel,
                [Scale::Active; 3],
                op.iter.iter_syms(layout),
                layout,
                stick,
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_offset(w_off)
            .with_df(operand_df)
            .map_err(|e| e.0)?;
            *op.args_mut().get_mut(KERNEL_OPERAND).ok_or_else(|| {
                format!("no operand at {KERNEL_OPERAND} to re-declare as the kernel")
            })? = AnyTensorArg::R3(kernel);
        }
        // ⭐⭐⭐⭐⭐ THE TOKEN-PLANE FORM — entries on `mb` (one per token row, each a RAW expert id),
        // no second pin: the prefill-m>1 per-expert batched matmul. The kernel is re-declared
        // rank-3 with the PINNED DIM FIRST — `["mb","in","out"]`, NOT the KV arm's
        // `["in","out","mb"]` — because that is the spelling the one-matmul card probe measured
        // (2026-10-09, `/tmp/prefill-m1-probe-report.md`): `maxDimSizes_ [1,-1,-1]` pins position 0,
        // dxp reads the operand list POSITIONALLY (`getMinParamBmm` front/.at(1)/.back), and the
        // scheduled tree engaged the vendor's paged loop nest at BOTH the small and 26b-gate
        // geometries with `RC=0`. A different dim order here is not a cosmetic choice: the pin
        // lands wherever `mb` sits, and the mds the emitter derives would page a different axis.
        //
        // The same pairing law as the KV arm: the rank-3 kernel is sound ONLY WITH the gather, and
        // this arm lives inside the gathered builder for exactly that reason. Its group compiles with
        // `DISABLE_ABOVE_LX_CHUNK_EXPLORE=1` (the exploration path's flop-per-byte accounting is
        // uninputtable for a gathered index — a vendor ordering gap, not a gather prohibition; the
        // bake sets it per group, `superdsc_bake::ChunkExplore`) and
        // the plan splits `mb` only (enforced below), or `skip_addr` shrinks below one expert plane.
        if g.entry_dim == crate::superdsc_opspec::KernelAxis::Batch && g.per_position.is_none() {
            // ⭐⭐⭐⭐⭐ THE PLAN SPLITS `mb` ONLY, ONE ENTRY A CORE — enforced where the plan is
            // made. The generic splitter pairs with the form, and at a prefill geometry with a
            // MULTI-STICK `out` (the 26b DOWN chunk's 704 = 11 sticks) the cost model K- and
            // N-splits — legal and PSUM-accumulated on an ungathered matmul, but under this gather
            // `skip_addr` is the pin × the per-core extents of the UNPINNED `in`/`out`, so a split
            // there makes every index entry step a FRACTION of the expert plane it names (the
            // emit-time guard refuses that BY NAME — this division never trips it). And `mb`
            // divides one entry a core ([`OneEntryACore`]'s card table: two or more a core read
            // the wrong planes), so an entry count past the cores has no plan.
            //
            // [`OneEntryACore`]: crate::superdsc_opspec::OneEntryACore
            let entries = op.iter.extent(MbAxis::DIM);
            let one_a_core =
                crate::superdsc_opspec::OneEntryACore::of(entries).ok_or_else(|| {
                    format!(
                        "the token-plane gathered contraction divides one entry a core: {entries} \
                     entries on {} cores has no division",
                        crate::device_gen::BUILD_CORES
                    )
                })?;
            let mb_only = crate::work_split::Splits::NONE.with(MbAxis::DIM, one_a_core.get());
            if op.iter.splits() != mb_only {
                let dims = op.iter.dims().to_vec();
                op.iter = crate::superdsc_opspec::WorkPlan::divide(
                    &dims,
                    crate::device_gen::whole(),
                    |_, _| mb_only,
                )?;
            }
            let stick = crate::superdsc_opspec::KernelAxis::Slot.dim();
            let layout = [
                crate::superdsc_opspec::KernelAxis::Batch.dim(),
                crate::superdsc_opspec::KernelAxis::Feature.dim(),
                stick,
            ];
            let kernel = TensorArg::<3>::new(
                true,
                w_name.to_string(),
                Role::Kernel,
                [Scale::Active; 3],
                op.iter.iter_syms(layout),
                layout,
                stick,
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_offset(w_off)
            .with_df(operand_df)
            .map_err(|e| e.0)?;
            *op.args_mut().get_mut(KERNEL_OPERAND).ok_or_else(|| {
                format!("no operand at {KERNEL_OPERAND} to re-declare as the kernel")
            })? = AnyTensorArg::R3(kernel);
        }
        op.attach_gather_index(g, KERNEL_OPERAND).ok_or_else(|| {
            format!(
                "the matmul has {} operand(s), so position {KERNEL_OPERAND} is not a kernel a \
                     gather can read through",
                op.args().len()
            )
        })?;
    }
    Ok(op)
}

/// The unbatched form's row facts: each row-carrying operand's tensor row count when an unbatched
/// op (`batch <= 1`) sweeps only part of its rows, read by [`matmul_opspec_split`] for the `mb`
/// pitches. Activation and output differ where a row-sliced contraction reads a standalone batch
/// block ([`super::assemble::RowsShape`]); head-pitch doors use [`PhysRows::shared`]. The batched
/// form has [`MatmulRows`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysRows {
    /// The activation's row count.
    pub activation: u32,
    /// The output's row count.
    pub output: u32,
}

impl PhysRows {
    /// Both operands at one row count.
    pub fn shared(rows: u32) -> PhysRows {
        PhysRows {
            activation: rows,
            output: rows,
        }
    }
}

/// THE BATCHED FORM'S ROW FACT — the activation's row count, when a `y`-batched op sweeps only part
/// of its rows. Its only one: the batched output's pitch rides on the output's own placement
/// ([`crate::sdsc_abstract::BatchStrides`]), so this type has no output field to leave unread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActivationRows(u32);

impl ActivationRows {
    fn get(self) -> u32 {
        self.0
    }
}

/// A matmul's batch with its form's row facts: unbatched (`batch <= 1`) carries [`PhysRows`],
/// batched the activation's row count. The boundary is [`Self::at_depth`]; the builder reads
/// [`Self::is_batched`].
#[derive(Clone, Copy, Debug)]
pub struct MatmulRows(MatmulForm);

#[derive(Clone, Copy, Debug)]
enum MatmulForm {
    Unbatched {
        batch: u32,
        phys: Option<PhysRows>,
    },
    Batched {
        batch: u32,
        activation: Option<ActivationRows>,
    },
}

impl MatmulRows {
    /// `batch`'s form, every operand's tensor exactly the rows the op sweeps.
    pub fn whole(batch: u32) -> MatmulRows {
        MatmulRows::at_depth(batch, None)
    }

    /// `batch`'s form, its row-carrying operands placed at ONE depth `rows` when the op sweeps part
    /// of them — the head-pitch doors: the unbatched form states it on both operands, the batched
    /// form on the activation.
    pub fn at_depth(batch: u32, rows: Option<u32>) -> MatmulRows {
        MatmulRows(if batch <= 1 {
            MatmulForm::Unbatched {
                batch,
                phys: rows.map(PhysRows::shared),
            }
        } else {
            MatmulForm::Batched {
                batch,
                activation: rows.map(ActivationRows),
            }
        })
    }

    /// The unbatched form (`batch == 1`) over each operand's own row count — the row-sliced
    /// contraction ([`super::assemble::assemble_matmul_rows`]).
    pub fn unbatched(phys: PhysRows) -> MatmulRows {
        MatmulRows(MatmulForm::Unbatched {
            batch: 1,
            phys: Some(phys),
        })
    }

    /// The batch.
    pub fn batch(self) -> u32 {
        match self.0 {
            MatmulForm::Unbatched { batch, .. } | MatmulForm::Batched { batch, .. } => batch,
        }
    }

    /// Whether the op is `y`-batched — read off the form, never re-decided from the batch.
    pub fn is_batched(self) -> bool {
        matches!(self.0, MatmulForm::Batched { .. })
    }
}

/// [`matmul_opspec_off`] with an INJECTABLE work-division `splitter` — the SEAM the Kani-verified tower
/// (`scratchy-sdsc`) drives: it passes a `CoreSplit`-derived splitter so the emitted SDSC uses the PROVEN
/// 32-core partition (disjoint+covering, #50-free by proof), while this fn keeps owning the ABI OpSpec /
/// TensorArg assembly. `splitter` matches `WorkPlan::divide`'s: `(dims, max_cores) -> {name → >1 split}`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_split<DF: DataFormat, S>(
    m: crate::extent::Extent,
    n: crate::extent::Extent,
    k: crate::extent::Extent,
    // The batch with its form's row facts ([`MatmulRows`]), `None` when each tensor has exactly the
    // rows the op sweeps. Under the request-batch form the y-walk is head-outermost: one `y` step
    // is one head plane of `mb·in` elements, from the `mb` device extent, so a one-row-per-head
    // pass needs `mb = 1` and the activation's own plane depth.
    batch_rows: MatmulRows,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
    operand_df: Df,
    // WHICH walk pair the batch>1 arm declares — see [`SharedKernelBmmForm`]. The live callers pick
    // the splitter from this same value (`matmul_split_map_for`); the Kani seam injects its own
    // splitter and states the proven form.
    form: SharedKernelBmmForm,
    // ⛔ THE TWO BATCHED OPERANDS' REAL HEAD STRIDES, so this builder can refuse a walk that would
    // step into another head. `None` ONLY at `batch <= 1`, where there is no `y` and the question does
    // not exist — and the only producer of a `Some` is `MatY::of_gqa_group`, which cannot be called
    // without both placements. This raw seam takes them as a value because it takes every other extent
    // as a value too (the Kani tower drives it); the TYPED door above is where they are demanded.
    batch_strides: Option<crate::sdsc_abstract::BatchStrides>,
    splitter: S,
) -> Result<OpSpec, String>
where
    S: Fn(&[crate::superdsc_opspec::ItDim], u32) -> crate::work_split::Splits,
{
    // N and K are constructed as typed [`StickExtent<DF>`] — for `DF = Fp8` this is a
    // 128-multiple witness, so a non-128 fp8 extent is a Rust `Err` at emit, NEVER the
    // on-card `L3DlOpsScheduler:1070 multiple-of-stick` DtException. The `DF` also flows
    // into `matmul_dims`, stamping the stick dims with `DF::DF` so the work-division's
    // stick basis is the operand format's (fp8 ⇒ 128) by TYPE, not a hand-picked 64.
    let n_ext = StickExtent::<DF>::of(n)?;
    let k_ext = StickExtent::<DF>::of(k)?;
    let (m_dim, m, n, k) = (m, m.get(), n.get(), k.get());
    let batch = batch_rows.batch();
    // ⛔⛔⛔ A `y`-BATCHED SHARED-KERNEL MATMUL CONTRACTS ONE STICK, OR IT IS REFUSED. MEASURED on
    // granite-3.1-8b (hd 128): with the score leg `y`-batched over `in = hd = 128`, two sticks, every
    // per-core address was correct and decode was incoherent from the second token
    // (`hd128-gate-protects-the-batched-decode-arm`). The dxp-validated batched form has one stick on
    // the contraction ("`y` indexes successive sticks"), and nothing has run another. A wider
    // contraction is either split by slab (`OneStickContraction::by_slab_split`, one stick per op) or
    // runs unbatched (`y = 1`, the per-head and query-group scores), and anything else is this build
    // failure rather than fluent garbage on card.
    if batch_rows.is_batched() && k_ext.stick_count() > 1 {
        return Err(format!(
            "matmul_opspec_split('{a_name}' x '{w_name}' -> '{o_name}'): a y-batched (batch {batch}) \
             shared-kernel matmul contracts {k} elements, {} sticks. The batched form is card-validated \
             only at a one-stick contraction; a multi-stick contraction under a y batch measured \
             incoherent on granite-3.1-8b. Split the contraction by slab, or run it unbatched.",
            k_ext.stick_count()
        ));
    }
    let mut dims = matmul_dims::<DF>(m_dim, &n_ext, &k_ext, batch);
    // ⭐⭐⭐ THE REDUCTION'S STICK BASIS IS THE **OPERAND'S**, PER AXIS — and this line is the whole
    // difference between "N and K share one format" and what the machine actually does.
    //
    // The fp8 path calls this with `DF = Fp16` ON PURPOSE (see main's `lower_matmul_node` fq_mm site): the
    // OUTPUT is fp16 and the packed fp8 KERNEL's N-stick is 64, so the `out` work-division must split on
    // the 64 basis. But the fp8 ACTIVATION's K-stick is 128, and `stick_basis` — which is what
    // `WorkPlan::divide`'s stick clause and the split search both measure against — reads the DIM's `df`.
    // Left at `DF::DF` the reduction is measured in fp16 sticks, so a per-core `in` slice of 960 elements
    // passes as "15 whole sticks" when it is SEVEN AND A HALF fp8 sticks.
    //
    // ⛔ AND THAT IS NOT HYPOTHETICAL — it is gemma-4's dxp wall, measured one op per compile on branch
    // `worktree-spyre-gemma4` (`a1cde93f`): `k=3840 n=15360` split `in=4 out=8` is refused with
    // `DtException: There must be at least one valid candidate.` (`L3DlOpsScheduler.cpp:1375`) while
    // `in=1 out=30` and `in=5 out=6` compile. granite never hit it because its cost model picks `in=1` for
    // every projection (`SCRATCHY_SDSC_OPHIST`'s stream lines show `"in": 1` on all seven), so the wrong
    // basis was inert on every model that had run — the same shape as every other coincidence in this file.
    //
    // The fq_mm site's own comment claims the reduction is "never split", and for granite's extents that
    // is TRUE BY ARITHMETIC rather than by construction. This makes the basis right whether it is split or
    // not, so the claim no longer has to hold for the emission to be legal.
    if let Some(d) = dims
        .iter_mut()
        .find(|d| d.name() == super::walk::InAxis::NAME)
    {
        d.df = operand_df;
    }
    // LOWER to TileIR: this matmul's iteration domain + kind, ONE `TileOp` declaration instead of the
    // inline `WorkPlan::divide` + hand-picked residency call — reached from the REAL `lower_one_node`
    // SubtileTape dispatch (every `SubOp::MatmulTile`), same pattern as `pointwise_opspec`/
    // `reduce_opspec_df`. `DF::DF` bridges the compile-time format marker to the runtime `Df`
    // `TileOp::resident_bytes` dispatches on (fp8 ⇒ its 1-byte operand path, unchanged).
    let tile_op = TileOp::new(
        crate::ir::island::tile_op::TileOpKind::Matmul,
        &dims,
        operand_df,
    );
    // ── WHO STAGES THE OPERANDS THROUGH LX ──
    // An UNBATCHED dense matmul is handed to dxp WHOLE — torch-spyre's form: ONE descriptor over
    // the cost model's split, HBM operands, no frontend LX-fit time trips; dxp stages the slab
    // through the fifth of LX it keeps, up to the EAR envelope
    // ([`KernelSpan::fits_ear`]). Past it dxp refuses the whole descriptor, so the op
    // takes the same `out` time trips as the batched arm (card-proven). The whole-dxp candidate
    // division runs first, because the envelope is a fact of it ([`KernelSpan::of_plan`]); the
    // trips arm re-derives the same division, so inside the envelope no byte changes.
    // A `y`-BATCHED matmul keeps the frontend's LX-fit time trips: its kernel is per batch and
    // its forms are the card-proven ones (the rope-rotate and attention score doors route here).
    let (plan, time_tile) = if batch_rows.is_batched() {
        let tiled = tile_op
            .tile(crate::device_gen::whole(), splitter, OutAxis::NAME)
            .map_err(|e| e.0)?;
        (tiled.plan, tiled.time_tile)
    } else {
        let whole = WorkPlan::divide(&tile_op.dims, crate::device_gen::whole(), &splitter)?;
        if !KernelSpan::of_plan(&whole).fits_ear(operand_df) {
            let tiled = tile_op
                .tile(crate::device_gen::whole(), splitter, OutAxis::NAME)
                .map_err(|e| e.0)?;
            (tiled.plan, tiled.time_tile)
        } else {
            (whole, None)
        }
    };

    // The CANONICAL matmul dim set is EXACTLY {mb(M), in(K), out(N), x(batch)} — NO
    // phantom `y` (verified against torch-spyre's own test_coarse_tiling.py:1330-1343:
    // INPUT dim_order ["mb","in","x"], OUTPUT ["mb","out","x"], iteration [x,mb,out,in];
    // matmul takes use_op_dims=False ⇒ args carry ONLY their own dims, ALL scale=1, and
    // the reduction is expressed PURELY by OMITTING `in` from OUTPUT). A spurious `y`
    // (scratchy's old 1535 workaround) breaks dxp's contraction inference → the matmul
    // computed an orthogonal product. in(=K) is the INPUT stick (Active keeps its ×64
    // stick factor — no 1535); out(=N) is the KERNEL/OUTPUT stick.
    // dxp-VALIDATED fixture exact match (l0_tethering MatMul_49):
    // INPUT  [mb,in,y]  stick=in   scale[1,1,1].
    // KERNEL [in,out]   stick=out  scale[1,1]   — BARE 2-D, shared weight (broadcast
    //                                             across mb+y); a 3-D kernel makes dxp
    //                                             treat the weight as per-batch → garbage.
    // OUTPUT [mb,out,y] stick=out  scale[1,1,1] (reduction = OMIT `in`).
    // KERNEL is always the bare 2-D shared weight [in,out] (broadcast across mb+batch).
    let kernel_walk = Walk2::kernel_shared();
    let kernel = TensorArg::<2>::new(
        true,
        w_name.to_string(),
        Role::Kernel,
        [Scale::Active, Scale::Active],
        plan.iter_syms(kernel_walk.order()),
        kernel_walk.order(),
        kernel_walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_offset(w_off);

    // INPUT/OUTPUT rank tracks the op: a PLAIN 2-D matmul (batch==1) is [mb,in]/[mb,out] (opFuncName
    // "matmul", matching torch-spyre's generate_sdsc — the `y` phantom + batchmatmul was THE mq>1
    // prefill collapse). A true batched matmul (batch>1, attention bmm) keeps the `y`(=batch) dim.
    let args = match batch_rows.0 {
        MatmulForm::Unbatched { phys: phys_mb, .. } => {
            let input_walk = Walk2::input_rows_by_k();
            let input = TensorArg::<2>::new(
                true,
                a_name.to_string(),
                Role::Input,
                [Scale::Active, Scale::Active],
                plan.iter_syms(input_walk.order()),
                input_walk.order(),
                input_walk.stick(),
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_offset(a_off);
            // The activation's own row count when the op sweeps a slice of it: addressed with the
            // tensor's rows as a pitch, not a window (`TensorArg::with_pitch`): the walk carries
            // the back gap `phys − swept` past the whole `mb` sweep; a pinned walk is a size cap
            // the card never strides by. `Pitch::past` decides at, past and short of the sweep.
            let input = match phys_mb {
                Some(phys) => input
                    .with_pitch::<MbAxis>(&plan, phys.activation)
                    .map_err(|e| e.0)?,
                None => input,
            };
            let output_walk = Walk2::output_rows_by_n();
            let output = TensorArg::<2>::new(
                false,
                o_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::Active],
                plan.iter_syms(output_walk.order()),
                output_walk.order(),
                output_walk.stick(),
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_offset(o_off);
            // The output's own row count when it is a slice of a taller buffer, which lets one op
            // write a head's whole `[mq, hd]` block: a stick-blocked view's stick-group stride
            // comes from `dims[0]`, so sweeping one head's `mq` rows of a `[nqh*mq, hd]`
            // accumulator would stride groups `nqh`× too close past the first (inert at one stick
            // group). Same law as the input: the output's batch rows sit `phys.output` apart, the
            // walk's back gap, and `Pitch::past` refuses a count shorter than the sweep.
            let output = match phys_mb {
                Some(phys) => output
                    .with_pitch::<MbAxis>(&plan, phys.output)
                    .map_err(|e| e.0)?,
                None => output,
            };
            [
                AnyTensorArg::R2(input),
                AnyTensorArg::R2(kernel),
                AnyTensorArg::R2(output),
            ]
        }
        MatmulForm::Batched {
            activation: a_phys_mb,
            ..
        } => {
            // Which rank-3 walk pair: the regime's own typed order, carried into
            // [`batched_walk_args`] (see `RungRegime`):
            //
            //   * BatchInnerMq1Proven: `[mb, y, in]` / `[mb, y, out]`, card-proven for the mq==1
            //     decode g-form. At `mb > 1` a pinned walk of this order declares the strides
            //     swapped (measured at mq=23).
            //   * HeadOutermostRequests: `[y, mb, in]` / `[y, mb, out]`, the rows-are-requests
            //     decode rungs: `y` steps one head plane (`mb·in`), `mb` one row, the layout every
            //     head-major attention tensor has.
            //
            // The stick dim stays last in both. `[mb, in, y]` has no constructor: `y` innermost
            // strides one element inside each stick (a 64× mis-stride at batch 4).
            //
            // The stride the walk uses must be the stride the operands have, checked at build:
            // `MatY::of_gqa_group` needs both placements, so the required strides are compared
            // against the walk's (`RungRegime::y_stride_elems`); an `Err` here is a `cargo build`
            // failure naming the op.
            let pitches =
                batch_strides.map(|w| (w.activation_pitch().get(), w.output_pitch().get()));
            if let Some(want) = batch_strides {
                // Each operand's own pitch: the score leg's token-stream `qs` needs `mq*nslab` at a
                // one-stick `in` while its head-major `sc` needs `mq`, so one shared `phys_mb`
                // could not satisfy both.
                let a_mb_dev = want
                    .activation_pitch()
                    .get()
                    .max(a_phys_mb.map_or(m, ActivationRows::get));
                let o_mb_dev = want.output_pitch().get().max(1);
                let check = |regime_stride: u32,
                             have: crate::addr::AxisStride,
                             role: &str,
                             axis: &str,
                             ext: u32|
                 -> Result<(), String> {
                    if regime_stride == have.elems() {
                        return Ok(());
                    }
                    Err(format!(
                        "matmul '{o_name}': the batched {role} walk strides `y` by {regime_stride} elems \
                         (derived={regime_stride}, {axis}={ext}), but this operand's placement law puts adjacent \
                         heads {} elems apart. A `y`-batch would step into another head. If the operand is \
                         head-major its pitch is `mb*stick`, so declare ONE STICK of `{axis}`; if it is a \
                         token stream its pitch is `mb*hd` and the full width is right. (This is the \
                         relation the head_dim==64 gate used to stand in for.)",
                        have.elems(),
                    ))
                };
                match form.regime() {
                    SharedKernelBmmRegime::Proven(r) => {
                        check(
                            r.y_stride_elems(a_mb_dev, k),
                            want.activation(),
                            "input",
                            "in",
                            k,
                        )?;
                        check(
                            r.y_stride_elems(o_mb_dev, n),
                            want.output(),
                            "output",
                            "out",
                            n,
                        )?;
                    }
                    SharedKernelBmmRegime::Requests(r) => {
                        check(
                            r.y_stride_elems(a_mb_dev, k),
                            want.activation(),
                            "input",
                            "in",
                            k,
                        )?;
                        check(
                            r.y_stride_elems(o_mb_dev, n),
                            want.output(),
                            "output",
                            "out",
                            n,
                        )?;
                    }
                }
            }
            let (input, output) = match form.regime() {
                SharedKernelBmmRegime::Proven(regime) => batched_walk_args(
                    regime, &plan, a_name, o_name, a_off, o_off, a_phys_mb, pitches,
                )?,
                SharedKernelBmmRegime::Requests(regime) => batched_walk_args(
                    regime, &plan, a_name, o_name, a_off, o_off, a_phys_mb, pitches,
                )?,
            };
            let args = [
                AnyTensorArg::R3(input),
                AnyTensorArg::R2(kernel),
                AnyTensorArg::R3(output),
            ];
            windows_are_not_crossed_inside_a_core(o_name, &plan, &args)?;
            args
        }
    };
    // The operand RESIDENCY is the same `DF` type decision as the stick basis: stamp every
    // non-output arg (activation + weight) with `DF::DF` so `::<Fp8>` yields 1-byte packed
    // fp8 HBM reads (`wordLength`=1) AND the 128 stick basis ATOMICALLY. You cannot pick the
    // fp8 basis without the fp8 residency — this closes the "forgot `set_df` ⇒ silent 2-byte
    // fp16 weight read" reward-hack (see fp8-reward-hack-lessons). `DF = Fp16` is the default
    // ⇒ this is a no-op for every dense/attention matmul (byte-identical).
    let mut args = args;
    for arg in &mut args {
        if !matches!(arg.view().role, Role::Output) {
            arg.set_df(DF::DF).map_err(|e| e.0)?;
        }
    }
    let [input, kernel, output]: [AnyTensorArg; 3] = args;
    Ok(
        OpSpec::new(OpFunc::matmul(batch), plan, vec![input, kernel], output)
            .map_err(|e| e.0)?
            .with_time_tile(time_tile),
    )
}

/// BOTH rank-3 args of one regime's shared-kernel batched matmul, from the regime's own typed walk
/// pair. The pair rides as `Walk3` values down to the descriptor constructors: the input slot
/// ([`batched_input_arg`]) admits only a stick-`in` walk and the output slot
/// ([`batched_output_arg`]) only a stick-`out` walk, so handing either half to the other's
/// descriptor is an `E0308` — there is no point between the regime and the descriptor write where
/// the two halves exist as interchangeable values.
#[allow(clippy::too_many_arguments)]
fn batched_walk_args<R: RungRegime>(
    regime: R,
    plan: &WorkPlan,
    a_name: &str,
    o_name: &str,
    a_off: u32,
    o_off: u32,
    phys_mb: Option<ActivationRows>,
    // ⭐ EACH OPERAND'S OWN DECLARED ROW PITCH, from its own placement law (see `BatchStrides`). The
    // two genuinely differ on the score leg: a token-stream activation stepped one stick at a time
    // needs `mq*nslab` while the head-major output needs `mq`. One shared `phys_mb` could satisfy
    // only one of them, which is what made a one-stick contraction look unrepresentable.
    pitches: Option<(u32, u32)>,
) -> Result<(TensorArg<3>, TensorArg<3>), String> {
    let input = batched_input_arg(a_name, regime.input_walk(), plan)?.with_offset(a_off);
    // A phys SMALLER than the swept extent is a mis-declaration, not a window (same rule the
    // kernel override enforces): the walk would describe less memory than the op reads.
    let input = match phys_mb.map(ActivationRows::get) {
        Some(phys) => {
            let swept = plan.extent(MbAxis::DIM);
            if phys < swept {
                return Err(format!(
                    "matmul_opspec '{a_name}': phys_mb={phys} is SMALLER than the swept mb                          {swept}. device_extent declares a window into a LARGER allocation."
                ));
            }
            input
                .with_device_extent(MbAxis::NAME, phys)
                .map_err(|e| e.0)?
        }
        None => input,
    };
    // The ACTIVATION's own pitch, when its placement declares one larger than the swept rows.
    let input = match pitches.map(|(a, _)| a) {
        Some(a_pitch) if a_pitch > plan.extent(MbAxis::DIM) => input
            .with_device_extent(MbAxis::NAME, a_pitch)
            .map_err(|e| e.0)?,
        _ => input,
    };
    let output = batched_output_arg(o_name, regime.output_walk(), plan)?.with_offset(o_off);
    // ⛔ AND THE OUTPUT DECLARES ITS OWN — this is the half that was missing. Checking the output
    // against a pitch it never declared makes the two agree on paper while the emitted walk still
    // strides by the shared value.
    let output = match pitches.map(|(_, o)| o) {
        Some(o_pitch) if o_pitch > plan.extent(MbAxis::DIM) => output
            .with_device_extent(MbAxis::NAME, o_pitch)
            .map_err(|e| e.0)?,
        _ => output,
    };
    Ok((input, output))
}

/// A rank-3 batched operand whose `mb` is a window of a taller allocation relies on one head a
/// core: inside one core the walk steps every axis outside `mb` by the swept `mb` plane
/// (`maxDimSizes_` is a size cap, `dsc/dsc2.cpp:2806-2815`; a window states no back gap). So in the
/// head-outermost walk (`[y, mb, ·]`) a plan handing a core two `y` steps is a build error naming
/// op, operand and axis; the batch-inner walk relies on nothing. (Stating `mb` as a pitch would
/// lift this but changes main's decode-batch bytes; it waits for a card A/B.)
fn windows_are_not_crossed_inside_a_core(
    o_name: &str,
    plan: &WorkPlan,
    args: &[AnyTensorArg],
) -> Result<(), String> {
    let swept = plan.extent(MbAxis::DIM);
    for a in args {
        let v = a.view();
        let Some(at) = v.layout.iter().position(|&d| d == MbAxis::NAME) else {
            continue;
        };
        if !matches!(v.device_extent[at], crate::superdsc_opspec::DeviceAxis::Window(p) if p > swept)
        {
            continue;
        }
        if let Some(&outer) = v.layout[..at]
            .iter()
            .find(|&&d| plan.per_core_extent_of_name(d) > 1)
        {
            return Err(format!(
                "matmul '{o_name}': operand '{}' states its `mb` as a window of a taller allocation \
                 and the plan hands one core {} steps of '{outer}', which is laid out outside it — \
                 inside a core the walk steps '{outer}' by the swept `mb` plane, not the window's \
                 (`maxDimSizes_` is a size cap and a window states no back gap), so every step past \
                 a core's first would land short. One '{outer}' step a core, or the operand's `mb` \
                 as a pitch (`backGapCore_`), card-proven first.",
                v.name,
                plan.per_core_extent_of_name(outer)
            ));
        }
    }
    Ok(())
}

/// The batched INPUT descriptor write. Its walk slot is `Walk3<_, _, InAxis>` — only a
/// reduction-sticked walk can describe the operand this constructor stamps `Role::Input`.
fn batched_input_arg<A: WalkAxis, B: WalkAxis>(
    name: &str,
    walk: Walk3<A, B, InAxis>,
    plan: &WorkPlan,
) -> Result<TensorArg<3>, String> {
    TensorArg::<3>::new(
        true,
        name.to_string(),
        Role::Input,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(walk.order()),
        walk.order(),
        walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)
}

/// The batched OUTPUT descriptor write. Its walk slot is `Walk3<_, _, OutAxis>` — only an
/// output-sticked walk can describe the operand this constructor stamps `Role::Output`.
fn batched_output_arg<A: WalkAxis, B: WalkAxis>(
    name: &str,
    walk: Walk3<A, B, OutAxis>,
    plan: &WorkPlan,
) -> Result<TensorArg<3>, String> {
    TensorArg::<3>::new(
        false,
        name.to_string(),
        Role::Output,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(walk.order()),
        walk.order(),
        walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)
}

/// Build the typed [`OpSpec`] for a TRUE PER-BATCH (3-D-kernel) batchmatmul —
/// `A[batch,m,k] · W[batch,k,n] → O[batch,m,n]`, the multi-head attention bmm.
///
/// THE FIX for the confirmed shared-K attention bug: [`matmul_opspec`]'s KERNEL is a BARE 2-D
/// `["in","out"]` (broadcast across the batch — the dxp `SHARED_WEIGHT_UNIT_BMM`, correct ONLY
/// for batch=1 / a shared weight). For attention `batch=nqh>1` that makes EVERY query head
/// attend with head-0's K/V. torch-spyre's `lower_bmm` (`_inductor/lowering.py:417`) handles
/// this as the `x_ndim==3 && y_ndim==3` case: `tmp2 = y[i0,r0,i2]` — the KERNEL is
/// indexed PER-BATCH (`y[batch,K,N]`), and `_static_bmm_custom_meta` confirms a
/// batch>1 bmm gets NO shared-weight marker. So ALL THREE operands carry the batch
/// dim, BATCH-OUTERMOST (mirroring the reference's `[i0,…]`-first index):
///   INPUT  `[y,mb,in]`  stick `in`  — `y`=batch(nqh), `mb`=M(=mq), `in`=K
///   KERNEL `[y,in,out]` stick `out` — the 3-D per-batch weight (`y[batch,K,N]`)
///   OUTPUT `[y,mb,out]` stick `out`
/// With `y` in the KERNEL's layout, `per_core_addr`/`build_coordinates` emit a
/// per-`y` coordinate ⇒ dxp advances the kernel base by one head's `in·out` block
/// per batch (the per-head K/V). The caller MUST lay the kernel tensor out
/// head-contiguous batch-outermost (`[nqh,in,out]`) — the K-cache restickify now
/// emits `[mb,out,y]` for exactly this.
pub fn matmul_opspec_batched(
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_name: &str,
    w_name: &str,
    o_name: &str,
) -> Result<OpSpec, String> {
    // The untyped wrapper boundary. Its own contract (the fn doc above) fixes the meanings: `m` is
    // the query rows and `batch` carries the HEADS of the per-batch bmm.
    matmul_opspec_batched_off(
        MatM::of_query_rows(crate::sdsc_abstract::QueryRowCount::of_mq(m)),
        MatN::of_out_features(n),
        MatK::of_in_features(k),
        MatY::of_heads(batch),
        a_name,
        w_name,
        o_name,
        0,
        0,
        0,
    )
}

/// [`matmul_opspec_batched`] with per-operand ELEMENT start-offsets — each block of the
/// online-softmax loop reads a 64-slot window of the resident K/V cache, so the kernel starts at
/// `b · <block stride>`, not 0. At zero offsets it is [`matmul_opspec_batched`] exactly.
#[allow(clippy::too_many_arguments)]
pub fn matmul_opspec_batched_off(
    m: MatM,
    n: MatN,
    k: MatK,
    batch: MatY,
    a_name: &str,
    w_name: &str,
    o_name: &str,
    a_off: u32,
    w_off: u32,
    o_off: u32,
) -> Result<OpSpec, String> {
    // ⛔⛔⛔ THIS FORM IS NOT FOR REQUESTS, AND THAT IS A CARD MEASUREMENT. A `RequestAxis` parameter here
    // once carried the three `y` steps a request-batched fold leg would take, checked against the walk
    // this function declares. The form it guarded — a per-batch 3-D `[y,in,out]` KERNEL, one distinct
    // weight start per core — faulted at `job_bin_ptr + numCoresUsed_*128` at every rung, one flit past
    // the program's per-core patch table, and rung 4's `{mb:1, y:4}` (the proven solo-decode split)
    // faulted identically, so the kernel RANK is the fault and not the split. The collapsed fold now
    // emits the shared-2-D-kernel form per request; see `attn.rs`'s collapsed-fold arm.
    //
    // The floor of the typed run for the batched form: raw extents from here down.
    let (m, n, k, batch) = (m.get(), n.get(), k.get(), batch.get());
    let n_ext = StickExtent::<Fp16>::new(n)?;
    let k_ext = StickExtent::<Fp16>::new(k)?;
    // Attention bmm operands are fp16 (SEN169) — 64-lane sticks.
    let dims = matmul_dims::<Fp16>(crate::extent::Extent::lit(m), &n_ext, &k_ext, batch);
    // LOWER to TileIR: same pattern as `matmul_opspec_split` — the batched-attention bmm's TileOp.
    let tile_op = TileOp::new(
        crate::ir::island::tile_op::TileOpKind::Matmul,
        &dims,
        Df::Fp16,
    );
    let tiled = tile_op
        .tile(crate::device_gen::whole(), matmul_split_map, OutAxis::NAME)
        .map_err(|e| e.0)?;
    let (plan, time_tile) = (tiled.plan, tiled.time_tile);
    // INPUT [y,mb,in] stick=in (batch-outermost; reduction = OMIT `in` from OUTPUT).
    let input_walk = Walk3::input_head_outermost();
    let input = TensorArg::<3>::new(
        true,
        a_name.to_string(),
        Role::Input,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(input_walk.order()),
        input_walk.order(),
        input_walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_offset(a_off);
    // KERNEL [y,in,out] stick=out — the 3-D PER-BATCH weight (`y` carries the head),
    // NOT the 2-D shared kernel. This is the entire difference from `matmul_opspec`.
    let kernel_walk = Walk3::kernel_per_head();
    let kernel = TensorArg::<3>::new(
        true,
        w_name.to_string(),
        Role::Kernel,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(kernel_walk.order()),
        kernel_walk.order(),
        kernel_walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_offset(w_off);
    let output_walk = Walk3::output_head_outermost();
    let output = TensorArg::<3>::new(
        false,
        o_name.to_string(),
        Role::Output,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(output_walk.order()),
        output_walk.order(),
        output_walk.stick(),
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_offset(o_off);
    Ok(OpSpec::new(
        OpFunc::matmul(batch),
        plan,
        vec![AnyTensorArg::R3(input), AnyTensorArg::R3(kernel)],
        AnyTensorArg::R3(output),
    )
    .map_err(|e| e.0)?
    .with_time_tile(time_tile))
}

/// ⭐ A BATCHED CONTRACTION'S EXTENTS — `batch` contractions of `[m, k] × [k, n]`, each the number
/// and the dim it is the value of. `n` and `k` are whole sticks.
#[derive(Clone, Copy, Debug)]
pub struct BatchDims {
    pub batch: crate::extent::Extent,
    pub m: crate::extent::Extent,
    pub n: crate::extent::Extent,
    pub k: crate::extent::Extent,
}

impl BatchDims {
    /// The literal extents `batch`, `m`, `n`, `k`.
    pub const fn lit(batch: u32, (m, n, k): (u32, u32, u32)) -> BatchDims {
        use crate::extent::Extent;
        BatchDims {
            batch: Extent::lit(batch),
            m: Extent::lit(m),
            n: Extent::lit(n),
            k: Extent::lit(k),
        }
    }

    /// `(batch, m, n, k)`, the numbers.
    pub const fn numbers(self) -> (u32, u32, u32, u32) {
        (self.batch.get(), self.m.get(), self.n.get(), self.k.get())
    }
}

/// ⭐⭐ torch-spyre's BATCH-DIVIDED CONTRACTION — `[b, m, k] × [b, k, n] → [b, m, n]` as ONE
/// `batchmatmul` over `N_ {x: b, mb: m, out: n, in: k}`, split `{x: b, mb: chunks}`: core `(x, mb)`
/// contracts row run `mb` of batch `x`'s `[m, k]` against batch `x`'s own `[k, n]` kernel.
/// - At one chunk it is the compiled decode trip's QKᵀ and P·V (`numWkSlicesPerDim_ {x: 8, mb: 1,
///   out: 1, in: 1}`), one kv head a core.
/// - At more it is the reference's grouped expert trip (`work_div {G, T}`), each batch's rows over
///   the cores the batches leave, each core reading its batch's kernel block from HBM at its own
///   start.
///
/// Either way the op divides as the trip's elementwise ops do whenever its cores number its batch
/// as their high digit ([`crate::work_split::WorkSplit::slice_of`]), so every intermediate can stay
/// in each core's LX.
///
/// The activation and output are the flat frames a walk's rank-3 values live in, `[b·m, k]` and
/// `[b·m, n]` stick-major ([`crate::superdsc_opspec::ViewFrame::FoldedRows`]: core `(x, mb)` starts
/// at row `x·m + mb·m/chunks`), stated to dxp innermost-first as the reference states them
/// (`['mb','x','in']`, `['mb','x','out']`).
///
/// The kernel is the blocks a batched transpose, a page gather or a bank lays one after another:
/// batch `x`'s stick-major `[k, n]` at `(first + x)·k·n` (`['in','out','x']`, the reference's own
/// kernel order), `first` the run's first block.
pub fn matmul_opspec_x_batched(
    dims: BatchDims,
    contracted: crate::superdsc_opspec::Contracted,
    chunks: std::num::NonZeroU32,
    first: u32,
    (a_name, w_name, o_name): (&str, &str, &str),
) -> Result<OpSpec, String> {
    use crate::superdsc_opspec::{ItDim, ViewFrame};
    let (batch, m, n, _) = dims.numbers();
    StickExtent::<Fp16>::new(n)?;
    contracted.whole_k(dims.k)?;
    // One batch's `[k, n]` kernel block, of the dims it is the product of.
    let block = dims.k.times(dims.n);
    // One batch a core group, or past the cores, as many consecutive batches a group as divide
    // evenly (a decode batch's `J · B · KV` blocks): the trip's one split law.
    let splits = crate::work::batch_splits(batch, chunks, crate::device_gen::BUILD_CORES);
    let cores = splits.of_dim(crate::wire::Dim::X);
    if batch <= 1 || cores <= 1 || !m.is_multiple_of(chunks.get()) {
        return Err(format!(
            "matmul_opspec_x_batched('{o_name}'): a batch of {batch} by {m} rows divides over no \
             {chunks} row runs of {cores} core groups",
            cores = crate::device_gen::BUILD_CORES / chunks
        ));
    }
    let dim =
        |dim: crate::wire::Dim, size: crate::extent::Extent, is_reduction: bool, is_stick: bool| {
            ItDim {
                dim,
                size,
                is_reduction,
                is_stick,
                df: Df::Fp16,
            }
        };
    let dims = [
        dim(crate::wire::Dim::X, dims.batch, false, false),
        dim(MbAxis::DIM, dims.m, false, false),
        dim(OutAxis::DIM, dims.n, false, true),
        // The reduction axis steps the operands' sticks.
        ItDim {
            df: contracted.operand_df(),
            ..dim(InAxis::DIM, dims.k, true, true)
        },
    ];
    let plan = WorkPlan::divide(&dims, crate::device_gen::whole(), |_, _| splits)?;
    let active = [Scale::Active, Scale::Active, Scale::Active];
    let input = TensorArg::<3>::new(
        true,
        a_name.to_string(),
        Role::Input,
        active,
        plan.iter_syms(["x", MbAxis::NAME, InAxis::NAME]),
        ["x", MbAxis::NAME, InAxis::NAME],
        InAxis::NAME,
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_frame(ViewFrame::FoldedRows)
    .with_device_order([MbAxis::NAME, "x", InAxis::NAME])
    .map_err(|e| e.0)?;
    let kernel = TensorArg::<3>::new(
        true,
        w_name.to_string(),
        Role::Kernel,
        active,
        plan.iter_syms(["x", InAxis::NAME, OutAxis::NAME]),
        ["x", InAxis::NAME, OutAxis::NAME],
        OutAxis::NAME,
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_device_order([InAxis::NAME, OutAxis::NAME, "x"])
    .map_err(|e| e.0)?
    .with_blocks(crate::wire::Dim::X, block)
    .map_err(|e| e.0)?
    .with_offset(first * block.get());
    let output = TensorArg::<3>::new(
        false,
        o_name.to_string(),
        Role::Output,
        active,
        plan.iter_syms(["x", MbAxis::NAME, OutAxis::NAME]),
        ["x", MbAxis::NAME, OutAxis::NAME],
        OutAxis::NAME,
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_frame(ViewFrame::FoldedRows)
    .with_device_order([MbAxis::NAME, "x", OutAxis::NAME])
    .map_err(|e| e.0)?;
    let mut op = OpSpec::new(
        OpFunc::matmul(batch),
        plan,
        vec![AnyTensorArg::R3(input), AnyTensorArg::R3(kernel)],
        AnyTensorArg::R3(output),
    )
    .map_err(|e| e.0)?;
    op.contract(contracted).map_err(|e| e.0)?;
    Ok(op)
}

/// Where a batched operand's batch sits among its rows in the flat frame `[b·m, ·]` it lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchRows {
    /// Batch-major: batch `x`'s row `r` is flat row `x·m + r` (the head-major frame).
    Outer,
    /// Batch-minor: flat row `r·b + x`, every batch's row `r` together — the reference's prompt trip,
    /// its kv heads innermost, so a split of the rows hands each core one contiguous run.
    Inner,
}

impl BatchRows {
    /// The view's own frame, outermost first.
    const fn layout(self, stick: &'static str) -> [&'static str; 3] {
        match self {
            BatchRows::Outer => ["x", MbAxis::NAME, stick],
            BatchRows::Inner => [MbAxis::NAME, "x", stick],
        }
    }

    /// The same frame in the order dxp reads `layoutDimOrder_`, innermost first.
    const fn device(self, stick: &'static str) -> [&'static str; 3] {
        match self {
            BatchRows::Outer => [MbAxis::NAME, "x", stick],
            BatchRows::Inner => ["x", MbAxis::NAME, stick],
        }
    }
}

/// ⭐⭐ torch-spyre's PROMPT-TRIP CONTRACTION — `[b, m, k] × [b, k, n] → [b, m, n]` as ONE `batchmatmul`
/// over `N_ {x: b, mb: m, out: n, in: k}`, split `{mb: chunks}` and the batch whole on every core: core
/// `c` contracts rows `c·m/chunks..` of every batch against every batch's kernel. The reference's
/// compiled prompt trip divides its QKᵀ and P·V this way (split on its prompt rows alone,
/// `numWkSlicesPerDim_ {y: 16}`), so its kernels — Kᵀ and V — are read from HBM at ONE start by every
/// core, never patched per core (the per-core 3-D HBM kernel is the form that faulted,
/// [`matmul_opspec_batched_off`]'s doc).
///
/// The activation and the output each state where the batch sits in their rows ([`BatchRows`]); the
/// reference's own QKᵀ reads its query head-major and writes its scores kv-innermost, so the two may
/// differ. Both are flat stick-major frames read through
/// [`crate::superdsc_opspec::ViewFrame::FoldedRows`]. The kernel is the batch's blocks one after another
/// (`['in','out','x']`), as [`matmul_opspec_x_batched`]'s.
pub fn matmul_opspec_rows_split(
    dims: BatchDims,
    chunks: u32,
    (a_rows, o_rows): (BatchRows, BatchRows),
    (a_name, w_name, o_name): (&str, &str, &str),
) -> Result<OpSpec, String> {
    use crate::superdsc_opspec::ViewFrame;
    let plan = rows_split_plan(dims, None, chunks, o_name)?;
    let active = [Scale::Active, Scale::Active, Scale::Active];
    let rows = |is_input: bool,
                name: &str,
                role: Role,
                order: BatchRows,
                stick: &'static str|
     -> Result<TensorArg<3>, String> {
        TensorArg::<3>::new(
            is_input,
            name.to_string(),
            role,
            active,
            plan.iter_syms(order.layout(stick)),
            order.layout(stick),
            stick,
            Allocation::Hbm,
        )
        .map_err(|e| e.0)?
        .with_frame(ViewFrame::FoldedRows)
        .with_device_order(order.device(stick))
        .map_err(|e| e.0)
    };
    let input = rows(true, a_name, Role::Input, a_rows, InAxis::NAME)?;
    let kernel = rows_split_kernel(&plan, w_name)?;
    let output = rows(false, o_name, Role::Output, o_rows, OutAxis::NAME)?;
    OpSpec::new(
        OpFunc::matmul(dims.batch.get()),
        plan,
        vec![AnyTensorArg::R3(input), AnyTensorArg::R3(kernel)],
        AnyTensorArg::R3(output),
    )
    .map_err(|e| e.0)
}

/// ⭐ GQA's FOLD — `kv_heads` kv heads, each serving a whole `group` of query heads, so
/// `kv_heads · group` query heads by construction. Minted once ([`GqaFold::of`]), where the
/// query-head count and the kernel's kv-head count are both known: "the batch holds whole groups"
/// is this type, never a check downstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GqaFold {
    kv_heads: NonZeroU32,
    group: NonZeroU32,
}

impl GqaFold {
    /// `heads` query heads over `kv_heads` kv heads: `None` unless each kv head serves a whole,
    /// non-empty group.
    pub fn of(heads: u32, kv_heads: u32) -> Option<Self> {
        let kv = NonZeroU32::new(kv_heads)?;
        if !heads.is_multiple_of(kv_heads) {
            return None;
        }
        Some(Self {
            kv_heads: kv,
            group: NonZeroU32::new(heads / kv_heads)?,
        })
    }

    /// The kv heads: the kernel's own blocks.
    pub fn kv_heads(self) -> u32 {
        self.kv_heads.get()
    }

    /// The query heads one kv head serves.
    pub fn group(self) -> u32 {
        self.group.get()
    }

    /// The query heads, `kv_heads · group`.
    pub fn heads(self) -> u32 {
        self.kv_heads.get() * self.group.get()
    }
}

/// ⭐ THE PROMPT-TRIP CONTRACTION UNDER GQA — [`matmul_opspec_rows_split`] with the query heads
/// batch-minor in both the activation's and the output's rows, against a kernel of the kv heads'
/// own blocks, `fold.group()` query heads to one.
///
/// The kernel's batch is the KV HEAD: the iteration space gains ONE non-reduction `y` dim of size
/// `group` ([`YAxis`], the GQA-group axis) and `x` is the kv-head count, while the kernel still
/// names `x`, `in`, `out` only — read once per kv head, the way a plain matmul's kernel ignores
/// `mb`. The activation and output fold `[mb, x, y]` outermost-first into the flat row
/// `p·heads + kv·group + g`: the same bytes as the groupless form's `p·heads + h` with
/// `h = kv·group + g`, so no op that produces or consumes those rows moves. A fold of one query
/// head per kv head IS the groupless form, built by it, so a model without GQA bakes byte-identical.
pub fn matmul_opspec_rows_split_grouped(
    fold: GqaFold,
    (m, n, k): (
        crate::extent::Extent,
        crate::extent::Extent,
        crate::extent::Extent,
    ),
    chunks: u32,
    (a_name, w_name, o_name): (&str, &str, &str),
) -> Result<OpSpec, String> {
    use crate::extent::Extent;
    use crate::superdsc_opspec::ViewFrame;
    if fold.group() == 1 {
        return matmul_opspec_rows_split(
            BatchDims {
                batch: Extent::lit(fold.heads()),
                m,
                n,
                k,
            },
            chunks,
            (BatchRows::Inner, BatchRows::Inner),
            (a_name, w_name, o_name),
        );
    }
    let plan = rows_split_plan(
        BatchDims {
            batch: Extent::lit(fold.kv_heads()),
            m,
            n,
            k,
        },
        Some(fold.group()),
        chunks,
        o_name,
    )?;
    // `[mb, x, y, stick]`, read by dxp innermost-first `[y, x, mb, stick]`: the flat row
    // `p·heads + kv·group + g`.
    let rows = |is_input: bool,
                name: &str,
                role: Role,
                stick: &'static str|
     -> Result<TensorArg<4>, String> {
        TensorArg::<4>::new(
            is_input,
            name.to_string(),
            role,
            [Scale::Active, Scale::Active, Scale::Active, Scale::Active],
            plan.iter_syms([MbAxis::NAME, "x", YAxis::NAME, stick]),
            [MbAxis::NAME, "x", YAxis::NAME, stick],
            stick,
            Allocation::Hbm,
        )
        .map_err(|e| e.0)?
        .with_frame(ViewFrame::FoldedRows)
        .with_device_order([YAxis::NAME, "x", MbAxis::NAME, stick])
        .map_err(|e| e.0)
    };
    let input = rows(true, a_name, Role::Input, InAxis::NAME)?;
    let kernel = rows_split_kernel(&plan, w_name)?;
    let output = rows(false, o_name, Role::Output, OutAxis::NAME)?;
    OpSpec::new(
        OpFunc::matmul(fold.heads()),
        plan,
        vec![AnyTensorArg::R4(input), AnyTensorArg::R3(kernel)],
        AnyTensorArg::R4(output),
    )
    .map_err(|e| e.0)
}

/// The row-split contraction's iteration space, `{x: batch, [y: group,] mb: m, out: n, in: k}`,
/// split `{mb: chunks}` — the rows into 2 to [`crate::device_gen::BUILD_CORES`] whole chunks.
fn rows_split_plan(
    dims: BatchDims,
    group: Option<u32>,
    chunks: u32,
    o_name: &str,
) -> Result<WorkPlan, String> {
    use crate::superdsc_opspec::ItDim;
    let (batch, m, n, k) = dims.numbers();
    StickExtent::<Fp16>::new(n)?;
    StickExtent::<Fp16>::new(k)?;
    if batch == 0
        || chunks <= 1
        || chunks > crate::device_gen::BUILD_CORES
        || !m.is_multiple_of(chunks)
    {
        return Err(format!(
            "matmul_opspec_rows_split('{o_name}'): {m} rows of {batch} batch(es) in {chunks} chunks \
             — the rows split into 2 to {cores} whole chunks",
            cores = crate::device_gen::BUILD_CORES
        ));
    }
    let dim =
        |dim: crate::wire::Dim, size: crate::extent::Extent, is_reduction: bool, is_stick: bool| {
            ItDim {
                dim,
                size,
                is_reduction,
                is_stick,
                df: Df::Fp16,
            }
        };
    let group = group.map(|g| dim(YAxis::DIM, crate::extent::Extent::lit(g), false, false));
    let dims: Vec<ItDim> = std::iter::once(dim(crate::wire::Dim::X, dims.batch, false, false))
        .chain(group)
        .chain([
            dim(MbAxis::DIM, dims.m, false, false),
            dim(OutAxis::DIM, dims.n, false, true),
            dim(InAxis::DIM, dims.k, true, true),
        ])
        .collect();
    WorkPlan::divide(&dims, crate::device_gen::whole(), |_, _| {
        crate::work_split::Splits::NONE.with(MbAxis::DIM, chunks)
    })
}

/// The row-split contraction's kernel: the batch's blocks one after another, `['in','out','x']`,
/// read from HBM at one start by every core.
fn rows_split_kernel(plan: &WorkPlan, w_name: &str) -> Result<TensorArg<3>, String> {
    TensorArg::<3>::new(
        true,
        w_name.to_string(),
        Role::Kernel,
        [Scale::Active, Scale::Active, Scale::Active],
        plan.iter_syms(["x", InAxis::NAME, OutAxis::NAME]),
        ["x", InAxis::NAME, OutAxis::NAME],
        OutAxis::NAME,
        Allocation::Hbm,
    )
    .map_err(|e| e.0)?
    .with_device_order([InAxis::NAME, OutAxis::NAME, "x"])
    .map_err(|e| e.0)
}

#[cfg(test)]
mod x_batched_tests {
    use super::*;

    /// `n` row runs a batch.
    fn runs(n: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(n).expect("a run count past zero")
    }

    /// Each operand's `(layoutDimOrder_, per-core start offsets from core 0, in bytes)`.
    fn operands(op: &OpSpec) -> Vec<(Vec<String>, Vec<u64>)> {
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        let mut sym = 0i64;
        let emitted = crate::emit::emit_sdsc_tiled::<crate::collective::TpWorld<1>>(
            "bmm_x", op, &folds, &mut sym, None,
        )
        .expect("the all-heads contraction emits");
        let sdsc = emitted.op.expect("a descriptor");
        let work = sdsc.work;
        sdsc.placed()
            .filter(|n| n.nodeType_ == "allocate")
            .map(|n| {
                let at = |c: u32| -> u64 { n.at(work, c) };
                let order = serde_json::to_value(&n.layoutDimOrder_).expect("an order");
                let order = order
                    .as_array()
                    .expect("a list")
                    .iter()
                    .map(|v| v.as_str().expect("a dim").to_string())
                    .collect();
                let cores = op.iter.cores_used().get();
                (order, (0..cores).map(|c| at(c) - at(0)).collect())
            })
            .collect()
    }

    /// ⭐ THE GROUPED EXPERT TRIP AT 256 ROWS, 8 EXPERTS A TRIP: `[8, 256, 2816] × [8, 2816, 768]`,
    /// each expert's rows in 4 runs. The batch is the split's high digit (8 slices against 4), so
    /// core `c` holds expert `c / 4`, run `c mod 4`: flat row `64·c` of the activation and the output
    /// (128 bytes a row into the stick-major frame), the row block rows first hands it. Its kernel is
    /// expert `c / 4`'s block of the run that starts at the bank's block 16.
    #[test]
    fn the_grouped_trip_hands_each_core_its_experts_row_run() {
        let op = matmul_opspec_x_batched(
            BatchDims::lit(8, (256, 768, 2816)),
            crate::superdsc_opspec::Contracted::Values,
            runs(4),
            16,
            ("x", "g", "o"),
        )
        .expect("the grouped gate builds");
        assert_eq!(op.iter.split_of(crate::wire::Dim::X), 8);
        assert_eq!(op.iter.split_of(crate::wire::Dim::Mb), 4);
        assert_eq!(op.iter.cores_used().get(), 32);
        let ops = operands(&op);
        let rows = (0..32).map(|c| c * 64 * 128).collect::<Vec<u64>>();
        let block = 2816 * 768 * 2;
        assert_eq!(ops[0].1, rows, "row run c of the flat activation");
        assert_eq!(
            ops[1].1,
            (0..32).map(|c| c / 4 * block).collect::<Vec<u64>>(),
            "expert c / 4's block"
        );
        assert_eq!(ops[2].1, rows, "row run c of the flat output");
    }

    /// At 4 experts a trip the row runs are the high digit (8 slices against 4): core `c` holds
    /// expert `c mod 4`, run `c / 4`, so its flat row is `256·(c mod 4) + 32·(c / 4)` — not the row
    /// block rows first hands it.
    #[test]
    fn at_four_experts_a_trip_the_row_runs_are_the_high_digit() {
        let op = matmul_opspec_x_batched(
            BatchDims::lit(4, (256, 768, 2816)),
            crate::superdsc_opspec::Contracted::Values,
            runs(8),
            0,
            ("x", "g", "o"),
        )
        .expect("the grouped gate builds");
        let ops = operands(&op);
        assert_eq!(
            ops[0].1,
            (0..32)
                .map(|c| (256 * (c % 4) + 32 * (c / 4)) * 128)
                .collect::<Vec<u64>>()
        );
    }

    /// ⭐ ONE NUMBERING FOR THE TRIP — at 4 experts a trip of 512 rows, the down contraction's
    /// `[4·512, 2816]` output and the elementwise op over it (the route weighting's add) hand core `c`
    /// the same flat rows: the op states the trip's batches ([`crate::work::TripBatches::fold`]) and both
    /// number their cores by one `slice_of` over `{x: 4, mb: 8}`, so its rows are `512·(c mod 4) +
    /// 64·(c / 4)` for both, not the `64·c` rows first would hand the op.
    #[test]
    fn a_trips_elementwise_op_holds_its_contractions_rows() {
        let down = matmul_opspec_x_batched(
            BatchDims::lit(4, (512, 2816, 768)),
            crate::superdsc_opspec::Contracted::Values,
            runs(8),
            0,
            ("a", "d", "o"),
        )
        .expect("the grouped down builds");
        let (r, c) = (4 * 512, 2816);
        let (o, acc) = (crate::emit::rb("o", r, c), crate::emit::rb("acc", r, c));
        let add = crate::emit::pointwise_broadcast_opspec_df(
            crate::emit::op_func_from_str("add"),
            crate::extent::Extent::lit(r),
            crate::extent::Extent::lit(c),
            &[
                crate::emit::In::full(&acc).ew(),
                crate::emit::In::full(&o).ew(),
            ],
            "acc2",
            crate::addr::OutCorner::ZERO,
            false,
            Df::Fp16,
            None,
            crate::work::EwDivision::Batches(four_experts_a_trip()),
        )
        .expect("the trip's add builds");
        let rows = four_experts_a_trips_rows();
        assert_eq!(operands(&down)[2].1, rows, "the contraction's output rows");
        for (i, (_, at)) in operands(&add).iter().enumerate() {
            assert_eq!(*at, rows, "the add's operand {i} rows");
        }
    }

    /// The grouped trip of [`a_trips_elementwise_op_holds_its_contractions_rows`]: 4 experts of 512
    /// rows, each expert's rows in 8 runs.
    fn four_experts_a_trip() -> crate::work::TripBatches {
        crate::work::TripBatches::of(crate::placement::WalkDivision::Batches {
            batches: 4,
            rows: 512,
            chunks: runs(8),
        })
        .expect("eight runs a batch are a trip's batches")
    }

    /// Core `c`'s first row of [`four_experts_a_trip`], in bytes into a 128-byte-a-row stick-major
    /// frame: `512·(c mod 4) + 64·(c / 4)`.
    fn four_experts_a_trips_rows() -> Vec<u64> {
        (0..32)
            .map(|c| (512 * (c % 4) + 64 * (c / 4)) * 128)
            .collect()
    }

    /// ⭐ THE TRIP'S ROW-WISE OPS HOLD ITS CONTRACTIONS' ROWS — the activation quantizer over the
    /// trip's `[4·512, 2816]` rows: its row max
    /// ([`crate::ir::bridge::tiled_op_sdsc_op::reduce::ReduceDivision::Batches`])
    /// and its fp8 convert ([`crate::emit::ConvertFrame::Trip`]) hand core `c` the rows the trip's
    /// contractions and elementwise ops hand it, so the scratchpad plan can keep every value of the
    /// chain in that core's LX. Each operand is 128 bytes a row into its own stick-major frame: the
    /// fp16 data a 64-lane stick, the row max one fp16 stick a row, the fp8 codes a 128-lane stick.
    #[test]
    fn a_trips_row_reduce_and_convert_hold_its_contractions_rows() {
        let (r, c) = (4 * 512, 2816);
        use crate::ir::bridge::tiled_op_sdsc_op::reduce;
        let max = reduce::reduce_opspec_df_divided(
            crate::superdsc_opspec::OpFunc::Max,
            crate::extent::Extent::lit(r),
            crate::extent::Extent::lit(c),
            ("x", "amax"),
            false,
            Df::Fp16,
            reduce::ReduceDivision::Batches(four_experts_a_trip()),
        )
        .expect("the trip's row max builds");
        let quantize = crate::emit::convert_opspec(
            crate::superdsc_opspec::OpFunc::Qfp8ch,
            crate::extent::Extent::lit(r),
            crate::extent::Extent::lit(c),
            "x",
            "codes",
            crate::emit::ConvertFrame::Trip(four_experts_a_trip()),
        )
        .expect("the trip's fp8 convert builds");
        let rows = four_experts_a_trips_rows();
        for (name, op) in [("row max", &max), ("fp8 convert", &quantize)] {
            assert_eq!(op.iter.cores_used().get(), 32, "the {name}'s cores");
            for (i, (_, at)) in operands(op).iter().enumerate() {
                assert_eq!(*at, rows, "the {name}'s operand {i} rows");
            }
        }
    }

    /// ⭐ THE REFERENCE'S QKᵀ AT granite-3.1-2b's 128-SLOT PAGE — 8 kv heads, a core each: core `x`
    /// reads kv head `x`'s 4 query rows of the flat `[32, 64]` query (`x·4·64` elements in), its own
    /// `[64, 128]` Kᵀ block (`x·64·128`), and writes its 4 rows of the flat `[32, 128]` scores, whose
    /// second stick sits a whole 32-row plane on, so its rows start `x·4·64` in as well. Each operand
    /// states its order to dxp innermost-first, as the reference's compiled program does.
    #[test]
    fn the_all_heads_contraction_hands_each_core_its_kv_head() {
        let op = matmul_opspec_x_batched(
            BatchDims::lit(8, (4, 128, 64)),
            crate::superdsc_opspec::Contracted::Values,
            runs(1),
            0,
            ("q", "kt", "sc"),
        )
        .expect("the 2b score leg builds");
        assert_eq!(
            op.iter.split_of(crate::wire::Dim::X),
            8,
            "one kv head a core"
        );
        assert_eq!(op.iter.cores_used().get(), 8);
        let ops = operands(&op);
        let step = |bytes: u64| (0..8).map(|c| c * bytes).collect::<Vec<u64>>();
        assert_eq!(
            ops[0],
            (vec!["mb".into(), "x".into(), "in".into()], step(4 * 64 * 2))
        );
        assert_eq!(
            ops[1],
            (
                vec!["in".into(), "out".into(), "x".into()],
                step(64 * 128 * 2)
            )
        );
        assert_eq!(
            ops[2],
            (
                vec!["mb".into(), "x".into(), "out".into()],
                step(4 * 64 * 2)
            )
        );
    }

    /// The P·V at the same page: the probabilities' 4 rows of the flat `[32, 128]` (two sticks a row,
    /// the second a plane on) against kv head `x`'s `[128, 64]` V block, into its 4 rows of `[32, 64]`.
    #[test]
    fn the_value_contraction_reads_the_flat_probabilities() {
        let op = matmul_opspec_x_batched(
            BatchDims::lit(8, (4, 64, 128)),
            crate::superdsc_opspec::Contracted::Values,
            runs(1),
            0,
            ("p", "v", "pv"),
        )
        .expect("the 2b value leg builds");
        let ops = operands(&op);
        let step = |bytes: u64| (0..8).map(|c| c * bytes).collect::<Vec<u64>>();
        assert_eq!(ops[0].1, step(4 * 64 * 2), "row x·4 of the first plane");
        assert_eq!(ops[1].1, step(128 * 64 * 2), "kv head x's block");
        assert_eq!(ops[2].1, step(4 * 64 * 2));
    }
}

#[cfg(test)]
mod rows_split_tests {
    use super::*;

    /// Each operand's `(layoutDimOrder_, every core's start offset from core 0, in bytes)`.
    fn operands(op: &OpSpec) -> Vec<(serde_json::Value, Vec<u64>)> {
        let folds = crate::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
        let mut sym = 0i64;
        let emitted = crate::emit::emit_sdsc_tiled::<crate::collective::TpWorld<1>>(
            "bmm_r", op, &folds, &mut sym, None,
        )
        .expect("the contraction emits");
        let sdsc = emitted.op.expect("a descriptor");
        let work = sdsc.work;
        let cores = op.iter.cores_used().get();
        sdsc.placed()
            .filter(|n| n.nodeType_ == "allocate")
            .map(|n| {
                let at = |c: u32| -> u64 { n.at(work, c) };
                (
                    serde_json::to_value(&n.layoutDimOrder_).expect("an order"),
                    (0..cores).map(|c| at(c) - at(0)).collect(),
                )
            })
            .collect()
    }

    /// ⭐ THE REFERENCE'S PROMPT QKᵀ SHAPE at granite-3.1-2b's 128-row chunk: 8 kv heads of `4·128`
    /// query rows against `[64, 128]` Kᵀ blocks, the rows in 16 chunks. Core `c` reads chunk `c` of
    /// every kv head's rows of the head-major query (32 rows in), every Kᵀ block at the SAME start, and
    /// writes its chunk of the kv-innermost scores: 32 rows of 8 kv heads, 256 rows in.
    #[test]
    fn each_core_contracts_its_rows_of_every_head_against_the_shared_kernel() {
        let op = matmul_opspec_rows_split(
            BatchDims::lit(8, (512, 128, 64)),
            16,
            (BatchRows::Outer, BatchRows::Inner),
            ("q", "kt", "sc"),
        )
        .expect("the 2b prompt score leg builds");
        assert_eq!(op.iter.split_of(crate::wire::Dim::Mb), 16);
        assert_eq!(
            op.iter.split_of(crate::wire::Dim::X),
            1,
            "every kv head on every core"
        );
        let ops = operands(&op);
        let step = |bytes: u64| (0..16).map(|c| c * bytes).collect::<Vec<u64>>();
        assert_eq!(
            ops[0],
            (serde_json::json!(["mb", "x", "in"]), step(32 * 64 * 2))
        );
        assert_eq!(
            ops[1],
            (serde_json::json!(["in", "out", "x"]), vec![0; 16]),
            "one kernel start for every core"
        );
        assert_eq!(
            ops[2],
            (serde_json::json!(["x", "mb", "out"]), step(32 * 8 * 64 * 2))
        );
    }

    /// A chunk count that does not divide the rows is refused.
    #[test]
    fn rows_that_do_not_divide_are_refused() {
        assert!(
            matmul_opspec_rows_split(
                BatchDims::lit(8, (500, 128, 64)),
                16,
                (BatchRows::Inner, BatchRows::Inner),
                ("a", "w", "o"),
            )
            .is_err()
        );
    }

    /// ⭐ GQA AT granite-3.1-8b's OWN RATIO — 8 query heads over 2 kv heads (`group = 4`): the
    /// kernel names `x`, `in`, `out` ONLY (read once per kv head, the way a plain matmul's kernel
    /// ignores `mb`), and the batch-minor activation and output fold `[mb, x, y]` outermost-first
    /// into the flat row `p·8 + kv·4 + g` — the same bytes the groupless form's `p·8 + h` holds
    /// with `h = kv·4 + g`, so every core's start and every sweep inside it address the rows the
    /// producing ops already laid. The kernel's one start for every core is the whole point: no
    /// expansion op, the page's own block read as-is.
    #[test]
    fn the_group_folds_into_the_flat_row_and_the_kernel_names_no_group_dim() {
        let fold = GqaFold::of(8, 2).expect("8 query heads over 2 kv heads are whole groups");
        let lit = crate::extent::Extent::lit;
        let op = matmul_opspec_rows_split_grouped(
            fold,
            (lit(128), lit(128), lit(128)),
            8,
            ("q", "kt", "sc"),
        )
        .expect("the 8b prompt score leg at G=4 builds");
        // The iteration space: 2 kv heads of a 4-head group, the rows as stated.
        assert_eq!(op.iter.extent(crate::wire::Dim::X), 2);
        assert_eq!(op.iter.extent(YAxis::DIM), 4);
        assert_eq!(op.iter.extent(MbAxis::DIM), 128);
        assert_eq!(op.iter.split_of(MbAxis::DIM), 8);
        let ops = operands(&op);
        // The kernel: `['in','out','x']` — no group dim — at ONE start for every core.
        assert_eq!(ops[1], (serde_json::json!(["in", "out", "x"]), vec![0; 8]));
        // The activation and the output: `[y, x, mb, stick]` innermost-first, so the flat row
        // folds `p·8 + kv·4 + g` — the fold's mb stride is the WHOLE batch `x·y = 8`, not
        // `x = 2` alone: core `c`'s 16-row chunk starts at flat row `c·16·8`, which in the
        // stick-blocked row frame is `c·16·8·64` elements (a row's place in its first stick
        // group, `rows` interleaved inside one — the RowBlocked packing), `×2` bytes.
        let step = (0..8).map(|c| c * 16 * 8 * 64 * 2).collect::<Vec<u64>>();
        assert_eq!(
            ops[0],
            (serde_json::json!(["y", "x", "mb", "in"]), step.clone())
        );
        assert_eq!(ops[2], (serde_json::json!(["y", "x", "mb", "out"]), step));
    }
}
