//! Bridge 3 (`TiledOp -> SdscOp`), reduce family: the PRIMITIVE (one `TileOp` in, one
//! `OpSpec`/`EmittedOp` out, no internal decomposition) TileIR→SdscOp entry points for stick
//! reduces (sum/mean/max). See `super`'s module doc for why this is its own small file rather
//! than folded into a bigger one.

use crate::addr::{DevOff, Win};
use crate::emit::{EmittedOp, op_func_from_str, sen169_bits};
use crate::ir::island::tile_op::{TileOp, TileOpKind};
use crate::placement::BundleLayout;
use crate::sdsc_abstract::{BlockCols, KindTag, RowCount, StickKind, Stk};
use crate::superdsc_opspec::{
    Allocation, AnyTensorArg, DataFormat, Df, Fp16, OpFunc, OpInfo, OpSpec, Role,
    SamvCoordinateMask, Scale, SdscFoldSet, TensorArg,
};
use crate::work::distribute_cores;

/// ⛔ A REDUCE'S TileOp KIND IS THE DDL's OWN INPUT ARITY, NOT A LITERAL OPERAND COUNT. The
/// FUSED unseeded reduce (`quantscalepertokenfp8`, `Some(1)`) keeps its accumulator ON-CHIP
/// as a `ddl.internal_tensor` (`quant_scale_per_token.ddl:41`), so its per-core LX residency
/// is ONE `[per_core_mb, k]` operand — `PointwiseOrReduce { n_operands: 1 }`, the charge that
/// was always correct for it. The SEEDED convention (`sum`/`max`/`mean`,
/// `ddl_input_arity() = None`) binds data + accumulator as `inputLabeledDs[0..1]` — two
/// HBM-resident operands — and its accumulator is ONE STICK PER ROW whatever the trip, so its
/// kind is `SeededReduce`: the data at its per-trip width plus the accum at its true
/// one-stick size. A literal `n_operands = 2` modeled the accum as data-width, an
/// OVER-CHARGE that split wide reduces into time-tiled forms whose per-trip outputs ALIAS —
/// the accum is `Scale::RedStick`, stride-exempt in `rewrite_op_for_time_tile` — exactly the
/// collision the #50 `tiled_trips_alias` guard refuses. Two measured bites of the same law:
/// a PRIME prefill rung where `core_split` keeps the whole row count per core (the fused
/// arity fix: granite-3.1-2b mq=71 k=8192 billed 2,324,224 B; gemma-4-12b mq=43 k=15360
/// billed 2,641,920 B vs the 1,677,721-B budget). Anything else (`None`/`Some(2)+`) is the
/// seeded convention.
fn reduce_tile_kind(op: OpFunc) -> TileOpKind {
    match op.ddl_input_arity() {
        Some(1) => TileOpKind::PointwiseOrReduce { n_operands: 1 },
        _ => TileOpKind::SeededReduce,
    }
}

/// The stick-padded extent of `cols` under `df` — the reduction axis's TRUE on-device width.
/// Unlike a matmul's N/K extents ([`crate::superdsc_opspec::StickExtent::new`] REFUSES
/// sub-stick widths outright — a non-multiple-of-64 tile faults the scheduler,
/// L3DlOpsScheduler:1040), a reduce PADS UP to the next whole stick and masks the pad lanes
/// with the reduce's identity ([`reduce_coordinate_mask`]): the padded extent is still a
/// whole-stick dim the scheduler accepts, and the mask makes the padding numerically inert.
/// This is the vendor's own shape — `_get_padded_iteration_space` (codegen/superdsc.py:477-507)
/// pads every iteration space to stick alignment, and their `[mb=32, 514]` max fixture walks
/// `out_ = 576` with `coordinateMasking_: {"out": [[514, 62]]}` (sdsc_max.json).
pub(crate) fn reduce_stick_elems(cols: u32, df: Df) -> Result<u32, String> {
    // A reduce states its stick on the fp32 or the fp16 basis.
    let basis = if matches!(df, Df::Fp32) {
        Df::Fp32
    } else {
        Df::Fp16
    };
    basis
        .stick_padded(cols)
        .map_err(|e| format!("reduce width {cols}: {e}"))
}

/// The reduce's SHARED `TileOp` front matter — the `[mb, out(stick), y]` iteration domain
/// (the stick-padded `cols` as the reduction stick axis) plus the arity-picked kind — ONE
/// constructor behind both `reduce_opspec_df` and `reduce_opspec_off`, so the two variants
/// cannot drift in what they declare to the tiler. `Err` only where the emission itself
/// would refuse (a `StickExtent` no stick-legal reduce can state). Returns the padded stick
/// extent alongside, the number the coordinate mask is computed from.
fn reduce_dims_kind(
    op: OpFunc,
    rows: crate::extent::Extent,
    cols: crate::extent::Extent,
    df: Df,
) -> Result<(Vec<crate::superdsc_opspec::ItDim>, TileOpKind, u32), String> {
    let stick_elems = reduce_stick_elems(cols.get(), df)?;
    // The width padded up to a whole stick is the target's number, not the dim's.
    let out = if stick_elems == cols.get() {
        cols
    } else {
        crate::extent::Extent::lit(stick_elems)
    };
    let dims = vec![
        crate::superdsc_opspec::ItDim {
            dim: crate::wire::Dim::Mb,
            size: rows,
            is_reduction: false,
            is_stick: false,
            df,
        },
        crate::superdsc_opspec::ItDim {
            dim: crate::wire::Dim::Out,
            size: out,
            is_reduction: true,
            is_stick: true,
            df,
        },
        crate::superdsc_opspec::ItDim {
            dim: crate::wire::Dim::Y,
            size: crate::extent::Extent::lit(1),
            is_reduction: false,
            is_stick: false,
            df,
        },
    ];
    Ok((dims, reduce_tile_kind(op), stick_elems))
}

/// ⭐ THE SAMV COORDINATE MASK on a padded reduce stick — the vendor's own answer to an
/// unaligned reduced width. A reduce over `cols` that is not a stick multiple still walks the
/// STICK-PADDED extent (the allocator hands out whole sticks), so the pad lanes ride the
/// reduction as whatever the buffer holds — for `max` over non-positive data that is a
/// zeros-read (`max(−65504, 0, x) = 0`, the measured `mxp=0` signature). The device's fix is
/// `coordinateMasking_` plus a `samv-maskvalue` constant: every coordinate past `valid` is fed
/// the mask word instead of a memory read, and the mask word is the reduce's IDENTITY — the
/// padding then contributes nothing. torch-spyre builds exactly this pair whenever the reduced
/// stick dim padded (`_get_coordinate_mask` + `constants["samv-maskvalue"] =
/// _get_mask_value(op)`, codegen/superdsc.py:2357-2365 and :281-319), and the backend's own
/// multi-row max fixture pins the wire form (`ddc/ddl_templates/test/sdsc_max.json`:
/// `coordinateMasking_: {"out": [[514, 62]]}`, const word `"65534"`).
///
/// `mask_bits` is the RAW SEN169 word, NOT `sen169_bits` of a value: the fixture's `65534` =
/// `0xFFFE` is the DDL's own `negInf` pattern (`summeanmaxexx2.ddl:69-72` defines it as a
/// `define_constant`), not the value-true encoding of −65504 (`0xDE00`). `max` masks with
/// negInf; every other seeded kind (sum/mean/exx2) masks with 0 — the additive identity.
///
/// fp32 is REFUSED, not masked: SAMV masking is a ≤16-bit-element mechanism (the vendor's own
/// element-bit guard in `_get_coordinate_mask`), so an fp32 padded reduce has no faithful
/// descriptor — it would fold the padding into the result. That is a build `Err` here (garbage
/// refuses at bake), never a silent wrong answer.
fn reduce_coordinate_mask(
    op: OpFunc,
    cols: u32,
    stick_elems: u32,
    df: Df,
    accum_name: &str,
) -> Result<Option<SamvCoordinateMask>, String> {
    let pad = stick_elems - cols;
    if pad == 0 {
        return Ok(None);
    }
    if matches!(df, Df::Fp32) {
        return Err(format!(
            "reduce `{accum_name}`: the reduced width {cols} is not a stick multiple (stick \
             extent {stick_elems}, pad {pad}) and SAMV coordinate masking is fp16-only (the \
             vendor's own ≤16-bit element limit) — an fp32 reduce here would fold the padding \
             into the result. Keep the fp32 reduced width a stick multiple."
        ));
    }
    Ok(Some(SamvCoordinateMask {
        dim: crate::wire::Dim::Out,
        valid: cols,
        pad,
        // The reduce's identity, the template's own words (`summeanmaxexx2.ddl:69-72`): negInf for
        // max, posInf for min, zero otherwise.
        mask_bits: match op {
            OpFunc::Max => 0xFFFE,
            OpFunc::Min => 0x7FFE,
            _ => 0,
        },
    }))
}

/// ⭐ THE REDUCE FAMILY'S MINT — the DATA operand's [`Win`], the DEVICE ACCESS window this family's
/// own descriptor declares. The reduce walks the STICK-PADDED width (`reduce_stick_elems`: the pad
/// lanes ride the reduction masked by [`reduce_coordinate_mask`]), so the window's columns are the
/// padded extent — minting at the logical `cols` would under-bound the very read the descriptor
/// bills. `rows`/`cols` are the op's own typed dims, so a caller cannot state the extents by hand.
///
/// The authority is whichever the caller holds: a [`BundleLayout`] mints through
/// [`BundleLayout::win`] (both doors — the handle's declared shape and the placement footprint,
/// resolved by name exactly as the bake-time guard resolves it); without one there IS no placement
/// authority — the same absence `resolve_seg_base` has, where it checks nothing — so the handle's
/// own declared shape is the bound. The extents are stated from the typed dims either way; the
/// [`Win`] binds identity, offset and extents as ONE value, so a name and an offset from different
/// laws no longer type-check as a pair.
pub fn win_reduce_data<'a, K: KindTag>(
    layout: Option<&BundleLayout>,
    stk: &'a Stk<K>,
    off: DevOff,
    rows: RowCount,
    cols: BlockCols,
    df: Df,
    what: &str,
) -> Result<Win<'a, K>, String> {
    let stick_elems = reduce_stick_elems(cols.get(), df)?;
    mint_reduce_win(layout, stk, off, rows.get(), stick_elems, what)
}

/// ⭐ THE REDUCE FAMILY'S MINT — the ACCUMULATOR's [`Win`]: ONE STICK PER ROW whatever the trip
/// (the `Scale::RedStick` collapse — the seeded convention's own law, `reduce_tile_kind`'s doc).
/// The handle passed here must carry the buffer's true shape (a `[rows, 64]` stick-wide buffer),
/// not the `1×64` annotation the family's `hm` sites historically used: the mint is the first
/// reader of a handle's layout as a BOUND, and the bound is only as true as the declaration.
pub fn win_reduce_accum<'a, K: KindTag>(
    layout: Option<&BundleLayout>,
    stk: &'a Stk<K>,
    off: DevOff,
    rows: RowCount,
    df: Df,
    what: &str,
) -> Result<Win<'a, K>, String> {
    mint_reduce_win(layout, stk, off, rows.get(), df.elems_per_stick(), what)
}

/// The two family mints' shared door: the placement authority when the caller holds one, the
/// handle's declared shape when it does not. A refusal is an expansion-time `Err` — a `cargo
/// build` failure — and names `what` (the op and operand role), the offset, the extents and the
/// bound it exceeded.
fn mint_reduce_win<'a, K: KindTag>(
    layout: Option<&BundleLayout>,
    stk: &'a Stk<K>,
    off: DevOff,
    rows: u32,
    cols: u32,
    what: &str,
) -> Result<Win<'a, K>, String> {
    match layout {
        Some(l) => l.win(stk, off, rows, cols, what),
        None => {
            // No layout was handed to the mint, so there is no placement to consult — the same
            // absence the bake-time guard has (its `None` arm checks nothing). The handle's own
            // declared shape is the bound: the SAME shape [`BundleLayout::win`]'s first door
            // checks, so a mint that passes here cannot refuse there.
            let declared = stk.layout();
            let shape_elems = declared.rows as u64 * declared.cols as u64;
            let off_elems = off.into_raw_elems() as u64;
            let end_elems = off_elems + rows as u64 * cols as u64;
            if end_elems > shape_elems {
                return Err(format!(
                    "{what}: the operand window [{off_elems}, {end_elems}) (elements) of '{}' \
                     runs past the end its handle declares — {rows}×{cols} elements over a handle \
                     that declares {}×{} at {:?}. An op that sweeps past its own tensor is a \
                     defect in the computation that produced this offset; it cannot compile.",
                    stk.name(),
                    declared.rows,
                    declared.cols,
                    declared.df,
                ));
            }
            Ok(Win::minted(stk, off, rows, cols))
        }
    }
}

/// `cols` axis. Two operands: `data` (all active) + `accum` (the accumulator,
/// both `inputLabeledDs[1]` and the sole output, `out`-axis stick-reduction
/// `[Active, RedStick, Active]`).
/// ⭐ THE REDUCE'S OWN SCALING CONST — ONE construction for every seeded-reduce builder (the named
/// and the offset-carrying `_off` family both), so the two cannot drift about what a reduce's
/// `op_info` states. The sum/mean/max reduce template (summeanmaxexx2.ddl) requires a
/// `scaling_factor` external const (= 1/N for mean, 1.0 for sum/max — packed fp16). `cols` is the
/// reduced extent N. `exx2` divides by the SAME 1/N — its `exx2scale` const is the E[x²] divisor
/// (the template's own `@outDivisor@`).
///
/// The const is read by the device as SEN169_FP16 (1-6-9), NOT IEEE f16 (1-5-10) — see
/// `sen169_bits`'s own doc for why a plain `half::f16` encoding silently mis-scales every reduce.
/// The const's element type MUST match the OP's data_format (torch-spyre
/// `encode_constant(value, data_format)`, compute_ops.py:127): the fp32 reduce (mq>1 rmsnorm
/// mean(x²)) needs an IEEE_FP32 const (raw f32 bits), else a SEN169_FP16 const feeding an fp32 op
/// is a MIXED [fp16,fp32] op → DD2 "Unsupported result precision conversion".
fn reduce_op_info(op: OpFunc, cols: u32, df: Df, accum_name: &str) -> Result<OpInfo, String> {
    let scale = match op {
        OpFunc::Mean | OpFunc::Exx2 => 1.0f32 / cols as f32,
        _ => 1.0f32, // sum / max: identity scaling
    };
    if op == OpFunc::Exx2 {
        // BUILD-TIME GUARD (guard-every-crash-at-build-time): the exx2 bind in summeanmaxexx2.ddl
        // declares %type_fp16 ONLY — an fp32 exx2 does not exist on the device, and emitting one
        // would fail at dxp with an op-mapping refusal that names neither the dtype nor the op.
        // The fp32 rmsnorm island keeps its elementary mean(x²) chain instead.
        if matches!(df, Df::Fp32) {
            return Err(format!(
                "reduce `{accum_name}`: exx2 is fp16-only (summeanmaxexx2.ddl binds %type_fp16 \
                 exclusively) — the fp32 mean(x²) must ride the elementary chain"
            ));
        }
        // The pair `exx2scale` + `useZeroMean` (the RAW 0 — at 1 ddc renames the op to
        // exx2_zeromean, which the runtime smc table cannot resolve; see OpInfo::Exx2Scale's doc).
        return Ok(OpInfo::Exx2Scale(sen169_bits(scale) as u32));
    }
    Ok(if matches!(df, Df::Fp32) {
        OpInfo::ReduceScalingFp32(scale.to_bits())
    } else {
        OpInfo::ReduceScaling(sen169_bits(scale) as u32)
    })
}

/// fp16 wrapper (every existing caller). The torch-spyre fp32 `mean(x²)` uses [`reduce_opspec_df`].
pub fn reduce_opspec(
    op: OpFunc,
    rows: u32,
    cols: u32,
    data_name: &str,
    accum_name: &str,
    head_major: bool,
) -> Result<OpSpec, String> {
    reduce_opspec_df(op, rows, cols, data_name, accum_name, head_major, Df::Fp16)
}

pub fn reduce_opspec_df(
    op: OpFunc,
    rows: u32,
    cols: u32,
    data_name: &str,
    accum_name: &str,
    head_major: bool,
    df: Df,
) -> Result<OpSpec, String> {
    reduce_opspec_df_divided(
        op,
        crate::extent::Extent::lit(rows),
        crate::extent::Extent::lit(cols),
        (data_name, accum_name),
        head_major,
        df,
        ReduceDivision::Rows,
    )
}

/// [`reduce_opspec_df`] under a STATED row division: [`ReduceDivision::Rows`] is it byte for byte, and
/// [`ReduceDivision::Groups`] and [`ReduceDivision::Batches`] are the scratchpad plan's
/// ([`assemble_reduce_seeded`]).
pub fn reduce_opspec_df_divided(
    op: OpFunc,
    // The reduce's rows and its reduced width, each with the dim it is the value of.
    rows_e: crate::extent::Extent,
    cols_e: crate::extent::Extent,
    (data_name, accum_name): (&str, &str),
    head_major: bool,
    df: Df,
    division: ReduceDivision,
) -> Result<OpSpec, String> {
    let (rows, cols) = (rows_e.get(), cols_e.get());
    // LOWER to TileIR: this reduce's iteration domain + kind, ONE `TileOp` declaration instead of
    // the inline `WorkPlan::divide` + hand-picked `pointwise_lx_resident` closure — reached from the
    // REAL `lower_one_node` SubtileTape dispatch (every reduce: rmsnorm's mean, softmax's max/sum,
    // fp8's amax), same as `pointwise_opspec`. The kind comes off the DDL's own input arity, and the
    // seeded accum is charged at its TRUE one-stick-per-row size — see [`reduce_tile_kind`].
    let (dims, kind, stick_elems) = reduce_dims_kind(op, rows_e, cols_e, df)?;
    // The pad-lane mask, stated before anything else so an unmaskable shape (fp32 + pad) is a
    // build Err here, not a descriptor that silently folds its padding into the result.
    let coordinate_mask = reduce_coordinate_mask(op, cols, stick_elems, df, accum_name)?;
    let tile_op = TileOp::new(kind, &dims, df);
    let stickmajor = !head_major && rows > 1 && cols > Fp16::ELEMS_PER_STICK;
    // A stick-major reduce over a grouped trip's batches states them, as the trip's elementwise ops
    // do (`FramedTile::of`); any other keeps its own tile.
    let trip = match division {
        ReduceDivision::Batches(t) if stickmajor => t.fold(&tile_op),
        ReduceDivision::Batches(_)
        | ReduceDivision::Rows
        | ReduceDivision::ReducedAxis
        | ReduceDivision::Groups(_) => None,
    };
    let tiled = match division {
        ReduceDivision::Groups(n) => tile_op.tile(
            crate::device_gen::whole(),
            |dims, max_cores| crate::work::row_groups(dims, max_cores, n),
            "out",
        ),
        ReduceDivision::Batches(t) => trip.as_ref().unwrap_or(&tile_op).tile(
            crate::device_gen::whole(),
            |dims, max_cores| t.split(dims, max_cores),
            "out",
        ),
        ReduceDivision::Rows => tile_op.tile(crate::device_gen::whole(), distribute_cores, "out"),
        ReduceDivision::ReducedAxis => {
            return Err(format!(
                "reduce `{accum_name}`: a split of the reduced axis is `reduce_opspec_off_divided`'s, \
                 whose operands state their windows"
            ));
        }
    }
    .map_err(|e| e.0)?;
    let (plan, time_tile) = (tiled.plan, tiled.time_tile);
    // The trip's frame: data and accum `[x, mb, out]` over the flat rows, the accum its one reduced
    // stick a row — one rank, so they share the op's one `primaryDsInfo`.
    let trip_arg = |is_input: bool, name: &str, scale: [Scale; 3]| {
        super::pointwise::trip_batches_arg(is_input, name, Role::Output, scale, &plan, df)
            .map(|t| AnyTensorArg::R3(t.with_row_blocked(matches!(df, Df::Fp32))))
    };
    let device_dims = plan.iter_syms(["mb", "out", "y"]);
    // ── STICK-MAJOR RESIDUAL ── flip ONLY the DATA input to rank-2
    // stick-major [mb,out] so it matches a stick-major pointwise producer (e.g. rmsnorm's x²); at
    // rows>1 AND cols>64 the flat read scrambles per-row sums → inf. The ACCUM (the reduced single
    // 64-stick output) is UNCHANGED (already one stick). head_major (per-head attn reduce) stays rank-3.
    // `cols > 64` is this fn's OWN stated precondition (see the comment above) but was never actually
    // checked — dropping to rank-2 for EVERY rows>1 reduce regardless of width omits the `y` dim from
    // `layoutDimOrder_` entirely (not just size-1s it), which a real pod dxp_standalone crash
    // (`vector::_M_range_check`) confirmed breaks dxp's own dim-handling for a `cols<=64` op (the
    // attention softmax sum reduces, `attn_dp`/`attn_dn`, at prefill). Restricting to `cols > 64`
    // keeps the real fix for wide reduces intact (`stickmajor`, above).
    let device_dims_r2 = plan.iter_syms(["mb", "out"]);

    let data = if trip.is_some() {
        trip_arg(true, data_name, [Scale::Active; 3])?
    } else if stickmajor {
        AnyTensorArg::R2(
            TensorArg::<2>::new(
                true,
                data_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::Active],
                device_dims_r2,
                ["mb", "out"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32)),
        )
    } else {
        AnyTensorArg::R3(
            TensorArg::<3>::new(
                true,
                data_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::Active, Scale::Active],
                device_dims,
                ["mb", "out", "y"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32)),
        )
    };
    // The accum MUST match the DATA's rank: a rank-2 stick-major data with a rank-3 accum is a MIXED-RANK
    // op — the shared `primaryDsInfo` is rank-2 `[mb,out]`, so dxp interprets the rank-3 accum against it,
    // searches for a dim it can't find, gets -1, and range-checks it against the 3-dim vector
    // (`vector::_M_range_check __n=18446744073709551615 >= size 3`, dxp out_of_range = a BUILD failure).
    // So in the stick-major path the accum is ALSO rank-2 `[mb,out]` (out = RedStick, the reduced single
    // stick); the rank-3 `[mb,out,y]` form stays only for the head-major (per-head attn) reduce.
    let accum = if trip.is_some() {
        trip_arg(
            false,
            accum_name,
            [Scale::Active, Scale::Active, Scale::RedStick],
        )?
    } else if stickmajor {
        AnyTensorArg::R2(
            TensorArg::<2>::new(
                false,
                accum_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::RedStick],
                device_dims_r2,
                ["mb", "out"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32)),
        )
    } else {
        AnyTensorArg::R3(
            TensorArg::<3>::new(
                false,
                accum_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::RedStick, Scale::Active],
                device_dims,
                ["mb", "out", "y"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32)),
        )
    };

    let args = [&data, &accum];
    // BUILD-TIME GUARD (guard-every-crash-at-build-time): DATA and ACCUM are both `Role::Output`, so they
    // SHARE one `primaryDsInfo` LayoutInfo of rank N. dxp interprets EACH operand's AllocNode dims against
    // that single rank-N layout — a mismatched-rank operand makes dxp search for a dim that isn't there,
    // get -1, and range-check it against the N-dim vector (`vector::_M_range_check __n=…MAX >= size N`, an
    // out_of_range abort = a dxp BUILD failure, seen when the stick-major data was rank-2 but the accum
    // rank-3). This runs in the `#[forward]` proc-macro, so returning `Err` here makes the INVALID
    // mixed-rank reduce a `cargo build` error instead — it can't compile if it's invalid.
    let ranks: Vec<usize> = args.iter().map(|a| a.view().layout.len()).collect();
    if let Some(&bad) = ranks.iter().find(|&&r| r != ranks[0]) {
        return Err(format!(
            "reduce `{accum_name}`: operands have MIXED ranks {ranks:?} (rank {} vs {bad}) — data and \
             accum share ONE primaryDsInfo, so every operand MUST be the same rank or dxp aborts \
             out_of_range. Build both from the same rank branch.",
            ranks[0]
        ));
    }
    let op_info = reduce_op_info(op, cols, df, accum_name)?;
    Ok(OpSpec::new(op, plan, vec![data], accum)
        .map_err(|e| e.0)?
        .with_op_info(op_info)
        .with_time_tile(time_tile)
        .with_coordinate_mask(coordinate_mask))
}

/// fp32 REDUCE (the torch-spyre RMSNorm `mean(x²)`): native fp32 SFP reduce over `cols`, keeping all
/// `rows` (NOT matmul — PSUM is fp16-only). `data` must be an fp32 tensor from a `dl16tofp32` convert.
#[allow(clippy::too_many_arguments)]
pub fn assemble_reduce_df<T: crate::collective::Tp>(
    op_name: &str,
    op_func: &'static str,
    rows: u32,
    cols: u32,
    data_name: &str,
    accum_name: &str,
    df: Df,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<EmittedOp<T>, crate::superdsc_error::SuperDscError> {
    // head_major=TRUE ⇒ rank-3 flat, matching the flat fp32 island (see assemble_pointwise_broadcast_df).
    let op = reduce_opspec_df(
        op_func_from_str(op_func),
        rows,
        cols,
        data_name,
        accum_name,
        true,
        df,
    )
    .map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_df {op_name}: {e}"))
    })?;
    let folds = SdscFoldSet::new(op.iter.cores_used());
    crate::emit::emit_sdsc_tiled(op_name, &op, &folds, sym_id_base, layout).map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_df {op_name}: {e}"))
    })
}

/// Assemble a complete SuperDSC for ONE REDUCTION over `[rows, cols]` reducing
/// the `cols` axis → `[rows, 1]`: `op_func` ∈ {"sum","max","mean"} (sfp unit),
/// via the typed [`reduce_opspec`] builder + `emit_sdsc`.
pub fn assemble_reduce<T: crate::collective::Tp, D: KindTag, A: KindTag>(
    op_name: &str,
    op_func: &'static str,
    rows: u32,
    cols: u32,
    data: &Stk<D>,
    accum: &Stk<A>,
    layout: Option<&BundleLayout>,
) -> Result<EmittedOp<T>, crate::superdsc_error::SuperDscError> {
    let mut sym_id_base: i64 = 0;
    assemble_reduce_seeded(
        op_name,
        op_func,
        crate::extent::Extent::lit(rows),
        crate::extent::Extent::lit(cols),
        data,
        accum,
        &mut sym_id_base,
        layout,
    )
}

/// [`assemble_reduce`] with an explicit running symbol-id counter (risk #1).
#[allow(clippy::too_many_arguments)]
pub fn assemble_reduce_seeded<T: crate::collective::Tp, D: KindTag, A: KindTag>(
    op_name: &str,
    op_func: &'static str,
    // The reduce's rows and its reduced width, each with the dim it is the value of.
    rows: crate::extent::Extent,
    cols: crate::extent::Extent,
    data: &Stk<D>,
    accum: &Stk<A>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<EmittedOp<T>, crate::superdsc_error::SuperDscError> {
    // DATA's kind now DRIVES head_major (was hardcoded `false`, forcing every caller's data operand
    // through the RowBlocked/stickmajor-eligible path regardless of what actually consumes it next).
    // The stick-major optimization exists ONLY so a whole-tensor pointwise producer's output agrees
    // with a SUBSEQUENT STICK-MAJOR-READING MATMUL consumer (see pointwise.rs's own doc) — it was never
    // meant to apply to a tensor whose ONLY consumer is a reduce. RmsNorm's `sq16` (x²) is exactly that
    // case: its sole consumer is THIS mean-reduce, never a matmul, yet it was picking up the
    // stickmajor rank-2 form (rows>1 && cols>64) because `assemble_reduce_seeded` always told
    // `reduce_opspec` `head_major=false`, keeping the door open for it. A real pod crash (fp8-dynamic
    // granite prefill: RmsNorm's mean(x²) producing inf from a perfectly finite embedding) traced to
    // this — the reduce's data-side coordInfo, walking the shared rank-2 `primaryDsInfo`, does not
    // correctly reduce a stick-major activation along `cols` (sums across the WRONG rows; the native
    // reduce mechanism itself is fine, matching torch-spyre's own `torch.mean` — this was scratchy's own
    // addressing gap for that specific rank-2 combination). Callers that pass `Stk<FlatTag>` (e.g.
    // rmsnorm's `sq16`) now correctly force `head_major=true`, keeping data flat/rank-3; existing
    // `Stk<RowBlockedTag>` callers (fp8 amax, etc.) are UNCHANGED (`RowBlockedTag::kind() !=
    // StickKind::Flat`, so `head_major` still resolves to `false` exactly as before — byte-identical).
    let head_major = D::kind() == StickKind::Flat;
    let division = layout.map_or(ReduceDivision::Rows, BundleLayout::reduce_rows);
    let op = reduce_opspec_df_divided(
        op_func_from_str(op_func),
        rows,
        cols,
        (data.name(), accum.name()),
        head_major,
        Df::Fp16,
        division,
    )
    .map_err(|e| crate::superdsc_error::SuperDscError(format!("assemble_reduce {op_name}: {e}")))?;
    let folds = SdscFoldSet::new(op.iter.cores_used());
    crate::emit::emit_sdsc_tiled(op_name, &op, &folds, sym_id_base, layout).map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce {op_name}: {e}"))
    })
}

/// [`reduce_opspec`] with per-operand ELEMENT offsets — for per-head/offset reduce slices.
///
/// # ⛔ THIS DOC'S TWO PREVIOUS ATTRIBUTIONS OF THE reduce-MAX DEFECT WERE BOTH WRONG
///
/// v1 said the on-card reduce-**MAX** returns 0 (the seed) "when `rows>1`" and is correct only at
/// `rows=1`, naming the remedy as splitting the softmax max into nqh single-row reduces. v2
/// corrected that to "the conjunction `rows>1` **AND** a reduced extent past one stick" — and a
/// KTIR-door guard was built on v2 that refused the wide multi-row max by name. Each version had
/// shipping counter-examples against the other's axis (`attn_bmax` reduces MAX at `rows=nqh>1`
/// with width one stick on card at 31 tok/s; `fq_amax_op` reduces MAX over the whole hidden width
/// at `m==1` on card at 41 tok/s) — and both attributed to the REDUCE what the template's own DDL
/// shows was never the reduce's:
///
/// * `summeanmaxexx2.ddl` seeds the identity ITSELF — `ddl.define_constant`s at `:69-72` that
///   the PE accumulator LRFs are initialized from (negInf for max at `:209`/`:235`, zero for sum),
///   with the accumulator's HBM content read only on second-and-later reduce-dim chunk trips
///   (`:159-196`, `:583-585`). "Hands back the seed" was mechanically wrong, and a seed-win
///   reads −65504, not 0.
/// * The one measured diagnostic (`mxp = 0` over `[nqh, cap]`, 2026-07-28) is the ZEROS-READ
///   signature — the unaligned `cap` walking its stick padding, which read a fresh buffer's
///   zeros (`max(−65504, 0, x) = 0`) — and it was measured BEFORE the row-mixing fixes:
///   `wire.rs`'s `group_stride` law records the same-era SUM signature ("summed a single stick
///   across 32 consecutive rows (+ zero padding) instead of one row's 32 sticks → Σx²≈0 →
///   amax≈0"), and that fix landed 2026-09-16 (`d878aceae`), with the `head_major` fix in the
///   same window. The cell carried OUR addressing defect and OUR unmasked padding at once.
///
/// Both causes are closed: the addressing by `group_stride`/`head_major` (sum at
/// `[rows>1, cols>64]` card-proven since — the rmsnorm prefill parity runs; the template's sum
/// and max paths differ only in compute type and internal seed) and the padding by
/// [`reduce_coordinate_mask`] above. The wide multi-row max LOWERS — the door's law doc
/// ([`crate::emit::lower_ktir_to_superdsc::reduce`]) carries the card gate that arbitrates it,
/// because `dxp_standalone` executes no arithmetic. Splitting rows remains wrong for the reason
/// it always was: the reverted per-row experiment bought nothing and costs `rows` descriptors
/// per softmax.
///
/// None of this changes what THIS function is for: per-operand element offsets, so a per-head or
/// otherwise offset slice of a shared buffer can be reduced in place. The offsets have callers of their
/// own (`attn_dp`/`attn_dn`) and are unrelated to the defect history above. Each operand now
/// arrives as ONE [`Win`] minted by [`win_reduce_data`]/[`win_reduce_accum`] — name, offset and
/// extents bound as a single value, checked at the mint — instead of a name and a raw `u32` that
/// had to be re-paired by convention here.
pub fn reduce_opspec_off<D: KindTag, A: KindTag>(
    op: OpFunc,
    rows: u32,
    cols: u32,
    data: Win<'_, D>,
    accum: Win<'_, A>,
    df: Df,
) -> Result<OpSpec, String> {
    reduce_opspec_off_divided(ReduceOffSpec {
        op,
        rows,
        cols,
        data,
        accum,
        df,
        division: ReduceDivision::Rows,
        scaling: ScalingExtent::whole(cols),
    })
}

/// ⭐ HOW A SEEDED REDUCE's CORES ARE SPENT — the reduce family's twin of
/// [`crate::work::EwDivision`]. Every reduce takes [`Self::Rows`] unless its caller states otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceDivision {
    /// [`distribute_cores`]: the output dims only (`mb` first); the reduced axis is never split, so
    /// every core reduces its own rows' whole extent. The division every reduce has always had.
    Rows,
    /// ⭐ THE REDUCED AXIS ACROSS THE CORES, rows whole: every core reduces a whole-stick run of every
    /// row, and the op's template rings the per-core partials into the one accum
    /// ([`OpFunc::template_combines_a_core_split_reduction`], which the emitter's shared-output guard
    /// holds the op to). For a stick-major `[rows, cols]` block, core `c` reads ONE contiguous run of
    /// sticks; [`Self::Rows`] hands each core its rows as `cols/64` strided one-row bursts.
    ReducedAxis,
    /// ⭐ `n` ROW GROUPS, one a core ([`crate::work::row_groups`]) — the scratchpad plan's division for
    /// a walk whose ops divide as its batched contractions do ([`crate::work::EwDivision::Groups`]).
    Groups(u32),
    /// ⭐ A GROUPED TRIP'S BATCHES ([`crate::work::TripBatches`]): a reduce along the rows of the
    /// trip's batches states them ([`crate::work::TripBatches::fold`]) and splits as the trip's
    /// batched contractions and elementwise ops do ([`crate::work::EwDivision::Batches`]), so each
    /// core reduces the rows it holds of the trip's every other value.
    Batches(crate::work::TripBatches),
}

/// ⭐ THE EXTENT A SEEDED REDUCE'S SCALING CONST DIVIDES BY (mean/exx2's 1/N): the reduce's
/// LOGICAL reduced extent. Private field, TWO mints and no others — [`Self::whole`] (the
/// scaling extent IS the reduce's own width, every whole reduce) and [`ReduceSlices`]'s own
/// (`scaling_of`, a long-reduce SLICE stating the parent extent the slices were minted FROM
/// — infallible, because slice j's width ≤ the parent's extent is `ReduceSlices`'s own
/// construction law). No caller can therefore state a scaling extent smaller than the width
/// it sweeps: the law `scaling ≥ cols` is the type's own, and the
/// partials-add-to-the-single-shot law (every slice carries the SAME 1/N, never its own
/// slice width) holds by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalingExtent {
    cols: u32,
}

impl ScalingExtent {
    /// A WHOLE reduce: the scaling extent is the reduced width itself — the one width the
    /// plain constructor ([`reduce_opspec_off`]) states.
    pub fn whole(cols: u32) -> Self {
        Self { cols }
    }

    /// The extent itself — private to this module, read once where the scaling const is built.
    fn get(self) -> u32 {
        self.cols
    }
}

/// The parameter list of [`reduce_opspec_off_divided`], carried as a struct. Every field but
/// `division` is [`reduce_opspec_off`]'s argument of the same name, with the same contract.
/// `head_major` is no longer a field: it is DERIVED from the data operand's kind
/// (`D::kind() == StickKind::Flat` — a `Stk<FlatTag>` data input IS a head-major per-head
/// attention reduce), which is the derivation the assemble layer always made; as a raw `bool` it
/// could have disagreed with the handle it arrived beside.
pub struct ReduceOffSpec<'a, D: KindTag, A: KindTag> {
    pub op: OpFunc,
    pub rows: u32,
    pub cols: u32,
    pub data: Win<'a, D>,
    pub accum: Win<'a, A>,
    /// The reduce's own device format — the stick basis, the pad-lane mask and the scaling const
    /// all state it. `Df::Fp16` is every caller this family had before the long-reduce split
    /// threaded fp32 through it.
    pub df: Df,
    /// How the cores are spent. [`ReduceDivision::Rows`] is [`reduce_opspec_off`] byte for byte.
    pub division: ReduceDivision,
    /// The extent the scaling const divides by (mean/exx2's 1/N): the reduce's LOGICAL reduced
    /// extent, TYPED ([`ScalingExtent`]). Equals `cols` for every whole reduce; a long-reduce
    /// SLICE states the WHOLE reduce's extent here while `cols` carries the slice's own
    /// geometry, so the slices' partials ADD to the single-shot result — each slice's pad
    /// lanes are masked to the reduce's identity and contribute nothing.
    pub scaling: ScalingExtent,
}

/// [`reduce_opspec_off`] under a STATED [`ReduceDivision`]. A [`ReduceDivision::ReducedAxis`] reduce
/// of an op whose template cannot combine the cores' partials is a build `Err` here, before the
/// emitter's own guard would refuse its shared output.
pub fn reduce_opspec_off_divided<D: KindTag, A: KindTag>(
    r: ReduceOffSpec<'_, D, A>,
) -> Result<OpSpec, String> {
    let ReduceOffSpec {
        op,
        rows,
        cols,
        data,
        accum,
        df,
        division,
        scaling,
    } = r;
    // TYPED: `head_major` is DERIVED from the DATA operand's kind (see `ReduceOffSpec`'s doc) —
    // the Win carries the handle, so the kind crosses into this layer by type.
    let head_major = D::kind() == StickKind::Flat;
    let data_name = data.name();
    let accum_name = accum.name();
    let data_off = data.off().into_raw_elems();
    let accum_off = accum.off().into_raw_elems();
    // ── THE AGREEMENT-ASSERT — the mint/guard flip ──
    // The wins are the DEVICE ACCESS windows this descriptor itself declares (what the bake-time
    // footprint guard bills as `materialized_bytes`): data `[rows, stick-padded cols]`, accum
    // `[rows, one stick]`. A win minted at any other extents is a caller whose window and whose
    // iteration dims come from different laws — the exact pairing the raw `(name, u32)` seam used
    // to allow. Refused here, naming the op and both extents.
    let stick_elems = reduce_stick_elems(cols, df)?;
    let eps = df.elems_per_stick();
    if data.rows() != rows || data.cols() != stick_elems {
        return Err(format!(
            "reduce `{accum_name}`: the data operand's window is {}×{} but the op sweeps \
             {rows}×{stick_elems} (rows × stick-padded width of logical {cols}) — the window and \
             the iteration dims must come from the SAME law. Mint the data window with \
             `win_reduce_data`, which states the padded extent from the op's own typed dims.",
            data.rows(),
            data.cols(),
        ));
    }
    if accum.rows() != rows || accum.cols() != eps {
        return Err(format!(
            "reduce `{accum_name}`: the accumulator's window is {}×{} but the op writes {rows} \
             rows at ONE stick ({eps} elements) per row — the accumulator is `Scale::RedStick`, \
             one stick per row whatever the trip. Mint it with `win_reduce_accum`.",
            accum.rows(),
            accum.cols(),
        ));
    }
    // LOWER to TileIR: same pattern as `reduce_opspec_df` — the per-head/offset reduce variant
    // over the SAME shared declaration, kind picked off the DDL arity ([`reduce_tile_kind`]).
    let (dims, kind, stick_elems) = reduce_dims_kind(
        op,
        crate::extent::Extent::lit(rows),
        crate::extent::Extent::lit(cols),
        df,
    )?;
    // The pad-lane mask (see `reduce_opspec_df`'s identical call): stated first so an
    // unmaskable shape is a build Err, never a silently-wrong descriptor.
    let coordinate_mask = reduce_coordinate_mask(op, cols, stick_elems, df, accum_name)?;
    let tile_op = TileOp::new(kind, &dims, df);
    let tiled = match division {
        ReduceDivision::Rows => tile_op.tile(crate::device_gen::whole(), distribute_cores, "out"),
        ReduceDivision::Groups(n) => tile_op.tile(
            crate::device_gen::whole(),
            |dims, max_cores| crate::work::row_groups(dims, max_cores, n),
            "out",
        ),
        // A windowed reduce states its rows in its own frame: the trip's row groups
        // ([`crate::work::TripBatches::split`] over rows that are not the batches).
        ReduceDivision::Batches(t) => tile_op.tile(
            crate::device_gen::whole(),
            |dims, max_cores| t.split(dims, max_cores),
            "out",
        ),
        ReduceDivision::ReducedAxis => {
            if !op.template_combines_a_core_split_reduction() {
                return Err(format!(
                    "reduce `{accum_name}` ({}): a split of the reduced axis needs a template that \
                     combines the cores' partials (`OpFunc::template_combines_a_core_split_reduction`), \
                     and this op's does not — 32 cores would write one accum",
                    op.name()
                ));
            }
            tile_op.tile(
                crate::device_gen::whole(),
                crate::work::distribute_cores_reduced_axis,
                "out",
            )
        }
    }
    .map_err(|e| e.0)?;
    let (plan, time_tile) = (tiled.plan, tiled.time_tile);
    let device_dims = plan.iter_syms(["mb", "out", "y"]);
    // ── STICK-MAJOR RESIDUAL ── flip ONLY the DATA input to rank-2
    // stick-major to match a stick-major producer (see `reduce_opspec`); a per-head OFFSET slice
    // (non-block-aligned data_off/accum_off) is head-structured and stays rank-3. head_major forces
    // rank-3 too.
    // `cols > 64` matches `reduce_opspec`'s identical fix: rank-2 drops `y` from `layoutDimOrder_`
    // entirely, which only needs to happen for the wide (`cols>64`) case this optimization exists
    // for — a real pod crash confirmed a `cols<=64` per-head reduce (attn_dp/attn_dn) breaks
    // otherwise.
    //
    // ⛔ OFFSETS: only a WHOLE-BLOCK shift of this op's own `[rows, cols]` slab keeps rank-2 — the
    // SAME rule `pointwise.rs` documents for its `out_offset`. A RowBlocked stick-group is
    // `rows·64` elements, so a sub-block read at element base `k·(rows·cols)` (a whole number of
    // the op's own blocks, each block a whole number of stick-groups since `cols` is a stick
    // multiple) addresses through the identical law: the full tensor's `(r, k·cols + c)` sits at
    // exactly `k·rows·cols + ((c/64)·rows·64 + r·64 + c%64)`. A NON-block-aligned offset (a flat
    // column slice, a per-head head offset) is NOT a whole-block shift — a column slice of a
    // stick-major tensor is NOT contiguous — so it stays rank-3 flat, exactly as before. Zero is
    // block-aligned, so every existing caller (attn_dp/attn_dn at `DevOff::ZERO`) is byte-identical.
    let block = rows.saturating_mul(cols).max(1);
    let stickmajor = !head_major
        && rows > 1
        && cols > df.elems_per_stick()
        && data_off.is_multiple_of(block)
        && accum_off.is_multiple_of(block);
    let device_dims_r2 = plan.iter_syms(["mb", "out"]);
    let data = if stickmajor {
        AnyTensorArg::R2(
            TensorArg::<2>::new(
                true,
                data_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::Active],
                device_dims_r2,
                ["mb", "out"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32))
            .with_offset(data_off),
        )
    } else {
        AnyTensorArg::R3(
            TensorArg::<3>::new(
                true,
                data_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::Active, Scale::Active],
                device_dims,
                ["mb", "out", "y"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32))
            .with_offset(data_off),
        )
    };
    // The accum MUST match the DATA's rank (see `reduce_opspec_df`'s identical guard/fix): a rank-2
    // stick-major data with a rank-3 accum is a MIXED-RANK op — the shared `primaryDsInfo` is rank-2
    // `[mb,out]`, so dxp interprets the rank-3 accum against it, searches for a dim it can't find,
    // gets -1, and range-checks it against the 3-dim vector (`vector::_M_range_check
    // __n=18446744073709551615 >= size 3`, dxp out_of_range = a BUILD failure) — this variant
    // (`reduce_opspec_off`, the per-head/offset reduce attn_dp/attn_dn use) hardcoded accum to R3
    // unconditionally, so it broke the instant `stickmajor` could fire (once the `cols>64` fix let it
    // trigger for a real active_cap/mq_pad width) while `reduce_opspec_df` never did.
    let accum = if stickmajor {
        AnyTensorArg::R2(
            TensorArg::<2>::new(
                false,
                accum_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::RedStick],
                device_dims_r2,
                ["mb", "out"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32))
            .with_offset(accum_off),
        )
    } else {
        AnyTensorArg::R3(
            TensorArg::<3>::new(
                false,
                accum_name.to_string(),
                Role::Output,
                [Scale::Active, Scale::RedStick, Scale::Active],
                device_dims,
                ["mb", "out", "y"],
                "out",
                Allocation::Hbm,
            )
            .map_err(|e| e.0)?
            .with_df(df)
            .map_err(|e| e.0)?
            .with_row_blocked(matches!(df, Df::Fp32))
            .with_offset(accum_off),
        )
    };
    let args = [&data, &accum];
    // Mirror reduce_opspec_df's build-time guard: a mixed-rank data/accum pair is unconditionally
    // wrong (dxp abort), so catch it here too rather than let a future edit reintroduce it silently.
    let ranks: Vec<usize> = args.iter().map(|a| a.view().layout.len()).collect();
    if let Some(&bad) = ranks.iter().find(|&&r| r != ranks[0]) {
        return Err(format!(
            "reduce `{accum_name}`: operands have MIXED ranks {ranks:?} (rank {} vs {bad}) — data and \
             accum share ONE primaryDsInfo, so every operand MUST be the same rank or dxp aborts \
             out_of_range. Build both from the same rank branch.",
            ranks[0]
        ));
    }
    // The scaling const divides by the reduce's LOGICAL extent (`ScalingExtent`), never by
    // this emission's slice geometry — see `ReduceOffSpec::scaling`.
    let op_info = reduce_op_info(op, scaling.get(), df, accum_name)?;
    Ok(OpSpec::new(op, plan, vec![data], accum)
        .map_err(|e| e.0)?
        .with_op_info(op_info)
        .with_time_tile(time_tile)
        .with_coordinate_mask(coordinate_mask))
}

#[allow(clippy::too_many_arguments)]
// The row/width slots are TYPED: `rows` arrives only through `RowCount`'s named doors (the
// whole-batch `nqh*mq` shared-buffer extent or the per-request `nqh` — a head count, `mq_pad` or a
// lane count no longer type-checks there), and `cols` names which of the numerically-coincident
// widths (one stick / `mq_pad` / head dim) the sweep is. The operands arrive as `Win`s minted by
// [`win_reduce_data`]/[`win_reduce_accum`] — checked where their offsets are BORN — in place of
// the `(Stk, DevOff)` pairs whose name and offset could come from different laws (the #717 class).
pub fn assemble_reduce_off<T: crate::collective::Tp, D: KindTag, A: KindTag>(
    op_name: &str,
    op_func: &'static str,
    rows: crate::sdsc_abstract::RowCount,
    cols: crate::sdsc_abstract::BlockCols,
    data: Win<'_, D>,
    accum: Win<'_, A>,
    df: Df,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<EmittedOp<T>, crate::superdsc_error::SuperDscError> {
    let op = reduce_opspec_off(
        op_func_from_str(op_func),
        rows.get(),
        cols.get(),
        data,
        accum,
        df,
    )
    .map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_off {op_name}: {e}"))
    })?;
    let folds = SdscFoldSet::new(op.iter.cores_used());
    crate::emit::emit_sdsc_tiled(op_name, &op, &folds, sym_id_base, layout).map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_off {op_name}: {e}"))
    })
}

/// The parameter list of [`assemble_reduce_off_divided`], carried as a struct (the `PointwiseDivided`
/// shape). Every field but `division` is [`assemble_reduce_off`]'s, with the same contract.
pub struct ReduceDivided<'a, D: KindTag, A: KindTag> {
    pub op_name: &'a str,
    pub op_func: &'static str,
    pub rows: crate::sdsc_abstract::RowCount,
    pub cols: crate::sdsc_abstract::BlockCols,
    pub data: Win<'a, D>,
    pub accum: Win<'a, A>,
    pub df: Df,
    /// How the cores are spent. [`ReduceDivision::Rows`] is [`assemble_reduce_off`] byte for byte.
    pub division: ReduceDivision,
}

/// [`assemble_reduce_off`] under a STATED [`ReduceDivision`] — the decode batch chunk's row max and row
/// sum take [`ReduceDivision::ReducedAxis`] (`attn`'s `ChunkBufs::red_division_of` says why).
pub fn assemble_reduce_off_divided<T: crate::collective::Tp, D: KindTag, A: KindTag>(
    r: ReduceDivided<'_, D, A>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<EmittedOp<T>, crate::superdsc_error::SuperDscError> {
    let ReduceDivided {
        op_name,
        op_func,
        rows,
        cols,
        data,
        accum,
        df,
        division,
    } = r;
    let op = reduce_opspec_off_divided(ReduceOffSpec {
        op: op_func_from_str(op_func),
        rows: rows.get(),
        cols: cols.get(),
        data,
        accum,
        df,
        division,
        scaling: ScalingExtent::whole(cols.get()),
    })
    .map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_off_divided {op_name}: {e}"))
    })?;
    let folds = SdscFoldSet::new(op.iter.cores_used());
    crate::emit::emit_sdsc_tiled(op_name, &op, &folds, sym_id_base, layout).map_err(|e| {
        crate::superdsc_error::SuperDscError(format!("assemble_reduce_off_divided {op_name}: {e}"))
    })
}

/// ⭐⭐⭐⭐⭐ THE LONG-REDUCE SPLIT — the ONE law for a seeded row reduce too long for one
/// on-core LX pass.
///
/// A seeded reduce `[rows, N] → [rows, 1]` whose per-core LX residency overruns the budget
/// time-tiles: the tiler answers `time > 1` with the reduced axis unsplit across cores, and
/// every trip of a time-tiled seeded reduce would write the SAME one-stick accum (the `RedStick`
/// scale is stride-exempt in `rewrite_op_for_time_tile`) — the #50 `tiled_trips_alias` alias.
/// The split is the remedy `reduce.rs` has always named, stated ONCE here for every seeded row
/// reduce in the tree (the rmsnorm means, the per-head windowed mean, and the bare-reduce door):
///
/// * THE TILER DECIDES — the probe builds the SAME opspec the caller's own single-shot emission
///   builds (same op, rows, cols, df, division; the operand names and offsets cannot move the
///   tiler's answer) and reads its typed time-tile answer ([`DividedSticks`] — trips that
///   divide the reduced dim's own stick count, proven inside the tiler's divisor search) and
///   the reduced axis's core split. One trip, or a [`ReduceDivision::ReducedAxis`] reduce whose
///   template rings the cores' partials itself, returns `Ok(None)` and the caller emits its
///   single descriptor UNCHANGED — byte-identical for every reduce that fits, which is every
///   shipped bundle.
/// * THE SPLIT: `time` SINGLE-SHOT seeded reduces, each over one column slice of the data at
///   `col_of`'s whole-block shift of the op's own slab (the fp8 amax-partial precedent). The
///   tiler divided the reduced dim's PADDED stick count, so every slice but the last is a
///   whole-stick run at the full per-trip width, and a sub-stick width's tail pad rides the
///   LAST slice as its raw remainder — masked by the reduce's own coordinate mask, the same law
///   the single-shot padded reduce lives by. Slice 0 seeds the CALLER's accum
///   (attn's bmax→run_m law: no copy op for the only-ever-first slot); slices 1..time each land
///   in their OWN `[rows, stick]` synth under the reduce's place
///   ([`crate::place::SynthRole::ReducePartial`]), so no two reduces share an output byte — the
///   alias is unrepresentable, not avoided. Each slice is single-shot BY CONSTRUCTION: its
///   residency is at most the per-trip residency the tiler validated when it chose `time`.
/// * THE COMBINE, ONE PER REDUCE KIND, never per shape or model: `max` takes the maximum —
///   exactly reassociable, the same bits in any order — and every sum-class kind (sum, mean,
///   exx2) ADDS its partials: each slice's scaling const is the SAME 1/N, so the running add of
///   the partials is the single-shot result (a split sum re-associates its adds at the reduce's
///   own precision; the alternative is no lowering at all, and the card gate arbitrates the
///   numerics). Running, in place on the caller's accum, through the SAME pointwise door every
///   other combine in the tree takes.
///
/// The fp8 `quantscalepertokenfp8` partials in `emit/ktir_matmul_fp8.rs` are NOT this body: that
/// is the FUSED unseeded op, whose combine folds SCALES not amaxes (a monotone-commutation
/// proof of its own). Two op classes, two combine laws, one slice mechanics.
pub struct ReduceSplit<'a, D: KindTag, A: KindTag> {
    /// The op-name prefix the slice and combine ops take (`{op_name}_p{j}_op`, `{op_name}_c{j}_op`).
    op_name: &'a str,
    op: OpFunc,
    /// At least one row — a zero-row reduce has no output byte to combine into.
    rows: std::num::NonZeroU32,
    /// The reduced extent N — the window's LOGICAL width, not the parent's. NOT a
    /// [`crate::superdsc_opspec::StickExtent`]: the reduce family PADS a sub-stick width up to
    /// a whole stick and masks the pad lanes ([`reduce_stick_elems`] — the vendor's own
    /// `[32, 514]` max fixture), so a fitted sub-stick reduce is a legal single shot. The
    /// whole-stick law is a law OF THE SPLIT, and it lives where the split is decided: the
    /// [`ReduceSlices`] type below, minted from the tiler's own [`DividedSticks`] witness.
    cols: u32,
    df: Df,
    /// The data's PARENT handle, declared at the parent's own full `[rows, parent_cols]`
    /// extents — the stick-major nest `col_of` addresses the slices within.
    data: &'a Stk<D>,
    /// The parent's full column extent, read ONCE at the mint (u32, or the build refuses —
    /// an overflowing width is a real error, never a silent `u32::MAX` the addressing
    /// would fold into every slice corner). The body and the column-window mint read this
    /// stored value; neither re-derives it off the handle.
    parent_cols: u32,
    /// The reduce window's base column in the parent (0 for a whole buffer) — typed as the
    /// whole-stick column window it must be: a sub-stick base sits mid-plane, so no slice
    /// corner of it is a stick-major tensor of its own.
    data_col: crate::addr::ColWindow,
    /// The result handle: `[rows, one stick]` at the reduce's own df.
    accum: &'a Stk<A>,
    accum_off: DevOff,
    /// The place the partial synthetics mint under — the reduce's own place, whatever the
    /// caller holds for it.
    parent: crate::place::SynthId,
    /// The caller's OWN core division — the probe must ask the tiler the question the caller's
    /// single-shot emission asks.
    division: ReduceDivision,
}

/// ⭐ THE SPLIT'S GEOMETRY — the reduce's own facts as ONE value: the op, the row count,
/// the reduced extent, the device format, and the caller's core division. `rows` enters
/// RAW here and nowhere else — the one mint of the row count a split can state.
#[derive(Clone, Copy, Debug)]
pub struct ReduceGeometry {
    op: OpFunc,
    rows: std::num::NonZeroU32,
    cols: u32,
    df: Df,
    division: ReduceDivision,
}

impl ReduceGeometry {
    /// THE ONE MINT of the row count: a zero-row reduce has no output byte to combine
    /// into, so the raw `u32` a program states is non-zero or the build refuses here.
    pub fn new(
        op: OpFunc,
        rows: u32,
        cols: u32,
        df: Df,
        division: ReduceDivision,
    ) -> Result<Self, String> {
        Ok(Self {
            op,
            rows: std::num::NonZeroU32::new(rows)
                .ok_or_else(|| "a long reduce needs at least one row".to_string())?,
            cols,
            df,
            division,
        })
    }
}

/// The split's DATA leg — the PARENT handle and its base column in the parent, ONE value.
/// The column is minted to a whole-stick [`ColWindow`] by [`ReduceSplit::new`], against the
/// geometry's own row count and the handle's own full width, so a sub-stick base (a corner
/// that sits mid-plane) is refused at that one mint.
pub struct ReduceDataLeg<'a, D: KindTag> {
    stk: &'a Stk<D>,
    col: u32,
}

impl<'a, D: KindTag> ReduceDataLeg<'a, D> {
    /// The leg at the parent's own column 0 — every whole-buffer caller.
    pub fn whole(stk: &'a Stk<D>) -> Self {
        Self { stk, col: 0 }
    }

    /// The leg at a stated base column — a per-head window's offset in the parent.
    pub fn at_column(stk: &'a Stk<D>, col: u32) -> Self {
        Self { stk, col }
    }
}

/// The split's ACCUM leg — the result handle and its device offset, ONE value. Both facts
/// are already typed ([`Stk`], [`DevOff`]); the leg is the grouping, not a new law.
pub struct ReduceAccumLeg<'a, A: KindTag> {
    stk: &'a Stk<A>,
    off: DevOff,
}

impl<'a, A: KindTag> ReduceAccumLeg<'a, A> {
    pub fn new(stk: &'a Stk<A>, off: DevOff) -> Self {
        Self { stk, off }
    }
}

impl<'a, D: KindTag, A: KindTag> ReduceSplit<'a, D, A> {
    /// THE ONE CONSTRUCTOR: the grouped facts the caller holds, typed at the mint. The one
    /// `Err` is the data leg's column mint ([`col_window_of`] — a base column that is not a
    /// whole stick of the data's own parent); the row count's mint lives on
    /// [`ReduceGeometry::new`], so the body below cannot spell an untyped extent.
    pub fn new(
        op_name: &'a str,
        geometry: ReduceGeometry,
        data: ReduceDataLeg<'a, D>,
        accum: ReduceAccumLeg<'a, A>,
        parent: crate::place::SynthId,
    ) -> Result<Self, String> {
        let parent_cols = u32::try_from(data.stk.layout().cols).map_err(|_| {
            format!(
                "{op_name}: the data handle's width {} overflows u32 — the parent's own \
                 extent is the nest every slice corner is addressed within, so a width the \
                 address law cannot state cannot split",
                data.stk.layout().cols
            )
        })?;
        Ok(Self {
            op_name,
            op: geometry.op,
            rows: geometry.rows,
            cols: geometry.cols,
            df: geometry.df,
            data: data.stk,
            parent_cols,
            data_col: crate::addr::col_window_of(
                geometry.rows.get(),
                parent_cols,
                data.col,
                geometry.df,
            )
            .map_err(|e| format!("{op_name}: {e}"))?,
            accum: accum.stk,
            accum_off: accum.off,
            parent,
            division: geometry.division,
        })
    }
}

/// ⭐ THE SLICES of a split long reduce. Minted only from the tiler's own typed answer
/// ([`DividedSticks`] — trips that divide the stick count of the dim the tiler tiled, proven
/// inside `time_tile_for_lx`'s divisor search, superdsc_opspec.rs), so the TimeTile invariant
/// ("every slice is a whole-stick run of every row") is the TYPE's law and no divisibility is
/// ever re-checked here.
///
/// The sticks the tiler divided are the reduced dim's PADDED extent (`reduce_dims_kind` states
/// the "out" dim at [`reduce_stick_elems`]'s pad-up), and a sub-stick reduced width pads its
/// tail into the LAST slice: every slice but the last is a whole-stick run at the full slice
/// width, and the last slice carries the RAW remainder, whose own pad lanes are masked by the
/// reduce's own coordinate mask — the same [`reduce_coordinate_mask`] law the single-shot
/// padded reduce lives by, stated per slice because each slice IS an ordinary reduce at its
/// own width. No width is refused: the split is the LOWERING, and the masked tail is
/// numerically inert in the combine (the mask word is the reduce's identity).
struct ReduceSlices {
    time: u32,
    slice_cols: u32,
    last_cols: u32,
    /// The PARENT reduce's logical extent — the width every slice's scaling const divides by.
    whole_cols: u32,
}

impl ReduceSlices {
    /// The slices of `cols` under the tiler's own divided sticks. The raw width always reaches
    /// into the last slice (`padded < cols + stick`, and one slice is at least a whole stick),
    /// so the remainder below is at least one element and at most one slice.
    fn of(divided: crate::superdsc_opspec::DividedSticks, cols: u32, stick: u32) -> ReduceSlices {
        let time = divided.trips();
        let slice_cols = divided.sticks_per_trip() * stick;
        ReduceSlices {
            time,
            slice_cols,
            last_cols: cols - (time - 1) * slice_cols,
            whole_cols: cols,
        }
    }

    /// Slice `j`'s raw element width — the full whole-stick run, or the last slice's remainder.
    fn cols_of(&self, j: u32) -> u32 {
        if j + 1 == self.time {
            self.last_cols
        } else {
            self.slice_cols
        }
    }

    /// Slice `j`'s SCALING extent — the parent's, which the slices were minted from.
    /// INFALLIBLE by this type's own construction law: every slice's width (whole-stick runs
    /// of `cols`' padded sticks, the last one its raw remainder) is at most `whole_cols`, so
    /// no slice can state a scaling extent smaller than the width it sweeps. This is the
    /// slice's ONLY mint of a [`ScalingExtent`] — the fact the split already knows, stated
    /// where it is known, never re-derived or re-checked by the caller.
    fn scaling_of(&self, _j: u32) -> ScalingExtent {
        ScalingExtent {
            cols: self.whole_cols,
        }
    }
}

/// ⭐ THE PROBE-AND-SPLIT BODY. `Ok(None)` = the reduce fits (or the cores split the reduced
/// axis): the caller emits its own single descriptor unchanged. `Ok(Some(ops))` = the split —
/// the caller extends with these INSTEAD of its single-shot reduce. Every `Err` PROPAGATES:
/// the probe states the caller's own single-shot opspec (the same op, rows, cols, df and
/// division, its windows the caller's own extents against the caller's own handles), so an
/// `Err` here is the same fact the caller's own single-shot builder refuses — stated once,
/// here, with this body's op name. Swallowing it instead would turn a past-the-budget reduce
/// into a silently-unsplit wrong program, which is the one thing this body exists to make
/// impossible.
pub fn assemble_reduce_split<T: crate::collective::Tp, D: KindTag, A: KindTag>(
    s: ReduceSplit<'_, D, A>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Option<Vec<EmittedOp<T>>>, crate::superdsc_error::SuperDscError> {
    let rows = s.rows.get();
    let rows_t = crate::sdsc_abstract::RowCount::of_token_rows(crate::extent::Extent::lit(rows));
    // The parent's full column extent, read off the handle — the nest every slice corner is
    // addressed within, the one law the caller cannot restate differently.
    let probe_data = win_reduce_data(
        layout,
        s.data,
        s.data_col.dev(),
        rows_t,
        crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(s.cols)),
        s.df,
        &format!("{}: the long-reduce probe's data window", s.op_name),
    )
    .map_err(crate::superdsc_error::SuperDscError)?;
    let probe_accum = win_reduce_accum(
        layout,
        s.accum,
        s.accum_off,
        rows_t,
        s.df,
        &format!("{}: the long-reduce probe's accum window", s.op_name),
    )
    .map_err(crate::superdsc_error::SuperDscError)?;
    let probe = reduce_opspec_off_divided(ReduceOffSpec {
        op: s.op,
        rows,
        cols: s.cols,
        data: probe_data,
        accum: probe_accum,
        df: s.df,
        division: s.division,
        scaling: ScalingExtent::whole(s.cols),
    })
    .map_err(|e| crate::superdsc_error::SuperDscError(format!("{}: {e}", s.op_name)))?;
    if probe.iter.split_of(crate::wire::Dim::Out) > 1 {
        return Ok(None);
    }
    // The tiler's own typed answer: `None` is one trip (the reduce fits — the caller's single
    // shot), `Some` is trips that divide the reduced dim's stick count by the search's own law.
    let Some(divided) = probe.time_divided() else {
        return Ok(None);
    };
    let stick = s.df.elems_per_stick();
    let slices = ReduceSlices::of(divided, s.cols, stick);
    let time = slices.time;
    // The partials: `time - 1` synthetics under the reduce's own place, one stick per row each,
    // so no two slice reduces share an output byte. Slice 0 seeds the CALLER's accum.
    use crate::place::SynthRole as R;
    let partial_ids: Vec<crate::place::SynthId> = (1..time)
        .map(|j| s.parent.synth(R::ReducePartial(j)))
        .collect();
    let partial_names: Vec<String> = partial_ids
        .iter()
        .map(|id| crate::placement::syn(layout, *id))
        .collect();
    if let Some(l) = layout {
        for id in &partial_ids {
            l.synth(*id, &[rows, stick]);
        }
    }
    let partials: Vec<Stk<A>> = partial_names
        .iter()
        .map(|n| partial_accum_handle(n, rows, stick, s.df))
        .collect::<Result<_, _>>()
        .map_err(crate::superdsc_error::SuperDscError)?;
    let mut ops: Vec<EmittedOp<T>> = Vec::new();
    for j in 0..time {
        let slice_cols = slices.cols_of(j);
        let corner = crate::addr::col_of(
            rows,
            s.parent_cols,
            s.data_col.column() + j * slices.slice_cols,
            s.df,
        );
        let op_name = format!("{}_p{j}_op", s.op_name);
        let data_win = win_reduce_data(
            layout,
            s.data,
            corner,
            rows_t,
            crate::sdsc_abstract::BlockCols::of_feature_cols(crate::extent::Extent::lit(
                slice_cols,
            )),
            s.df,
            &format!("{op_name}: the slice's data window"),
        )
        .map_err(crate::superdsc_error::SuperDscError)?;
        let accum_win = if j == 0 {
            win_reduce_accum(
                layout,
                s.accum,
                s.accum_off,
                rows_t,
                s.df,
                &format!("{op_name}: the slice's accum window (the caller's own)"),
            )
            .map_err(crate::superdsc_error::SuperDscError)?
        } else {
            let p = &partials[(j - 1) as usize];
            win_reduce_accum(
                layout,
                p,
                DevOff::ZERO,
                rows_t,
                s.df,
                &format!("{op_name}: the slice's accum window (its own partial)"),
            )
            .map_err(crate::superdsc_error::SuperDscError)?
        };
        // The slice's own geometry (`cols` = the slice's width, its pad lanes masked) with the
        // WHOLE reduce's scaling extent — the partials must add to the single-shot result.
        let spec = reduce_opspec_off_divided(ReduceOffSpec {
            op: s.op,
            rows,
            cols: slice_cols,
            data: data_win,
            accum: accum_win,
            df: s.df,
            division: ReduceDivision::Rows,
            scaling: slices.scaling_of(j),
        })
        .map_err(crate::superdsc_error::SuperDscError)?;
        let folds = SdscFoldSet::new(spec.iter.cores_used());
        ops.push(crate::emit::emit_sdsc_tiled(
            &op_name,
            &spec,
            &folds,
            sym_id_base,
            layout,
        )?);
    }
    // THE COMBINE, one per reduce kind: accum = accum ∘ partial_j, running, in place on the
    // caller's accum, through the same pointwise door every other combine takes. The width is
    // the accum handle's own declared stick — one law, read once. fp16 rides the shipped offset
    // door; every other df rides the SAME one builder that door wraps
    // (`pointwise_broadcast_opspec_df`), stated at the reduce's own df — an fp32 accum is 32
    // lanes wide, a width the fp16-stick door cannot even spell (and an fp16 add over fp32
    // lanes would mis-read every value).
    let combine_cols = crate::sdsc_abstract::BlockCols::of_feature_cols(
        crate::extent::Extent::lit(u32::try_from(s.accum.layout().cols).unwrap_or(stick)),
    );
    let combine = combine_op_func_of(s.op);
    for (i, p) in partials.iter().enumerate() {
        let op_name = format!("{}_c{}_op", s.op_name, i + 1);
        if matches!(s.df, Df::Fp16) {
            ops.push(crate::emit::assemble_pointwise_broadcast_off(
                &op_name,
                combine,
                rows_t,
                combine_cols,
                &[
                    crate::emit::In::sliced(s.accum, s.accum_off).ew(),
                    crate::emit::In::full(p).ew(),
                ],
                s.accum,
                s.accum_off,
                sym_id_base,
                layout,
            )?);
        } else {
            let mut op = crate::emit::pointwise_broadcast_opspec_df(
                op_func_from_str(combine),
                crate::extent::Extent::lit(rows),
                crate::extent::Extent::lit(stick),
                &[
                    crate::emit::In::sliced(s.accum, s.accum_off).ew(),
                    crate::emit::In::full(p).ew(),
                ],
                s.accum.name(),
                crate::addr::OutCorner::At(s.accum_off),
                A::kind() == StickKind::Flat,
                s.df,
                layout,
                crate::work::EwDivision::Law,
            )
            .map_err(|e| crate::superdsc_error::SuperDscError(format!("{op_name}: {e}")))?;
            crate::emit::apply_lx_residency(&mut op, layout)?;
            let folds = SdscFoldSet::new(op.iter.cores_used());
            ops.push(crate::emit::emit_sdsc_tiled(
                &op_name,
                &op,
                &folds,
                sym_id_base,
                layout,
            )?);
        }
    }
    Ok(Some(ops))
}

/// The COMBINE op of a reduce kind — ONE table, stated per kind, never per shape: `max` is
/// exactly reassociable so the partials take their maximum; every sum-class kind adds (each
/// slice carries the same scaling const, so the running add is the single-shot result).
fn combine_op_func_of(op: OpFunc) -> &'static str {
    match op {
        OpFunc::Max => "maximum",
        _ => "add",
    }
}

/// A reduce ACCUM handle at the buffer's TRUE device shape — the accum's own kind and df,
/// `[rows, one stick]` ([`win_reduce_accum`]'s own contract: the seeded convention writes one
/// stick per row whatever the trip, and the placement reserves exactly that through
/// `row_footprint_bytes`). Minted for a long-reduce partial's synthetic name AND for a door's
/// reduce-output buffer alike — one law, one mint. A `Kernel` accum is not a seeded reduce's
/// and is refused by name rather than re-tagged.
pub(crate) fn partial_accum_handle<A: KindTag>(
    name: &str,
    rows: u32,
    stick: u32,
    df: Df,
) -> Result<Stk<A>, String> {
    let layout = match A::kind() {
        StickKind::RowBlocked => {
            crate::sdsc_abstract::StickLayout::row_blocked_df(rows as usize, stick as usize, df)
        }
        StickKind::Flat => {
            crate::sdsc_abstract::StickLayout::flat_df(rows as usize, stick as usize, df)
        }
        other => {
            return Err(format!(
                "{name}: a long-reduce partial is a row-blocked or flat one-stick-per-row \
                 buffer, not a {other:?} tensor — the partial carries the accum's own kind"
            ));
        }
    };
    Stk::new(name, layout).map_err(|e| {
        format!(
            "{name}: a long-reduce partial handle at the accum's own kind: {:?}",
            e
        )
    })
}

/// A reduce DOOR's DATA handle — the buffer's TRUE device shape: the stick-padded width
/// ([`reduce_stick_elems`], the same pad-up the single-shot descriptor's iteration domain
/// states, and the same whole sticks the placement reserves through `row_footprint_bytes`),
/// at the door's own kind and df. The probe's data window is `rows × padded` — minting the
/// handle at the logical `cols` would under-declare the very sweep the descriptor bills.
pub(crate) fn reduce_data_handle<D: KindTag>(
    name: &str,
    rows: u32,
    cols: u32,
    df: Df,
) -> Result<Stk<D>, String> {
    let padded = reduce_stick_elems(cols, df)?;
    let layout = match D::kind() {
        StickKind::RowBlocked => {
            crate::sdsc_abstract::StickLayout::row_blocked_df(rows as usize, padded as usize, df)
        }
        StickKind::Flat => {
            crate::sdsc_abstract::StickLayout::flat_df(rows as usize, padded as usize, df)
        }
        other => {
            return Err(format!(
                "{name}: a reduce door's data operand is a row-blocked or flat activation, \
                 not a {other:?} tensor — the kind the single shot states is the kind the \
                 probe asks its question at"
            ));
        }
    };
    Stk::new(name, layout).map_err(|e| {
        format!(
            "{name}: a reduce door's data handle at the buffer's true device shape: {:?}",
            e
        )
    })
}

#[cfg(test)]
mod long_reduce_split {
    use super::*;
    use crate::superdsc_opspec::Fp32;

    /// A handle for the tests: a row-blocked `[rows, cols]` data parent and a `[rows, stick]`
    /// accum, over plain names (no layout — the mints' no-authority bound is the handle's own
    /// declared shape, the same absence every unit test of this family runs under).
    fn handles(
        rows: u32,
        cols: u32,
    ) -> (
        Stk<crate::sdsc_abstract::RowBlockedTag>,
        Stk<crate::sdsc_abstract::RowBlockedTag>,
    ) {
        let data = Stk::new(
            "w",
            crate::sdsc_abstract::StickLayout::row_blocked(rows as usize, cols as usize),
        )
        .expect("the data handle mints");
        let stick = <Fp16 as DataFormat>::ELEMS_PER_STICK;
        let accum = Stk::new(
            "j",
            crate::sdsc_abstract::StickLayout::row_blocked(rows as usize, stick as usize),
        )
        .expect("the accum handle mints");
        (data, accum)
    }

    /// ⭐ THE SHAPE THAT USED TO REFUSE NOW SPLITS: the gemma-4 argmax max32 geometry (fp32,
    /// one row, 524288 wide) billed past the usable LX, the tiler answered time=2, and the
    /// emission refused "not in the partials form". The ONE split body lowers it: `time`
    /// single-shot slice reduces — slice 0 into the caller's own accum, the rest into their
    /// own partial synthetics — then `time - 1` running `maximum` combines into the accum.
    #[test]
    fn the_past_the_budget_max_splits_into_single_shot_slices_and_combines() {
        let data = Stk::<crate::sdsc_abstract::FlatTag>::new(
            "w",
            crate::sdsc_abstract::StickLayout::flat_df(1, 524_288, Df::Fp32),
        )
        .expect("the fp32 flat data handle mints");
        let accum = Stk::<crate::sdsc_abstract::FlatTag>::new(
            "j",
            crate::sdsc_abstract::StickLayout::flat_df(
                1,
                <Fp32 as DataFormat>::ELEMS_PER_STICK as usize,
                Df::Fp32,
            ),
        )
        .expect("the fp32 flat accum handle mints");
        let split = assemble_reduce_split::<crate::collective::TpWorld<1>, _, _>(
            ReduceSplit::new(
                "max32",
                ReduceGeometry::new(OpFunc::Max, 1, 524_288, Df::Fp32, ReduceDivision::Rows)
                    .expect("the split's geometry mints"),
                ReduceDataLeg::whole(&data),
                ReduceAccumLeg::new(&accum, DevOff::ZERO),
                crate::place::SynthId::Act(1),
            )
            .expect("the split request mints"),
            &mut 0i64,
            None,
        )
        .expect("the split body runs")
        .expect("the past-the-budget row genuinely splits");
        // time=2: two slice reduces + one combine.
        assert_eq!(split.len(), 2 + 1, "two slices and their combine");
    }

    /// ⭐ A REDUCE THAT FITS IS NOT SPLIT — the single-trip row returns `Ok(None)` and the
    /// caller emits its own single descriptor, byte-identical. (The residency of one 4096-wide
    /// fp16 row is 8 KiB against the 1,677,721-B budget.)
    #[test]
    fn a_fitting_reduce_is_left_to_the_callers_single_shot() {
        let (data, accum) = handles(1, 4096);
        let split = assemble_reduce_split::<crate::collective::TpWorld<1>, _, _>(
            ReduceSplit::new(
                "sum16",
                ReduceGeometry::new(OpFunc::Sum, 1, 4096, Df::Fp16, ReduceDivision::Rows)
                    .expect("the split's geometry mints"),
                ReduceDataLeg::whole(&data),
                ReduceAccumLeg::new(&accum, DevOff::ZERO),
                crate::place::SynthId::Act(1),
            )
            .expect("the split request mints"),
            &mut 0i64,
            None,
        )
        .expect("the split body runs");
        assert!(
            split.is_none(),
            "a fitting reduce is the caller's own single shot"
        );
    }

    /// The op's one `dscs_` entry, keyed by its emitted name — where the DSC-level fields live.
    fn dsc(e: &EmittedOp<crate::collective::TpWorld<1>>, name: &str) -> serde_json::Value {
        serde_json::to_value(&e.op).unwrap()["dscs_"][0][name].clone()
    }

    /// ⭐ A SUB-STICK REDUCED WIDTH SPLITS TOO, and the split is the LOWERING the old refusal
    /// never owed: the tiler divided the PADDED stick count (16,384 sticks of 64), so the 31
    /// pad lanes ride the LAST slice as its raw remainder, masked by the reduce's own
    /// coordinate mask — the same law the single-shot padded reduce lives by. And EVERY slice
    /// carries the WHOLE reduce's 1/N scaling const (`ReduceOffSpec::scaling`), the fact
    /// that makes the running add of the partials the single-shot mean: a slice-local 1/cols
    /// would add to `time` × it.
    ///
    /// (fp16, one row, 1,048,545 wide — 31 lanes past the stick-aligned 1,048,576; full-width
    /// residency 2,097,280 B bills past the 1,677,721-B budget, and half of it fits, so the
    /// tiler answers time=2.)
    #[test]
    fn a_sub_stick_width_splits_with_its_pad_masked_on_the_last_slice() {
        let cols = 1_048_545u32;
        // The data handle declares the caller's PADDED extent (the stick-granular buffer the
        // allocator hands out) — the same contract every caller of the win mints states, and
        // the mint's own bound.
        let data = Stk::<crate::sdsc_abstract::FlatTag>::new(
            "w",
            crate::sdsc_abstract::StickLayout::flat_df(1, 1_048_576, Df::Fp16),
        )
        .expect("the fp16 flat data handle mints");
        let accum = Stk::<crate::sdsc_abstract::FlatTag>::new(
            "j",
            crate::sdsc_abstract::StickLayout::flat_df(
                1,
                <Fp16 as DataFormat>::ELEMS_PER_STICK as usize,
                Df::Fp16,
            ),
        )
        .expect("the fp16 flat accum handle mints");
        let split = assemble_reduce_split::<crate::collective::TpWorld<1>, _, _>(
            ReduceSplit::new(
                "mean16",
                ReduceGeometry::new(OpFunc::Mean, 1, cols, Df::Fp16, ReduceDivision::Rows)
                    .expect("the split's geometry mints"),
                ReduceDataLeg::whole(&data),
                ReduceAccumLeg::new(&accum, DevOff::ZERO),
                crate::place::SynthId::Act(1),
            )
            .expect("the split request mints"),
            &mut 0i64,
            None,
        )
        .expect("the split body runs")
        .expect("the past-the-budget row genuinely splits");
        // time=2: two slice reduces + one combine.
        assert_eq!(split.len(), 2 + 1, "two slices and their combine");
        let d0 = dsc(&split[0], "mean16_p0_op");
        let d1 = dsc(&split[1], "mean16_p1_op");
        // Both slices walk their own padded extent (524,288 = 8,192 sticks)...
        assert_eq!(
            d0["N_"]["out_"].as_u64(),
            Some(524_288),
            "slice 0's padded out"
        );
        assert_eq!(
            d1["N_"]["out_"].as_u64(),
            Some(524_288),
            "slice 1's padded out"
        );
        // ...but only the LAST slice masks: its raw remainder is 524,257, 31 lanes short.
        assert_eq!(
            d0["coordinateMasking_"].to_string(),
            "{}",
            "slice 0 is stick-aligned"
        );
        assert_eq!(
            d1["coordinateMasking_"].to_string(),
            r#"{"out":[[524257,31]]}"#,
            "the tail pad rides the last slice, masked"
        );
        // Every slice's scaling const is the SAME whole-reduce 1/N — never its own slice width.
        assert_eq!(
            d0["constantInfo_"]["0"]["name_"], "scaling_factor",
            "the mean's scaling const"
        );
        assert_eq!(
            d0["constantInfo_"]["0"], d1["constantInfo_"]["0"],
            "both slices carry the WHOLE reduce's 1/N, so the partials add to the single-shot mean"
        );
        // ...and that shared const IS the whole-row mean's divisor, at the program's own
        // precision (the SEN169 fp16 word `reduce_op_info` encodes): 1/1,048,545, NEVER the
        // slice-local 1/524,288. A slice-local divisor is the numerics bug the split's
        // binding order caught — each partial would be a mean of its own half-width and the
        // running add would land at `time` × the true mean. With the SAME 1/N on every slice
        // and an `add` combine, the two partial means sum to the whole-row mean (re-associated
        // at fp16; the card gate arbitrates the numerics).
        let whole = (sen169_bits(1.0f32 / cols as f32) as u32).to_string();
        let slice_local = (sen169_bits(1.0f32 / 524_288f32) as u32).to_string();
        assert_ne!(
            whole, slice_local,
            "the fixture's two candidate divisors must differ, or the pin is vacuous"
        );
        for (d, which) in [(&d0, "slice 0"), (&d1, "slice 1")] {
            assert_eq!(
                d["constantInfo_"]["0"]["data_"]["data_"]["[0, 0, 0]"][0],
                whole.as_str(),
                "{which}'s scaling const is the WHOLE reduce's 1/N at the program's precision"
            );
        }
        // The combine is the sum-class law: an `add`, running, in place on the caller's accum.
        let c = dsc(&split[2], "mean16_c1_op");
        assert_eq!(
            c["computeOp_"][0]["opFuncName"], "add",
            "the mean's combine"
        );
    }
}

/// ⭐ THE DDL ARITY IS A CONSTRUCTION FACT: `OpSpec::new` refuses an operand list its op function's
/// template cannot bind, and every descriptor that reaches `emit_sdsc` lists the count the template
/// binds — so there is no emit-time arity arm left to reach.
#[cfg(test)]
mod the_arity_is_checked_where_the_op_is_built {
    use crate::superdsc_opspec::{
        Allocation, AnyTensorArg, CoreBudget, ItDim, OpFunc, OpSpec, Role, Scale, SdscFoldSet,
        TensorArg, WorkPlan,
    };

    fn plan() -> WorkPlan {
        let dims = [
            ItDim {
                dim: crate::wire::Dim::Mb,
                size: crate::extent::Extent::lit(4),
                is_reduction: false,
                is_stick: false,
                df: crate::superdsc_opspec::Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::Out,
                size: crate::extent::Extent::lit(64),
                is_reduction: true,
                is_stick: true,
                df: crate::superdsc_opspec::Df::Fp16,
            },
        ];
        WorkPlan::divide(&dims, CoreBudget::whole(), |_, _| {
            crate::work_split::Splits::NONE
        })
        .expect("a two-dim plan divides")
    }

    fn arg(p: &WorkPlan, is_input: bool, name: &str, out: Scale) -> AnyTensorArg {
        AnyTensorArg::R2(
            TensorArg::<2>::new(
                is_input,
                name.to_string(),
                Role::Output,
                [Scale::Active, out],
                p.iter_syms(["mb", "out"]),
                ["mb", "out"],
                "out",
                Allocation::Hbm,
            )
            .expect("a [mb, out] arg"),
        )
    }

    fn build(op: OpFunc, inputs: usize) -> Result<OpSpec, crate::superdsc_error::SuperDscError> {
        let p = plan();
        let ins = (0..inputs)
            .map(|i| arg(&p, true, &format!("in{i}"), Scale::Active))
            .collect();
        let out = arg(&p, false, "acc", Scale::RedStick);
        OpSpec::new(op, p, ins, out)
    }

    fn input_refs(op: &OpSpec) -> usize {
        let folds = SdscFoldSet::new(op.iter.cores_used());
        let e = crate::emit::emit_sdsc("arity_o1", op, &folds, None).expect("emits");
        let j = serde_json::to_value(&e).expect("serializes");
        j["dscs_"][0]["arity_o1"]["computeOp_"][0]["inputLabeledDs"]
            .as_array()
            .expect("an input list")
            .len()
    }

    /// The match, on both rows of the table that bind a fixed arity through a reduce: the fused
    /// per-token scale binds ONE (its accumulator is template-internal), and the descriptor lists one.
    #[test]
    fn a_one_input_fused_reduce_builds_and_lists_one_input() {
        let op = build(OpFunc::QuantScalePerTokenFp8, 1).expect("one operand is the bind");
        assert!(!op.accum_is_input(), "the accumulator is template-internal");
        assert_eq!(input_refs(&op), 1);
    }

    /// The neighbour with NO fixed row: a seeded `sum` lists its accumulator as its second input,
    /// the `summeanmaxexx2.ddl` bind — unchanged by the move.
    #[test]
    fn a_seeded_reduce_lists_its_accumulator_as_an_input() {
        let op = build(OpFunc::Sum, 1).expect("a seeded sum builds");
        assert!(op.accum_is_input());
        assert_eq!(input_refs(&op), 2);
    }

    /// Near-miss: one operand too many for the one-input bind is refused AT CONSTRUCTION, naming the
    /// template's count — before any descriptor exists.
    #[test]
    fn one_operand_too_many_refuses_at_construction() {
        let e =
            build(OpFunc::QuantScalePerTokenFp8, 2).expect_err("two operands, a one-input bind");
        assert!(e.0.contains("binds exactly 1"), "names the bind: {}", e.0);
    }

    /// Near-miss: the same table row refuses an operand list with no input at all.
    #[test]
    fn no_operand_refuses_at_construction() {
        let e = build(OpFunc::QuantScalePerTokenFp8, 0).expect_err("no input, a one-input bind");
        assert!(e.0.contains("binds exactly 1"), "names the bind: {}", e.0);
    }

    /// Near-miss: a seeded `sum` with a SECOND data operand — the count rule this replaced decided
    /// "accumulator is an input" from `inputs.len() == 1`, so two operands silently made it not one.
    /// The row decides it now, and two data operands plus the accumulator are three, not the
    /// template's two.
    #[test]
    fn a_seeded_reduce_with_two_data_operands_refuses_at_construction() {
        let e = build(OpFunc::Sum, 2).expect_err("two data operands, a two-input bind");
        assert!(e.0.contains("binds exactly 2"), "names the bind: {}", e.0);
        assert!(
            e.0.contains("+ the accumulator"),
            "counts the accumulator: {}",
            e.0
        );
    }

    /// The table, row by row: every seeded reduce lists its accumulator, every internal-state
    /// reduction does not, and a non-reduction is not a reduction.
    #[test]
    fn each_op_func_states_how_its_template_binds_the_accumulator() {
        use crate::superdsc_opspec::ReductionBinding as B;
        for op in [OpFunc::Sum, OpFunc::Max, OpFunc::Mean, OpFunc::Exx2] {
            assert_eq!(op.reduction_binding(), B::Seeded, "{op:?}");
            assert_eq!(op.ddl_input_arity(), Some(2), "{op:?}: data + accumulator");
        }
        for op in [
            OpFunc::Matmul,
            OpFunc::BatchMatmul,
            OpFunc::QuantScalePerTokenFp8,
            OpFunc::TopKIndex,
            OpFunc::TopKValue,
        ] {
            assert_eq!(op.reduction_binding(), B::Internal, "{op:?}");
            assert!(!op.reduction_binding().accum_is_input(), "{op:?}");
        }
        assert!(!OpFunc::Add.reduction_binding().is_reduction());
    }

    /// An attached operand is a tensor, never a bound input: a fused epilogue's addend sits past the
    /// inputs `OpSpec::new` checked, so the descriptor's `inputLabeledDs` is the same list before
    /// and after, and the addend appears only in the SECOND computeOp_ entry.
    #[test]
    fn an_attached_epilogue_moves_no_bound_input() {
        use crate::superdsc_opspec::{EpilogueOpFunc, EpilogueSpec, EpilogueSpecs};
        let ins = |op: &OpSpec| -> serde_json::Value {
            let folds = SdscFoldSet::new(op.iter.cores_used());
            let e = crate::emit::emit_sdsc("epi_o1", op, &folds, None).expect("emits");
            serde_json::to_value(&e).expect("serializes")["dscs_"][0]["epi_o1"]["computeOp_"]
                .clone()
        };
        let mut op =
            crate::ir::bridge::tiled_op_sdsc_op::matmul_opspec(1, 64, 64, 1, "a", "w", "o")
                .expect("a legal matmul");
        let before = ins(&op)[0]["inputLabeledDs"].clone();
        let bound = op.bound_inputs();
        op.attach_fused_epilogue(EpilogueSpecs {
            one: EpilogueSpec {
                operand_name: "bias".to_string(),
                offset_elems: 0,
                op_func: EpilogueOpFunc::StridedAdd,
                broadcast_dims: &[],
                broadcast_batch: false,
            },
        });
        let after = ins(&op);
        assert_eq!(
            op.bound_inputs(),
            bound,
            "the bound inputs are fixed at construction"
        );
        assert_eq!(
            after[0]["inputLabeledDs"], before,
            "the matmul's own inputs do not move"
        );
        assert_eq!(
            after[1]["inputLabeledDs"],
            serde_json::json!(["Tensor3-idx3", "Tensor2-idx2"]),
            "the addend is the epilogue's, read with the slid output"
        );
    }

    /// Near-miss on a non-reduction row: `clip` binds one input; two refuse.
    #[test]
    fn a_two_input_clip_refuses_at_construction() {
        let p = plan();
        let ins = vec![
            arg(&p, true, "a", Scale::Active),
            arg(&p, true, "b", Scale::Active),
        ];
        let out = arg(&p, false, "o", Scale::Active);
        let e = OpSpec::new(OpFunc::Clip, p, ins, out).expect_err("clip binds one");
        assert!(e.0.contains("binds exactly 1"), "names the bind: {}", e.0);
    }
}
