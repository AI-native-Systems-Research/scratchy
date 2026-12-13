//! Bridge 3 (`TiledOp -> SdscOp`), RmsNorm composite decomposition.
//!
//! The torch-spyre formula (`torch_spyre/_inductor/decompositions.py:999`, `spyre_rms_norm`):
//!
//! ```python
//! mean = torch.mean(input * input, dim=-1, keepdim=True)
//! rsqrt_inp = torch.rsqrt(mean + eps)
//! output = input * rsqrt_inp
//! if weight is not None:
//!     output = output * weight
//! ```
//!
//! ONE formula, unconditional on row count and on the gain — torch-spyre's decomposition has no
//! `m==1` vs `m>1` branch and no gained vs unit-gain branch; the same expression is lowered by
//! Inductor for any shape, and `weight is None` only drops the last multiply. [`assemble_rmsnorm`]
//! is that one decomposition, for every row count and every [`NormForm`].
//!
//! The HEAD is fused one step past the vendor's own RMS shape where `rinv` can live in LX.
//! torch-spyre lowers `mean(x·x)` as TWO elementary ops (`x·x` pointwise, then `mean` reduce) —
//! but their LAYER-norm decomposition (decompositions.py:1020, `spyre_layer_norm`) proves the
//! device's own fused head: ONE `exx2` reduce squares and accumulates in a single SFP_FMA inside
//! the reduce, so the [rows,cols] x² intermediate never touches HBM at all. The chain borrows that
//! head for RMS in the vendor's own production configuration (`useZeroMean` = 0 — the plain op
//! both moments are computed in, E[x] simply unread). See [`OpFunc::Exx2`]'s doc for the full wire
//! contract, and [`assemble_rmsnorm`] for where `rinv` lives.
//!
//! [`OpFunc::Exx2`]: crate::superdsc_opspec::OpFunc::Exx2

use super::reduce::{
    ReduceAccumLeg, ReduceDataLeg, ReduceDivision, ReduceGeometry, ReduceSplit,
    assemble_reduce_seeded, assemble_reduce_split,
};
use crate::emit::{EmittedOp, In, op_func_from_str, pw1, pw2, rb};
use crate::extent::Extent;
use crate::placement::BundleLayout;
use crate::sdsc_abstract::{BlockCols, Lanes, RowCount};
use crate::superdsc_opspec::{DataFormat, Df, Fp16};

/// A gain row's convention: `Scale` multiplies the normalised rows by the stored gamma;
/// `OnePlus` by `gamma + 1`, `ones` the bound `[1, stick]` constant holding 1.0 that ONE `add`
/// reads — the formula the spliced program states (`rmsnorm_oneplus_fwd`'s
/// `w = load + GAIN_OFFSET`), never the algebraic `xn + xn·w` rewrite.
#[derive(Clone, Copy)]
pub enum GainConvention<'a> {
    Scale,
    OnePlus { ones: &'a str },
}

/// A norm's gain: the stored `[1, cols]` gamma row, under its convention.
#[derive(Clone, Copy)]
pub struct Gain<'a> {
    pub gamma: &'a str,
    pub convention: GainConvention<'a>,
}

/// What a norm multiplies its normalised rows by: nothing (`Unit` — the normalising multiply
/// writes the output), or a [`Gain`] ([`assemble_gain`], the norm's last step).
#[derive(Clone, Copy)]
pub enum NormForm<'a> {
    Unit,
    Gained(Gain<'a>),
}

/// ONE rmsnorm as its door states it: `x[rows, cols]` normalised into `out_id`'s `[rows, cols]`,
/// `eps_const` the bound `[1, stick]` epsilon, in its [`NormForm`]. `prefix` names its ops.
pub struct RmsNorm<'a> {
    pub prefix: &'a str,
    /// The norm's token rows.
    pub rows_e: Extent,
    /// The norm's feature width.
    pub cols_e: Extent,
    pub x: &'a str,
    pub out_id: crate::place::SynthId,
    pub eps_const: &'a str,
    pub form: NormForm<'a>,
}

/// Assemble torch-spyre's `spyre_rms_norm` decomposition for one [`RmsNorm`] — ONE chain for every
/// row count and every form:
///
/// 1. `E[x²]`, the reduce over `x`;
/// 2. `+ eps` (the `+ eps` inside `torch.rsqrt`);
/// 3. `rinv = rsqrt(E[x²] + eps)` — ONE native `rsqrt`, not sqrt+reciprocal;
/// 4. the normalised rows `x · rinv` (`rinv` per row, out-broadcast over the columns) — the
///    output in the unit form, else `Xn`, which only the gain reads;
/// 5. in the gained form, the gain ([`assemble_gain`]).
///
/// ⭐ WHERE `rinv` LIVES DECIDES HOW STEPS 1-4 READ, AND IT IS THE PIN'S CLAIM, MADE ONCE, HERE.
/// The fused head (`exx2`, the vendor's LAYER-norm reduce) writes `E[x²]` at element 8 of its moment
/// pair, a SUB-STICK lane, and a sub-stick read survives the compile chain only on the LX path: on
/// HBM the +16 B is floored away twice over (the L3 EBR is stick-granular, and the reader's 2bsplat
/// then reads the landing stick at imm 0, i.e. element 0 = rsqrt(E[x]+eps) ≈ 316 — a saturated
/// constant that once turned every card run into byte-identical garbage with a GREEN bake). An LX
/// allocate is byte-granular end-to-end (lbrInit_ in bytes → lxlu register → LDSTU address), so
/// writer-at-pin / reader-at-pin+16 is exactly expressible. So the fused head runs exactly when
/// `rinv`'s op-local pin is claimed ([`BundleLayout::claim_op_local`]): LX is per-core private, the
/// pin's writer is replicated across every core (each computes the whole `[rows, stick]` into its own
/// scratchpad), and the reader's own slice corner selects its rows there. Where the pin's class has
/// no slot — the window holds no `[rows, stick]` replica of that many rows, or this program already
/// holds the class — the chain reads whole sticks: `x²`, a `mean` reduce and `rinv` in HBM, the
/// vendor's `spyre_rms_norm` op for op.
///
/// `x` feeds the reduce as the residual stream it is, WRITTEN stick-major by the previous layer's
/// rank-2 pointwise, so its handle is RowBlocked: a Flat handle would force the reduce rank-3 flat,
/// which reads a stick-major `[rows, cols]` tensor scrambled at `rows > 1` and `cols > 64`.
pub fn assemble_rmsnorm<T: crate::collective::Tp>(
    norm: RmsNorm<'_>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
    lx_scope: &mut crate::placement::LxScope,
) -> Result<Vec<EmittedOp<T>>, crate::superdsc_error::SuperDscError> {
    let RmsNorm {
        prefix,
        rows_e,
        cols_e,
        x,
        out_id,
        eps_const,
        form,
    } = norm;
    let (rows, cols) = (rows_e.get(), cols_e.get());
    use crate::place::SynthRole as R;
    let stk = Fp16::ELEMS_PER_STICK; // 64 — the per-row reduce/scalar lane (one fp16 stick)
    // The op's operand SPELLINGS, rendered from the identity the layout is keyed by.
    let syn = |r: R| crate::placement::syn(layout, out_id.synth(r));
    let out_s = out_id.to_string();
    let normed_s = match form {
        NormForm::Unit => out_s.clone(),
        NormForm::Gained(_) => syn(R::Xn),
    };
    let mean_s = syn(R::Mean); // (E[x], E[x²]) or mean(x²)  [rows, stk]
    let meps_s = syn(R::Meps); // + eps                      [rows, stk]
    if let Some(l) = layout {
        l.synth(out_id.synth(R::Mean), &[rows, stk]);
        l.synth(out_id.synth(R::Meps), &[rows, stk]);
        if let NormForm::Gained(_) = form {
            l.synth(out_id.synth(R::Xn), &[rows, cols]);
        }
    }
    let x = rb(x, rows, cols);
    let normed = rb(&normed_s, rows, cols);
    let mean = rb(&mean_s, rows, stk);
    let meps = rb(&meps_s, rows, stk);
    let eps = rb(eps_const, 1, stk);
    // The norm's typed extents: `rows` is the residual stream's token rows, `cols` its feature
    // width, and the per-row mean/rsqrt scalars live in ONE-STICK-wide tensors.
    let t_rows = RowCount::of_token_rows(rows_e);
    let f_cols = BlockCols::of_feature_cols(cols_e);
    let s_cols = BlockCols::of_one_stick(Lanes::FP16);
    // The pin's one statement of its extents: `rows` one-stick rows. A norm over zero rows has no
    // row to normalise, so the row count is refused HERE, at the one mint — the reduce refuses it
    // too, over the same count.
    let pin_shape = crate::placement::OpLocalShape::rows_of_one_stick(t_rows).ok_or_else(|| {
        crate::superdsc_error::SuperDscError(format!(
            "rmsnorm {prefix}: a norm needs at least one row"
        ))
    })?;
    let mut ops: Vec<EmittedOp<T>> = Vec::new();
    match BundleLayout::claim_op_local(
        layout,
        lx_scope,
        out_id,
        crate::place::OpLocalRole::RINV,
        pin_shape,
    ) {
        Some(pin) => {
            // 1. ONE native `exx2` reduce reading `x` directly — the square happens INSIDE the
            //    reduce (SFP_FMA x·x+acc, one rounding — the vendor's own fused numerics). It writes
            //    TWO half-stick values per row: elements [0..8) = E[x] (computed and unread),
            //    elements [8..16) = E[x²]·(1/cols scale) — the vendor's own write AND read-back of
            //    the second value both sit at `stick_replicated_dim_offset_elements=8`
            //    (summeanmaxexx2.ddl:625/:192, and layernormscale_32.ddl:75 reads it there too).
            //    The 1/N rides the op's `exx2scale` const, and `useZeroMean` stays the RAW 0 — the
            //    vendor's production spelling (see OpInfo::Exx2Scale). The reduce writes those two
            //    half-sticks and no lane past them, so `mean` is Padded on its lanes.
            let (moments, mean) = crate::emit::padded::moments_into(
                &format!("rmmean_{prefix}"),
                (rows_e, cols_e),
                &x,
                mean,
                out_id,
                sym_id_base,
                layout,
            )?;
            ops.extend(moments);
            // 2. The add sweeps `mean`'s stick: lanes [0..8) compute E[x]+eps, [8..16) E[x²]+eps,
            //    and the lanes past them compute over bytes no op wrote — so `meps` is Padded over
            //    `mean`'s window, and the reader below reads only a lane inside it.
            let (eps_add, meps) = crate::emit::padded::pointwise_onto(
                &format!("rmeps_{prefix}"),
                "add",
                (t_rows, s_cols),
                (&mean, In::scalar(&eps)),
                meps,
                sym_id_base,
                layout,
            )?;
            ops.extend(eps_add);
            // 3 + 4. THE PIN, ITS WRITER AND ITS READER, AS ONE CONSTRUCTION. `rinv`'s element 8
            //    IS E[x²]'s rsqrt — the FIRST element of the exx2 output's second half-stick —
            //    read via a one-element view step into the single-stick-wide view. ⛔ NOT element
            //    1: a card run that read element 1 (the E[x] half, ≈0 for a signed activation
            //    row) multiplied the whole norm by rsqrt(E[x]+eps) — a saturated, degenerate
            //    generation. The half-stick map is the DDL's, not a guess.
            let second_moment = meps.col_at(
                &format!("rmsnorm {prefix}"),
                crate::superdsc_opspec::OpFunc::EXX2_HALF_STICK,
            )?;
            let (rsqrt_op, xn_op) = crate::emit::lx_op_local_pair(
                crate::emit::OpLocalPair {
                    pin,
                    writer: crate::emit::PinWriter {
                        op_name: format!("rmrsqrt_{prefix}"),
                        op_func: "rsqrt",
                        inputs: vec![meps.swept().ew()],
                    },
                    reader: crate::emit::PinReader {
                        op_name: format!("rmxn_{prefix}"),
                        op_func: "multiply",
                        cols: f_cols,
                        before: vec![In::full(&x).ew()],
                        pin: second_moment,
                        after: vec![],
                        out: &normed,
                    },
                },
                sym_id_base,
                layout,
            )?;
            ops.push(rsqrt_op);
            ops.push(xn_op);
        }
        None => {
            let sq16_s = syn(R::Sq16); // x²        [rows, cols]
            let rinv_s = syn(R::Rinv); // 1/√mean   [rows, stk]
            if let Some(l) = layout {
                l.synth(out_id.synth(R::Sq16), &[rows, cols]);
                l.synth(out_id.synth(R::Rinv), &[rows, stk]);
            }
            let sq16 = rb(&sq16_s, rows, cols);
            let rinv = rb(&rinv_s, rows, stk);
            // 1. x², then its mean — the vendor's two elementary ops.
            ops.push(pw2(
                &format!("rmsq_{prefix}"),
                "mul",
                t_rows,
                f_cols,
                In::full(&x),
                In::full(&x),
                &sq16,
                sym_id_base,
                layout,
            )?);
            // THE ONE PROBE-AND-SPLIT BODY owns the long form — the same body, the same question,
            // never a second spelling of the split law.
            let rmmean_op = format!("rmmean_{prefix}");
            let split = assemble_reduce_split(
                ReduceSplit::new(
                    &rmmean_op,
                    ReduceGeometry::new(
                        op_func_from_str("mean"),
                        rows,
                        cols,
                        Df::Fp16,
                        layout.map_or(ReduceDivision::Rows, BundleLayout::reduce_rows),
                    )
                    .map_err(crate::superdsc_error::SuperDscError)?,
                    ReduceDataLeg::whole(&sq16),
                    ReduceAccumLeg::new(&mean, crate::addr::DevOff::ZERO),
                    out_id,
                )
                .map_err(crate::superdsc_error::SuperDscError)?,
                sym_id_base,
                layout,
            )?;
            if let Some(split) = split {
                ops.extend(split);
            } else {
                ops.push(assemble_reduce_seeded(
                    &rmmean_op,
                    "mean",
                    rows_e,
                    cols_e,
                    &sq16,
                    &mean,
                    sym_id_base,
                    layout,
                )?);
            }
            // 2. mean + eps.
            ops.push(pw2(
                &format!("rmeps_{prefix}"),
                "add",
                t_rows,
                s_cols,
                In::full(&mean),
                In::scalar(&eps),
                &meps,
                sym_id_base,
                layout,
            )?);
            // 3. 1/√(mean + eps).
            ops.push(pw1(
                &format!("rmrsqrt_{prefix}"),
                "rsqrt",
                t_rows,
                s_cols,
                In::full(&meps),
                &rinv,
                sym_id_base,
                layout,
            )?);
            // 4. x · rinv, the whole-stick `rinv` read at its lane 0.
            ops.push(pw2(
                &format!("rmxn_{prefix}"),
                "multiply",
                t_rows,
                f_cols,
                In::full(&x),
                In::col(&rinv),
                &normed,
                sym_id_base,
                layout,
            )?);
        }
    }
    // 5. out = xn·γ — the gain, every gained norm's last step.
    if let NormForm::Gained(gain) = form {
        ops.extend(assemble_gain(
            prefix,
            (rows_e, cols_e),
            (&normed, &rb(&out_s, rows, cols)),
            out_id,
            gain,
            sym_id_base,
            layout,
        )?);
    }
    Ok(ops)
}

/// ⭐ THE GAIN — `out = xn · γ` over `[rows, cols]`, the `[1, cols]` row mb-broadcast: every gained
/// norm's last step. In the OnePlus convention ONE `add` ahead of it fills the `[1, cols]` `Gw` row
/// (keyed off `out_id`) with `γ + 1` — the stored row plus the `[1,1]`-broadcast offset, the eps
/// operand mode — and the multiply reads THAT row. The stored gamma is never rewritten. In the Scale
/// convention there is no add: the multiply reads the stored gamma.
fn assemble_gain<T: crate::collective::Tp>(
    prefix: &str,
    (rows_e, cols_e): (Extent, Extent),
    (xn, out): (
        &crate::sdsc_abstract::Stk<crate::sdsc_abstract::RowBlockedTag>,
        &crate::sdsc_abstract::Stk<crate::sdsc_abstract::RowBlockedTag>,
    ),
    out_id: crate::place::SynthId,
    Gain { gamma, convention }: Gain<'_>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, crate::superdsc_error::SuperDscError> {
    let cols = cols_e.get();
    let stk = Fp16::ELEMS_PER_STICK;
    let gamma = rb(gamma, 1, cols);
    let mut ops: Vec<EmittedOp<T>> = Vec::new();
    // The handles are hoisted OUT of the arm because `In::mb` borrows: the multiply's operand must
    // outlive the `match` that minted it.
    let gw_ones = match convention {
        GainConvention::Scale => None,
        GainConvention::OnePlus { ones } => {
            let gw_id = out_id.synth(crate::place::SynthRole::Gw);
            if let Some(l) = layout {
                l.synth(gw_id, &[1, cols]);
            }
            Some((
                rb(&crate::placement::syn(layout, gw_id), 1, cols),
                rb(ones, 1, stk),
            ))
        }
    };
    let gamma_operand = match &gw_ones {
        Some((gw, ones)) => {
            ops.push(pw2(
                &format!("rmga_{prefix}"),
                "add",
                RowCount::of_token_rows(Extent::lit(1)),
                BlockCols::of_feature_cols(cols_e),
                In::mb(&gamma),
                In::scalar(ones),
                gw,
                sym_id_base,
                layout,
            )?); // gw = γ + 1
            In::mb(gw)
        }
        None => In::mb(&gamma),
    };
    ops.push(pw2(
        &format!("rmg_{prefix}"),
        "multiply",
        RowCount::of_token_rows(rows_e),
        BlockCols::of_feature_cols(cols_e),
        In::full(xn),
        gamma_operand,
        out,
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}

/// Assemble the tanh soft cap — `x[rows,cols]`, `cap_const` a bound `[1,1]`
/// config constant → `out[rows,cols] = cap · tanh(x / cap)`.
///
/// THREE pointwise ops, because that IS the function: `realdiv` by the cap,
/// `tanh`, `multiply` by the cap. Both `realdiv` and `tanh` are DDL primitives
/// already live on card (`attn.rs`'s rescale, `rmsnorm`'s rsqrt chain), and the
/// cap const is read through `In::scalar` — the `[1,1]` out-broadcast mode the
/// rmsnorm uses for its epsilon — so the SAME bound constant serves the divide
/// and the multiply.
///
/// ⭐ NO SYNTHETIC ROLE FOR THE SCALED INTERMEDIATE. `x/cap` is `[rows, cols]`
/// like its producer and consumer, but it is a fresh buffer this lowering
/// mints, so it takes a `SynthRole` (`Tanhc`) and is reserved through the
/// layout exactly as `Sq16` is — placed, never aliased.
#[allow(clippy::too_many_arguments)]
pub fn assemble_tanhsoftcap<T: crate::collective::Tp>(
    prefix: &str,
    // The norm's token rows and feature width, each with the dim it is the value of.
    rows_e: Extent,
    cols_e: Extent,
    x: &str,
    out_id: crate::place::SynthId,
    cap_const: &str,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, crate::superdsc_error::SuperDscError> {
    let (rows, cols) = (rows_e.get(), cols_e.get());
    use crate::place::SynthRole as R;
    let mut ops: Vec<EmittedOp<T>> = Vec::new();
    let out_s = out_id.to_string();
    let out = out_s.as_str();
    let tanhc = crate::placement::syn(layout, out_id.synth(R::Tanhc)); // tanh(x/cap) [rows, cols]
    if let Some(l) = layout {
        l.synth(out_id.synth(R::Tanhc), &[rows, cols]);
    }
    let x = rb(x, rows, cols);
    let out = rb(out, rows, cols);
    let tanhc = rb(&tanhc, rows, cols);
    let cap = rb(cap_const, 1, Fp16::ELEMS_PER_STICK);
    let t_rows = RowCount::of_token_rows(rows_e);
    let f_cols = BlockCols::of_feature_cols(cols_e);
    // 1. scaled = x / cap (the cap `[1,1]` const, out-broadcast — the rmsnorm's
    //    `eps` operand mode).
    ops.push(pw2(
        &format!("tscdiv_{prefix}"),
        "realdiv",
        t_rows,
        f_cols,
        In::full(&x),
        In::scalar(&cap),
        &tanhc,
        sym_id_base,
        layout,
    )?);
    // 2. tanh — in place on the scaled buffer's name, into the same synth.
    ops.push(pw1(
        &format!("tscth_{prefix}"),
        "tanh",
        t_rows,
        f_cols,
        In::full(&tanhc),
        &tanhc,
        sym_id_base,
        layout,
    )?);
    // 3. out = cap · tanh(x/cap).
    ops.push(pw2(
        &format!("tscmul_{prefix}"),
        "multiply",
        t_rows,
        f_cols,
        In::full(&tanhc),
        In::scalar(&cap),
        &out,
        sym_id_base,
        layout,
    )?);
    Ok(ops)
}
