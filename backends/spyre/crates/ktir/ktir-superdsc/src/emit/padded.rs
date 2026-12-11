// SPDX-License-Identifier: Apache-2.0
//! ⭐ AN ARENA VALUE IS FILLED OR PADDED.
//!
//! An op's scratch lives in the scratch arena, which every session's forwards share. Its bytes hold
//! what its writers put there and, past that, whatever the last forward left: any session's
//! leftovers, some of them not finite. So a scratch value is one of two types.
//!
//! - **Filled:** its declared extent is its writers' output. Any op may read it.
//! - **Padded** ([`Padded`]): it carries the window its writers filled, rows `0..rows` and lanes
//!   `0..lanes` of its declared extent. Only an op whose every output lane depends on the same input
//!   lane alone may read the rest: a copy, a pointwise op, a transpose (which moves a lane to a row
//!   and nothing else), or a compare-and-select such as `keepbyindex`. What it produces is Padded
//!   again.
//! - **An op that reduces along an axis** takes a value with no unwritten bytes on that axis: the
//!   axes a Padded value's pad sits on are its type parameter ([`Rows`], [`Lanes`], [`RowsLanes`]),
//!   and a reduction states the axes it can read ([`RowsWritten`]).
//! - **An op that computes an address from a value** (a gather's or a scatter's index) takes a
//!   Filled value. That is a rule about addresses, never about an operand's name: `keepbyindex`
//!   compares its index operand against a counter and addresses nothing, so it reads Padded lanes.
//!
//! A scratch starts as a [`Buf`], declared and written by no op, which is a destination only. Each
//! writer below takes a `Buf` and returns the `Padded` it wrote, and each reader takes a `Padded` and
//! states what it reads of it. A `Padded` does not hand out its buffer. A writer that writes its
//! value's whole declared extent returns a [`Filled`].
//!
//! A `Padded` value names its bytes by its [`Carrier`]: the walk's [`Region`], or the bridge
//! layer's stick handle [`Stk`]. Its window and its reader rule are the same over both.

use super::lower_ktir_to_superdsc::{Error, Region, elementwise, err, transpose};
use super::{EmittedOp, In, PinRead};
use crate::extent::Extent;
use crate::ir::bridge::tiled_op_sdsc_op::OpDecl;
use crate::ktir_node::Elementwise;
use crate::placement::BundleLayout;
use crate::sdsc_abstract::{BlockCols, KindTag, RowBlockedTag, RowCount, Stk};
use crate::superdsc_error::SuperDscError;
use std::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Rows {}
    impl Sealed for super::Lanes {}
    impl Sealed for super::RowsLanes {}

    pub trait Carrier {}
    impl Carrier for super::Region {}
    impl<K: crate::sdsc_abstract::KindTag> Carrier for crate::sdsc_abstract::Stk<K> {}
}

/// What names a [`Padded`] value's bytes: the walk's [`Region`], or the bridge layer's stick
/// handle [`Stk`].
pub trait Carrier: sealed::Carrier {}
impl Carrier for Region {}
impl<K: KindTag> Carrier for Stk<K> {}

/// Which axes of a [`Padded`] value hold bytes no op wrote. The three below are all there are:
///
/// ```compile_fail,E0277
/// use ktir_superdsc::emit::padded::{Lanes, PadAxes};
/// #[derive(Clone, Copy)]
/// enum Nowhere {}
/// impl PadAxes for Nowhere {
///     type Transposed = Lanes;
/// }
/// ```
pub trait PadAxes: sealed::Sealed + Copy {
    /// The same pad after a transpose, which turns rows into lanes and lanes into rows.
    type Transposed: PadAxes;
}

/// Unwritten rows past the written ones. Every lane of a written row is written.
#[derive(Clone, Copy, Debug)]
pub enum Rows {}

/// Unwritten lanes past the written ones. Every row is written.
#[derive(Clone, Copy, Debug)]
pub enum Lanes {}

/// Unwritten rows and unwritten lanes.
#[derive(Clone, Copy, Debug)]
pub enum RowsLanes {}

impl PadAxes for Rows {
    type Transposed = Lanes;
}
impl PadAxes for Lanes {
    type Transposed = Rows;
}
impl PadAxes for RowsLanes {
    type Transposed = RowsLanes;
}

/// The pads that hold no unwritten row: what an op that reduces along the rows may read. A value
/// padded on its rows is not one:
///
/// ```compile_fail,E0277
/// use ktir_superdsc::emit::padded::{Rows, RowsWritten};
/// fn reads_every_row<A: RowsWritten>() {}
/// reads_every_row::<Rows>();
/// ```
pub trait RowsWritten: PadAxes {}
impl RowsWritten for Lanes {}

/// ⭐ A FILLED VALUE: every byte of its declared extent was written by this forward. It does not
/// mean the values are in range: an index that is in range is so by the program's own fact, stated
/// where its table is.
///
/// One rule mints it: a writer that writes its value's whole declared extent returns it. A bound
/// program parameter is one ([`Filled::parameter`]): its producer, an earlier program of the forward
/// or the host, wrote its declared extent. A chained gather's run of index words is another
/// ([`index_run`]). An op that computes an address from a value takes it as a `Filled`, so no
/// [`Padded`] value reaches an address.
///
/// Its field is private, so no code outside those writers names a buffer `Filled`:
///
/// ```compile_fail,E0603
/// let _ = ktir_superdsc::emit::padded::Filled(9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Filled(u32);

impl Filled {
    /// The buffer bound to parameter `arg` of `k`'s function, which its producer wrote whole.
    pub(super) fn parameter(k: &crate::ktir_node::KtirNode, arg: usize) -> Option<Filled> {
        k.bindings.get(arg).map(|b| Filled(b.get()))
    }

    /// The buffer's tid.
    pub fn tid(self) -> u32 {
        self.0
    }
}

/// ⭐ A CHAINED GATHER'S RUN OF INDEX WORDS: `run` declared as one [`super::lower_ktir_to_superdsc::INDEX_RUN_WORDS`]
/// int32 row and written whole by the gather of `g`'s index table through entry `chain.via_entry`
/// of the position table ([`super::lower_ktir_to_superdsc::index_run_gather`]). The copy writes the
/// run's whole declared extent, so the run is [`Filled`], and the chained gather's second gather
/// takes it as its index.
pub fn index_run<T: crate::collective::Tp>(
    name: &str,
    g: &super::lower_ktir_to_superdsc::Gather,
    chain: super::lower_ktir_to_superdsc::ChainedIndex,
    (run, zero): (u32, u32),
    sym_id_base: &mut i64,
    layout: &BundleLayout,
) -> Result<(Vec<EmittedOp<T>>, Filled), Error> {
    layout.synth_df(
        crate::place::SynthId::Act(run),
        &[1, super::lower_ktir_to_superdsc::INDEX_RUN_WORDS],
        crate::superdsc_opspec::Df::SenUint32,
    );
    let ops = super::lower_ktir_to_superdsc::index_run_gather(
        name,
        g,
        chain,
        (run, zero),
        sym_id_base,
        Some(layout),
    )?;
    Ok((ops, Filled(run)))
}

/// What a writer below returns: its ops, and the value they wrote.
pub type Written<T, V, E = Error> = Result<(Vec<EmittedOp<T>>, V), E>;

/// A scratch an op's lowering declared and no op has written yet: a destination, and nothing reads
/// it. Only an op's lowering declares one:
///
/// ```compile_fail,E0624
/// fn declare(layout: &ktir_superdsc::placement::BundleLayout) {
///     let _ = ktir_superdsc::emit::padded::Buf::declare(layout, 7, [64, 64], [64, 64]);
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Buf(Region);

impl Buf {
    /// Declares `tid` in `layout` at `dims` and views it at `view`. This is the one place an op's
    /// scratch is declared.
    pub(super) fn declare(layout: &BundleLayout, tid: u32, dims: [u32; 2], view: [u32; 2]) -> Buf {
        layout.synth(crate::place::SynthId::Act(tid), &dims);
        let lit = Extent::lit;
        Buf(Region::whole(tid, [lit(view[0]), lit(view[1])], true))
    }

    /// The scratch's rows and lanes, as its view states them.
    pub fn view(&self) -> [u32; 2] {
        [self.0.v_rows.get(), self.0.v_cols.get()]
    }
}

/// A scratch its writers filled only in part: rows `0..rows` and lanes `0..lanes` of its view, with
/// the axes `A` holding bytes no op wrote ([`PadAxes`]), its bytes named by `H` ([`Carrier`]). It
/// does not hand out its buffer:
///
/// ```compile_fail,E0616
/// use ktir_superdsc::emit::padded::{Lanes, Padded};
/// fn buffer(p: Padded<Lanes>) {
///     let _ = p.at;
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Padded<A: PadAxes, H: Carrier = Region> {
    at: H,
    rows: u32,
    lanes: u32,
    pad: PhantomData<A>,
}

impl<A: PadAxes, H: Carrier> Padded<A, H> {
    fn over(at: H, rows: u32, lanes: u32) -> Self {
        Padded {
            at,
            rows,
            lanes,
            pad: PhantomData,
        }
    }

    /// The written rows and lanes.
    pub fn window(&self) -> [u32; 2] {
        [self.rows, self.lanes]
    }
}

impl<A: PadAxes> Padded<A> {
    fn written(at: Buf, rows: u32, lanes: u32) -> Self {
        Padded::over(at.0, rows, lanes)
    }

    /// What an element-local reader takes: the whole view, told the rows that were written.
    fn swept(self) -> Region {
        Region {
            r_len: Extent::lit(self.rows),
            r_cover: (0, self.rows),
            is_out: false,
            ..self.at
        }
    }
}

/// ⭐ ROWS INTO A TALLER SCRATCH: `src`'s first `rows` rows copied, every lane, into the first `rows`
/// rows of `buf`. The rows past them are not written.
pub fn rows_into<T: crate::collective::Tp>(
    name: &str,
    src: Region,
    rows: u32,
    buf: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<Rows>> {
    let lanes = buf.0.v_cols.get();
    let dst = Region {
        r_len: Extent::lit(rows),
        r_cover: (0, rows),
        ..buf.0
    };
    let ops = elementwise(
        name,
        Elementwise::Identity,
        &[src, dst],
        &[None],
        sym_id_base,
        layout,
    )?;
    Ok((ops, Padded::written(buf, rows, lanes)))
}

/// ⭐ A WINDOW INTO A WIDER, TALLER SCRATCH: `src` `[rows, lanes]` copied into the first `rows` rows
/// and `lanes` lanes of `buf`. The rows and the lanes past them are not written.
pub fn window_into<T: crate::collective::Tp>(
    name: &str,
    src: Region,
    [rows, lanes]: [u32; 2],
    buf: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<RowsLanes>> {
    let lit = Extent::lit;
    let dst = Region {
        r_len: lit(rows),
        r_cover: (0, rows),
        c_len: lit(lanes),
        v_cols: lit(lanes),
        ..buf.0
    };
    let ops = elementwise(
        name,
        Elementwise::Identity,
        &[src, dst],
        &[None],
        sym_id_base,
        layout,
    )?;
    Ok((ops, Padded::written(buf, rows, lanes)))
}

/// ⭐ A TRANSPOSE OF A PADDED VALUE: the descriptor sweeps `src`'s whole view, so its unwritten rows
/// land in `dst`'s lanes and its unwritten lanes in `dst`'s rows. Each element moves alone, so the pad
/// stays pad, on the swapped axes.
pub fn transposed<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    dst: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<A::Transposed>> {
    let ops = transpose(name, &[src.swept(), dst.0], sym_id_base, layout)?;
    Ok((ops, Padded::written(dst, src.lanes, src.rows)))
}

/// ⭐ A TRANSPOSE OF A ROW-PADDED VALUE ONTO A PROGRAM VALUE: as [`transposed`], into `out`, the
/// value the op produces. `src`'s unwritten rows land in `out`'s lanes past its declared columns,
/// in its stick pad, where no reader reads; [`transpose`] holds `out` to `src`'s written rows,
/// swapped.
pub fn transposed_onto_value<T: crate::collective::Tp>(
    name: &str,
    src: Padded<Rows>,
    out: Region,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    transpose(name, &[src.swept(), out], sym_id_base, layout)
}

/// ⭐ THE WRITTEN ROWS INTO A TALLER SCRATCH: `src`'s written rows, every lane of them, copied into
/// the first rows of `dst`. The rows past them are not written, and `src`'s unwritten lanes stay
/// unwritten lanes.
pub fn written_rows_into<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    dst: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<RowsLanes>> {
    let ops = copy_written_rows(name, src, dst, sym_id_base, layout)?;
    Ok((ops, Padded::written(dst, src.rows, src.lanes)))
}

/// ⭐ THE WRITTEN ROWS ONTO A SCRATCH OF EXACTLY THOSE ROWS: as [`written_rows_into`], into a `dst`
/// whose rows are `src`'s written rows, so every row of it is written and only its lanes are padded.
/// A `dst` of other rows is refused by name: its rows past the copy would hold bytes no op wrote.
pub fn written_rows_onto<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    dst: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<Lanes>> {
    let rows = dst.0.v_rows.get();
    if rows != src.rows {
        return err(format!(
            "{name}: t{} has {rows} rows, and the copy writes {} of them — a scratch is padded only on \
             its lanes when the copy writes every row",
            dst.0.tid, src.rows,
        ));
    }
    let ops = copy_written_rows(name, src, dst, sym_id_base, layout)?;
    Ok((ops, Padded::written(dst, src.rows, src.lanes)))
}

fn copy_written_rows<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    dst: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let dst = Region {
        r_len: Extent::lit(src.rows),
        r_cover: (0, src.rows),
        ..dst.0
    };
    elementwise(
        name,
        Elementwise::Identity,
        &[src.swept(), dst],
        &[None],
        sym_id_base,
        layout,
    )
}

/// ⭐ THE WRITTEN ROWS ONTO A PROGRAM VALUE: `src`'s written rows, every lane of them, copied into
/// `out`. The copy sweeps the stick-padded width, so `src`'s unwritten lanes land past `out`'s
/// declared columns, in its stick pad. `src` must have written `out`'s whole declared extent: a
/// window short of it would carry bytes no op wrote into the value, and is refused by name.
pub fn written_rows_onto_value<T: crate::collective::Tp, A: PadAxes>(
    name: &str,
    src: Padded<A>,
    out: Region,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let (rows, cols) = (out.r_len.get(), out.c_len.get());
    if src.rows != rows || src.lanes < cols {
        return err(format!(
            "{name}: t{} is `[{rows}, {cols}]`, and its source t{} has written `[{}, {}]` — a program \
             value is filled over its declared extent, so the copy must carry exactly its rows and at \
             least its columns of written bytes",
            out.tid, src.at.tid, src.rows, src.lanes,
        ));
    }
    elementwise(
        name,
        Elementwise::Identity,
        &[src.swept(), out],
        &[None],
        sym_id_base,
        layout,
    )
}

/// ⭐ THE TOP-K PAIR: a scan over the candidates, which are the rows on the token stick. It reduces
/// along the rows, so it reads a value with no unwritten row ([`RowsWritten`]). It is lane by lane
/// over the tokens, so a token lane past the written ones yields slots in that lane alone.
pub fn topk_pair<T: crate::collective::Tp, A: RowsWritten>(
    name: &str,
    op_name: &str,
    member: crate::superdsc_opspec::OpFunc,
    scan: Padded<A>,
    slots: Buf,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<(EmittedOp<T>, Padded<Lanes>), Error> {
    let geom = super::TopKGeom {
        candidates: scan.at.v_rows.get(),
        slots: slots.0.v_rows.get(),
        tokens: slots.0.v_cols.get(),
    };
    let op = super::try_assemble_topk(
        op_name,
        member,
        geom,
        &scan.at.name(),
        &slots.0.name(),
        sym_id_base,
        layout,
    )
    .map_err(|message| Error {
        message: format!("{name}: {message}"),
    })?;
    Ok((op, Padded::written(slots, geom.slots, scan.lanes)))
}

/// ⭐ KEEP BY INDEX: `keepbyindex` compares each token lane's indices against the candidate counter
/// and keeps the value or the fill, lane by lane. It computes no address from an index, so a token
/// lane past the written ones decides that lane's output alone: it reads Padded lanes and writes
/// Padded lanes. It reads every row of both operands, so neither may have an unwritten row.
pub fn keep_by_index<T: crate::collective::Tp>(
    name: &str,
    op_name: &str,
    (values, indices): (Padded<Lanes>, Padded<Lanes>),
    kept: Buf,
    fill: f32,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Result<(EmittedOp<T>, Padded<Lanes>), Error> {
    let geom = super::TopKGeom {
        candidates: kept.0.v_rows.get(),
        slots: indices.at.v_rows.get(),
        tokens: kept.0.v_cols.get(),
    };
    let op = super::try_assemble_keepbyindex(
        op_name,
        geom,
        super::KeepByIndexTensors {
            values: &values.at.name(),
            indices: &indices.at.name(),
            out: &kept.0.name(),
        },
        fill,
        sym_id_base,
        layout,
    )
    .map_err(|message| Error {
        message: format!("{name}: {message}"),
    })?;
    Ok((op, Padded::written(kept, geom.candidates, values.lanes)))
}

impl<A: PadAxes, K: KindTag> Padded<A, Stk<K>> {
    /// What an element-local reader takes: the whole handle, as a pointwise operand. Each lane it
    /// computes depends on the same lane alone, so the pad stays pad in what it writes.
    pub(crate) fn swept(&self) -> In<'_, K> {
        In::full(&self.at)
    }

    /// ⭐ ONE LANE OF EACH ROW, as a pin's reader reads an element-local image of this value. The
    /// lane must be one this value's writers wrote: a lane past the window is a byte no op wrote,
    /// refused by name.
    pub(crate) fn col_at(&self, name: &str, lane: u32) -> Result<PinRead, SuperDscError> {
        if lane >= self.lanes {
            return Err(SuperDscError(format!(
                "{name}: lane {lane} of `{}` is past the {} lanes its writers wrote",
                self.at.name(),
                self.lanes
            )));
        }
        Ok(PinRead::ColAt(crate::addr::DevOff::from_view_step(lane)))
    }
}

/// A row's two moments, as [`moments_into`] writes them.
pub type Moments = Padded<Lanes, Stk<RowBlockedTag>>;

/// ⭐ THE TWO MOMENTS OF EACH ROW: one `exx2` reduce of `x` `[rows, cols]` into `accum`
/// `[rows, stick]`. It writes E[x] and E[x²] at the head of each row's stick
/// ([`crate::superdsc_opspec::OpFunc::EXX2_HALF_STICK`]) and no lane past them, so `accum` is Padded
/// on its lanes. A width too wide for one LX pass splits into single-shot slices and their running
/// combine ([`assemble_reduce_split`](crate::ir::bridge::tiled_op_sdsc_op::reduce::assemble_reduce_split));
/// a fitting one is the single seeded reduce.
pub(crate) fn moments_into<T: crate::collective::Tp, D: KindTag>(
    name: &str,
    (rows_e, cols_e): (Extent, Extent),
    x: &Stk<D>,
    accum: Stk<RowBlockedTag>,
    parent: crate::place::SynthId,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Moments, SuperDscError> {
    use crate::ir::bridge::tiled_op_sdsc_op::reduce::{
        ReduceAccumLeg, ReduceDataLeg, ReduceDivision, ReduceGeometry, ReduceSplit,
        assemble_reduce_seeded, assemble_reduce_split,
    };
    let (rows, cols) = (rows_e.get(), cols_e.get());
    let split = assemble_reduce_split(
        ReduceSplit::new(
            name,
            ReduceGeometry::new(
                super::op_func_from_str("exx2"),
                rows,
                cols,
                crate::superdsc_opspec::Df::Fp16,
                layout.map_or(ReduceDivision::Rows, BundleLayout::reduce_rows),
            )
            .map_err(SuperDscError)?,
            ReduceDataLeg::whole(x),
            ReduceAccumLeg::new(&accum, crate::addr::DevOff::ZERO),
            parent,
        )
        .map_err(SuperDscError)?,
        sym_id_base,
        layout,
    )?;
    let ops = match split {
        Some(split) => split,
        None => vec![assemble_reduce_seeded(
            OpDecl {
                op_name: name,
                op_func: "exx2",
                rows: rows_e,
                cols: cols_e,
            },
            x,
            &accum,
            sym_id_base,
            layout,
        )?],
    };
    let lanes = 2 * crate::superdsc_opspec::OpFunc::EXX2_HALF_STICK;
    Ok((ops, Padded::over(accum, rows, lanes)))
}

/// ⭐ A POINTWISE OP OVER A PADDED HANDLE: `op_func(src, other)` written to `out`, lane by lane, so
/// an unwritten lane of `src` decides that lane of `out` alone: `out` is Padded over `src`'s window.
/// `other` is the op's second operand as the caller states it.
pub(crate) fn pointwise_onto<
    T: crate::collective::Tp,
    A: PadAxes,
    K: KindTag,
    B: KindTag,
    O: KindTag,
>(
    name: &str,
    op_func: &'static str,
    (rows, cols): (RowCount, BlockCols),
    (src, other): (&Padded<A, Stk<K>>, In<'_, B>),
    out: Stk<O>,
    sym_id_base: &mut i64,
    layout: Option<&BundleLayout>,
) -> Written<T, Padded<A, Stk<O>>, SuperDscError> {
    let op = super::pw2(
        OpDecl {
            op_name: name,
            op_func,
            rows,
            cols,
        },
        src.swept(),
        other,
        &out,
        sym_id_base,
        layout,
    )?;
    Ok((vec![op], Padded::over(out, src.rows, src.lanes)))
}
