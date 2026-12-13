// SPDX-License-Identifier: Apache-2.0
//! ⭐ A SPRAY OF A BANK'S ROWS OVER A TRIP'S BATCHES IS A RESTAGE AND ONE OP — a buffer allocated as
//! rows of its elements (`RowOrder::Elements`: a bank's per-channel scales, one expert a row), each
//! source row repeated down its batch's rows, under a scratchpad plan that divides the program by
//! those batches:
//!
//!   * the source's rows are restaged stick-major first (one `identity`, the rows read where the
//!     bank holds them, from the window's first row);
//!   * the op is then ONE op in the trip's `[x, mb, out]` frame, the restaged rows read one a batch,
//!     marked along the batch's rows.
//!
//! And what keeps the row-vector ops (one per source row): no plan dividing the program, a plan
//! whose batches are not the source's rows, and a dense operand that is a window of its view.

use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::SprayOrder;
use ktir_superdsc::emit::lower_ktir_to_superdsc::{
    BcastAxis, EwTile, Region, Spray, SprayOf, elementwise_df,
};
use ktir_superdsc::ktir_node::Elementwise;
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement, WalkDivision};
use ktir_superdsc::superdsc_opspec::{Df, Fp16};

type W = TpWorld<1>;

const DENSE: u32 = 10;
const BANK: u32 = 11;
const OUT: u32 = 12;

/// The bank's rows: sixteen experts, the source's window four of them.
const BANK_ROWS: u32 = 16;
const BATCHES: u32 = 4;
const Y: u32 = 64;
const COLS: u32 = 768;

fn region(tid: u32, v_rows: u32, r_start: u32, r_len: u32) -> Region {
    Region {
        tid,
        v_rows: ktir_superdsc::extent::Extent::lit(v_rows),
        v_cols: ktir_superdsc::extent::Extent::lit(COLS),
        r_start,
        r_len: ktir_superdsc::extent::Extent::lit(r_len),
        r_cover: (r_start, r_start + r_len),
        c_start: 0,
        c_len: ktir_superdsc::extent::Extent::lit(COLS),
        c_cover: (0, COLS),
        is_out: tid == OUT,
        elem: ktir_core::dtypes::DType::F16,
        band: None,
    }
}

/// The three tensors placed, the bank allocated as rows of its elements, and — when `plan` — the
/// scratchpad plan dividing the program by `batches` of `rows` rows.
fn layout(dense_rows: u32, plan: Option<(u32, u32)>) -> BundleLayout {
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for (tid, r) in [(DENSE, dense_rows), (BANK, BANK_ROWS), (OUT, BATCHES * Y)] {
        let size = u64::from(r) * u64::from(COLS) * 2;
        l.ids.borrow_mut().insert(act_name(tid), PlaceId::Act(tid));
        l.placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Activation,
                segment: 3,
                bank: 0,
                offset: FlitOffset::mint(off),
                size,
            },
        );
        off += size.next_multiple_of(128);
    }
    l.segment_bytes[3] = off;
    l.allocate_row_outermost::<Fp16>(BANK)
        .expect("the bank is rows of its elements");
    if let Some((batches, rows)) = plan {
        l.lx_division.set(Some(WalkDivision::Batches {
            batches,
            rows,
            chunks: std::num::NonZeroU32::new(2).expect("two"),
        }));
    }
    l
}

/// `dense · spray(bank rows first..first + 4)`, each row repeated over `Y` rows; every dsc the door
/// emits, in order, with its op's name.
fn sprayed(dense: Region, first: u32, l: &BundleLayout) -> Vec<(String, serde_json::Value)> {
    emitted(dense, first, l)
        .into_iter()
        .map(|(name, v)| {
            let d = v["dscs_"][0]
                .as_object()
                .expect("a dsc map")
                .values()
                .next()
                .expect("one dsc")
                .clone();
            (name, d)
        })
        .collect()
}

/// [`sprayed`]'s ops whole, their addresses with them.
fn emitted(dense: Region, first: u32, l: &BundleLayout) -> Vec<(String, serde_json::Value)> {
    let spray = Spray {
        count: Y,
        order: SprayOrder::Inner,
        of: SprayOf::Tile,
    };
    let mut sym = 0i64;
    let ops = elementwise_df::<W>(
        "scale",
        Elementwise::Mul,
        &[
            dense,
            region(BANK, BANK_ROWS, first, BATCHES),
            region(OUT, BATCHES * Y, 0, BATCHES * Y),
        ],
        &[None, Some(BcastAxis::Y(spray))],
        EwTile { df: Df::Fp16 },
        &mut sym,
        Some(l),
    )
    .unwrap_or_else(|e| panic!("dense · spray of the bank's rows: {}", e.message));
    ops.iter()
        .map(|o| {
            (
                o.op_name.clone(),
                serde_json::to_value(&o.op).expect("the op serializes"),
            )
        })
        .collect()
}

fn whole_dense() -> Region {
    region(DENSE, BATCHES * Y, 0, BATCHES * Y)
}

fn op_func(d: &serde_json::Value) -> String {
    d["computeOp_"][0]["opFuncName"]
        .as_str()
        .expect("an op func")
        .to_string()
}

fn scales(d: &serde_json::Value, operand: usize) -> Vec<i64> {
    d["labeledDs_"][operand]["scale_"]
        .as_array()
        .expect("scale_")
        .iter()
        .map(|s| s.as_i64().expect("a scale"))
        .collect()
}

/// Every integer that differs between two emissions of one shape, as `(a, b)` pairs — a number, or
/// a string the wire writes a number as.
fn differing_ints(a: &serde_json::Value, b: &serde_json::Value, out: &mut Vec<(i64, i64)>) {
    use serde_json::Value;
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(x), Some(y)) = (x.as_i64(), y.as_i64())
                && x != y
            {
                out.push((x, y));
            }
        }
        (Value::String(x), Value::String(y)) if x != y => {
            let (x, y) = (
                x.parse::<i64>()
                    .unwrap_or_else(|_| panic!("a moved string is a number: {x:?} vs {y:?}")),
                y.parse::<i64>()
                    .unwrap_or_else(|_| panic!("a moved string is a number: {x:?} vs {y:?}")),
            );
            out.push((x, y));
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "one shape");
            x.iter().zip(y).for_each(|(x, y)| differing_ints(x, y, out));
        }
        (Value::Object(x), Value::Object(y)) => {
            for (k, v) in x {
                differing_ints(v, &y[k], out);
            }
        }
        _ => {}
    }
}

#[test]
fn a_banks_rows_over_a_trips_batches_are_restaged_then_one_op() {
    let l = layout(BATCHES * Y, Some((BATCHES, Y)));
    let ds = sprayed(whole_dense(), 8, &l);
    assert_eq!(
        ds.len(),
        2,
        "a restage and one op: {:?}",
        ds.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
    let (restage, op) = (&ds[0].1, &ds[1].1);
    assert_eq!(op_func(restage), "identity", "the restage moves the rows");
    assert_eq!(op_func(op), "mul");
    assert_eq!(
        op["N_"]["x_"].as_u64(),
        Some(u64::from(BATCHES)),
        "the trip's batches: {}",
        op["N_"]
    );
    assert_eq!(
        op["N_"]["mb_"].as_u64(),
        Some(u64::from(Y)),
        "a batch's rows: {}",
        op["N_"]
    );
    // The restaged rows to dxp innermost first `[mb, x, out]`: marked along the batch's rows only.
    assert_eq!(
        scales(op, 1).iter().map(|&s| s == 1).collect::<Vec<_>>(),
        [false, true, true],
        "the restaged rows read one a batch, down its rows: {:?}",
        scales(op, 1)
    );
    assert!(
        scales(restage, 0).iter().all(|&s| s == 1),
        "the restage marks no axis: {:?}",
        scales(restage, 0)
    );
}

#[test]
fn the_restage_reads_the_sources_rows_from_its_first() {
    let l = layout(BATCHES * Y, Some((BATCHES, Y)));
    let at0 = emitted(whole_dense(), 0, &l);
    let l = layout(BATCHES * Y, Some((BATCHES, Y)));
    let at8 = emitted(whole_dense(), 8, &l);
    let mut moved = Vec::new();
    differing_ints(&at0[0].1, &at8[0].1, &mut moved);
    let row_bytes = i64::from(COLS) * 2;
    assert!(
        !moved.is_empty(),
        "the window's first row moves the restage's read"
    );
    assert!(
        moved.iter().all(|&(a, b)| b - a == 8 * row_bytes),
        "every moved address is eight rows of the bank on: {moved:?}"
    );
    let mut op_moved = Vec::new();
    differing_ints(&at0[1].1, &at8[1].1, &mut op_moved);
    assert!(
        op_moved.is_empty(),
        "the op reads the restaged rows, wherever they came from: {op_moved:?}"
    );
}

#[test]
fn no_plan_keeps_the_row_vector_ops() {
    let l = layout(BATCHES * Y, None);
    assert_eq!(
        sprayed(whole_dense(), 8, &l).len(),
        BATCHES as usize,
        "one op per source row"
    );
}

#[test]
fn batches_that_are_not_the_sources_rows_keep_the_row_vector_ops() {
    let l = layout(BATCHES * Y, Some((BATCHES / 2, 2 * Y)));
    assert_eq!(
        sprayed(whole_dense(), 8, &l).len(),
        BATCHES as usize,
        "one op per source row"
    );
}

#[test]
fn a_dense_window_keeps_the_row_vector_ops() {
    // The dense operand is the op's rows of a taller parent, from its first row.
    let l = layout(2 * BATCHES * Y, Some((BATCHES, Y)));
    let dense = region(DENSE, 2 * BATCHES * Y, 0, BATCHES * Y);
    assert_eq!(
        sprayed(dense, 8, &l).len(),
        BATCHES as usize,
        "one op per source row"
    );
}
