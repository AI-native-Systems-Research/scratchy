// SPDX-License-Identifier: Apache-2.0
//! ⭐ A SPRAY OF PER-ROW SCALARS IS ONE OP where its frame states it — the two forms the outer
//! spray's flat ops (one op per spray and stick column) give way to:
//!
//!   * ONE ROW'S SCALAR over the whole output: a `RowScalars` source of one row holds one value,
//!     sprayed down every row and along every lane, which is the device's scalar operand
//!     (`In::scalar`, rmsnorm's epsilon) — a token's activation scale over its experts' rows;
//!   * UNDER A TRIP'S BATCHES, a `RowScalars` source of `mb` rows read at its base for every batch
//!     beside a dense operand in the batched contraction's own `[x, mb, out]` frame — a trip's
//!     tokens' scales over each of its experts' contraction rows.
//!
//! And what keeps its form: a source of several rows outside a trip's batches, and a `Tile` source
//! of one row (the row vector, one op per stick column).

use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::SprayOrder;
use ktir_superdsc::emit::lower_ktir_to_superdsc::{
    BcastAxis, EwTile, Region, Spray, SprayOf, elementwise_df,
};
use ktir_superdsc::ktir_node::Elementwise;
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement, WalkDivision};
use ktir_superdsc::superdsc_opspec::Df;

type W = TpWorld<1>;

const DENSE: u32 = 10;
const SRC: u32 = 11;
const OUT: u32 = 12;

fn region(tid: u32, rows: u32, cols: u32) -> Region {
    Region {
        tid,
        v_rows: ktir_superdsc::extent::Extent::lit(rows),
        v_cols: ktir_superdsc::extent::Extent::lit(cols),
        r_start: 0,
        r_len: ktir_superdsc::extent::Extent::lit(rows),
        r_cover: (0, rows),
        c_start: 0,
        c_len: ktir_superdsc::extent::Extent::lit(cols),
        c_cover: (0, cols),
        is_out: tid == OUT,
        elem: ktir_core::dtypes::DType::F16,
        band: None,
    }
}

fn layout(rows: u32, cols: u32, src_rows: u32) -> BundleLayout {
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for (tid, r, c) in [(DENSE, rows, cols), (SRC, src_rows, 64), (OUT, rows, cols)] {
        let size = u64::from(r) * u64::from(c) * 2;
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
    l
}

/// `dense · spray(src)` for a `[rows, cols]` dense operand and a source of `src_rows` rows sprayed
/// `rows / src_rows` times outermost; every dsc the door emits, in order.
fn sprayed(
    (rows, cols, src_rows): (u32, u32, u32),
    of: SprayOf,
    layout: Option<&BundleLayout>,
) -> Vec<serde_json::Value> {
    let src_cols = match of {
        SprayOf::RowScalars => 1,
        SprayOf::Tile => cols,
    };
    let spray = Spray {
        count: rows / src_rows,
        order: SprayOrder::Outer,
        of,
    };
    let mut sym = 0i64;
    let ops = elementwise_df::<W>(
        "scale",
        Elementwise::Mul,
        &[
            region(DENSE, rows, cols),
            region(SRC, src_rows, src_cols),
            region(OUT, rows, cols),
        ],
        &[None, Some(BcastAxis::Y(spray))],
        EwTile { df: Df::Fp16 },
        &mut sym,
        layout,
    )
    .unwrap_or_else(|e| panic!("[{rows}, {cols}] · spray of [{src_rows}, ·]: {}", e.message));
    ops.iter()
        .map(|o| {
            let v = serde_json::to_value(&o.op).expect("the op serializes");
            v["dscs_"][0]
                .as_object()
                .expect("a dsc map")
                .values()
                .next()
                .expect("one dsc")
                .clone()
        })
        .collect()
}

fn scales(d: &serde_json::Value, operand: usize) -> Vec<i64> {
    d["labeledDs_"][operand]["scale_"]
        .as_array()
        .expect("scale_")
        .iter()
        .map(|s| s.as_i64().expect("a scale"))
        .collect()
}

#[test]
fn one_rows_scalar_over_the_whole_output_is_one_op() {
    let ds = sprayed((8, 768, 1), SprayOf::RowScalars, None);
    assert_eq!(ds.len(), 1, "one op");
    let d = &ds[0];
    assert_eq!(d["N_"]["mb_"].as_u64(), Some(8), "every row");
    assert_eq!(d["N_"]["out_"].as_u64(), Some(768), "every lane");
    let s = scales(d, 1);
    assert!(
        s.iter().all(|&x| x != 1),
        "the source is reduced on every dim it is read along (a scalar): {s:?}"
    );
    assert!(
        scales(d, 0).iter().all(|&x| x == 1),
        "the dense operand is Active everywhere"
    );
}

#[test]
fn several_rows_scalars_outside_a_trip_keep_the_flat_ops() {
    // Four sprays of a two-row source over a 768-wide output: one op per spray and stick column.
    assert_eq!(
        sprayed((8, 768, 2), SprayOf::RowScalars, None).len(),
        4 * 12
    );
}

#[test]
fn a_one_row_tile_keeps_its_row_vector_ops() {
    // A row vector of a source is a stick per column: one op per stick column.
    assert_eq!(sprayed((8, 768, 1), SprayOf::Tile, None).len(), 12);
}

#[test]
fn under_a_trips_batches_a_spray_of_row_scalars_is_one_batched_op() {
    let (rows, cols, mb) = (256u32, 128u32, 64u32);
    let l = layout(rows, cols, mb);
    l.lx_division.set(Some(WalkDivision::Batches {
        batches: rows / mb,
        rows: mb,
        chunks: std::num::NonZeroU32::new(2).expect("two"),
    }));
    let ds = sprayed((rows, cols, mb), SprayOf::RowScalars, Some(&l));
    assert_eq!(ds.len(), 1, "one op over the trip's batches");
    assert_eq!(
        ds[0]["N_"]["x_"].as_u64(),
        Some(u64::from(rows / mb)),
        "the batched frame: {}",
        ds[0]["N_"]
    );
    // The control: the same op with no plan dividing it is its flat ops.
    let l = layout(rows, cols, mb);
    assert_eq!(
        sprayed((rows, cols, mb), SprayOf::RowScalars, Some(&l)).len(),
        (rows / mb * cols / 64) as usize
    );
}
