// SPDX-License-Identifier: Apache-2.0
//! ⭐ A DENSE ROW BAND BESIDE A FLAT BROADCAST IS PLACED AT ITS CORNER — the dense arm's own law
//! ([`band_corner`], `In::row_window`), read by the broadcast arm's flat form.
//!
//! A token's row of a `[T, H]` activation several sticks wide, divided by that row's own scale (a
//! `[1, 1]` per-row `Col` operand): the row's sticks lie a view-height apart in the stick-major
//! parent, so the op walks the band at the parent's pitch, the same back gap a dense band states
//! (`zz_a_row_band_states_its_parent_pitch_as_a_back_gap.rs`), at the band's own corner.
//!
//! What this file pins:
//!   * the match: row `j` of a `[4, 256]` parent beside a `Col` operand lowers as ONE op sweeping
//!     one row, the band's operand carrying the parent's pitch as its back gap, the `Col` operand
//!     read RedStick, and every row's descriptor differing from row 0's in the band's operand only;
//!   * the control: the same op over a whole one-row view keeps the whole-view form, no gap;
//!   * the near-miss: a band of two rows against a one-row output is refused, not swept.

use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::lower_ktir_to_superdsc::{BcastAxis, EwTile, Region, elementwise_df};
use ktir_superdsc::ktir_node::Elementwise;
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement};
use ktir_superdsc::superdsc_opspec::Df;

type W = TpWorld<1>;

const PARENT: u32 = 10;
const SCALE: u32 = 11;
const OUT: u32 = 12;
const T: u32 = 4;
const H: u32 = 256;

fn layout(parent_rows: u32) -> BundleLayout {
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for (tid, rows, cols) in [(PARENT, parent_rows, H), (SCALE, 1, 64), (OUT, 1, H)] {
        let size = u64::from(rows) * u64::from(cols) * 2;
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

fn region(tid: u32, (v_rows, v_cols): (u32, u32), (r_start, r_len): (u32, u32)) -> Region {
    Region {
        tid,
        v_rows: ktir_superdsc::extent::Extent::lit(v_rows),
        v_cols: ktir_superdsc::extent::Extent::lit(v_cols),
        r_start,
        r_len: ktir_superdsc::extent::Extent::lit(r_len),
        r_cover: (r_start, r_start + r_len),
        c_start: 0,
        c_len: ktir_superdsc::extent::Extent::lit(v_cols),
        c_cover: (0, v_cols),
        is_out: tid == OUT,
        elem: ktir_core::dtypes::DType::F16,
        band: None,
    }
}

/// `x / s` for `x` rows `[r_start, r_start + r_len)` of a `[parent_rows, H]` parent and `s` the
/// one row's scale; the one dsc, or the door's refusal.
fn divide(parent_rows: u32, r_start: u32, r_len: u32) -> Result<serde_json::Value, String> {
    let l = layout(parent_rows);
    let ins = [
        region(PARENT, (parent_rows, H), (r_start, r_len)),
        region(SCALE, (1, 1), (0, 1)),
        region(OUT, (1, H), (0, 1)),
    ];
    let mut sym = 0i64;
    let ops = elementwise_df::<W>(
        "quantize",
        Elementwise::RealDiv,
        &ins,
        &[None, Some(BcastAxis::Col)],
        EwTile { df: Df::Fp16 },
        &mut sym,
        Some(&l),
    )
    .map_err(|e| e.message)?;
    assert_eq!(ops.len(), 1, "one op");
    let v = serde_json::to_value(&ops[0].op).expect("the op serializes");
    Ok(v["dscs_"][0]
        .as_object()
        .expect("a dsc map")
        .values()
        .next()
        .expect("one dsc")
        .clone())
}

fn nodes(d: &serde_json::Value) -> Vec<serde_json::Value> {
    d["scheduleTree_"]
        .as_array()
        .expect("a schedule tree")
        .clone()
}

#[test]
fn a_row_of_a_taller_parent_is_divided_at_its_own_corner() {
    let at = |j: u32| divide(T, j, 1).unwrap_or_else(|e| panic!("row {j} of [{T}, {H}]: {e}"));
    let first = at(0);
    assert_eq!(
        first["N_"]["mb_"].as_u64(),
        Some(1),
        "the op sweeps the row"
    );
    let band = &nodes(&first)[0];
    assert_eq!(
        band["backGapCore_"],
        serde_json::json!({"mb": {"-1": (T - 1).to_string()}}),
        "the row walks its parent at the parent's pitch: {band}"
    );
    assert!(
        first["labeledDs_"][1]["scale_"]
            .as_array()
            .expect("scale_")
            .iter()
            .any(|s| s.as_i64() == Some(-2)),
        "the scale is read one value per row (RedStick): {}",
        first["labeledDs_"][1]["scale_"]
    );
    for j in 1..T {
        let d = at(j);
        let (n0, nj) = (nodes(&first), nodes(&d));
        assert_ne!(n0[0], nj[0], "row {j}'s band sits at its own corner");
        assert_eq!(n0[1..], nj[1..], "row {j}: only the band moves");
    }
}

#[test]
fn a_whole_one_row_view_keeps_the_whole_view_form() {
    let d = divide(1, 0, 1).unwrap_or_else(|e| panic!("[1, {H}]: {e}"));
    assert!(
        nodes(&d)[0].get("backGapCore_").is_none(),
        "a whole view walks no parent: {}",
        nodes(&d)[0]
    );
}

#[test]
fn a_band_taller_than_the_op_is_refused() {
    let e = match divide(T, 1, 2) {
        Err(e) => e,
        Ok(d) => panic!("two rows against a one-row output must be refused, not swept: {d}"),
    };
    assert!(
        e.contains("requires `[1, 256]`"),
        "the refusal names the extent: {e}"
    );
}
