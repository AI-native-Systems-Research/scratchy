// SPDX-License-Identifier: Apache-2.0
//! `test-fixtures/ladder_ops.py`, one kernel per general lowering, from Triton source to SuperDSC:
//! each lowers, and states the device ops its law says it emits.

use std::collections::HashMap;
use std::path::PathBuf;

use ktir_superdsc::ktir_node::Program;
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

/// The kernel's module after the passes, and its ops through the whole-function door.
fn lowered(kernel: &str, ptrs: &[&str], consts: &[(&str, i128)]) -> (triton_ktir::ir::Module, Vec<Op>) {
    let mut signature = HashMap::new();
    for p in ptrs {
        signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    for &(k, v) in consts {
        signature.insert(k.to_string(), ArgSpec::parse("constexpr").expect("constexpr"));
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures/ladder_ops.py");
    let spec = KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: file.to_string_lossy().into_owned(),
    };
    let src = std::fs::read_to_string(&file).expect("read the fixture");
    let mut tt = triton_frontend::codegen::compile(&src, &spec, Target::spyre())
        .unwrap_or_else(|e| panic!("{kernel}: front end: {e}"));
    triton_frontend::opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("{kernel}: make_ttir: {e}"));
    let mut m = triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("{kernel}: from_ttir: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("{kernel}: make_ktir: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).unwrap_or_else(|e| panic!("{kernel}: to_ktir: {e}"));
    // `Program::Sample` is the label the case table's probes ride to the whole-function walk; the
    // walk reads no fact off it.
    let node = triton_ktir_superdsc::node_for(&m, Program::Sample)
        .unwrap_or_else(|e| panic!("{kernel}: node: {e:?}"));
    // The bake's arrangement propagation over the same program (`graph_wiring`): a fixture lowers
    // only as the bake lowers it.
    ktir_superdsc::emit::whole_function::staggered_sources::<ktir_core::ddl_binds::Baked>(&node)
        .unwrap_or_else(|e| panic!("{kernel}: arrangement: {}", e.message));
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let flat = ktir_superdsc::emit::loop_fold::flatten(&node)
        .unwrap_or_else(|e| panic!("{kernel}: flatten: {e:?}"));
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).unwrap_or_else(|e| panic!("{kernel}: regions: {e:?}"));
    let layout = triton_ktir_superdsc::layout::for_regions(&node, &regions)
        .unwrap_or_else(|e| panic!("{kernel}: layout: {e}"));
    let ops = triton_ktir_superdsc::emit_whole(&node, Some(&layout))
        .unwrap_or_else(|e| panic!("{kernel}: door: {e:?}"));
    (m, ops)
}

fn funcs(ops: &[Op]) -> Vec<String> {
    ops.iter()
        .flat_map(|o| {
            o.dsc()
                .dscs_
                .dsc()
                .computeOp_
                .iter()
                .map(|c| c.opFuncName.to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

const RN: &[(&str, i128)] = &[("R", 64), ("N", 64)];

/// The narrow back over the widen's stagger lands standard (the measured inverse), so the island's
/// product with a standard operand is pointwise in one order and reaches its store: the bake's
/// arrangement propagation passes it (`lowered` runs it), and the door emits the fp32 `exp` and the
/// product.
#[test]
fn a_narrow_over_the_widens_stagger_is_standard() {
    let (_, ops) = lowered("widen_exp_narrow", &["x", "out"], RN);
    assert_eq!(funcs(&ops), ["exp", "mul"], "the island's exp, then the product");
}

/// A transpose of 25 rows copies them into a 64-row buffer and transposes whole sticks; a whole
/// stick of rows transposes as it is, with no copy.
#[test]
fn a_transpose_of_rows_under_a_stick_transposes_a_padded_copy() {
    let count = |f: &[String], op: &str| f.iter().filter(|g| *g == op).count();
    let short = funcs(&lowered("transpose_short_rows", &["x", "out"], &[("R", 25), ("N", 64)]).1);
    assert_eq!(count(&short, "identity"), 1, "one padded copy: {short:?}");
    assert_eq!(count(&short, "ReStickifyOpHBM"), 1, "one transpose: {short:?}");
    let whole = funcs(&lowered("transpose_short_rows", &["x", "out"], &[("R", 64), ("N", 64)]).1);
    assert_eq!(count(&whole, "identity"), 0, "a whole stick of rows needs no copy: {whole:?}");
    assert_eq!(count(&whole, "ReStickifyOpHBM"), 1, "one transpose: {whole:?}");
}

/// One ramp read at two types is staged once per type: an fp16 lane buffer and an fp32 one.
#[test]
fn a_ramp_read_at_two_types_is_staged_at_each() {
    let (m, _) = lowered("shared_ramp_two_types", &["x", "out"], RN);
    let mut elems: Vec<_> = m
        .compiler_buffers
        .iter()
        .filter_map(|b| match b.contents() {
            triton_ktir::ir::BufferContents::Lanes(r) => Some(format!("{:?}", r.elem())),
            _ => None,
        })
        .collect();
    elems.sort();
    assert_eq!(elems, ["Some(F16)", "Some(F32)"], "one lane buffer per type the ramp is read at");
}

#[test]
fn a_row_minimum_is_the_devices_min() {
    let (_, ops) = lowered("row_min", &["x", "out"], RN);
    assert_eq!(funcs(&ops), ["min", "sub"], "the row minimum, then the per-row subtract");
}

#[test]
fn a_lane_ramp_read_as_fp16_is_a_float_constant_buffer() {
    let (m, ops) = lowered("lane_ramp_row", &["x", "out"], RN);
    assert_eq!(funcs(&ops), ["add"], "the ramp is a load; the convert folded away");
    assert_eq!(m.compiler_buffers.len(), 1, "one staged ramp");
}

#[test]
fn a_ramp_down_the_rows_is_staged_at_the_shape_it_is_read_at() {
    let (m, ops) = lowered("lane_ramp_column", &["x", "out"], RN);
    assert_eq!(funcs(&ops), ["add"], "the ramp is a per-row column operand");
    assert_eq!(m.compiler_buffers.len(), 1, "one staged ramp");
}

#[test]
fn a_pointwise_op_over_part_of_a_stick_walks_the_padded_stick() {
    let (_, ops) = lowered("narrow_row", &["x", "out"], &[("W", 8)]);
    assert_eq!(funcs(&ops), ["mul"]);
}

#[test]
fn a_broadcast_a_contraction_reads_is_materialized_by_the_byte_move() {
    let (_, ops) = lowered(
        "broadcast_into_dot",
        &["x", "w", "out"],
        &[("B", 4), ("M", 4), ("K", 64), ("N", 64)],
    );
    let f = funcs(&ops);
    assert_eq!(f.first().map(String::as_str), Some("identity"), "the spray, written once: {f:?}");
    assert!(f.len() > 1, "then the contraction: {f:?}");
}

#[test]
fn a_per_row_scalar_repeated_in_a_row_is_a_repeated_column() {
    let (_, ops) = lowered("row_scalars_inner", &["v", "w", "out"], &[("K", 8), ("G", 4), ("N", 64)]);
    let f = funcs(&ops);
    assert_eq!(
        f,
        ["mul", "sum", "identity", "mul"],
        "the row as a column (`I · v` folded), the column repeated, then the per-row multiply"
    );
}

#[test]
fn each_trips_table_row_is_a_row_vector_at_its_row() {
    let (_, ops) = lowered("route_rows", &["x", "r", "out"], &[("T", 64), ("E", 4), ("N", 64)]);
    let f = funcs(&ops);
    // Each trip: its row as a column (`I · v` folded), the per-row multiply, the accumulate (the
    // first trip's accumulate is into the zeros, folded away).
    let trip = ["mul", "sum", "mul"];
    let mut want: Vec<&str> = trip.to_vec();
    for _ in 1..4 {
        want.extend(trip);
        want.push("add");
    }
    assert_eq!(f, want);
}

/// [`each_trips_table_row_is_a_row_vector_at_its_row`]'s ops for a row two sticks wide (stored
/// width): the row-as-column multiply once per stick column.
fn two_stick_route_rows() -> Vec<&'static str> {
    let trip = ["mul", "mul", "sum", "mul"];
    let mut want: Vec<&str> = trip.to_vec();
    for _ in 1..4 {
        want.extend(trip);
        want.push("add");
    }
    want
}

/// A table row several sticks wide, at each trip's row: the row-as-column chain sprays it one stick
/// column at a time, each column reading the row at its own offset.
#[test]
fn each_trips_table_row_wider_than_a_stick_is_read_at_its_row() {
    let (_, ops) = lowered("route_rows", &["x", "r", "out"], &[("T", 128), ("E", 4), ("N", 64)]);
    assert_eq!(funcs(&ops), two_stick_route_rows());
}

/// A table row whose last stick is partial: the spray runs at the row's stored, stick-padded width.
#[test]
fn each_trips_table_row_ending_inside_a_stick_sprays_its_padded_width() {
    let (_, ops) = lowered("route_rows", &["x", "r", "out"], &[("T", 80), ("E", 4), ("N", 64)]);
    assert_eq!(funcs(&ops), two_stick_route_rows());
}

#[test]
fn one_computed_index_has_one_home_for_every_gather_of_it() {
    // The int door's own width: 64 entries, the device width its tiles plan at.
    let (m, _) = lowered("shared_index", &["a", "b", "out"], &[("V", 128), ("R", 64), ("N", 64)]);
    let indices = m
        .compiler_buffers
        .iter()
        .filter(|b| matches!(b.contents(), triton_ktir::ir::BufferContents::Index(_)))
        .count();
    assert_eq!(indices, 1, "the two gathers share the one spilled index");
}

#[test]
fn a_stored_leading_fold_writes_the_parameter_it_is_stored_to() {
    let (_, ops) = lowered("fold_to_store", &["x", "out"], &[("J", 4), ("N", 64)]);
    assert_eq!(funcs(&ops), ["maximum", "maximum"], "J = 4 halves in two levels");
}
