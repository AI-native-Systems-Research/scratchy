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
fn lowered(
    kernel: &str,
    ptrs: &[&str],
    consts: &[(&str, i128)],
) -> (triton_ktir::ir::Module, Vec<Op>) {
    let mut signature = HashMap::new();
    for p in ptrs {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").expect("pointer spec"),
        );
    }
    let mut constexprs = HashMap::new();
    for &(k, v) in consts {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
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
    let mut m =
        triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("{kernel}: from_ttir: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("{kernel}: make_ktir: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("{kernel}: to_ktir: {e}"));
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
                .compute_op
                .iter()
                .map(|c| c.op_func_name.to_string())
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
    assert_eq!(
        funcs(&ops),
        ["exp", "mul"],
        "the island's exp, then the product"
    );
}

/// A transpose of 25 rows copies them into a 64-row buffer and transposes whole sticks; a whole
/// stick of rows transposes as it is, with no copy.
#[test]
fn a_transpose_of_rows_under_a_stick_transposes_a_padded_copy() {
    let count = |f: &[String], op: &str| f.iter().filter(|g| *g == op).count();
    let short = funcs(
        &lowered(
            "transpose_short_rows",
            &["x", "out"],
            &[("R", 25), ("N", 64)],
        )
        .1,
    );
    assert_eq!(count(&short, "identity"), 1, "one padded copy: {short:?}");
    assert_eq!(
        count(&short, "ReStickifyOpHBM"),
        1,
        "one transpose: {short:?}"
    );
    let whole = funcs(
        &lowered(
            "transpose_short_rows",
            &["x", "out"],
            &[("R", 64), ("N", 64)],
        )
        .1,
    );
    assert_eq!(
        count(&whole, "identity"),
        0,
        "a whole stick of rows needs no copy: {whole:?}"
    );
    assert_eq!(
        count(&whole, "ReStickifyOpHBM"),
        1,
        "one transpose: {whole:?}"
    );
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
    assert_eq!(
        elems,
        ["Some(F16)", "Some(F32)"],
        "one lane buffer per type the ramp is read at"
    );
}

/// The relayout a row reduction read as a vector takes: the diagonal clamp's minimum, then the
/// fold of its rows (a maximum reassociates, so the fold halves: `log₂ rows` combines).
fn relaid(rows: usize) -> Vec<&'static str> {
    let mut want = vec!["minimum"];
    want.extend(std::iter::repeat_n("maximum", rows.ilog2() as usize));
    want
}

/// A row reduction's result stored as a vector: the per-row values relaid as a row.
#[test]
fn a_row_reduction_stored_as_a_vector_is_relaid_as_a_row() {
    let (_, ops) = lowered("row_max_vector", &["x", "out"], &[("R", 8), ("N", 64)]);
    let mut want = vec!["max"];
    want.extend(relaid(8));
    assert_eq!(funcs(&ops), want);
}

/// A row reduction's result cast to int32 and read as a gather's index: relaid as a row before
/// the cast, so the index the gather reads is the vector in order.
#[test]
fn a_row_reduction_indexes_a_gather() {
    let (m, ops) = lowered(
        "row_max_gather",
        &["x", "t", "out"],
        &[("R", 8), ("N", 64), ("V", 128)],
    );
    // The widen, the row max, its relayout, the index cast, the gathered rows, the add.
    let mut want = vec!["dl16tofp32", "max"];
    want.extend(relaid(8));
    want.extend(["fp32toint32", "identity", "add"]);
    assert_eq!(funcs(&ops), want);
    let clamps = m
        .compiler_buffers
        .iter()
        .filter(|b| {
            matches!(
                b.contents(),
                triton_ktir::ir::BufferContents::DiagonalClamp(_)
            )
        })
        .count();
    assert_eq!(clamps, 1, "one diagonal clamp relays the reduced vector");
}

/// A row top-k's ops on the device pair member `member`: the rows copied to whole sticks,
/// transposed onto the device's token stick, the member at the `K` slots, its slots copied to a
/// whole-stick landing, transposed back and copied to the `[R, K]` store.
fn topk_member(member: &'static str) -> [&'static str; 6] {
    [
        "identity",
        "ReStickifyOpHBM",
        member,
        "identity",
        "ReStickifyOpHBM",
        "identity",
    ]
}

/// A row top-k stated as its rounds is the device's top-k pair: the values and the indices.
#[test]
fn a_row_topk_is_the_devices_topk_pair() {
    let (_, ops) = lowered(
        "row_topk",
        &["x", "vals", "idxs"],
        &[("R", 64), ("N", 128), ("K", 8)],
    );
    let want: Vec<&str> = [topk_member("topkvalue"), topk_member("topkindex")].concat();
    assert_eq!(funcs(&ops), want);
}

/// One row: the same pair, its rows padded to a stick of tokens.
#[test]
fn a_one_row_topk_is_the_devices_topk_pair() {
    let (_, ops) = lowered(
        "row_topk",
        &["x", "vals", "idxs"],
        &[("R", 1), ("N", 128), ("K", 8)],
    );
    let want: Vec<&str> = [topk_member("topkvalue"), topk_member("topkindex")].concat();
    assert_eq!(funcs(&ops), want);
}

/// One row per trip of an unrolled walk: every trip's rounds are the device pair over its own row,
/// though the trips share the ramps and the slot compares — the chain's constants, not its
/// interiors — and no round lowers op by op.
#[test]
fn a_row_topk_per_trip_is_the_devices_topk_pair_per_trip() {
    let trips = 4;
    let f = funcs(
        &lowered(
            "row_topk_per_trip",
            &["x", "vals", "idxs"],
            &[("T", trips), ("N", 128), ("K", 8)],
        )
        .1,
    );
    let count = |g: &str| f.iter().filter(|h| *h == g).count();
    assert_eq!(
        (count("topkvalue"), count("topkindex")),
        (trips as usize, trips as usize),
        "one pair a trip: {f:?}"
    );
    assert!(
        f.iter().all(|g| g != "max" && g != "min" && g != "equal"),
        "no round lowers op by op: {f:?}"
    );
}

/// The near misses lower op by op: rounds that take the highest lane among equals (another tie
/// rule), and rounds whose lanes taken are read outside them (an interior the pair would destroy).
#[test]
fn rounds_that_are_not_the_devices_topk_lower_op_by_op() {
    let shape: &[(&str, i128)] = &[("R", 64), ("N", 128), ("K", 2)];
    for (kernel, ptrs) in [
        ("row_topk_highest_lane", ["x", "vals", "idxs"]),
        ("row_topk_taken_read", ["x", "vals", "used"]),
    ] {
        let f = funcs(&lowered(kernel, &ptrs, shape).1);
        assert!(
            f.iter().all(|g| !g.starts_with("topk")) && f.iter().any(|g| g == "max"),
            "{kernel}: {f:?}"
        );
    }
}

/// Rounds read only through their last marking are the device's indices and `keepbyindex`: the
/// pair member, then the keep — its values and lanes onto the token stick, the kept values off it.
#[test]
fn a_keep_of_the_lanes_taken_is_the_devices_keepbyindex() {
    let (_, ops) = lowered(
        "row_topk_keep",
        &["x", "out"],
        &[("R", 64), ("N", 128), ("K", 8)],
    );
    let want: Vec<&str> = [
        &topk_member("topkindex")[..],
        &[
            "identity",
            "ReStickifyOpHBM",
            "identity",
            "ReStickifyOpHBM",
            "identity",
            "keepbyindex",
            "ReStickifyOpHBM",
            "identity",
        ],
    ]
    .concat();
    assert_eq!(funcs(&ops), want);
}

/// A keep at another constant than the rounds mark is no keep of the lanes taken: op by op.
#[test]
fn a_keep_at_another_mark_lowers_op_by_op() {
    let f = funcs(
        &lowered(
            "row_topk_keep_other_mark",
            &["x", "out"],
            &[("R", 64), ("N", 128), ("K", 2)],
        )
        .1,
    );
    assert!(
        f.iter()
            .all(|g| !g.starts_with("topk") && g != "keepbyindex")
            && f.iter().any(|g| g == "max"),
        "{f:?}"
    );
}

/// A select on a ramp compare that holds at every lane is its true operand: the sum alone.
#[test]
fn a_select_on_a_ramp_compare_true_at_every_lane_is_its_operand() {
    let (_, ops) = lowered("ramp_mask_uniform", &["x", "out"], RN);
    assert_eq!(funcs(&ops), ["add"]);
}

/// A row reduction expanded to the `[R, 1]` column it is held as moves no byte: the sum, then the
/// per-row product.
#[test]
fn a_row_reduction_expanded_to_its_column_moves_no_byte() {
    let (_, ops) = lowered("row_sum_column", &["x", "w", "out"], RN);
    assert_eq!(funcs(&ops), ["sum", "mul"]);
}

/// A column read through a broadcast and directly: the sum, the broadcast product, the direct one.
#[test]
fn a_column_read_through_a_broadcast_and_directly_lowers_both_readers() {
    let (_, ops) = lowered("column_read_twice", &["x", "w", "out", "col"], RN);
    assert_eq!(funcs(&ops), ["sum", "mul", "mul"]);
}

/// A max over the axis its operand is broadcast along is the column: nothing for it, then the
/// per-row product.
#[test]
fn a_max_over_a_broadcast_axis_is_the_column() {
    let (_, ops) = lowered("max_of_broadcast_column", &["x", "c", "out"], RN);
    assert_eq!(funcs(&ops), ["mul"]);
}

#[test]
fn a_row_minimum_is_the_devices_min() {
    let (_, ops) = lowered("row_min", &["x", "out"], RN);
    assert_eq!(
        funcs(&ops),
        ["min", "sub"],
        "the row minimum, then the per-row subtract"
    );
}

#[test]
fn a_lane_ramp_read_as_fp16_is_a_float_constant_buffer() {
    let (m, ops) = lowered("lane_ramp_row", &["x", "out"], RN);
    assert_eq!(
        funcs(&ops),
        ["add"],
        "the ramp is a load; the convert folded away"
    );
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
    assert_eq!(
        f.first().map(String::as_str),
        Some("identity"),
        "the spray, written once: {f:?}"
    );
    assert!(f.len() > 1, "then the contraction: {f:?}");
}

#[test]
fn a_per_row_scalar_repeated_in_a_row_is_a_repeated_column() {
    let (_, ops) = lowered(
        "row_scalars_inner",
        &["v", "w", "out"],
        &[("K", 8), ("G", 4), ("N", 64)],
    );
    let f = funcs(&ops);
    assert_eq!(
        f,
        ["mul", "sum", "identity", "mul"],
        "the row as a column (`I · v` folded), the column repeated, then the per-row multiply"
    );
}

#[test]
fn each_trips_table_row_is_a_row_vector_at_its_row() {
    let (_, ops) = lowered(
        "route_rows",
        &["x", "r", "out"],
        &[("T", 64), ("E", 4), ("N", 64)],
    );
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
    let (_, ops) = lowered(
        "route_rows",
        &["x", "r", "out"],
        &[("T", 128), ("E", 4), ("N", 64)],
    );
    assert_eq!(funcs(&ops), two_stick_route_rows());
}

/// A table row whose last stick is partial: the spray runs at the row's stored, stick-padded width.
#[test]
fn each_trips_table_row_ending_inside_a_stick_sprays_its_padded_width() {
    let (_, ops) = lowered(
        "route_rows",
        &["x", "r", "out"],
        &[("T", 80), ("E", 4), ("N", 64)],
    );
    assert_eq!(funcs(&ops), two_stick_route_rows());
}

#[test]
fn one_computed_index_has_one_home_for_every_gather_of_it() {
    // The int door's own width: 64 entries, the device width its tiles plan at.
    let (m, _) = lowered(
        "shared_index",
        &["a", "b", "out"],
        &[("V", 128), ("R", 64), ("N", 64)],
    );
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
    assert_eq!(
        funcs(&ops),
        ["maximum", "maximum"],
        "J = 4 halves in two levels"
    );
}

/// One fold a trip, each stored at its own row of the output: the store's window is the trip's
/// row, never the hull of every trip's stores, so each trip squares its block and halves it in two
/// levels.
#[test]
fn a_stored_leading_fold_per_trip_writes_its_own_row() {
    let (_, ops) = lowered(
        "fold_to_store_per_trip",
        &["x", "out"],
        &[("T", 4), ("J", 4), ("N", 64)],
    );
    assert_eq!(
        funcs(&ops),
        ["mul", "maximum", "maximum"].repeat(4),
        "4 trips of the square and 2 levels"
    );
}
