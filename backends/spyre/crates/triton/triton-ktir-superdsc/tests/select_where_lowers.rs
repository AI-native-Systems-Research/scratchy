// SPDX-License-Identifier: Apache-2.0
//! `tl.where(x == y, a, b)` from Triton source to SuperDSC (`test-fixtures/select_where.py`): the
//! compare is the `equal` mask and the select is the device's `where3` over it.

use std::collections::HashMap;
use std::path::PathBuf;

use ktir_superdsc::ktir_node::Program;
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

fn lowered(kernel: &str, ptrs: &[&str]) -> Vec<Op> {
    let mut signature = HashMap::new();
    for p in ptrs {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").expect("pointer spec"),
        );
    }
    let mut constexprs = HashMap::new();
    for (k, v) in [("R", 64), ("N", 64)] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures/select_where.py");
    let spec = KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: file.to_string_lossy().into_owned(),
    };
    let src = std::fs::read_to_string(&file).expect("read the fixture");
    let mut tt =
        triton_frontend::codegen::compile(&src, &spec, Target::spyre()).expect("front end");
    triton_frontend::opt::make_ttir(&mut tt).expect("make_ttir");
    let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
    triton_ktir::make_ktir(&mut m, &[1]).expect("make_ktir");
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).expect("to_ktir");
    // `Program::Sample` is the label the case table's probes ride to the whole-function walk; the
    // walk reads no fact off it.
    let node = triton_ktir_superdsc::node_for(&m, Program::Sample).expect("node");
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let flat = ktir_superdsc::emit::loop_fold::flatten(&node).expect("flatten");
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).expect("regions");
    let layout = triton_ktir_superdsc::layout::for_regions(&node, &regions).expect("layout");
    triton_ktir_superdsc::emit_whole(&node, Some(&layout))
        .unwrap_or_else(|e| panic!("{kernel}: {e:?}"))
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

#[test]
fn a_select_on_an_equality_is_equal_then_where3() {
    let ops = lowered("select_where", &["x", "y", "a", "b", "out"]);
    assert_eq!(
        funcs(&ops),
        ["equal", "where3"],
        "the mask, then the device's select"
    );
}

#[test]
fn the_masking_select_lowers_the_same_way() {
    let ops = lowered("select_where_masking", &["x", "y", "b", "out"]);
    let f = funcs(&ops);
    assert!(
        f.first().map(String::as_str) == Some("equal")
            && f.last().map(String::as_str) == Some("where3"),
        "the mask first, the device's select last; got {f:?}"
    );
}
