// SPDX-License-Identifier: Apache-2.0
//! A GATHER OF COMPUTED INDICES, FROM TRITON SOURCE TO SUPERDSC.
//!
//! `test-fixtures/gather_computed.py`'s `gather_computed` — `out = 2 · table[base + step]`, the
//! indices computed by the kernel — through the front end, `make_ktir` (whose
//! `spill_gather_indices` gives the computed index its buffer), `to_ktir` and the whole-function
//! door. The door emits the gathered rows' materialization — a KERNEL-less `identity` carrying the
//! indirect-access index, its value operand the TABLE — and the `addf` that doubles them reads the
//! materialization, never the table at its base (the wrong-rows trap).

use std::collections::HashMap;
use std::path::PathBuf;

use ktir_superdsc::ktir_node::Program;
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

fn spec() -> KernelSpec {
    let mut signature = HashMap::new();
    for (p, t) in [
        ("base", "*i32"),
        ("step", "*i32"),
        ("table", "*fp16"),
        ("out", "*fp16"),
    ] {
        signature.insert(p.to_string(), ArgSpec::parse(t).expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    // T = 64: the door's int32 add takes whole 64-element extents.
    for (k, v) in [("T", 64), ("E", 64), ("D", 64)] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    KernelSpec {
        kernel: "gather_computed".to_string(),
        signature,
        constexprs,
        file: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../test-fixtures/gather_computed.py")
            .to_string_lossy()
            .into_owned(),
    }
}

fn lowered() -> Vec<Op> {
    let spec = spec();
    let src = std::fs::read_to_string(&spec.file).expect("read the fixture");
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
        .expect("the whole-function door lowers it")
}

fn func_names(op: &Op) -> Vec<String> {
    op.dsc()
        .dscs_
        .dsc()
        .compute_op
        .iter()
        .map(|c| c.op_func_name.to_string())
        .collect()
}

fn is_gathered_copy(op: &Op) -> bool {
    op.dsc().dscs_.dsc().compute_op.iter().any(|c| {
        c.op_func_name.to_string() == "identity" && !c.indirect_access_index_labeled_ds.is_empty()
    })
}

/// Every allocate node's base address in `op`'s descriptor.
fn alloc_bases(op: &Op) -> Vec<u64> {
    op.dsc()
        .placed()
        .filter(|n| n.node_type == "allocate")
        .map(|n| n.base())
        .collect()
}

fn value_tensor_base(op: &Op) -> Option<u64> {
    op.dsc()
        .placed()
        .find(|n| {
            n.node_type == "allocate"
                && matches!(
                    n.indirection,
                    ktir_superdsc::wire::Indirection::Value { .. }
                )
        })
        .map(|n| n.base())
}

#[test]
fn the_computed_gather_lowers_to_a_gathered_copy_and_the_add_reads_the_copy() {
    let ops = lowered();
    let names: Vec<Vec<String>> = ops.iter().map(func_names).collect();
    let copies: Vec<&Op> = ops.iter().filter(|o| is_gathered_copy(o)).collect();
    assert!(
        !copies.is_empty(),
        "no gathered identity copy among {names:?}"
    );
    let table = value_tensor_base(copies[0]).expect("the copy's value alloc");
    for c in &copies {
        assert_eq!(
            value_tensor_base(c),
            Some(table),
            "every copy leg gathers from the one table"
        );
    }
    // The doubling: the f16 add after the copies. It reads the materialization, so no allocate
    // of its descriptor sits at the table's base.
    let last = ops.last().expect("ops");
    assert!(
        !is_gathered_copy(last),
        "the program's last op is the doubling, not a copy: {names:?}"
    );
    assert!(
        alloc_bases(last).len() >= 2,
        "the doubling declares its operand and output allocations (else the next check is vacuous): \
         {names:?}"
    );
    assert!(
        !alloc_bases(last).contains(&table),
        "the doubling reads the table at its base ({table:#x}) — the wrong-rows trap: {names:?}"
    );
}
