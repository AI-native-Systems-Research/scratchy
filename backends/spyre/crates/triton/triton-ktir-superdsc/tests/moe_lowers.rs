// SPDX-License-Identifier: Apache-2.0
//! `kernels/moe.py`'s two entry points, from Triton source to SuperDSC: the front end, `make_ktir`,
//! `to_ktir` and the whole-function door, at the emulator tests' small geometry with whole-stick
//! expert lanes.

use std::collections::HashMap;
use std::path::PathBuf;

use ktir_superdsc::ktir_node::Program;
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

fn spec(kernel: &str, tokens: i128) -> KernelSpec {
    let mut signature = HashMap::new();
    let mut ptrs = vec!["x", "router_logits", "gate_w", "up_w", "down_w", "out"];
    if kernel == "moe_persistent" {
        ptrs.push("route_buf");
    }
    for p in ptrs {
        signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    // E = 64: the expert lanes are whole 64-element sticks, as a real MoE's are (gemma-4-26b: 128).
    for (k, v) in [("TOKENS", tokens), ("H", 128), ("I", 64), ("E", 64), ("TOP_K", 8), ("STICK", 64)] {
        signature.insert(k.to_string(), ArgSpec::parse("constexpr").expect("constexpr"));
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../kernels/moe.py")
            .to_string_lossy()
            .into_owned(),
    }
}

fn lowered(kernel: &str, tokens: i128) -> Result<Vec<Op>, String> {
    let spec = spec(kernel, tokens);
    let src = std::fs::read_to_string(&spec.file).expect("read the kernel");
    let mut tt = triton_frontend::codegen::compile(&src, &spec, Target::spyre())
        .map_err(|e| format!("front end: {e}"))?;
    triton_frontend::opt::make_ttir(&mut tt).map_err(|e| format!("make_ttir: {e}"))?;
    let mut m = triton_ktir::from_ttir::convert(&tt).map_err(|e| format!("from_ttir: {e}"))?;
    triton_ktir::make_ktir(&mut m, &[1]).map_err(|e| format!("make_ktir: {e}"))?;
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).map_err(|e| format!("to_ktir: {e}"))?;    // `Program::Sample` is the label the case table's probes ride to the whole-function walk; the
    // walk reads no fact off it.
    let node = triton_ktir_superdsc::node_for(&m, Program::Sample).map_err(|e| format!("node: {e:?}"))?;
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let flat = ktir_superdsc::emit::loop_fold::flatten(&node).map_err(|e| format!("flatten: {e:?}"))?;
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).map_err(|e| format!("regions: {e:?}"))?;
    let layout =
        triton_ktir_superdsc::layout::for_regions(&node, &regions).map_err(|e| format!("layout: {e}"))?;
    // The expert pools — `gate_w`, `up_w`, `down_w`, parameters 2..=4 — are allocated
    // row-outermost, each expert's block one contiguous slab, as torch-spyre lays a `[E, ·, ·]`
    // pool out and as the paged KV cache is allocated: a gather of an expert is then one slab.
    for (i, pool) in node.bindings.iter().enumerate().take(5).skip(2) {
        layout
            .allocate_row_outermost::<ktir_superdsc::superdsc_opspec::Fp16>(pool.get())
            .map_err(|e| format!("pool {i}: {}", e.0))?;
    }
    triton_ktir_superdsc::emit_whole(&node, Some(&layout)).map_err(|e| format!("door: {e:?}"))
}

#[test]
fn the_gathered_entry_point_lowers_to_superdsc() {
    let ops = lowered("moe_gathered", 1).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    assert!(!ops.is_empty(), "moe_gathered emitted no ops");
}

#[test]
fn the_persistent_entry_point_lowers_to_superdsc() {
    // The persistent form runs past the gathered form's tokens (R:1155), at a whole stick of them:
    // its route is stored expert-major through a transpose, which the device states over whole
    // sticks of both extents.
    let ops = lowered("moe_persistent", 64).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    assert!(!ops.is_empty(), "moe_persistent emitted no ops");
}
