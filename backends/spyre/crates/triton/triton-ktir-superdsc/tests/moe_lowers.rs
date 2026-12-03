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

/// A routed-experts geometry: hidden width, expert intermediate width, experts.
#[derive(Clone, Copy)]
struct Geometry {
    h: i128,
    i: i128,
    e: i128,
}

/// The emulator tests' small geometry, with whole-stick expert lanes.
const SMALL: Geometry = Geometry { h: 128, i: 64, e: 64 };
/// gemma-4-26b-a4b's own (`configs/gemma4-moe/gemma-4-26b-a4b-it.json`: hidden 2816, moe intermediate
/// 704, 128 experts, top-8).
const GEMMA_4_26B: Geometry = Geometry { h: 2816, i: 704, e: 128 };

fn spec(kernel: &str, tokens: i128, g: Geometry) -> KernelSpec {
    let mut signature = HashMap::new();
    let mut ptrs = vec!["x", "router_logits", "gate", "up", "down", "per_expert_scale", "out"];
    if kernel == "moe_persistent" {
        ptrs.push("route_buf");
    }
    for p in ptrs {
        signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    // E = 64: the expert lanes are whole 64-element sticks, as a real MoE's are (gemma-4-26b: 128).
    for (k, v) in [("TOKENS", tokens), ("H", g.h), ("I", g.i), ("E", g.e), ("TOP_K", 8)] {
        signature.insert(k.to_string(), ArgSpec::parse("constexpr").expect("constexpr"));
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    signature.insert("ROUTE_SCALE".to_string(), ArgSpec::parse("constexpr").expect("constexpr"));
    constexprs.insert("ROUTE_SCALE".to_string(), Val::Float(0.25));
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

fn lowered(kernel: &str, tokens: i128, g: Geometry) -> Result<Vec<Op>, String> {
    let spec = spec(kernel, tokens, g);
    let src = std::fs::read_to_string(&spec.file).expect("read the kernel");
    let mut tt = triton_frontend::codegen::compile(&src, &spec, Target::spyre())
        .map_err(|e| format!("front end: {e}"))?;
    triton_frontend::opt::make_ttir(&mut tt).map_err(|e| format!("make_ttir: {e}"))?;
    let mut m = triton_ktir::from_ttir::convert(&tt).map_err(|e| format!("from_ttir: {e}"))?;
    triton_ktir::make_ktir(&mut m, &[1]).map_err(|e| format!("make_ktir: {e}"))?;
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).map_err(|e| format!("to_ktir: {e}"))?;    // `Program::Sample` is the label the case table's probes ride to the whole-function walk; the
    // walk reads no fact off it.
    let node = triton_ktir_superdsc::node_for(&m, Program::Sample).map_err(|e| format!("node: {e:?}"))?;
    // The bake's arrangement propagation over the same program (`graph_wiring`).
    ktir_superdsc::emit::whole_function::staggered_sources::<ktir_core::ddl_binds::Baked>(&node)
        .map_err(|e| format!("arrangement: {}", e.message))?;
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let flat = ktir_superdsc::emit::loop_fold::flatten(&node).map_err(|e| format!("flatten: {e:?}"))?;
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).map_err(|e| format!("regions: {e:?}"))?;
    let layout =
        triton_ktir_superdsc::layout::for_regions(&node, &regions).map_err(|e| format!("layout: {e}"))?;
    // The expert banks — `gate`, `up`, `down`, parameters 2..=4 — are allocated row-outermost, each
    // expert's block one contiguous slab, as torch-spyre lays a `[E, ·, ·]` pool out and as the
    // paged KV cache is allocated: a gather of an expert is then one slab.
    for (i, pool) in node.bindings.iter().enumerate().take(5).skip(2) {
        layout
            .allocate_row_outermost::<ktir_superdsc::superdsc_opspec::Fp16>(pool.get())
            .map_err(|e| format!("pool {i}: {}", e.0))?;
    }
    triton_ktir_superdsc::emit_whole(&node, Some(&layout)).map_err(|e| format!("door: {e:?}"))
}

#[test]
fn the_gathered_entry_point_lowers_to_superdsc() {
    let ops = lowered("moe_gathered", 1, SMALL).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    assert!(!ops.is_empty(), "moe_gathered emitted no ops");
}

#[test]
fn the_persistent_entry_point_lowers_to_superdsc() {
    // The persistent form runs past the gathered form's tokens (R:1155), at a whole stick of them:
    // its route is stored expert-major through a transpose, which the device states over whole
    // sticks of both extents.
    let ops = lowered("moe_persistent", 64, SMALL).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    assert!(!ops.is_empty(), "moe_persistent emitted no ops");
}

#[test]
fn the_gathered_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops = lowered("moe_gathered", 1, GEMMA_4_26B).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    eprintln!("moe_gathered at gemma-4-26b: {} descriptors {:?}", ops.len(), histogram(&ops));
    assert!(!ops.is_empty());
}

/// A decode batch and the prompt chunks under a stick: every token count is rows of the one
/// program, its route transposed through the padded copy.
#[test]
fn the_persistent_entry_point_lowers_a_batch_at_gemma_4_26b_geometry() {
    // The decode batches and the prompt chunks the bake's ladder asks for.
    let failed: Vec<String> = [2, 4, 8, 16, 25, 32, 35, 64, 71, 80, 88, 96, 112, 128]
        .into_iter()
        .filter_map(|tokens| match lowered("moe_persistent", tokens, GEMMA_4_26B) {
            Ok(ops) if !ops.is_empty() => None,
            Ok(_) => Some(format!("{tokens} tokens: no ops")),
            Err(e) => Some(format!("{tokens} tokens: {e}")),
        })
        .collect();
    assert!(failed.is_empty(), "moe_persistent:\n{}", failed.join("\n"));
}

#[test]
fn the_persistent_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops =
        lowered("moe_persistent", 64, GEMMA_4_26B).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    eprintln!("moe_persistent at gemma-4-26b: {} descriptors {:?}", ops.len(), histogram(&ops));
    assert!(!ops.is_empty());
}

/// Each device op's descriptor count, the price's first term.
fn histogram(ops: &[Op]) -> std::collections::BTreeMap<String, usize> {
    let mut h = std::collections::BTreeMap::new();
    for o in ops {
        for c in o.dsc().dscs_.dsc().computeOp_.iter() {
            *h.entry(c.opFuncName.to_string()).or_insert(0) += 1;
        }
    }
    h
}
