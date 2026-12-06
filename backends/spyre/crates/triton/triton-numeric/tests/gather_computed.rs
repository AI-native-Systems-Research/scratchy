// SPDX-License-Identifier: Apache-2.0
//! A GATHER OF COMPUTED INDICES, EXECUTED: `test-fixtures/gather_computed.py` through the front end,
//! `make_ktir` (whose `spill_gather_indices` gives the computed index its buffer) and the emulator,
//! against `out[t] = 2 · table[base[t] + step[t]]` computed here.
//!
//! The kernel as written states no index buffer; the lowered program has one more parameter than
//! the kernel — the compiler-placed `[T]` int32 index buffer, appended last — and its output equals
//! the hand-spilled kernel's (which states that buffer itself) and the host's, exactly: the rows are
//! copied and doubled, both exact in f16.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use ktir_emulator::interpreter::Arg;
use ktir_emulator::latency::HardwareConfig;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

const SRC: &str = include_str!("../../test-fixtures/gather_computed.py");

/// 64 indices: the door's int32 add takes whole 64-element extents.
const T: usize = 64;
const E: usize = 64;
const D: usize = 64;

fn spec(kernel: &str, ptrs: &[(&str, &str)]) -> KernelSpec {
    let mut signature = HashMap::new();
    for (k, v) in ptrs {
        signature.insert(k.to_string(), ArgSpec::parse(v).expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    for (k, v) in [("T", T), ("E", E), ("D", D)] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), Val::Int(v as i128));
    }
    KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: "gather_computed.py".to_string(),
    }
}

/// A lowered kernel and the buffers the compiler appended to its parameters.
struct Lowered {
    f: IRFunction<'static>,
    compiler_buffers: Vec<triton_ktir::ir::CompilerBuffer>,
}

fn lowered(spec: &KernelSpec) -> Lowered {
    let k = &spec.kernel;
    let mut tt = codegen::compile(SRC, spec, Target::spyre())
        .unwrap_or_else(|e| panic!("{k}: codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("{k}: make_ttir refused: {e}"));
    let mut m = triton_ktir::from_ttir::convert(&tt)
        .unwrap_or_else(|e| panic!("{k}: from_ttir refused: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("{k}: make_ktir refused: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("{k}: to_ktir refused: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("{k}: to_ktir_emit refused: {e}"));
    Lowered {
        f,
        compiler_buffers: m.compiler_buffers.clone(),
    }
}

struct Inputs {
    base: Vec<i32>,
    step: Vec<i32>,
    table: Vec<f64>,
}

fn inputs() -> Inputs {
    // Every index `base + step` lands in `[0, E)`, and they repeat and skip rows.
    let base: Vec<i32> = (0..T).map(|t| ((t * 37) % 32) as i32).collect();
    let step: Vec<i32> = (0..T).map(|t| ((t * 11 + 5) % 32) as i32).collect();
    let table: Vec<f64> = (0..E * D)
        .map(|i| (((i * 7) % 13) as f64 - 6.0) * 0.25)
        .collect();
    Inputs { base, step, table }
}

fn expected(x: &Inputs) -> Vec<f64> {
    let mut out = vec![0.0; T * D];
    for t in 0..T {
        let row = (x.base[t] + x.step[t]) as usize;
        for d in 0..D {
            out[t * D + d] = 2.0 * x.table[row * D + d];
        }
    }
    out
}

/// Execute `l`: the kernel's four shared buffers, the hand-spilled kernel's own `idx_buf` when
/// `own_index_buffer`, then each compiler buffer from `l`'s list; returns `out`.
fn executed(l: &Lowered, x: &Inputs, own_index_buffer: bool) -> Vec<f64> {
    let f = &l.f;
    let i32b = |v: &[i32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    let mut bound = vec![
        (i32b(&x.base), vec![T], DType::I32),
        (i32b(&x.step), vec![T], DType::I32),
        (f16b(&x.table), vec![E, D], DType::F16),
        (f16b(&vec![0.0; T * D]), vec![T, D], DType::F16),
    ];
    if own_index_buffer {
        bound.push((i32b(&[0; T]), vec![T], DType::I32));
    }
    bound.extend(
        l.compiler_buffers
            .iter()
            .map(triton_numeric::bound_compiler_buffer),
    );
    assert_eq!(
        bound.len(),
        params.len(),
        "every parameter is bound, each exactly once"
    );
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    raw.get(&params[3])
        .expect("`out` is written")
        .data
        .iter()
        .map(|&v| v as f64)
        .collect()
}

#[test]
fn a_computed_index_is_given_one_compiler_placed_buffer() {
    let plain = lowered(&spec(
        "gather_computed",
        &[
            ("base", "*i32"),
            ("step", "*i32"),
            ("table", "*fp16"),
            ("out", "*fp16"),
        ],
    ));
    assert_eq!(
        plain.compiler_buffers.len(),
        1,
        "one computed gather, one compiler buffer"
    );
    assert!(
        matches!(
            plain.compiler_buffers[0].contents(),
            triton_ktir::ir::BufferContents::Index(n) if n.get() as usize == T
        ),
        "it is an index buffer holding the T indices"
    );
    assert_eq!(
        plain.f.arguments.len(),
        5,
        "the kernel's four parameters, then the one index buffer the compiler appended"
    );
    let spilled = lowered(&spec(
        "gather_computed_spilled",
        &[
            ("base", "*i32"),
            ("step", "*i32"),
            ("table", "*fp16"),
            ("out", "*fp16"),
            ("idx_buf", "*i32"),
        ],
    ));
    assert!(
        spilled.compiler_buffers.is_empty(),
        "a gather of indices the kernel stored and loaded itself gets no compiler buffer"
    );
}

#[test]
fn the_gathered_rows_are_the_computed_indices_rows() {
    let x = inputs();
    let want = expected(&x);
    let plain = executed(
        &lowered(&spec(
            "gather_computed",
            &[
                ("base", "*i32"),
                ("step", "*i32"),
                ("table", "*fp16"),
                ("out", "*fp16"),
            ],
        )),
        &x,
        false,
    );
    let spilled = executed(
        &lowered(&spec(
            "gather_computed_spilled",
            &[
                ("base", "*i32"),
                ("step", "*i32"),
                ("table", "*fp16"),
                ("out", "*fp16"),
                ("idx_buf", "*i32"),
            ],
        )),
        &x,
        true,
    );
    assert_eq!(
        plain, want,
        "the compiler-spilled gather differs from the host's"
    );
    assert_eq!(
        spilled, want,
        "the hand-spilled gather differs from the host's"
    );
    // The control: a gather that read the table at its base (index 0 for every row) is wrong here.
    let at_base: Vec<f64> = (0..T * D).map(|i| 2.0 * x.table[i % D]).collect();
    assert_ne!(
        want, at_base,
        "the inputs cannot tell a real gather from a read at the base"
    );
}
