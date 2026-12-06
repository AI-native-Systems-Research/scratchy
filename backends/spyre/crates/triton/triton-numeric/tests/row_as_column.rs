// SPDX-License-Identifier: Apache-2.0
//! A ROW VECTOR RESHAPED INTO A COLUMN, EXECUTED: `test-fixtures/row_as_column.py` through the front
//! end, `make_ktir` (whose `relayout_row_vectors` lowers the reshape to the identity contraction) and
//! the emulator, against `out[i, j] = y[i, j] · x[i]` computed here — exactly, since every value is a
//! small integer and the contraction adds one product by 1.0 to products by 0.0.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use ktir_core::opkind::OpKind;
use ktir_emulator::interpreter::Arg;
use ktir_emulator::latency::HardwareConfig;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;
use triton_ktir::ir::{BufferContents, CompilerBuffer};

const SRC: &str = include_str!("../../test-fixtures/row_as_column.py");
const N: usize = 64;

fn lowered() -> (IRFunction<'static>, Vec<CompilerBuffer>) {
    let mut signature = HashMap::new();
    for p in ["x", "y", "out"] {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").expect("pointer spec"),
        );
    }
    signature.insert(
        "N".to_string(),
        ArgSpec::parse("constexpr").expect("constexpr"),
    );
    let constexprs = HashMap::from([("N".to_string(), Val::Int(N as i128))]);
    let spec = KernelSpec {
        kernel: "row_as_column".to_string(),
        signature,
        constexprs,
        file: "row_as_column.py".to_string(),
    };
    let mut tt = codegen::compile(SRC, &spec, Target::spyre()).expect("front end");
    opt::make_ttir(&mut tt).expect("make_ttir");
    let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
    triton_ktir::make_ktir(&mut m, &[1]).expect("make_ktir");
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).expect("to_ktir");
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global()).expect("to_ktir_emit");
    (f, m.compiler_buffers.clone())
}

#[test]
fn the_reshape_is_one_identity_contraction() {
    let (f, buffers) = lowered();
    assert!(
        matches!(buffers.as_slice(), [b] if matches!(b.contents(), BufferContents::Identity(id) if id.n().get() as usize == N)),
        "one compiler buffer, the [N, N] identity; got {buffers:?}"
    );
    assert_eq!(f.arguments.len(), 4, "x, y, out, then the identity buffer");
    assert!(
        f.ops_deep()
            .iter()
            .any(|o| o.op_type == OpKind::LinalgReduce),
        "the relayout is a row reduction"
    );
}

#[test]
fn the_column_holds_the_rows_values() {
    let (f, buffers) = lowered();
    let x: Vec<f64> = (0..N).map(|i| ((i * 5) % 7) as f64 - 3.0).collect();
    let y: Vec<f64> = (0..N * N).map(|k| ((k * 3) % 5) as f64 - 2.0).collect();
    let want: Vec<f64> = (0..N * N).map(|k| y[k] * x[k / N]).collect();
    // The control: the row read as if it were already a column — the trap — is different here.
    let read_as_row: Vec<f64> = (0..N * N).map(|k| y[k] * x[k % N]).collect();
    assert_ne!(
        want, read_as_row,
        "the inputs cannot tell a column from the row"
    );
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    let mut bound = vec![
        (f16b(&x), vec![1, N], DType::F16),
        (f16b(&y), vec![N, N], DType::F16),
        (f16b(&vec![0.0; N * N]), vec![N, N], DType::F16),
    ];
    bound.extend(buffers.iter().map(triton_numeric::bound_compiler_buffer));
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
        &f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    let got: Vec<f64> = raw
        .get(&params[2])
        .expect("`out` is written")
        .data
        .iter()
        .map(|&v| v as f64)
        .collect();
    assert_eq!(
        got, want,
        "the relayout's column differs from the row's values"
    );
}
