// SPDX-License-Identifier: Apache-2.0

//! THE LANE VECTOR, EXECUTED: `tl.arange` -> `tt.make_range` -> a load of its
//! compiler-placed lane buffer.
//!
//! The card has no op that constructs a lane vector, and a lane vector is a
//! compile-time constant, so `make_ktir`'s `stage_lane_ramps` gives each distinct
//! `tt.make_range` one appended `!tt.ptr<i32>` parameter whose buffer HOLDS the
//! ramp (`Module::compiler_buffers`, `BufferContents::Lanes`), and the arange is a
//! load of it. This file drives the whole value chain over one kernel that spells
//! both forms:
//!
//! ```text
//!   codegen::compile   .py -> raw ttir     (`tl.arange` -> `tt.make_range` with
//!                                           `start`/`end` attrs)
//!   opt::make_ttir     inline/fold/cse/dce
//!   from_ttir          the OP_SET/ATTR_KEYS gate -- `start`/`end` ride
//!                       `AttrKey::Other`
//!   make_ktir          `stage_lane_ramps`: each make_range a load of its lane buffer
//!   to_ktir + to_ktir_emit     -> ktir_core::IRFunction
//!   ktir_emulator      the executed numbers, each lane buffer bound holding its ramp
//! ```
//!
//! # WHAT THE TWO TESTS OWN
//!
//! 1. **The census**: two lane buffers, holding exactly `0..N` and `4..4+N`,
//!    appended after the kernel's two parameters, and no op constructing a lane
//!    vector.
//! 2. **The numbers, against a host model, EXACTLY**: every value is a small
//!    integer, so the i32 grid, the offset addi, the i32->f16 cast and the f16
//!    adds are all exact -- `max|err|` must be ZERO. A WRONG-`start` control
//!    (the host model treating the offset arange as starting at 0) must DIFFER,
//!    which is what proves the executed comparison can see a wrong `start` at
//!    all -- an arange whose bounds vanished between `Attr::Other` and the
//!    rewrite would otherwise read as green.
//!
//! ⚠️ WHY THE LANES REACH THE OUTPUT THROUGH AN f16 ADD AND NOT A STORE OF THE
//! RAW i32 TILE: no executed fixture plain-STORES an i32 tile (embedding's
//! `*i32` ids feed `tt.descriptor_gather`, not a store), while f16 stores are
//! exercised by every configuration here -- so the kernel derives its check
//! value with `.to(tl.float16)`, the cast the router's own fma lanes use, and
//! adds no unexercised store path while proving the grid.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use ktir_core::opkind::OpKind;
use triton_ktir::ir::{BufferContents, CompilerBuffer};
use ktir_emulator::interpreter::Arg;
use ktir_emulator::latency::HardwareConfig;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

/// The kernel: one f16 tile in, both arange forms, one f16 tile out.
///
/// `lanes` is the `start == 0` form the router's one-hot selection spells;
/// `off` is the `start != 0` form, which is the one that exercises the
/// const+addi body -- and the one the wrong-`start` control perturbs.
const SRC: &str = r#"
import triton
import triton.language as tl


@triton.jit
def arange_fwd(desc_x, desc_o, M: tl.constexpr, N: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(desc_x, shape=[M, N], strides=[N, 1],
                                       block_shape=[M, N])
    o_desc = tl.make_tensor_descriptor(desc_o, shape=[M, N], strides=[N, 1],
                                       block_shape=[M, N])
    x = x_desc.load([0, 0])
    lanes = tl.arange(0, N).to(tl.float16)
    off = tl.arange(4, 4 + N).to(tl.float16)
    o_desc.store([0, 0], x + lanes[None, :] + off[None, :])
"#;

const M: usize = 64;
const N: usize = 64;

fn spec() -> KernelSpec {
    let mut signature = HashMap::new();
    for k in ["desc_x", "desc_o"] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("*fp16").expect("*fp16 parses"),
        );
    }
    for k in ["M", "N"] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr parses"),
        );
    }
    let mut constexprs = HashMap::new();
    for (k, v) in [("M", M as i128), ("N", N as i128)] {
        constexprs.insert(k.to_string(), Val::Int(v));
    }
    KernelSpec {
        kernel: "arange_fwd".to_string(),
        signature,
        constexprs,
        file: "arange_fwd_test.py".to_string(),
    }
}

/// The whole chain to THEIR `IRFunction`, in the process-wide arena. Panics rather
/// than returning an error: a kernel that cannot reach the handoff is measuring
/// nothing, and the stage name in the panic is the finding.
fn lowered() -> (IRFunction<'static>, Vec<CompilerBuffer>) {
    let mut tt = codegen::compile(SRC, &spec(), Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused the kernel: {e}"));
    let mut m = triton_ktir::from_ttir::convert(&tt)
        .unwrap_or_else(|e| panic!("from_ttir refused the kernel: {e}"));
    triton_ktir::make_ktir(&mut m, &[1])
        .unwrap_or_else(|e| panic!("make_ktir refused the kernel: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("to_ktir refused the kernel: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused the kernel: {e}"));
    (f, m.compiler_buffers.clone())
}

/// The census: the kernel's two aranges are two lane buffers holding exactly `0..N` and `4..4+N`,
/// appended after the kernel's two parameters, and no op constructs a lane vector.
#[test]
fn each_arange_is_one_lane_buffer_holding_its_ramp() {
    let (f, buffers) = lowered();
    let ramps: Vec<Vec<i32>> = buffers
        .iter()
        .map(|b| match b.contents() {
            BufferContents::Lanes(r) => r.values().collect(),
            other => panic!("an arange kernel's compiler buffers are lane ramps; got {other:?}"),
        })
        .collect();
    let lanes: Vec<i32> = (0..N as i32).collect();
    let off: Vec<i32> = (4..4 + N as i32).collect();
    assert_eq!(ramps, [lanes, off], "one buffer per distinct arange, in program order, holding it");
    assert_eq!(
        f.arguments.len(),
        2 + buffers.len(),
        "the kernel's two parameters, then one per lane buffer"
    );
    assert!(
        f.ops_deep().iter().all(|op| op.op_type != OpKind::TensorGenerate),
        "no lane vector is constructed: every one is a load of its buffer"
    );
}

/// The input tile: small non-negative integers only, so the grid, the offset
/// addi, the i32->f16 cast and the f16 adds are all exact (see the module doc).
const X: &[f64] = &[0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0];

/// The host model of the kernel, `wrong_start` treating the offset arange as
/// starting at 0 -- the control that proves the executed numbers can see a
/// wrong `start`.
fn model(x: &[f64], wrong_start: bool) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &xv)| {
            let j = (i % N) as i64;
            let off = if wrong_start { j } else { 4 + j };
            // f16 of integers this small: exact.
            xv + j as f64 + off as f64
        })
        .collect()
}

/// The numbers, exactly: `max|err|` must be ZERO, and the wrong-`start` model
/// must differ -- the extension's own control.
#[test]
fn the_executed_kernel_computes_the_lane_vectors_exactly() {
    let (f, buffers) = lowered();
    let n = M * N;
    let x: Vec<f64> = (0..n).map(|i| X[i % X.len()]).collect();
    let encode = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };

    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    // THE BINDING IS POSITIONAL (the crate's own law): argument i is pointer
    // parameter i of the kernel, in declaration order -- x, then the output --
    // then each compiler buffer from its record, holding its contents.
    let mut bound: Vec<(Vec<u8>, Vec<usize>, DType)> = vec![
        (encode(&x), vec![M, N], DType::F16),
        (encode(&vec![0.0; n]), vec![M, N], DType::F16),
    ];
    for b in &buffers {
        let v = b.contents().initial_i32();
        let len = v.len();
        bound.push((v.iter().flat_map(|w| w.to_le_bytes()).collect(), vec![len], DType::I32));
    }
    assert_eq!(bound.len(), params.len(), "every parameter is bound, each exactly once");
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
    let out = raw
        .get(&params[1])
        .expect("desc_o is written by the store and read back");
    let got: Vec<f64> = out.data.iter().map(|&v| v as f64).collect();

    let truth = model(&x, false);
    let wrong = model(&x, true);
    let mut max_err = 0.0f64;
    let mut worst = 0usize;
    for (i, (&g, &r)) in got.iter().zip(&truth).enumerate() {
        let e = (g - r).abs();
        if e > max_err {
            max_err = e;
            worst = i;
        }
    }
    println!(
        "arange  n={n}  max|err| = {max_err:.6e} at [{worst}] (got {}, want {})",
        got[worst], truth[worst]
    );
    assert_eq!(
        max_err,
        0.0,
        "every value is a small integer, so every step -- the i32 grid, the offset \
         addi, the i32->f16 cast, the f16 adds -- is EXACT; any nonzero error is a \
         wiring defect, not rounding. First excess at [{worst}]: got {:+.6e}, want \
         {:+.6e} (x = {:+.6e})",
        got[worst],
        truth[worst],
        X[worst % X.len()]
    );
    // THE CONTROL: the wrong-`start` model must differ from the truth somewhere,
    // or the comparison above cannot see a vanished `start` and its green result
    // says nothing about which value the offset grid begins at.
    let flips: usize = truth.iter().zip(&wrong).filter(|(t, w)| t != w).count();
    assert!(
        flips > 0,
        "the wrong-start control must differ from the truth, or this test cannot see \
         a `start` that vanished between the ttir attrs and the generate body"
    );
}
