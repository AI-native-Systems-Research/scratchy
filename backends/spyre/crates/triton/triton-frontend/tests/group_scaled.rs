//! A GROUP-SCALED PARAMETER ([`GroupScaled`]): a kernel names one pointer and computes over its
//! values; the parameter is passed as its codes and its scales, and every read of it is the codes
//! widened, each run of `group` columns times its scale.

mod common;

use std::num::NonZeroU32;

use triton_frontend::codegen::{self, ArgSpec};
use triton_frontend::target::Target;
use triton_frontend::ttir::{Activations, FloatKind, GroupScaled, Module, Type};

/// A bank of `E` rows of `I·H` values, each row's runs of `H` one scale: rows gathered by
/// `read == "gather"`, the first `BLOCK` rows loaded otherwise; the values contracted against `x`.
fn kernel(read: &str) -> String {
    format!(
        r#"
import triton
import triton.language as tl


@triton.jit
def bank_kernel(x, bank, out, E: tl.constexpr, I: tl.constexpr, H: tl.constexpr,
                BLOCK: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[BLOCK, H], strides=[H, 1], block_shape=[BLOCK, H])
    rows = tl.make_tensor_descriptor(bank, shape=[E, I * H], strides=[I * H, 1],
                                     block_shape=[1, I * H])
    tiles = tl.make_tensor_descriptor(bank, shape=[E, I * H], strides=[I * H, 1],
                                      block_shape=[BLOCK, I * H])
    o_rows = tl.make_tensor_descriptor(out, shape=[BLOCK, I], strides=[I, 1],
                                       block_shape=[BLOCK, I])
    ids = tl.arange(0, BLOCK)
    {read}
    w = tl.reshape(v, [BLOCK, I, H])
    xs = tl.broadcast_to(tl.reshape(x_rows.load([0, 0]), [BLOCK, 1, H]), [BLOCK, 4, H])
    y = tl.dot(xs, tl.trans(w, (0, 2, 1)), out_dtype=tl.float16)
    o_rows.store([0, 0], tl.max(y, 1))
"#
    )
}

const GATHER: &str = "v = rows.gather(ids, 0)";
const LOAD: &str = "v = tiles.load([0, 0])";

fn storage() -> GroupScaled {
    GroupScaled {
        codes: FloatKind::F8E4M3FN,
        value: FloatKind::F16,
        group: NonZeroU32::new(64).expect("64 is not zero"),
        activations: Activations::AtValue,
    }
}

fn spec(bank: ArgSpec) -> codegen::KernelSpec {
    let mut s = common::simple_spec(
        "bank_kernel",
        &[
            ("x", "*fp16"),
            ("out", "*fp16"),
            ("E", "constexpr"),
            ("I", "constexpr"),
            ("H", "constexpr"),
            ("BLOCK", "constexpr"),
        ],
    );
    s.signature.insert("bank".to_string(), bank);
    for (k, v) in [("E", 16), ("I", 32), ("H", 64), ("BLOCK", 8)] {
        s.constexprs
            .insert(k.to_string(), triton_frontend::semantic::Val::Int(v));
    }
    s
}

fn compile(read: &str, bank: ArgSpec) -> Result<Module, String> {
    codegen::compile(&kernel(read), &spec(bank), Target::spyre()).map_err(|e| e.to_string())
}

fn count(m: &Module, op: &str) -> usize {
    m.funcs[0].body.blocks[0]
        .ops
        .iter()
        .filter(|o| o.name == op)
        .count()
}

#[test]
fn the_parameter_is_passed_as_its_codes_and_then_its_scales() {
    for read in [GATHER, LOAD] {
        let m = compile(read, ArgSpec::Scaled(storage())).unwrap_or_else(|e| panic!("{e}"));
        let args = &m.funcs[0].arg_types;
        assert_eq!(
            args,
            &[
                Type::ptr(Type::f16()),
                Type::ptr(Type::Float(FloatKind::F8E4M3FN)),
                Type::ptr(Type::f16()),
                Type::ptr(Type::f16()),
            ],
            "x, the bank's codes at its own place, out, then the bank's scales"
        );
        use triton_frontend::ttir::{KernelArg, ParamIx};
        assert_eq!(
            m.args,
            [
                KernelArg::Param(ParamIx(0)),
                KernelArg::Param(ParamIx(1)),
                KernelArg::Param(ParamIx(2)),
                KernelArg::Scale {
                    of: ParamIx(1),
                    storage: storage()
                },
            ],
            "each argument states what it binds, in the arguments' order"
        );
    }
}

#[test]
fn a_read_is_the_codes_widened_times_their_runs_scales() {
    for (read, op) in [
        (GATHER, "tt.descriptor_gather"),
        (LOAD, "tt.descriptor_load"),
    ] {
        let m = compile(read, ArgSpec::Scaled(storage())).unwrap_or_else(|e| panic!("{e}"));
        let plain = compile(read, ArgSpec::Ptr(Type::f16())).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            count(&m, op),
            count(&plain, op) + 1,
            "`{read}` reads the codes and the scales"
        );
        assert_eq!(
            count(&m, "tt.fp_to_fp"),
            1,
            "`{read}` widens the codes once"
        );
        assert_eq!(
            count(&m, "arith.mulf"),
            count(&plain, "arith.mulf") + 1,
            "`{read}` scales the widened codes once"
        );
        assert_eq!(count(&plain, "tt.fp_to_fp"), 0);
    }
}

#[test]
fn a_read_at_a_column_inside_a_run_does_not_compile() {
    let e = compile("v = tiles.load([0, 32])", ArgSpec::Scaled(storage()))
        .expect_err("a column offset inside a run of 64 has no scale column");
    assert!(
        e.contains("not a compile-time multiple of its group of 64"),
        "{e}"
    );
}

#[test]
fn a_group_scaled_descriptor_is_not_written() {
    let e = compile(
        "tiles.store([0, 0], tiles.load([0, 0]))\n    v = tiles.load([0, 0])",
        ArgSpec::Scaled(storage()),
    )
    .expect_err("a group-scaled weight is read-only");
    assert!(e.contains("read by `.load` and `.gather` alone"), "{e}");
}

#[test]
fn a_row_not_a_whole_number_of_runs_does_not_compile() {
    let s = GroupScaled {
        group: NonZeroU32::new(48).expect("48 is not zero"),
        ..storage()
    };
    let e = compile(GATHER, ArgSpec::Scaled(s)).expect_err("2048 columns are no whole runs of 48");
    assert!(e.contains("group of 48"), "{e}");
}
