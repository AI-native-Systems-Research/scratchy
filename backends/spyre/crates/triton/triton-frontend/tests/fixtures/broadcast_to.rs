//! `tl.broadcast_to(input, *shape)`: the accepting form is one `tt.broadcast`, and the two shapes
//! upstream's `semantic.broadcast_impl_shape` refuses are refused here in its own words.
//!
//! THE ORACLE'S MESSAGES, MEASURED by compiling each bad kernel with real triton-spyre's `make_ir`:
//!
//! | bad kernel | triton-spyre says |
//! |---|---|
//! | `[1, 64]` to `[1, 4, 64]` | `Cannot broadcast, rank mismatch: ['1', '64'], [1, 4, 64]` |
//! | `[2, 64]` to `[4, 64]` | `Cannot broadcast, the expanded size of the tensor (4) must match the existing size (2) at non-singleton dimension 0: ['2', '64'], [4, 64]` |

use crate::common;

use triton_frontend::codegen;
use triton_frontend::target::Target;

/// The kernel under test, parameterized only by the source rows and the stored expression.
fn kernel(rows: &str, store: &str) -> String {
    format!(
        r#"
import triton
import triton.language as tl


@triton.jit
def bcast(x, out, N: tl.constexpr):
    xd = tl.make_tensor_descriptor(x, shape=[{rows}, N], strides=[N, 1], block_shape=[{rows}, N])
    od = tl.make_tensor_descriptor(out, shape=[4, N], strides=[N, 1], block_shape=[4, N])
    od.store([0, 0], {store})
"#
    )
}

fn spec() -> codegen::KernelSpec {
    let mut s = common::simple_spec(
        "bcast",
        &[("x", "*fp16"), ("out", "*fp16"), ("N", "constexpr")],
    );
    s.constexprs
        .insert("N".to_string(), triton_frontend::semantic::Val::Int(64));
    s
}

fn refusal(src: &str) -> String {
    match codegen::compile(src, &spec(), Target::spyre()) {
        Ok(_) => panic!(
            "this kernel COMPILED, but triton-spyre itself refuses it: this front end would be more \
             permissive than its own oracle"
        ),
        Err(e) => e.to_string(),
    }
}

/// The control: a one-row source broadcast to four rows compiles, to exactly one `tt.broadcast`.
#[test]
fn a_one_row_source_broadcasts_to_four_rows() {
    let src = kernel("1", "tl.broadcast_to(xd.load([0, 0]), [4, N])");
    let m = codegen::compile(&src, &spec(), Target::spyre()).expect("the accepting form compiles");
    let n = m.funcs[0].body.blocks[0]
        .ops
        .iter()
        .filter(|o| o.name == "tt.broadcast")
        .count();
    assert_eq!(n, 1, "expected exactly one tt.broadcast");
}

#[test]
fn a_rank_mismatch_is_refused_in_the_oracles_words() {
    let msg = refusal(&kernel(
        "1",
        "tl.reshape(tl.broadcast_to(xd.load([0, 0]), [1, 4, N]), [4, N])",
    ));
    assert!(msg.contains("Cannot broadcast, rank mismatch"), "{msg}");
}

#[test]
fn a_non_singleton_extent_is_refused_in_the_oracles_words() {
    let msg = refusal(&kernel("2", "tl.broadcast_to(xd.load([0, 0]), [4, N])"));
    assert!(
        msg.contains(
            "the expanded size of the tensor (4) must match the existing size (2) at \
             non-singleton dimension 0"
        ),
        "{msg}"
    );
}
