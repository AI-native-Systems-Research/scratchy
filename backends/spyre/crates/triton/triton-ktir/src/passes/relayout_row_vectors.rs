// SPDX-License-Identifier: Apache-2.0
//! ⭐ A ROW VECTOR RESHAPED INTO A COLUMN IS A RELAYOUT, AND THIS IS ITS LOWERING.
//!
//! `tl.reshape(v, [N, 1])` of a `[1, N]` row reinterprets nothing on the card: stick-major, a row's
//! `N` elements share one stick and a column's sit one to a stick, so the reshape MOVES every element
//! (`ktir-superdsc`'s broadcast-source law refuses to read the one as the other). The device has no
//! sub-stick transpose (`lower_ktir_to_superdsc::transpose` takes whole sticks), but it does have
//! everything this needs:
//!
//! ```text
//!   col[i] = Σ_j I[i, j] · v[j]          I the [N, N] identity
//! ```
//!
//! — the row broadcast down `N` rows, multiplied by the identity, reduced along the stick axis: a row
//! reduction's result IS a column on the card. The identity is a compile-time constant, given one
//! appended parameter whose buffer holds it (`Module::compiler_buffers`, `BufferContents::Identity`),
//! as spyre-inference does the same relayout against an identity (`moe.py` R:447-448,
//! `packed @ route_identity`). Exact: each output is one product by 1.0 plus products by 0.0.
//!
//! ```text
//!   %c = tt.reshape %v : tensor<1xNxT> -> tensor<Nx1xT>
//! ```
//!
//! becomes
//!
//! ```text
//!   %I   = tt.descriptor_load (tt.make_tensor_descriptor %identity_buffer, [N, N], [N, 1]), [0, 0]
//!   %b   = tt.broadcast %v : tensor<1xNxT> -> tensor<NxNxT>
//!   %m   = arith.mulf %I, %b
//!   %s   = "tt.reduce"(%m) <{axis = 1}> ({ addf }) : tensor<NxNxT> -> tensor<NxT>
//!   %c   = tt.expand_dims %s {axis = 1} : tensor<NxT> -> tensor<Nx1xT>
//! ```

use std::collections::HashMap;

use crate::ir::*;
use crate::passes::walk;
use crate::{Refusal, Result};

const PASS: &str = "RelayoutRowVectors";

/// Lower every float row→column `tt.reshape` of `module`'s kernel to the identity contraction.
pub fn run(module: &mut Module) -> Result<()> {
    let index = module.def_index();
    let paths: Vec<walk::OpPath> = walk::paths(module)
        .into_iter()
        .filter(|p| {
            walk::at(module, p)
                .is_some_and(|o| o.kind == OpKind::TtReshape && row_to_column(&index, o).is_some())
        })
        .collect();
    let mut buffers: HashMap<Square, Ssa> = HashMap::new();
    let mut appended = Vec::new();
    let mut edits = Vec::new();
    for path in paths {
        let op = walk::at(module, &path).expect("path").clone();
        let Some(id) = row_to_column(&index, &op) else {
            continue;
        };
        let (n, elem) = (i64::from(id.n().get()), id.elem().dtype());
        let (src, result) = (op.operands[0], op.results[0]);
        let buffer = *buffers.entry(id).or_insert_with(|| {
            let b = module.fresh_named("identity_buffer");
            appended.push((b, id));
            b
        });
        let [
            c0,
            c_n,
            c_n64,
            c1,
            desc,
            eye,
            bcast,
            prod,
            acc_a,
            acc_b,
            sum_s,
            sum,
        ] = [
            "c0",
            "n",
            "n64",
            "c1",
            "identity_desc",
            "identity",
            "rows",
            "masked",
            "a",
            "b",
            "ab",
            "col",
        ]
        .map(|h| module.fresh_named(h));
        let square = Shape::from(vec![n, n]);
        module.described.insert(desc, square.clone());
        let tensor = |dims: Vec<i64>| IrType::Tensor {
            dims: Shape::from(dims),
            elem,
        };
        let constant = |v: Ssa, ty: DType, x: i64| {
            Op::new(OpKind::ArithConstant)
                .with_result(v, IrType::Scalar(ty))
                .with_attr(AttrKey::Value, Attr::Int(x))
        };
        edits.push((
            path,
            vec![
                constant(c0, DType::I32, 0),
                constant(c_n, DType::I32, n),
                constant(c_n64, DType::I64, n),
                constant(c1, DType::I64, 1),
                Op::new(OpKind::TtMakeTensorDescriptor)
                    .with_result(desc, IrType::TensorDesc { dims: square, elem })
                    .with_operands([buffer, c_n, c_n, c_n64, c1]),
                Op::new(OpKind::TtDescriptorLoad)
                    .with_result(eye, tensor(vec![n, n]))
                    .with_operands([desc, c0, c0]),
                Op::new(OpKind::TtBroadcast)
                    .with_result(bcast, tensor(vec![n, n]))
                    .with_operands([src]),
                Op::new(OpKind::ArithMulf)
                    .with_result(prod, tensor(vec![n, n]))
                    .with_operands([eye, bcast]),
                Op::new(OpKind::TtReduce)
                    .with_result(sum, tensor(vec![n]))
                    .with_operands([prod])
                    .with_attr(AttrKey::Axis, Attr::Int(1))
                    .with_region(Region {
                        args: vec![(acc_a, IrType::Scalar(elem)), (acc_b, IrType::Scalar(elem))],
                        ops: vec![
                            Op::new(OpKind::ArithAddf)
                                .with_result(sum_s, IrType::Scalar(elem))
                                .with_operands([acc_a, acc_b]),
                            Op::new(OpKind::TtReduceReturn).with_operands([sum_s]),
                        ],
                    }),
                Op::new(OpKind::TtExpandDims)
                    .with_result(result, tensor(vec![n, 1]))
                    .with_operands([sum])
                    .with_attr(AttrKey::Axis, Attr::Int(1)),
            ],
        ));
    }
    if appended.is_empty() {
        return Ok(());
    }
    let mut funcs = module.ops.iter_mut().filter(|o| o.kind == OpKind::TtFunc);
    let (Some(func), None) = (funcs.next(), funcs.next()) else {
        return Err(Refusal::new(
            PASS,
            "a row→column relayout in a module that is not exactly one `tt.func`: the identity \
             buffer is a parameter of the kernel, and there must be one kernel to append it to",
        ));
    };
    let args = &mut func.regions[0].args;
    for &(param, id) in &appended {
        args.push((
            param,
            IrType::Ptr {
                elem: id.elem().dtype(),
            },
        ));
    }
    walk::splice_many(module, edits);
    module.compiler_buffers.extend(
        appended
            .into_iter()
            .map(|(param, id)| CompilerBuffer::identity(param, id)),
    );
    Ok(())
}

/// The relayout `op` states: `Some(square)` — the `[N, N]` identity's — when it reshapes a `[1, N]`
/// float row (`N > 1`) to the `[N, 1]` column.
fn row_to_column(index: &DefIndex, op: &Op) -> Option<Square> {
    let src = index.type_of(*op.operands.first()?)?;
    let res = op.result_type()?;
    let elem = FloatElem::of(src.elem()?)?;
    match (src.dims()?, res.dims()?) {
        ([1, n], [m, 1]) if n == m && *n > 1 => Square::new(*n, elem),
        _ => None,
    }
}
