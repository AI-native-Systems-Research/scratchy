// SPDX-License-Identifier: Apache-2.0
//! ⭐ A ROW REDUCTION READ AS A VECTOR IS A RELAYOUT, AND THIS IS ITS LOWERING — the mirror of
//! [`super::relayout_row_vectors`].
//!
//! `tl.max(x, 1)` over a `[R, N]` tile is `R` values, and the card writes them one to a row: a row
//! reduction's result IS a column (`[R, 1]`, one value per stick). A reader that takes the `R`
//! values as the vector they are — a store of the `[R]` vector, a gather indexed by it, the
//! pointwise ops between — reads a ROW, every value in one stick. So the values must move, and the
//! device has everything that needs:
//!
//! ```text
//!   row[j] = Σ_i I[i, j] · col[i]          I the [R, R] identity
//! ```
//!
//! — the column broadcast across `R` columns, multiplied by the identity, reduced along the rows: a
//! reduction over the leading axis writes its result as a row. Exact: each output is one product by
//! 1.0 plus products by 0.0. The identity is the same compile-time constant buffer the row→column
//! relayout appends (`BufferContents::Identity`).
//!
//! ```text
//!   %r = "tt.reduce"(%x) <{axis = 1}> : tensor<RxNxT> -> tensor<RxT>
//! ```
//!
//! whose every reader — followed through the vector-valued ops between — ends at a store of the
//! vector or a gather it indexes becomes
//!
//! ```text
//!   %c   = "tt.reduce"(%x) <{axis = 1}> : tensor<RxNxT> -> tensor<RxT>
//!   %col = tt.expand_dims %c {axis = 1} : tensor<RxT> -> tensor<Rx1xT>
//!   %b   = tt.broadcast %col : tensor<Rx1xT> -> tensor<RxRxT>
//!   %I   = tt.descriptor_load (tt.make_tensor_descriptor %identity_buffer, [R, R], [R, 1]), [0, 0]
//!   %m   = arith.mulf %I, %b
//!   %r   = "tt.reduce"(%m) <{axis = 0}> ({ addf }) : tensor<RxRxT> -> tensor<RxT>
//! ```
//!
//! so every reader of `%r` reads the row. Any other reduction keeps its column: one read per row
//! (`tt.expand_dims %r {axis = 1}`) is the column it is, and a reader the walk does not follow — a
//! loop's yield, whose carried value is read past the loop (an online softmax's running max) — is
//! not known to read a vector.

use std::collections::HashMap;

use crate::ir::*;
use crate::passes::walk;
use crate::{Refusal, Result};

const PASS: &str = "RelayoutReducedVectors";

/// Lower every float row reduction whose result is read as a vector to the identity contraction.
pub fn run(module: &mut Module) -> Result<()> {
    let index = module.def_index();
    let all = walk::paths(module);
    let readers = |v: Ssa| -> Vec<Op> {
        all.iter()
            .filter_map(|p| walk::at(module, p))
            .filter(|o| o.operands.contains(&v))
            .cloned()
            .collect()
    };
    let per_row =
        |o: &Op| o.kind == OpKind::TtExpandDims && o.attr(&AttrKey::Axis) == Some(&Attr::Int(1));
    // A reader that takes the `[R]` values as a VECTOR: a store of them, or a gather or scatter
    // they index.
    let sink = |o: &Op| {
        matches!(
            o.kind,
            OpKind::TtDescriptorStore | OpKind::TtDescriptorGather | OpKind::TtDescriptorScatter
        )
    };
    // Whether EVERY reader of `v`, followed through the vector-valued ops it feeds (a cast, a
    // pointwise op over the `[R]` values), ends at a vector sink. A per-row read, or any reader
    // the walk does not follow — a loop's yield, whose carried value is read past the loop — is
    // not a vector read, and the reduction keeps its column.
    let read_as_vector = |v: Ssa| -> bool {
        let mut seen = std::collections::HashSet::new();
        let mut todo = vec![v];
        let mut sunk = false;
        while let Some(x) = todo.pop() {
            if !seen.insert(x) {
                continue;
            }
            for o in readers(x) {
                if sink(&o) {
                    sunk = true;
                    continue;
                }
                if per_row(&o) {
                    return false;
                }
                match o.results.first() {
                    Some(r)
                        if o.result_type().and_then(|t| t.dims().map(|d| d.len())) == Some(1) =>
                    {
                        todo.push(*r);
                    }
                    _ => return false,
                }
            }
        }
        sunk
    };
    let targets: Vec<(walk::OpPath, Op, Identity)> = all
        .iter()
        .filter_map(|p| {
            let op = walk::at(module, p)?;
            let id = row_reduction(&index, op)?;
            read_as_vector(op.results[0]).then(|| (p.clone(), op.clone(), id))
        })
        .collect();
    let mut buffers: HashMap<Identity, Ssa> = HashMap::new();
    let mut appended = Vec::new();
    let mut edits = Vec::new();
    for (path, op, id) in targets {
        let (n, elem) = (i64::from(id.n().get()), id.elem().dtype());
        let result = op.results[0];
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
            cols,
            col,
            bcast,
            prod,
            acc_a,
            acc_b,
            sum_s,
        ] = [
            "c0",
            "n",
            "n64",
            "c1",
            "identity_desc",
            "identity",
            "cols",
            "col",
            "spread",
            "masked",
            "a",
            "b",
            "ab",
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
        // The reduction itself, under a fresh name: the relayout's row takes the old one.
        let mut reduce = op.clone();
        reduce.results[0] = cols;
        edits.push((
            path,
            vec![
                reduce,
                Op::new(OpKind::TtExpandDims)
                    .with_result(col, tensor(vec![n, 1]))
                    .with_operands([cols])
                    .with_attr(AttrKey::Axis, Attr::Int(1)),
                Op::new(OpKind::TtBroadcast)
                    .with_result(bcast, tensor(vec![n, n]))
                    .with_operands([col]),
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
                Op::new(OpKind::ArithMulf)
                    .with_result(prod, tensor(vec![n, n]))
                    .with_operands([eye, bcast]),
                Op::new(OpKind::TtReduce)
                    .with_result(result, tensor(vec![n]))
                    .with_operands([prod])
                    .with_attr(AttrKey::Axis, Attr::Int(0))
                    .with_region(Region {
                        args: vec![(acc_a, IrType::Scalar(elem)), (acc_b, IrType::Scalar(elem))],
                        ops: vec![
                            Op::new(OpKind::ArithAddf)
                                .with_result(sum_s, IrType::Scalar(elem))
                                .with_operands([acc_a, acc_b]),
                            Op::new(OpKind::TtReduceReturn).with_operands([sum_s]),
                        ],
                    }),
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
            "a reduced-vector relayout in a module that is not exactly one `tt.func`: the identity \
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

/// The relayout `op` needs: `Some(identity)` when it reduces a `[R, N]` float tile along its last
/// axis (`R > 1`) to the `[R]` values.
fn row_reduction(index: &DefIndex, op: &Op) -> Option<Identity> {
    if op.kind != OpKind::TtReduce || op.attr(&AttrKey::Axis) != Some(&Attr::Int(1)) {
        return None;
    }
    let src = index.type_of(*op.operands.first()?)?;
    let res = op.result_type()?;
    let elem = FloatElem::of(res.elem()?)?;
    match (src.dims()?, res.dims()?) {
        ([r, _], [m]) if r == m && *r > 1 => Identity::new(*r, elem),
        _ => None,
    }
}
