// SPDX-License-Identifier: Apache-2.0
//! ⭐ A GATHER'S INDICES LIVE IN MEMORY — the one statement of that law.
//!
//! The device's gather reads its indices from an HBM index tensor (`ktir-superdsc`'s
//! `IndirectAccess`: `allocate-Tensor1_hbm indirectAllocType_ index_tensor`), and KTDP states it
//! the same way: `ktdp.construct_indirect_access_tile` names the memory VIEW its indices are read
//! from (`ConvertTTIRToKTDP.cpp`'s `traceToSourceMemoryView`). A kernel that COMPUTES its indices —
//! `table.gather(ids + offs, 0)`, the lanes a reduction picked — hands `tt.descriptor_gather` a value
//! that is in no memory at all.
//!
//! This pass gives every such value a home, as a compiler gives a value it must address a stack
//! slot: for each `tt.descriptor_gather` / `tt.descriptor_scatter` whose `x_offsets` is not a
//! `tt.descriptor_load`, it appends one `!tt.ptr<i32>` parameter to the kernel — a COMPILER-PLACED
//! INDEX BUFFER, `[N]` int32 for an `N`-entry index — and rewrites
//!
//! ```text
//!   %g = tt.descriptor_gather %table, %computed, %c0
//! ```
//!
//! to the form a kernel that read its indices from memory states:
//!
//! ```text
//!   %d = tt.make_tensor_descriptor %index_buffer, %cN, %c1 : !tt.tensordesc<Nxsi32>
//!   tt.descriptor_store %d, %c0, %computed
//!   %ids = tt.descriptor_load %d, %c0 : tensor<Nxi32>
//!   %g = tt.descriptor_gather %table, %ids, %c0
//! ```
//!
//! Every pass after this one sees a gather of loaded indices, the form it already lowers. The
//! appended parameters come AFTER the kernel's own, in the order their gathers appear, and are
//! recorded in [`Module::compiler_buffers`]: whoever binds the kernel binds each from that list.

use crate::ir::*;
use crate::passes::walk;
use crate::{Refusal, Result};

const PASS: &str = "SpillGatherIndices";

/// Spill every computed gather / scatter index of `module`'s kernel to an appended index buffer.
pub fn run(module: &mut Module) -> Result<()> {
    let indexed: Vec<(walk::OpPath, Op)> = walk::paths(module)
        .into_iter()
        .filter_map(|p| {
            let o = walk::at(module, &p)
                .filter(|o| {
                    matches!(
                        o.kind,
                        OpKind::TtDescriptorGather | OpKind::TtDescriptorScatter
                    )
                })?
                .clone();
            Some((p, o))
        })
        .collect();
    let mut edits = Vec::new();
    let mut appended = Vec::new();
    // ⭐ ONE HOME PER COMPUTED INDEX VALUE: the first gather of a value places its buffer, its store
    // and its load, and every later gather of the SAME value reads those ids — a value is written
    // once, wherever many gathers read it (one id selecting the rows of several tables alike).
    // Keyed by the value, where the first placement was made and the ids it loaded.
    let mut homes: std::collections::HashMap<Ssa, (walk::OpPath, Ssa)> =
        std::collections::HashMap::new();
    for (path, op) in indexed {
        let Some(&x) = op.operands.get(1) else {
            return Err(Refusal::new(
                PASS,
                format!("{} with no x_offsets operand", op.kind.spelling()),
            ));
        };
        if module
            .def_of(x)
            .is_some_and(|d| d.kind == OpKind::TtDescriptorLoad)
        {
            continue;
        }
        if let Some((first, ids)) = homes.get(&x) {
            // The first placement's load must dominate this gather: an op later in the first's own
            // block, or nested under a later op of it.
            let d = first.get().len() - 1;
            let dominated = path.get().len() > d
                && path.get()[..d] == first.get()[..d]
                && path.get()[d].0 == first.get()[d].0
                && path.get()[d].1 > first.get()[d].1;
            if !dominated {
                return Err(Refusal::new(
                    PASS,
                    format!(
                        "two {}s read the computed index %{} and the first's placement does not \
                         dominate the second — the one buffer the value is written to must be \
                         written before every read of it",
                        op.kind.spelling(),
                        x.get()
                    ),
                ));
            }
            let mut rewritten = op.clone();
            rewritten.operands[1] = *ids;
            edits.push((path, vec![rewritten]));
            continue;
        }
        let ty = module.type_of(x);
        let typed = match ty.as_ref().map(|t| (t, t.dims(), t.elem())) {
            Some((IrType::Tensor { .. }, Some(&[n]), Some(DType::I32))) => IndexEntries::new(n),
            _ => None,
        };
        let Some(typed) = typed else {
            return Err(Refusal::new(
                PASS,
                format!(
                    "a computed {} index of type {ty:?}: the index buffer holds a non-empty rank-1 \
                     int32 index",
                    op.kind.spelling()
                ),
            ));
        };
        let entries = i64::from(typed.get());
        let buffer = module.fresh_named("index_buffer");
        let (c0, c_n, c1) = (
            module.fresh_named("c0"),
            module.fresh_named("entries"),
            module.fresh_named("c1"),
        );
        let desc = module.fresh_named("index_desc");
        let ids = module.fresh_named("ids");
        module.described.insert(desc, Shape::from(vec![entries]));
        let constant = |v: Ssa, ty: DType, n: i64| {
            Op::new(OpKind::ArithConstant)
                .with_result(v, IrType::Scalar(ty))
                .with_attr(AttrKey::Value, Attr::Int(n))
        };
        let mut rewritten = op.clone();
        rewritten.operands[1] = ids;
        homes.insert(x, (path.clone(), ids));
        edits.push((
            path,
            vec![
                constant(c0, DType::I32, 0),
                constant(c_n, DType::I32, entries),
                constant(c1, DType::I64, 1),
                Op::new(OpKind::TtMakeTensorDescriptor)
                    .with_result(
                        desc,
                        IrType::TensorDesc {
                            dims: Shape::from(vec![entries]),
                            elem: DType::SI32,
                        },
                    )
                    .with_operands([buffer, c_n, c1]),
                Op::new(OpKind::TtDescriptorStore).with_operands([desc, c0, x]),
                Op::new(OpKind::TtDescriptorLoad)
                    .with_result(
                        ids,
                        IrType::Tensor {
                            dims: Shape::from(vec![entries]),
                            elem: DType::I32,
                        },
                    )
                    .with_operands([desc, c0]),
                rewritten,
            ],
        ));
        appended.push(CompilerBuffer::index(buffer, typed));
    }
    if appended.is_empty() {
        return Ok(());
    }
    let mut funcs = module.ops.iter_mut().filter(|o| o.kind == OpKind::TtFunc);
    let (Some(func), None) = (funcs.next(), funcs.next()) else {
        return Err(Refusal::new(
            PASS,
            "a computed gather index in a module that is not exactly one `tt.func`: the index buffer \
             is a parameter of the kernel, and there must be one kernel to append it to",
        ));
    };
    let args = &mut func.regions[0].args;
    for b in &appended {
        args.push((b.param(), IrType::Ptr { elem: DType::I32 }));
    }
    walk::splice_many(module, edits);
    module.compiler_buffers.extend(appended);
    Ok(())
}
