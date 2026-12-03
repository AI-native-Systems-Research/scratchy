// SPDX-License-Identifier: Apache-2.0
//! ⭐ A LANE RAMP IS A COMPILE-TIME CONSTANT THE KERNEL READS FROM MEMORY.
//!
//! `tl.arange(start, end)` — `tt.make_range` — is the lane vector `start, start + 1, …, end - 1`.
//! The card has no op that constructs it, and it needs none: every value is known when the kernel is
//! compiled. So, as a compiler places a constant it cannot materialize in a register into a constant
//! pool, this pass gives each distinct ramp of the kernel one appended `!tt.ptr<i32>` parameter whose
//! buffer HOLDS the ramp, and rewrites each `tt.make_range` to the load of it:
//!
//! ```text
//!   %lanes = tt.make_range {start = s, end = e} : tensor<Nxi32>
//! ```
//!
//! becomes
//!
//! ```text
//!   %d = tt.make_tensor_descriptor %lane_buffer, %cN, %c1 : !tt.tensordesc<Nxsi32>
//!   %lanes = tt.descriptor_load %d, %c0 : tensor<Nxi32>
//! ```
//!
//! Every pass after this one sees a load of a parameter, the form it already lowers. The ramp is
//! recorded in [`Module::compiler_buffers`] as [`BufferContents::Lanes`]: whoever binds the kernel
//! binds that parameter to a buffer holding exactly [`LaneRamp::values`].

use std::collections::HashMap;

use crate::ir::*;
use crate::passes::walk;
use crate::{Refusal, Result};

const PASS: &str = "StageLaneRamps";

/// Give every `tt.make_range` of `module`'s kernel its constant lane buffer.
pub fn run(module: &mut Module) -> Result<()> {
    let paths: Vec<walk::OpPath> = walk::paths(module)
        .into_iter()
        .filter(|p| walk::at(module, p).is_some_and(|o| o.kind == OpKind::TtMakeRange))
        .collect();
    let mut buffers: HashMap<LaneRamp, Ssa> = HashMap::new();
    let mut appended = Vec::new();
    let mut edits = Vec::new();
    for path in paths {
        let op = walk::at(module, &path).expect("path").clone();
        let bound = |key: &str| match op.attr(&AttrKey::Other(key.into())) {
            Some(Attr::Int(i)) => Some(*i),
            _ => None,
        };
        let (Some(start), Some(end), Some(&result)) = (bound("start"), bound("end"), op.results.first())
        else {
            return Err(Refusal::new(PASS, "tt.make_range states no `start`, `end` or result"));
        };
        let Some(ramp) = LaneRamp::new(start, end) else {
            return Err(Refusal::new(
                PASS,
                format!("tt.make_range {start}..{end} is not a non-empty int32 lane ramp"),
            ));
        };
        let entries = i64::from(ramp.count().get());
        let buffer = *buffers.entry(ramp).or_insert_with(|| {
            let b = module.fresh_named("lane_buffer");
            appended.push(CompilerBuffer::lanes(b, ramp));
            b
        });
        let (c0, c_n, c1, desc) = (
            module.fresh_named("c0"),
            module.fresh_named("lanes"),
            module.fresh_named("c1"),
            module.fresh_named("lane_desc"),
        );
        module.described.insert(desc, Shape::from(vec![entries]));
        let constant = |v: Ssa, ty: DType, n: i64| {
            Op::new(OpKind::ArithConstant)
                .with_result(v, IrType::Scalar(ty))
                .with_attr(AttrKey::Value, Attr::Int(n))
        };
        edits.push((
            path,
            vec![
                constant(c0, DType::I32, 0),
                constant(c_n, DType::I32, entries),
                constant(c1, DType::I64, 1),
                Op::new(OpKind::TtMakeTensorDescriptor)
                    .with_result(
                        desc,
                        IrType::TensorDesc { dims: Shape::from(vec![entries]), elem: DType::SI32 },
                    )
                    .with_operands([buffer, c_n, c1]),
                Op::new(OpKind::TtDescriptorLoad)
                    .with_result(result, IrType::Tensor { dims: Shape::from(vec![entries]), elem: DType::I32 })
                    .with_operands([desc, c0]),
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
            "a lane ramp in a module that is not exactly one `tt.func`: the lane buffer is a \
             parameter of the kernel, and there must be one kernel to append it to",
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
