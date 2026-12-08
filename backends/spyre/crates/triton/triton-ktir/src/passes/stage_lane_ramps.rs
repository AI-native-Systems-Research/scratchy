// SPDX-License-Identifier: Apache-2.0
//! ⭐ A LANE RAMP IS A COMPILE-TIME CONSTANT THE KERNEL READS FROM MEMORY.
//!
//! `tl.arange(start, end)` — `tt.make_range` — is the lane vector `start, start + 1, …, end - 1`.
//! The card has no op that constructs it, and it needs none: every value is known when the kernel is
//! compiled. So, as a compiler places a constant it cannot materialize in a register into a constant
//! pool, this pass gives each distinct staged ramp of the kernel (its values and the shape its load
//! lays them at) one appended `!tt.ptr<i32>` parameter whose buffer HOLDS the ramp, and rewrites
//! each `tt.make_range` to the load of it:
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

/// ⭐ A RAMP READ IN SEVERAL PLACES IS STAGED ONCE PER READING. Two `tl.arange`s of the same bounds
/// (and the same shape ops over them) are one chain after CSE, and each reader may read it at another
/// shape or type (one as fp16, one as fp32). Where a ramp's chain — the `make_range` and the
/// single-reader shape ops off it — reaches a value with several readers, the chain up to that value
/// is cloned once per further reader, beside it, so each reading's chain is its own and folds into
/// its own staged load. Identical readings still share one buffer (the staging keys its buffers by
/// the ramp it holds and the shape it is laid at, [`LaidRamp`]).
fn split_shared_ramps(module: &mut Module) {
    loop {
        let readers_of = |module: &Module, v: Ssa| -> Vec<walk::OpPath> {
            walk::paths(module)
                .into_iter()
                .filter(|p| walk::at(module, p).is_some_and(|o| o.operands.contains(&v)))
                .collect()
        };
        // The first ramp chain that reaches a shared value: the chain's ops, the shared value's
        // path, and its readers.
        let mut found = None;
        for path in walk::paths(module) {
            let Some(head) = walk::at(module, &path).filter(|o| o.kind == OpKind::TtMakeRange)
            else {
                continue;
            };
            let head = head.clone();
            let mut shape_ops: Vec<Op> = Vec::new();
            let mut at = path.clone();
            loop {
                let last = shape_ops.last().unwrap_or(&head);
                let Some(&v) = last.results.first() else {
                    break;
                };
                let readers = readers_of(module, v);
                if readers.len() > 1 {
                    found = Some((head.clone(), shape_ops.clone(), at.clone(), v, readers));
                    break;
                }
                match readers
                    .first()
                    .and_then(|p| walk::at(module, p).map(|o| (p, o)))
                {
                    Some((p, o)) if matches!(o.kind, OpKind::TtExpandDims | OpKind::TtReshape) => {
                        shape_ops.push(o.clone());
                        at = p.clone();
                    }
                    _ => break,
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some((head, shape_ops, at, shared, readers)) = found else {
            return;
        };
        let chain: Vec<Op> = std::iter::once(head.clone())
            .chain(shape_ops.iter().cloned())
            .collect();
        let mut inserted = vec![shape_ops.last().unwrap_or(&head).clone()];
        for reader in readers.iter().skip(1) {
            // A fresh copy of the whole chain, each op reading the previous copy's result.
            let mut prev: Option<(Ssa, Ssa)> = None;
            let mut last = shared;
            for op in &chain {
                let mut c = op.clone();
                if let Some((old, new)) = prev {
                    for v in c.operands.iter_mut().filter(|v| **v == old) {
                        *v = new;
                    }
                }
                let old = c.results[0];
                let new = module.fresh_named("lanes");
                c.results = vec![new];
                prev = Some((old, new));
                last = new;
                inserted.push(c);
            }
            if let Some(r) = walk::at_mut(module, reader) {
                for v in r.operands.iter_mut().filter(|v| **v == shared) {
                    *v = last;
                }
            }
        }
        walk::splice_many(module, vec![(at, inserted)]);
    }
}

/// ⭐ A STAGED RAMP IS ITS VALUES AND THE SHAPE ITS LOAD LAYS THEM AT: ONE CONSTANT. A `[1, 8]` row
/// and an `[8, 1]` column of the same values are two constants, so two buffers and two parameters.
/// The buffer map is keyed by it, and the load's extents and strides are read from it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LaidRamp {
    ramp: LaneRamp,
    dims: Vec<i64>,
}

impl LaidRamp {
    /// Each extent's row-major stride: the ramp's values laid in order under `dims`.
    fn strides(&self) -> Vec<i64> {
        (0..self.dims.len())
            .map(|i| self.dims[i + 1..].iter().product())
            .collect()
    }
}

/// Give every `tt.make_range` of `module`'s kernel its constant lane buffer.
pub fn run(module: &mut Module) -> Result<()> {
    split_shared_ramps(module);
    let ramps: Vec<(walk::OpPath, Op)> = walk::paths(module)
        .into_iter()
        .filter_map(|p| {
            let o = walk::at(module, &p)
                .filter(|o| o.kind == OpKind::TtMakeRange)?
                .clone();
            Some((p, o))
        })
        .collect();
    let mut buffers: HashMap<LaidRamp, Ssa> = HashMap::new();
    let mut appended = Vec::new();
    let mut edits = Vec::new();
    for (path, op) in ramps {
        let bound = |key: &str| match op.attr(&AttrKey::Other(key.into())) {
            Some(Attr::Int(i)) => Some(*i),
            _ => None,
        };
        let (Some(start), Some(end), Some(&result)) =
            (bound("start"), bound("end"), op.results.first())
        else {
            return Err(Refusal::new(
                PASS,
                "tt.make_range states no `start`, `end` or result",
            ));
        };
        let Some(int_ramp) = LaneRamp::new(start, end) else {
            return Err(Refusal::new(
                PASS,
                format!("tt.make_range {start}..{end} is not a non-empty int32 lane ramp"),
            ));
        };
        // ⭐ A CONSTANT IS STAGED AT THE SHAPE IT IS READ AT, IN THE TYPE IT IS READ AT. A shape op
        // moves no value, so a single-reader `tt.expand_dims` / `tt.reshape` chain off the ramp is
        // the same lanes under another shape: the chain folds into the staged load, which states
        // the chain's last shape (`[1, 4, 1]` is four values down the middle axis, and the load
        // says so). And when the chain ends in an `arith.sitofp` to fp16/fp32 at which every value
        // is exact, the buffer holds the float values and the load IS the convert's result.
        let sole_reader = |v: Ssa| -> Option<(walk::OpPath, Op)> {
            let mut r = walk::paths(module).into_iter().filter_map(|p| {
                let o = walk::at(module, &p)
                    .filter(|o| o.operands.contains(&v))?
                    .clone();
                Some((p, o))
            });
            match (r.next(), r.next()) {
                (Some(found), None) => Some(found),
                _ => None,
            }
        };
        let mut dims: Vec<i64> = vec![i64::from(int_ramp.count().get())];
        let mut read_as = result;
        let mut ramp = int_ramp;
        while let Some((p, o)) = sole_reader(read_as) {
            match (&o.kind, o.result(), o.result_type().and_then(IrType::dims)) {
                (OpKind::TtExpandDims | OpKind::TtReshape, Some(next), Some(d)) => {
                    dims = d.to_vec();
                    read_as = next;
                    edits.push((p, Vec::new()));
                }
                (OpKind::ArithSitofp, Some(converted), _) => {
                    let exact = o
                        .result_type()
                        .and_then(IrType::elem)
                        .and_then(FloatElem::of)
                        .and_then(|elem| int_ramp.as_float(elem));
                    if let Some(float_ramp) = exact {
                        ramp = float_ramp;
                        read_as = converted;
                        edits.push((p, Vec::new()));
                    }
                    break;
                }
                _ => break,
            }
        }
        let laid = LaidRamp { ramp, dims };
        let elem = laid.ramp.elem().map_or(DType::I32, FloatElem::dtype);
        let desc_elem = laid.ramp.elem().map_or(DType::SI32, FloatElem::dtype);
        let buffer = *buffers.entry(laid.clone()).or_insert_with(|| {
            let b = module.fresh_named("lane_buffer");
            appended.push((b, laid.ramp));
            b
        });
        let constant = |v: Ssa, ty: DType, n: i64| {
            Op::new(OpKind::ArithConstant)
                .with_result(v, IrType::Scalar(ty))
                .with_attr(AttrKey::Value, Attr::Int(n))
        };
        // The buffer is the ramp's lanes laid at its shape: each extent and its row-major stride,
        // one zero offset per axis.
        let (dims, strides) = (laid.dims.clone(), laid.strides());
        let c0 = module.fresh_named("c0");
        let mut staged = vec![constant(c0, DType::I32, 0)];
        let mut extent_ssas = Vec::new();
        for &n in &dims {
            let v = module.fresh_named("lanes");
            staged.push(constant(v, DType::I32, n));
            extent_ssas.push(v);
        }
        let mut stride_ssas = Vec::new();
        for &n in &strides {
            let v = module.fresh_named("stride");
            staged.push(constant(v, DType::I64, n));
            stride_ssas.push(v);
        }
        let desc = module.fresh_named("lane_desc");
        module.described.insert(desc, Shape::from(dims.clone()));
        staged.push(
            Op::new(OpKind::TtMakeTensorDescriptor)
                .with_result(
                    desc,
                    IrType::TensorDesc {
                        dims: Shape::from(dims.clone()),
                        elem: desc_elem,
                    },
                )
                .with_operands(
                    std::iter::once(buffer)
                        .chain(extent_ssas)
                        .chain(stride_ssas),
                ),
        );
        staged.push(
            Op::new(OpKind::TtDescriptorLoad)
                .with_result(
                    read_as,
                    IrType::Tensor {
                        dims: Shape::from(dims.clone()),
                        elem,
                    },
                )
                .with_operands(std::iter::once(desc).chain(dims.iter().map(|_| c0))),
        );
        edits.push((path, staged));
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
    for &(param, ramp) in &appended {
        args.push((
            param,
            IrType::Ptr {
                elem: ramp.elem().map_or(DType::I32, FloatElem::dtype),
            },
        ));
    }
    walk::splice_many(module, edits);
    module.compiler_buffers.extend(
        appended
            .into_iter()
            .map(|(param, ramp)| CompilerBuffer::lanes(param, ramp)),
    );
    Ok(())
}
