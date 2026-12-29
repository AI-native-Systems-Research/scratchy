// SPDX-License-Identifier: Apache-2.0
//! ⭐ AN OP OVER BROADCASTS IS THE OP OVER WHAT THEY BROADCAST, BROADCAST.
//!
//! `tt.broadcast` spreads a value along the axes where it has extent 1. Every op below computes the
//! same element at every position of such an axis when each tensor operand is spread along it, so it
//! runs once over the sources and its result is that, broadcast:
//!
//! * an elementwise op whose tensor operands are each a broadcast along the common axes `I`, or a
//!   splat (a splat is the same value along every axis): the op over each operand at extent 1 on `I`;
//! * a contraction `[.., m, k] × [.., k, n] + [.., m, n]` whose activation is a broadcast along its
//!   `m` axis and whose accumulator is one too, or a splat: each of its `m` rows is the one row's
//!   product, because a contraction's rows are independent — so it runs over one row;
//! * a reduce over an axis outside `I`: the reduce of the source, whose result is still a broadcast
//!   along `I`.
//!
//! The op is rewritten in place to its sources' shape, and its original result is redefined as the
//! broadcast of the new one, so a reader the rules above do not take reads the same value it read
//! before. A reduce over a broadcast axis itself is not one of them (a sum over it is `n` times its
//! source), and reads that broadcast. The broadcasts nothing reads are left for DCE.

use std::collections::HashMap;

use crate::Result;
use crate::ir::*;
use crate::passes::walk;

/// The value a sunk value is the broadcast of, and the axes it is spread along.
#[derive(Clone)]
struct Sunk {
    src: Ssa,
    axes: Vec<usize>,
}

/// `dims` with every axis of `axes` at extent 1.
fn at_one(dims: &[i64], axes: &[usize]) -> Vec<i64> {
    dims.iter()
        .enumerate()
        .map(|(i, &d)| if axes.contains(&i) { 1 } else { d })
        .collect()
}

/// Sink every op of the kernel's body over broadcasts to the broadcasts' sources.
pub fn run(module: &mut Module) -> Result<()> {
    let paths: Vec<walk::OpPath> = walk::paths(module)
        .into_iter()
        .filter(|p| p.get().len() == 2)
        .collect();
    let mut ty: HashMap<Ssa, IrType> = HashMap::new();
    for op in module.ops_deep() {
        for (r, t) in op.results.iter().zip(&op.result_types) {
            ty.insert(*r, t.clone());
        }
        for region in &op.regions {
            for (a, t) in &region.args {
                ty.insert(*a, t.clone());
            }
        }
    }
    let mut sunk: HashMap<Ssa, Sunk> = HashMap::new();
    // A splat operand: the op that makes it, re-made at another shape.
    let mut splats: HashMap<Ssa, Op> = HashMap::new();
    let mut edits: Vec<(walk::OpPath, Vec<Op>)> = Vec::new();
    for path in &paths {
        let Some(op) = walk::at(module, path) else {
            continue;
        };
        let (Some(&r), Some(r_ty)) = (op.results.first(), op.result_types.first()) else {
            continue;
        };
        match op.kind {
            OpKind::ArithConstant
                if matches!(op.attr(&AttrKey::Value), Some(Attr::SplatFloat(_)))
                    && r_ty.dims().is_some() =>
            {
                splats.insert(r, op.clone());
                continue;
            }
            OpKind::TtSplat => {
                splats.insert(r, op.clone());
                continue;
            }
            OpKind::TtBroadcast => {
                if let (Some(&s), Some(dr)) = (op.operands.first(), r_ty.dims())
                    && let Some(ds) = ty.get(&s).and_then(|t| t.dims())
                    && ds.len() == dr.len()
                {
                    let axes: Vec<usize> =
                        (0..dr.len()).filter(|&i| ds[i] == 1 && dr[i] > 1).collect();
                    if !axes.is_empty() {
                        sunk.insert(r, Sunk { src: s, axes });
                    }
                }
                continue;
            }
            _ => {}
        }
        let Some(full) = r_ty.dims().map(<[i64]>::to_vec) else {
            continue;
        };
        // The axes the op sinks along, and each operand's role in it.
        let common: Option<Vec<usize>> = if op.kind.is_elementwise() {
            let mut common: Option<Vec<usize>> = None;
            let mut ok = true;
            for o in &op.operands {
                match (sunk.get(o), splats.contains_key(o)) {
                    (Some(s), _) => {
                        common = Some(match common {
                            None => s.axes.clone(),
                            Some(c) => c.into_iter().filter(|a| s.axes.contains(a)).collect(),
                        });
                    }
                    (None, true) => {}
                    (None, false) => ok = false,
                }
            }
            common.filter(|c| ok && !c.is_empty())
        } else if op.kind == OpKind::TtDot {
            let m = full.len().checked_sub(2);
            match (m, &op.operands[..]) {
                (Some(m), [a, _, c])
                    if sunk.get(a).is_some_and(|s| s.axes.contains(&m))
                        && (splats.contains_key(c)
                            || sunk.get(c).is_some_and(|s| s.axes.contains(&m))) =>
                {
                    Some(vec![m])
                }
                _ => None,
            }
        } else if op.kind == OpKind::TtReduce {
            match (
                &op.operands[..],
                op.attr(&AttrKey::Axis).and_then(Attr::as_int),
            ) {
                ([x], Some(axis)) if op.results.len() == 1 => sunk
                    .get(x)
                    .filter(|s| !s.axes.contains(&(axis as usize)))
                    .map(|s| s.axes.clone()),
                _ => None,
            }
        } else {
            None
        };
        let Some(common) = common else { continue };
        let op = op.clone();
        let (r_ty, r) = (r_ty.clone(), r);
        // Each operand at extent 1 on `common`: its source, a broadcast of its source to that
        // shape, or its splat re-made there; the contraction's kernel as it is. An operand whose
        // shape is not stated leaves the op as it is.
        let mut run: Vec<Op> = Vec::new();
        let mut operands = Vec::with_capacity(op.operands.len());
        let mut whole = true;
        for (i, &o) in op.operands.iter().enumerate() {
            let kernel = op.kind == OpKind::TtDot && i == 1;
            let at_common = ty
                .get(&o)
                .and_then(|t| Some(t.with_dims(at_one(t.dims()?, &common))));
            let new = match (kernel, sunk.get(&o).cloned(), splats.get(&o), at_common) {
                (true, ..) => o,
                (false, Some(s), _, _) if s.axes == common => s.src,
                (false, Some(s), _, Some(t1)) => {
                    let v = module.fresh();
                    run.push(
                        Op::new(OpKind::TtBroadcast)
                            .with_result(v, t1.clone())
                            .with_operands([s.src]),
                    );
                    ty.insert(v, t1);
                    v
                }
                (false, None, Some(splat), Some(t1)) => {
                    let v = module.fresh();
                    let mut made = splat.clone();
                    made.results = vec![v];
                    made.result_types = vec![t1.clone()];
                    run.push(made);
                    ty.insert(v, t1);
                    v
                }
                _ => {
                    whole = false;
                    o
                }
            };
            operands.push(new);
        }
        if !whole {
            continue;
        }
        // The reduce's result drops its axis, so the axes it is still spread along shift past it.
        let out_axes: Vec<usize> = match (op.kind == OpKind::TtReduce)
            .then(|| op.attr(&AttrKey::Axis).and_then(Attr::as_int))
            .flatten()
        {
            Some(axis) => common
                .iter()
                .map(|&a| if a > axis as usize { a - 1 } else { a })
                .collect(),
            None => common.clone(),
        };
        let reduced = r_ty.with_dims(at_one(&full, &out_axes));
        let v = module.fresh();
        let mut moved = op.clone();
        moved.operands = operands;
        moved.results = vec![v];
        moved.result_types = vec![reduced.clone()];
        run.push(moved);
        run.push(
            Op::new(OpKind::TtBroadcast)
                .with_result(r, r_ty.clone())
                .with_operands([v]),
        );
        ty.insert(v, reduced);
        sunk.insert(
            r,
            Sunk {
                src: v,
                axes: out_axes,
            },
        );
        edits.push((path.clone(), run));
    }
    if edits.is_empty() {
        return Ok(());
    }
    walk::splice_many(module, edits);
    super::canonicalize::dce(module);
    Ok(())
}
