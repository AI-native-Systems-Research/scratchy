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
        .filter(|p| p.0.len() == 2)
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
                // A broadcast of a broadcast is one broadcast of the inner source: rewritten so,
                // never a spray of a spray.
                if let (Some(&o), Some(dr)) = (op.operands.first(), r_ty.dims()) {
                    let s = sunk.get(&o).map_or(o, |inner| inner.src);
                    if let Some(ds) = ty.get(&s).and_then(|t| t.dims())
                        && ds.len() == dr.len()
                    {
                        let axes: Vec<usize> =
                            (0..dr.len()).filter(|&i| ds[i] == 1 && dr[i] > 1).collect();
                        if !axes.is_empty() {
                            if s != o {
                                let mut once = op.clone();
                                once.operands = vec![s];
                                edits.push((path.clone(), vec![once]));
                            }
                            sunk.insert(r, Sunk { src: s, axes });
                        }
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
        } else if op.kind == OpKind::TtExpandDims {
            match &op.operands[..] {
                [x] if op.results.len() == 1 => sunk.get(x).map(|s| s.axes.clone()),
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
        // The reduce's result drops its axis, so the axes it is still spread along shift past it;
        // an expand's result gains one, so the axes at and past it shift up.
        let axis = op.attr(&AttrKey::Axis).and_then(Attr::as_int);
        let out_axes: Vec<usize> = match (&op.kind, axis) {
            (OpKind::TtReduce, Some(axis)) => common
                .iter()
                .map(|&a| if a > axis as usize { a - 1 } else { a })
                .collect(),
            (OpKind::TtExpandDims, Some(axis)) => common
                .iter()
                .map(|&a| if a >= axis as usize { a + 1 } else { a })
                .collect(),
            _ => common.clone(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse;

    /// A kernel reading one `[1, 64]` row `%x` of its parameter, its body `body`.
    fn sunk(body: &str) -> Module {
        let src = format!(
            "\
module {{
  tt.func public @k(%q: !tt.ptr<f16>) attributes {{noinline = false}} {{
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %r = arith.constant 1 : i32
    %c = arith.constant 64 : i32
    %s = arith.constant 64 : i64
    %x_desc = tt.make_tensor_descriptor %q, [%r, %c], [%s, %one] : <f16>, <1x64xf16>
    %x = tt.descriptor_load %x_desc[%z, %z] : !tt.tensordesc<1x64xf16> -> tensor<1x64xf16>
{body}
    tt.return
  }}
}}
"
        );
        let mut m = parse::parse(&src).unwrap_or_else(|e| panic!("{e:?}"));
        run(&mut m).unwrap_or_else(|e| panic!("{e:?}"));
        m
    }

    fn dims_of(m: &Module, kind: OpKind) -> Vec<Vec<i64>> {
        m.kernel().unwrap().regions[0]
            .ops
            .iter()
            .filter(|o| o.kind == kind)
            .filter_map(|o| o.result_type().and_then(IrType::dims).map(<[i64]>::to_vec))
            .collect()
    }

    #[test]
    fn an_expand_of_a_broadcast_is_the_expand_of_its_source_broadcast() {
        let m = sunk(
            "\
    %b = tt.broadcast %x : tensor<1x64xf16> -> tensor<4x64xf16>
    %e = tt.expand_dims %b {axis = 2 : i32} : tensor<4x64xf16> -> tensor<4x64x1xf16>
    %n = arith.negf %e : tensor<4x64x1xf16>",
        );
        assert_eq!(dims_of(&m, OpKind::TtExpandDims), vec![vec![1, 64, 1]]);
        assert_eq!(
            dims_of(&m, OpKind::ArithNegf),
            vec![vec![1, 64, 1]],
            "the op over the expand runs over its source"
        );
    }

    #[test]
    fn a_broadcast_of_a_broadcast_is_one_broadcast_of_its_source() {
        let m = sunk(
            "\
    %y = tt.reshape %x : tensor<1x64xf16> -> tensor<1x1x64xf16>
    %b = tt.broadcast %y : tensor<1x1x64xf16> -> tensor<4x1x64xf16>
    %bb = tt.broadcast %b : tensor<4x1x64xf16> -> tensor<4x8x64xf16>
    %n = arith.negf %bb : tensor<4x8x64xf16>",
        );
        assert_eq!(
            dims_of(&m, OpKind::ArithNegf),
            vec![vec![1, 1, 64]],
            "the op runs once over the inner source"
        );
    }

    /// The row a reduce leaves over a broadcast is spread along it again by its expand, and an op
    /// over that and the broadcast it reduced runs over the one row: no spread of a lone value
    /// along every axis is left for a reader.
    #[test]
    fn a_rows_reduction_spread_back_over_its_row_runs_once() {
        let m = sunk(
            "\
    %y = tt.reshape %x : tensor<1x64xf16> -> tensor<1x1x64xf16>
    %b = tt.broadcast %y : tensor<1x1x64xf16> -> tensor<8x4x64xf16>
    %m = \"tt.reduce\"(%b) <{axis = 2 : i32}> ({
    ^bb0(%l: f16, %r2: f16):
      %mx = arith.maxnumf %l, %r2 : f16
      tt.reduce.return %mx : f16
    }) : (tensor<8x4x64xf16>) -> tensor<8x4xf16>
    %e = tt.expand_dims %m {axis = 2 : i32} : tensor<8x4xf16> -> tensor<8x4x1xf16>
    %sp = tt.broadcast %e : tensor<8x4x1xf16> -> tensor<8x4x64xf16>
    %d = arith.divf %b, %sp : tensor<8x4x64xf16>
    %e8 = arith.constant 8 : i32
    %e4 = arith.constant 4 : i32
    %s256 = arith.constant 256 : i64
    %o_desc = tt.make_tensor_descriptor %q, [%e8, %e4, %c], [%s256, %s, %one] : <f16>, <8x4x64xf16>
    tt.descriptor_store %o_desc[%z, %z, %z], %d : !tt.tensordesc<8x4x64xf16>, tensor<8x4x64xf16>",
        );
        assert_eq!(
            dims_of(&m, OpKind::ArithDivf),
            vec![vec![1, 1, 64]],
            "{}",
            crate::text::print::print(&m)
        );
        let ops = &m.kernel().unwrap().regions[0].ops;
        let dims = |v: Ssa| {
            ops.iter()
                .find(|p| p.results.first() == Some(&v))
                .and_then(Op::result_type)
                .and_then(IrType::dims)
                .map(<[i64]>::to_vec)
        };
        for b in ops.iter().filter(|o| o.kind == OpKind::TtBroadcast) {
            let (Some(s), Some(r)) = (dims(b.operands[0]), dims(b.results[0])) else {
                panic!("a broadcast of no shape");
            };
            assert!(
                s.iter().zip(&r).any(|(a, b)| a == b),
                "the broadcast {s:?} -> {r:?} keeps an axis"
            );
        }
    }

    /// A broadcast of a broadcast that no sinking op reads is still one broadcast of the inner
    /// source: no reader sees a spray of a spray.
    #[test]
    fn a_broadcast_of_a_broadcast_read_where_nothing_sinks_reads_the_inner_source() {
        let m = sunk(
            "\
    %y = tt.reshape %x : tensor<1x64xf16> -> tensor<1x1x64xf16>
    %b = tt.broadcast %y : tensor<1x1x64xf16> -> tensor<4x1x64xf16>
    %bb = tt.broadcast %b : tensor<4x1x64xf16> -> tensor<4x8x64xf16>
    %t = tt.trans %bb {order = array<i32: 0, 2, 1>} : tensor<4x8x64xf16> -> tensor<4x64x8xf16>
    %e4 = arith.constant 4 : i32
    %e8 = arith.constant 8 : i32
    %s512 = arith.constant 512 : i64
    %s8 = arith.constant 8 : i64
    %o_desc = tt.make_tensor_descriptor %q, [%e4, %c, %e8], [%s512, %s8, %one] : <f16>, <4x64x8xf16>
    tt.descriptor_store %o_desc[%z, %z, %z], %t : !tt.tensordesc<4x64x8xf16>, tensor<4x64x8xf16>",
        );
        let ops = &m.kernel().unwrap().regions[0].ops;
        let broadcasts: Vec<&Op> = ops
            .iter()
            .filter(|o| o.kind == OpKind::TtBroadcast)
            .collect();
        assert_eq!(broadcasts.len(), 1, "{}", crate::text::print::print(&m));
        let src = broadcasts[0].operands[0];
        assert!(
            ops.iter()
                .find(|o| o.results.first() == Some(&src))
                .is_some_and(|o| o.kind == OpKind::TtReshape),
            "the one broadcast reads the reshape"
        );
    }
}
