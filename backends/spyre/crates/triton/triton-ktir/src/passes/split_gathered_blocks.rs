// SPDX-License-Identifier: Apache-2.0
//! ⭐ A GATHERED BLOCK IS ITS WHOLE-STICK COLUMN BLOCKS, GATHERED.
//!
//! A contraction of one row an entry against gathered `[n, k]` blocks —
//! `tt.descriptor_gather` of `b` rows of a `[E, n·k]` table, reshaped `[b, n, k]`, transposed
//! `[0, 2, 1]`, the kernel of a `tt.dot` over a `[b, 1, k]` activation — computes each output row
//! `e` as row `e` against block `idx[e]`. Its columns are independent, so it is the same contraction
//! over `s` column blocks of each block: row `e·s + q` against the `[n/s, k]` block `q` of block
//! `idx[e]`, which is row `idx[e]·s + q` of the same table read as `[E·s, (n/s)·k]` (block `q` of a
//! `[n, k]` row is its `(n/s)·k` elements from `q·(n/s)·k`, contiguous). The `b·s` results, row-major,
//! are the `b` rows of the original result.
//!
//! The device runs one entry a core ([`ktir_core::ddl_binds::gathered_column_blocks`]), so `b`
//! entries leave every core past `b` idle; `s` is the most whole-stick column blocks the cores hold.
//! A contraction already at the cores (or whose `n` has no such division) is left as it is.

use std::collections::HashMap;

use crate::Result;
use crate::ir::*;
use crate::passes::walk;

fn int_const(module: &mut Module, v: i64, ty: DType, run: &mut Vec<Op>) -> Ssa {
    let s = module.fresh();
    run.push(
        Op::new(OpKind::ArithConstant)
            .with_result(s, IrType::Scalar(ty))
            .with_attr(AttrKey::Value, Attr::Int(v)),
    );
    s
}

/// `op`'s regions with every value they define renamed fresh, so a copy of `op` beside it defines
/// nothing twice.
fn fresh_regions(module: &mut Module, op: &mut Op) {
    fn rename(module: &mut Module, ops: &mut [Op], map: &mut HashMap<Ssa, Ssa>) {
        for o in ops {
            for v in &mut o.operands {
                if let Some(n) = map.get(v) {
                    *v = *n;
                }
            }
            for r in &mut o.regions {
                for (a, _) in &mut r.args {
                    let n = module.fresh();
                    map.insert(*a, n);
                    *a = n;
                }
                rename(module, &mut r.ops, map);
            }
            for v in &mut o.results {
                let n = module.fresh();
                map.insert(*v, n);
                *v = n;
            }
        }
    }
    let mut map = HashMap::new();
    for r in &mut op.regions {
        for (a, _) in &mut r.args {
            let n = module.fresh();
            map.insert(*a, n);
            *a = n;
        }
        rename(module, &mut r.ops, &mut map);
    }
}

fn tensor(dims: &[i64], elem: DType) -> IrType {
    IrType::Tensor {
        dims: dims.to_vec().into(),
        elem,
    }
}

/// A value a split states ONCE A BLOCK, by the block it is stated in (the op prefix of a depth-two
/// path and the region its last pair names), the value it is derived from, and the extent it is
/// derived at: the widened index of an index at `s`, the spray of a `[1, 1, k]` row to `b·s` rows.
/// Every later split of the block deriving the same value reads the first one's.
type Stated = (((usize, usize), usize), Ssa, i64);

/// The widened index `idx[e]·s + q` at row `e·s + q`, as `[b·s]` i32, in the device's index idiom
/// over `red` (the max over a stick of the `[b, 1]` entry column spread across it) and `fpto` (its
/// conversion) — the ops pushed onto `run`.
fn widened_index(
    module: &mut Module,
    red: &Op,
    fpto: &Op,
    f32_: DType,
    [b, s, stick]: [i64; 3],
    run: &mut Vec<Op>,
) -> Ssa {
    let push = |run: &mut Vec<Op>, module: &mut Module, op: Op, d: &[i64]| -> Ssa {
        let v = module.fresh();
        run.push(op.with_result(v, tensor(d, f32_)));
        v
    };
    // The entries as the idiom reads them — the max over the stick, a reduction's column (the
    // stick's lanes are read only through that max) — times `s`, each over its own `s` rows.
    let e0 = module.fresh();
    let mut er = red.clone();
    er.results = vec![e0];
    er.result_types = vec![tensor(&[b], f32_)];
    fresh_regions(module, &mut er);
    run.push(er);
    // The entries back in the kernel's own type (exact: they came from it), times `s`, each down
    // its own `s` rows, widened for the add as the idiom widens its column.
    let half = |run: &mut Vec<Op>, module: &mut Module, op: Op, d: &[i64]| -> Ssa {
        let v = module.fresh();
        run.push(op.with_result(v, tensor(d, DType::F16)));
        v
    };
    let h0 = half(
        run,
        module,
        Op::new(OpKind::ArithTruncf).with_operands([e0]),
        &[b],
    );
    let e1 = half(
        run,
        module,
        Op::new(OpKind::TtExpandDims)
            .with_operands([h0])
            .with_attr(AttrKey::Axis, Attr::Int(1)),
        &[b, 1],
    );
    let cs = half(
        run,
        module,
        Op::new(OpKind::ArithConstant).with_attr(
            AttrKey::Value,
            Attr::SplatFloat(FloatBits::f16_from_f32(s as f32)),
        ),
        &[b, 1],
    );
    let h1 = half(
        run,
        module,
        Op::new(OpKind::ArithMulf).with_operands([e1, cs]),
        &[b, 1],
    );
    let c2 = half(
        run,
        module,
        Op::new(OpKind::TtExpandDims)
            .with_operands([h1])
            .with_attr(AttrKey::Axis, Attr::Int(1)),
        &[b, 1, 1],
    );
    let h3 = half(
        run,
        module,
        Op::new(OpKind::TtBroadcast).with_operands([c2]),
        &[b, s, stick],
    );
    let c3 = push(
        run,
        module,
        Op::new(OpKind::ArithExtf).with_operands([h3]),
        &[b, s, stick],
    );
    let r0 = module.fresh();
    run.push(
        Op::new(OpKind::TtMakeRange)
            .with_result(r0, tensor(&[s], DType::I32))
            .with_attr(AttrKey::Other("start".into()), Attr::Int(0))
            .with_attr(AttrKey::Other("end".into()), Attr::Int(s)),
    );
    // The ramp down the middle axis (`[1, s, 1]`, the shape it is staged at), then the column
    // block `q` of each row, the same down every entry.
    let r1 = module.fresh();
    run.push(
        Op::new(OpKind::TtReshape)
            .with_result(r1, tensor(&[1, s, 1], DType::I32))
            .with_operands([r0]),
    );
    let r2 = push(
        run,
        module,
        Op::new(OpKind::ArithSitofp).with_operands([r1]),
        &[1, s, 1],
    );
    let r3 = push(
        run,
        module,
        Op::new(OpKind::TtBroadcast).with_operands([r2]),
        &[b, s, stick],
    );
    let w1 = push(
        run,
        module,
        Op::new(OpKind::ArithAddf).with_operands([c3, r3]),
        &[b, s, stick],
    );
    let w2 = push(
        run,
        module,
        Op::new(OpKind::TtReshape).with_operands([w1]),
        &[b * s, stick],
    );
    let w3 = module.fresh();
    let mut nr = red.clone();
    nr.operands = vec![w2];
    nr.results = vec![w3];
    nr.result_types = vec![tensor(&[b * s], f32_)];
    fresh_regions(module, &mut nr);
    run.push(nr);
    let idx2 = module.fresh();
    let mut conv = fpto.clone();
    conv.operands = vec![w3];
    conv.results = vec![idx2];
    conv.result_types = vec![tensor(&[b * s], DType::I32)];
    run.push(conv);
    idx2
}

/// Split every gathered-block contraction of the kernel's body into its whole-stick column blocks.
pub fn run(module: &mut Module) -> Result<()> {
    let paths: Vec<walk::OpPath> = walk::paths(module)
        .into_iter()
        .filter(|p| p.get().len() == 2)
        .collect();
    let mut def: HashMap<Ssa, Op> = HashMap::new();
    let mut ty: HashMap<Ssa, IrType> = HashMap::new();
    let mut readers: HashMap<Ssa, usize> = HashMap::new();
    for op in module.ops_deep() {
        for (r, t) in op.results.iter().zip(&op.result_types) {
            ty.insert(*r, t.clone());
            def.insert(*r, op.clone());
        }
        for region in &op.regions {
            for (a, t) in &region.args {
                ty.insert(*a, t.clone());
            }
        }
        for o in &op.operands {
            *readers.entry(*o).or_insert(0) += 1;
        }
    }
    let sole = |v: Ssa| readers.get(&v).copied() == Some(1);
    // Where each value's defining op sits, so the chain a split replaces is erased with it (a gather
    // is a read, which DCE keeps).
    let at: HashMap<Ssa, walk::OpPath> = paths
        .iter()
        .filter_map(|p| Some((*walk::at(module, p)?.results.first()?, p.clone())))
        .collect();
    let dims = |v: Ssa| ty.get(&v).and_then(|t| t.dims()).map(<[i64]>::to_vec);
    let mut edits: Vec<(walk::OpPath, Vec<Op>)> = Vec::new();
    // What each committed split stated once for its block ([`Stated`]).
    let mut stated: HashMap<Stated, Ssa> = HashMap::new();
    for path in &paths {
        let Some(dot) = walk::at(module, path)
            .filter(|o| o.kind == OpKind::TtDot)
            .cloned()
        else {
            continue;
        };
        let (Some(&res), [a, t, c]) = (dot.results.first(), &dot.operands[..]) else {
            continue;
        };
        let (a, t, c) = (*a, *t, *c);
        // The kernel: trans [0,2,1] of a reshape [b, n, k] of a gather of b rows.
        let Some(tr) = def.get(&t).filter(|o| {
            o.kind == OpKind::TtTrans
                && matches!(o.attr(&AttrKey::Order), Some(Attr::IntList(p)) if *p == [0, 2, 1])
        }) else {
            continue;
        };
        let rs_v = tr.operands[0];
        let Some(rs) = def.get(&rs_v).filter(|o| o.kind == OpKind::TtReshape) else {
            continue;
        };
        let g_v = rs.operands[0];
        let Some(g) = def
            .get(&g_v)
            .filter(|o| o.kind == OpKind::TtDescriptorGather)
        else {
            continue;
        };
        if !(sole(t) && sole(rs_v) && sole(g_v)) {
            continue;
        }
        let (Some(bnk), Some(ad), Some(rd), Some(gd)) = (dims(rs_v), dims(a), dims(res), dims(g_v))
        else {
            continue;
        };
        let (&[b, n, k], &[ab, 1, ak], &[rb, 1, rn]) =
            (bnk.as_slice(), ad.as_slice(), rd.as_slice())
        else {
            continue;
        };
        if ab != b || ak != k || rb != b || rn != n || gd != [b, n * k] {
            continue;
        }
        let Some(desc) = def
            .get(&g.operands[0])
            .filter(|o| o.kind == OpKind::TtMakeTensorDescriptor)
        else {
            continue;
        };
        // The table's own extents: `[E, n·k]`, row-major.
        let [_, e_op, w_op, ..] = desc.operands[..] else {
            continue;
        };
        let (Some(e_rows), Some(w)) = (
            def.get(&e_op)
                .and_then(|o| o.attr(&AttrKey::Value))
                .and_then(Attr::as_int),
            def.get(&w_op)
                .and_then(|o| o.attr(&AttrKey::Value))
                .and_then(Attr::as_int),
        ) else {
            continue;
        };
        if w != n * k {
            continue;
        }
        // The device's gathered contraction reads fp16 blocks, and runs at the column blocks the
        // door lowers it at.
        let (Some(elem), Some(DType::F16)) = (
            ty.get(&res).and_then(IrType::elem),
            ty.get(&g_v).and_then(IrType::elem),
        ) else {
            continue;
        };
        let word = ktir_core::dtypes::DType::F16.bytes_per_elem() as u64;
        let (Ok(entries), Ok(cols)) = (u32::try_from(b), u32::try_from(n)) else {
            continue;
        };
        let Some(s) = ktir_core::ddl_binds::gathered_column_blocks(entries, cols, word) else {
            continue;
        };
        let s = i64::from(s);
        let (bs, ns) = (b * s, n / s);
        // The index: the device's index idiom — a column `[b, 1]` of entry values, spread across a
        // stick, max-reduced to the `[b]` vector (the max of equal values is the value), converted.
        // The widened index is the same idiom over `idx[e] · s + q`, row `e · s + q`.
        let idx = g.operands[1];
        let Some(fpto) = def
            .get(&idx)
            .filter(|o| o.kind.spelling() == "arith.fptosi")
        else {
            continue;
        };
        let Some(red) = def.get(&fpto.operands[0]).filter(|o| {
            o.kind == OpKind::TtReduce && o.attr(&AttrKey::Axis).and_then(Attr::as_int) == Some(1)
        }) else {
            continue;
        };
        let Some(spread) = def
            .get(&red.operands[0])
            .filter(|o| o.kind == OpKind::TtBroadcast)
        else {
            continue;
        };
        let col = spread.operands[0];
        let (Some(cd), Some(sd)) = (dims(col), dims(red.operands[0])) else {
            continue;
        };
        let (&[cb, 1], &[sb, stick]) = (cd.as_slice(), sd.as_slice()) else {
            continue;
        };
        if cb != b || sb != b {
            continue;
        }
        // The column is the kernel's fp16 entries, widened (`arith.extf`): the widened index is
        // computed in that type, so every value it holds — an integer below `E·s` — must be exact
        // there.
        let Some(DType::F16) = def
            .get(&col)
            .filter(|o| o.kind == OpKind::ArithExtf)
            .and_then(|o| ty.get(&o.operands[0]))
            .and_then(IrType::elem)
        else {
            continue;
        };
        let exact = ktir_core::dtypes::DType::F16.exact_integers();
        if !exact.is_some_and(|x| u64::try_from(e_rows * s).is_ok_and(|r| r <= x)) {
            continue;
        }
        let (Some(f32_), Some(a_elem)) = (
            ty.get(&col).and_then(IrType::elem),
            ty.get(&a).and_then(IrType::elem),
        ) else {
            continue;
        };
        let mut run: Vec<Op> = Vec::new();
        // ⭐ ONE WIDENED INDEX A BLOCK. Every contraction of a block that gathers by the same index
        // at the same `s` reads the same rows `idx[e]·s + q`: the first one's run states them, and
        // every later one reads that value — it precedes them in the block, so it dominates them.
        let key = ((path.get()[0], path.get()[1].0), idx, s);
        let idx2 = match stated.get(&key) {
            Some(&v) => v,
            None => widened_index(module, red, fpto, f32_, [b, s, stick], &mut run),
        };
        // The table read as `[E·s, (n/s)·k]` rows.
        let i32_ = DType::I32;
        let i64_ = DType::I64;
        let sh0 = int_const(module, e_rows * s, i32_, &mut run);
        let sh1 = int_const(module, ns * k, i32_, &mut run);
        let st0 = int_const(module, ns * k, i64_, &mut run);
        let st1 = int_const(module, 1, i64_, &mut run);
        let d2 = module.fresh();
        let mut nd = desc.clone();
        nd.operands = vec![desc.operands[0], sh0, sh1, st0, st1];
        nd.results = vec![d2];
        nd.result_types = vec![IrType::TensorDesc {
            dims: vec![1, ns * k].into(),
            elem,
        }];
        run.push(nd);
        let g2 = module.fresh();
        let mut ng = g.clone();
        ng.operands = vec![d2, idx2, g.operands[2]];
        ng.results = vec![g2];
        ng.result_types = vec![tensor(&[bs, ns * k], elem)];
        run.push(ng);
        let rs2 = module.fresh();
        run.push(
            Op::new(OpKind::TtReshape)
                .with_result(rs2, tensor(&[bs, ns, k], elem))
                .with_operands([g2]),
        );
        let t2 = module.fresh();
        let mut nt = tr.clone();
        nt.operands = vec![rs2];
        nt.results = vec![t2];
        nt.result_types = vec![tensor(&[bs, k, ns], elem)];
        run.push(nt);
        // The activation, each row once per column block. A row stated once for every entry is the
        // same `[b·s, 1, k]` spray for every contraction of the block that reads it at this `s`:
        // the first states it, the later ones read it (the index's own law, above).
        let mut spray: Option<(Stated, Ssa)> = None;
        let a2 = match def.get(&a).filter(|o| o.kind == OpKind::TtBroadcast) {
            Some(bc) if dims(bc.operands[0]).is_some_and(|d| d == [1, 1, k]) => {
                let key = (key.0, bc.operands[0], bs);
                match stated.get(&key) {
                    Some(&v) => v,
                    None => {
                        let v = module.fresh();
                        run.push(
                            Op::new(OpKind::TtBroadcast)
                                .with_result(v, tensor(&[bs, 1, k], a_elem))
                                .with_operands([bc.operands[0]]),
                        );
                        spray = Some((key, v));
                        v
                    }
                }
            }
            _ => {
                let x1 = module.fresh();
                run.push(
                    Op::new(OpKind::TtExpandDims)
                        .with_result(x1, tensor(&[b, 1, 1, k], a_elem))
                        .with_operands([a])
                        .with_attr(AttrKey::Axis, Attr::Int(1)),
                );
                let x2 = module.fresh();
                run.push(
                    Op::new(OpKind::TtBroadcast)
                        .with_result(x2, tensor(&[b, s, 1, k], a_elem))
                        .with_operands([x1]),
                );
                let x3 = module.fresh();
                run.push(
                    Op::new(OpKind::TtReshape)
                        .with_result(x3, tensor(&[bs, 1, k], a_elem))
                        .with_operands([x2]),
                );
                x3
            }
        };
        // The accumulator: the dot's own splat, at the column blocks' shape.
        let Some(acc) = def.get(&c).filter(|o| {
            o.kind == OpKind::ArithConstant
                && matches!(o.attr(&AttrKey::Value), Some(Attr::SplatFloat(_)))
        }) else {
            continue;
        };
        let c2 = module.fresh();
        let mut na = acc.clone();
        na.results = vec![c2];
        na.result_types = vec![tensor(&[bs, 1, ns], elem)];
        run.push(na);
        let d3 = module.fresh();
        let mut nd2 = dot.clone();
        nd2.operands = vec![a2, t2, c2];
        nd2.results = vec![d3];
        nd2.result_types = vec![tensor(&[bs, 1, ns], elem)];
        run.push(nd2);
        run.push(
            Op::new(OpKind::TtReshape)
                .with_result(res, tensor(&[b, 1, n], elem))
                .with_operands([d3]),
        );
        let (Some(pg), Some(pr), Some(pt)) = (at.get(&g_v), at.get(&rs_v), at.get(&t)) else {
            continue;
        };
        edits.push((pg.clone(), Vec::new()));
        edits.push((pr.clone(), Vec::new()));
        edits.push((pt.clone(), Vec::new()));
        edits.push((path.clone(), run));
        stated.entry(key).or_insert(idx2);
        stated.extend(spray);
    }
    if edits.is_empty() {
        return Ok(());
    }
    walk::splice_many(module, edits);
    super::canonicalize::dce(module);
    Ok(())
}
