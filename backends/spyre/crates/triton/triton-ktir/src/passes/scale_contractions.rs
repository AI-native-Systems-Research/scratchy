// SPDX-License-Identifier: Apache-2.0
//! ⭐ A KERNEL SCALED ALONG ITS OUTPUT AXIS SCALES THE CONTRACTION'S OUTPUT.
//!
//! A contraction `[.., m, k] × [.., k, n]` from zeros whose kernel is the transpose of a product
//! `w [.., n, k] · s [.., n]` — `s` spread along the contraction axis `k` — computes
//!
//! ```text
//!   out[.., i, j] = Σ_k a[.., i, k] · w[.., j, k] · s[.., j] = s[.., j] · Σ_k a[.., i, k] · w[.., j, k]
//! ```
//!
//! so it is the contraction against `w` alone, its output times `s` spread along `m`. A group-scaled
//! weight read one scale per output channel (`triton_frontend::ttir::GroupScaled` at a group of the
//! contraction width) is exactly this kernel. Spread along `k`, `s` holds one value per kernel row —
//! a column, which the device moves into place a stick at a time; spread along `m`, it is a row of
//! the output's own sticks, and the product covers `m · n` elements in place of `n · k`.
//!
//! ```text
//!   %e = tt.expand_dims %s {axis = r-1}          %t' = tt.trans %w {order}
//!   %b = tt.broadcast %e                         %d' = tt.dot %a, %t', %zero
//!   %p = arith.mulf %w, %b                 =>    %e' = tt.expand_dims %s {axis = r-2}
//!   %x = tt.reshape .. %p  (shape of %p)         %b' = tt.broadcast %e'
//!   %t = tt.trans %x {order: last two swapped}   %d  = arith.mulf %d', %b'
//!   %d = tt.dot %a, %t, %zero
//! ```
//!
//! Every interior value (`%p`, each reshape, `%t`) has the one reader the chain gives it, since the
//! rewrite removes it; a chain that does not close is left as it is.

use std::collections::HashMap;

use crate::Result;
use crate::ir::*;
use crate::passes::walk;

/// The scaled contraction a `tt.dot` states, as its rewrite reads it.
struct Scaled {
    /// The unscaled kernel's rows `w [.., n, k]`.
    w: Ssa,
    /// The scale `s [.., n]`.
    s: Ssa,
    /// The ops the rewrite removes: the product, its reshapes, the transpose.
    interior: Vec<Ssa>,
}

/// Rewrite every contraction of `module`'s kernel whose kernel is scaled along its output axis.
pub fn run(module: &mut Module) -> Result<()> {
    let paths = walk::paths(module);
    let mut def: HashMap<Ssa, Op> = HashMap::new();
    let mut at: HashMap<Ssa, walk::OpPath> = HashMap::new();
    let mut readers: HashMap<Ssa, usize> = HashMap::new();
    for p in &paths {
        let Some(op) = walk::at(module, p) else {
            continue;
        };
        for r in &op.results {
            def.insert(*r, op.clone());
            at.insert(*r, p.clone());
        }
        for o in &op.operands {
            *readers.entry(*o).or_insert(0) += 1;
        }
    }
    let sole = |v: Ssa| readers.get(&v).copied() == Some(1);
    let mut edits: Vec<(walk::OpPath, Vec<Op>)> = Vec::new();
    for path in &paths {
        let Some(dot) = walk::at(module, path)
            .filter(|o| o.kind == OpKind::TtDot)
            .cloned()
        else {
            continue;
        };
        let Some(m) = scaled(&def, &sole, &dot) else {
            continue;
        };
        let (Some(&d), Some(dty), Some(tty)) = (
            dot.results.first(),
            dot.result_type().cloned(),
            def.get(&dot.operands[1]).and_then(Op::result_type).cloned(),
        ) else {
            continue;
        };
        let (Some(dims), Some(elem)) = (dty.dims().map(<[i64]>::to_vec), dty.elem()) else {
            continue;
        };
        let rank = dims.len() as i64;
        let row: Vec<i64> = dims
            .iter()
            .enumerate()
            .map(|(i, &n)| if i as i64 == rank - 2 { 1 } else { n })
            .collect();
        let tensor = |dims: Vec<i64>| IrType::Tensor {
            dims: Shape::from(dims),
            elem,
        };
        let order = def
            .get(&dot.operands[1])
            .and_then(|t| t.attr(&AttrKey::Order).cloned());
        let [t, dw, e, b] =
            ["kernel", "unscaled", "scale_row", "scale_rows"].map(|h| module.fresh_named(h));
        let mut trans = Op::new(OpKind::TtTrans)
            .with_result(t, tty)
            .with_operands([m.w]);
        if let Some(order) = order {
            trans = trans.with_attr(AttrKey::Order, order);
        }
        let mut contraction = dot.clone();
        contraction.results = vec![dw];
        contraction.operands[1] = t;
        edits.push((
            path.clone(),
            vec![
                trans,
                contraction,
                Op::new(OpKind::TtExpandDims)
                    .with_result(e, tensor(row))
                    .with_operands([m.s])
                    .with_attr(AttrKey::Axis, Attr::Int(rank - 2)),
                Op::new(OpKind::TtBroadcast)
                    .with_result(b, tensor(dims))
                    .with_operands([e]),
                Op::new(OpKind::ArithMulf)
                    .with_result(d, dty)
                    .with_operands([dw, b]),
            ],
        ));
        for v in m.interior {
            if let Some(p) = at.get(&v) {
                edits.push((p.clone(), Vec::new()));
            }
        }
    }
    walk::splice_many(module, edits);
    Ok(())
}

/// The scaled contraction `dot` states, if its chain closes.
fn scaled(def: &HashMap<Ssa, Op>, sole: &impl Fn(Ssa) -> bool, dot: &Op) -> Option<Scaled> {
    let [_, t, acc] = dot.operands[..] else {
        return None;
    };
    // From zeros: a scale of the sum is a scale of each product only with nothing added to it.
    let zero = def.get(&acc).is_some_and(|c| {
        c.kind == OpKind::ArithConstant
            && matches!(c.attr(&AttrKey::Value), Some(Attr::SplatFloat(f)) if f.is_zero())
    });
    let tr = def.get(&t).filter(|o| o.kind == OpKind::TtTrans)?;
    let rank = tr.result_type()?.dims()?.len();
    // The transpose swaps the last two axes and keeps every other.
    let swaps = match tr.attr(&AttrKey::Order) {
        Some(Attr::IntList(p)) => {
            rank >= 2
                && p.len() == rank
                && p.iter().enumerate().all(|(i, &a)| {
                    let i = i as i64;
                    let r = rank as i64;
                    a == if i == r - 2 {
                        r - 1
                    } else if i == r - 1 {
                        r - 2
                    } else {
                        i
                    }
                })
        }
        _ => false,
    };
    if !zero || !swaps || !sole(t) {
        return None;
    }
    let x = tr.operands[0];
    let want = def.get(&x)?.result_type()?.dims()?.to_vec();
    // Through reshapes that end where the product's shape began.
    let mut interior = vec![t];
    let mut v = x;
    while let Some(r) = def.get(&v).filter(|o| o.kind == OpKind::TtReshape) {
        if !sole(v) {
            return None;
        }
        interior.push(v);
        v = r.operands[0];
    }
    let p = def.get(&v).filter(|o| o.kind == OpKind::ArithMulf)?;
    if !sole(v) || p.result_type()?.dims()? != want.as_slice() {
        return None;
    }
    interior.push(v);
    let n_axis = want.len().checked_sub(1)?;
    // The scale and its spread, the product's operand first (`[broadcast,] expand_dims`).
    let spread = |b: Ssa| -> Option<(Ssa, Vec<Ssa>)> {
        let mut chain = vec![b];
        let mut e = b;
        if let Some(bc) = def.get(&b).filter(|o| o.kind == OpKind::TtBroadcast) {
            e = bc.operands[0];
            chain.push(e);
        }
        let ex = def.get(&e).filter(|o| {
            o.kind == OpKind::TtExpandDims
                && o.attr(&AttrKey::Axis).and_then(Attr::as_int) == Some(n_axis as i64)
        })?;
        let s = ex.operands[0];
        let sd = def.get(&s)?.result_type()?.dims()?.to_vec();
        (sd.as_slice() == &want[..n_axis]).then_some((s, chain))
    };
    let (w, (s, chain)) = match p.operands[..] {
        [l, r] => match (spread(r), spread(l)) {
            (Some(s), _) => (l, s),
            (None, Some(s)) => (r, s),
            (None, None) => return None,
        },
        _ => return None,
    };
    // The spread goes with the product while each link's one reader does: a spread another op
    // also reads stays, for that reader.
    interior.extend(chain.into_iter().take_while(|v| sole(*v)));
    // The scale's element type is the output's: the product is taken at the output's type.
    let elem = |v: Ssa| def.get(&v).and_then(Op::result_type).and_then(IrType::elem);
    (elem(s) == dot.result_type()?.elem()).then_some(Scaled { w, s, interior })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{parse, print};

    /// A kernel over `[8, 128, 64]` rows `%w` scaled by `%s`, its body `body`: `%a [8, 4, 64]`,
    /// `%zero`/`%acc [8, 4, 128]` and the operands every fixture shares are stated here.
    fn kernel(body: &str) -> String {
        format!(
            "\
module {{
  tt.func public @k(%q: !tt.ptr<f16>) attributes {{noinline = false}} {{
    %a = arith.constant dense<1.000000e+00> : tensor<8x4x64xf16>
    %w = arith.constant dense<2.000000e+00> : tensor<8x128x64xf16>
    %zero = arith.constant dense<0.000000e+00> : tensor<8x4x128xf16>
    %acc = arith.constant dense<1.000000e+00> : tensor<8x4x128xf16>
{body}
    tt.return
  }}
}}
"
        )
    }

    /// The scale `[8, 128]` spread along `k`, its product with `%w`, the product re-framed flat
    /// and back, and the transpose a contraction reads — all but the contraction.
    const SCALED: &str = "\
    %s = arith.constant dense<3.000000e+00> : tensor<8x128xf16>
    %e = tt.expand_dims %s {axis = 2 : i32} : tensor<8x128xf16> -> tensor<8x128x1xf16>
    %b = tt.broadcast %e : tensor<8x128x1xf16> -> tensor<8x128x64xf16>
    %p = arith.mulf %w, %b : tensor<8x128x64xf16>
    %x = tt.reshape %p : tensor<8x128x64xf16> -> tensor<8x8192xf16>
    %y = tt.reshape %x : tensor<8x8192xf16> -> tensor<8x128x64xf16>
    %t = tt.trans %y {order = array<i32: 0, 2, 1>} : tensor<8x128x64xf16> -> tensor<8x64x128xf16>";

    fn run_on(src: &str) -> (Module, Module) {
        let before = parse::parse(src).unwrap_or_else(|e| panic!("{e:?}"));
        let mut after = before.clone();
        run(&mut after).unwrap_or_else(|e| panic!("{e:?}"));
        (before, after)
    }

    fn ops(m: &Module) -> &[Op] {
        &m.kernel().unwrap().regions[0].ops
    }

    fn count(m: &Module, kind: &str) -> usize {
        m.census()
            .iter()
            .find(|(k, _)| k == kind)
            .map_or(0, |(_, v)| *v)
    }

    fn unchanged(src: &str) {
        let (before, after) = run_on(src);
        assert_eq!(
            print::print(&before),
            print::print(&after),
            "the chain does not close"
        );
    }

    #[test]
    fn a_kernel_scaled_along_its_output_axis_scales_the_output() {
        let (_, m) = run_on(&kernel(&format!(
            "{SCALED}\n    %d = tt.dot %a, %t, %zero : tensor<8x4x128xf16>"
        )));
        let ops = ops(&m);
        let w = ops[1].results[0];
        let at = |k: OpKind| ops.iter().position(|o| o.kind == k).unwrap();
        let (trans, dot, expand, bcast, mul) = (
            &ops[at(OpKind::TtTrans)],
            &ops[at(OpKind::TtDot)],
            &ops[at(OpKind::TtExpandDims)],
            &ops[at(OpKind::TtBroadcast)],
            &ops[at(OpKind::ArithMulf)],
        );
        assert_eq!(
            trans.operands,
            vec![w],
            "the contraction reads the unscaled rows"
        );
        assert_eq!(dot.operands[1], trans.results[0]);
        assert_eq!(expand.attr(&AttrKey::Axis).and_then(Attr::as_int), Some(1));
        assert_eq!(bcast.operands, expand.results);
        assert_eq!(
            bcast.result_type().and_then(IrType::dims),
            Some(&[8, 4, 128][..]),
            "the scale is spread along the output's rows"
        );
        assert_eq!(mul.operands, vec![dot.results[0], bcast.results[0]]);
        assert!(at(OpKind::TtDot) < at(OpKind::ArithMulf));
        assert_eq!(
            count(&m, "tt.reshape"),
            0,
            "the product's re-frames go with it"
        );
        assert_eq!(count(&m, "arith.mulf"), 1);
        assert_eq!(
            count(&m, "tt.expand_dims"),
            1,
            "the spread along k goes with it"
        );
        assert_eq!(count(&m, "tt.broadcast"), 1);
    }

    #[test]
    fn a_spread_another_op_reads_stays_for_it() {
        let (_, m) = run_on(&kernel(&format!(
            "{SCALED}\n    %d = tt.dot %a, %t, %zero : tensor<8x4x128xf16>\n    %n = arith.negf %b : tensor<8x128x64xf16>"
        )));
        assert_eq!(
            count(&m, "tt.reshape"),
            0,
            "the scaled contraction is rewritten"
        );
        assert_eq!(
            count(&m, "tt.expand_dims"),
            2,
            "the read spread stays beside the new one"
        );
        assert_eq!(count(&m, "tt.broadcast"), 2);
        let ops = ops(&m);
        let neg = ops.iter().find(|o| o.kind == OpKind::ArithNegf).unwrap();
        let b = neg.operands[0];
        assert!(
            ops.iter().any(|o| o.results.first() == Some(&b)),
            "the spread the negation reads is still defined"
        );
    }

    #[test]
    fn a_contraction_onto_an_accumulator_is_left_as_it_is() {
        unchanged(&kernel(&format!(
            "{SCALED}\n    %d = tt.dot %a, %t, %acc : tensor<8x4x128xf16>"
        )));
    }

    #[test]
    fn a_scale_along_the_contraction_axis_is_left_as_it_is() {
        unchanged(&kernel(
            "\
    %s = arith.constant dense<3.000000e+00> : tensor<8x64xf16>
    %e = tt.expand_dims %s {axis = 1 : i32} : tensor<8x64xf16> -> tensor<8x1x64xf16>
    %b = tt.broadcast %e : tensor<8x1x64xf16> -> tensor<8x128x64xf16>
    %p = arith.mulf %w, %b : tensor<8x128x64xf16>
    %t = tt.trans %p {order = array<i32: 0, 2, 1>} : tensor<8x128x64xf16> -> tensor<8x64x128xf16>
    %d = tt.dot %a, %t, %zero : tensor<8x4x128xf16>",
        ));
    }

    #[test]
    fn an_interior_value_read_twice_is_left_as_it_is() {
        unchanged(&kernel(&format!(
            "{SCALED}\n    %d = tt.dot %a, %t, %zero : tensor<8x4x128xf16>\n    %n = arith.negf %y : tensor<8x128x64xf16>"
        )));
    }

    #[test]
    fn a_re_frame_that_is_not_the_products_shape_is_left_as_it_is() {
        unchanged(&kernel(
            "\
    %w2 = arith.constant dense<2.000000e+00> : tensor<8x64x128xf16>
    %s = arith.constant dense<3.000000e+00> : tensor<8x64xf16>
    %e = tt.expand_dims %s {axis = 2 : i32} : tensor<8x64xf16> -> tensor<8x64x1xf16>
    %b = tt.broadcast %e : tensor<8x64x1xf16> -> tensor<8x64x128xf16>
    %p = arith.mulf %w2, %b : tensor<8x64x128xf16>
    %y = tt.reshape %p : tensor<8x64x128xf16> -> tensor<8x128x64xf16>
    %t = tt.trans %y {order = array<i32: 0, 2, 1>} : tensor<8x128x64xf16> -> tensor<8x64x128xf16>
    %d = tt.dot %a, %t, %zero : tensor<8x4x128xf16>",
        ));
    }

    /// The neighbour: a contraction of one row an entry against gathered blocks
    /// ([`crate::passes::split_gathered_blocks`], which runs after this pass) states no scale, so
    /// this pass leaves its chain whole, and the split sees exactly what it sees alone.
    #[test]
    fn a_gathered_unscaled_kernel_is_left_to_the_block_split() {
        let src = "\
module {
  tt.func public @k(%desc_w: !tt.ptr<f16>, %desc_ids: !tt.ptr<i32>) attributes {noinline = false} {
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %e = arith.constant 64 : i32
    %row = arith.constant 8192 : i32
    %row64 = arith.constant 8192 : i64
    %k8 = arith.constant 8 : i32
    %w_desc = tt.make_tensor_descriptor %desc_w, [%e, %row], [%row64, %one] : <f16>, <1x8192xf16>
    %ids_desc = tt.make_tensor_descriptor %desc_ids, [%k8], [%one] : <i32>, <8xsi32>
    %ids = tt.descriptor_load %ids_desc[%z] : !tt.tensordesc<8xsi32> -> tensor<8xi32>
    %rows = tt.descriptor_gather %w_desc[%ids, %z] : (!tt.tensordesc<1x8192xf16>, tensor<8xi32>, i32) -> tensor<8x8192xf16>
    %y = tt.reshape %rows : tensor<8x8192xf16> -> tensor<8x128x64xf16>
    %t = tt.trans %y {order = array<i32: 0, 2, 1>} : tensor<8x128x64xf16> -> tensor<8x64x128xf16>
    %a = arith.constant dense<1.000000e+00> : tensor<8x1x64xf16>
    %zero = arith.constant dense<0.000000e+00> : tensor<8x1x128xf16>
    %d = tt.dot %a, %t, %zero : tensor<8x1x128xf16>
    tt.return
  }
}
";
        unchanged(src);
        let mut alone = parse::parse(src).unwrap_or_else(|e| panic!("{e:?}"));
        crate::passes::split_gathered_blocks::run(&mut alone).unwrap_or_else(|e| panic!("{e:?}"));
        let (_, mut after) = run_on(src);
        crate::passes::split_gathered_blocks::run(&mut after).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(print::print(&alone), print::print(&after));
    }
}
