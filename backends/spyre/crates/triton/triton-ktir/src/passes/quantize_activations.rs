// SPDX-License-Identifier: Apache-2.0
//! ⭐ A CONTRACTION AGAINST A PARAMETER WHOSE ACTIVATIONS ARE QUANTIZED PER ROW IS A CONTRACTION
//! OF CODES.
//!
//! A group-scaled parameter states how a contraction against it takes its other operand
//! ([`triton_frontend::ttir::Activations`]). When the statement is
//! [`DynamicPerRow`](triton_frontend::ttir::Activations::DynamicPerRow), the contraction is of the
//! activation's own codes against the parameter's: each row `a[.., i, :]` over the contraction axis
//! has the scale `r[.., i]` of [`ktir_core::codec::e4m3_row_scale`] (its largest magnitude, floored,
//! over the codes' largest finite value), is divided by it, saturated and cast to the codes' float,
//! and the contraction of those codes against the parameter's codes is the result divided by
//! nothing but `r` — the parameter's own scale is the one [`super::scale_contractions`] already
//! moved onto the contraction's output.
//!
//! ```text
//!   %x = arith.extf %c   (%c the codes)                %q  = quantize(%a)   (one per activation)
//!   %t = tt.trans %x {order: last two swapped}   =>    %t' = tt.trans %c {order}
//!   %d = tt.dot %a, %t, %zero                          %d' = tt.dot %q, %t', %zero
//!                                                      %d  = arith.mulf %d', broadcast(%r)
//! ```
//!
//! `%c` is the codes as the kernel reads them — a load or gather of the parameter, through reshapes
//! that only re-frame it. The rewrite removes the widen and the transpose of the widened value, so
//! each has the one reader the chain gives it. Each activation is quantized once in each block it
//! is contracted in, however many contractions read it, and `%r` — its rows' scales — is read by
//! each of their outputs.
//!
//! A contraction that reads such a parameter's codes at their value, in any other chain, is not
//! the contraction the parameter states, and is refused by name.

use std::collections::HashMap;

use triton_frontend::ttir::{Activations, FloatKind, GroupScaled, KernelArg};

use crate::ir::*;
use crate::passes::walk;
use crate::{Refusal, Result};

const PASS: &str = "quantize_activations";

/// A block's identity: the path of the op holding it, and its region index.
type Block = (Vec<(usize, usize)>, usize);

fn block_of(p: &walk::OpPath) -> Block {
    let n = p.0.len();
    (p.0[..n - 1].to_vec(), p.0[n - 1].0)
}

/// An activation's quantization, as each contraction that reads it reads it.
#[derive(Clone, Copy)]
struct Quantized {
    /// The codes, `[.., m, k]` at the parameter's codes.
    codes: Ssa,
    /// The rows' scales spread along a last axis of one, `[.., m, 1]`.
    scale_col: Ssa,
}

/// Rewrite every contraction against a parameter whose activations are quantized per row.
pub fn run(module: &mut Module) -> Result<()> {
    let params: Vec<Ssa> = module
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::TtFunc)
        .flat_map(|f| f.regions.first().map(|r| r.args.iter().map(|(v, _)| *v)))
        .flatten()
        .collect();
    // The storage of the parameter at block-argument position `p`, when it is group-scaled.
    let args = module.args.clone();
    let storage = |p: usize| -> Option<GroupScaled> {
        let KernelArg::Param(ix) = *args.get(p)? else {
            return None;
        };
        args.iter().find_map(|a| match *a {
            KernelArg::Scale { of, storage } if of == ix => Some(storage),
            _ => None,
        })
    };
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
    // The parameter whose activations are quantized per row that `v` is the codes of — a load or
    // gather of it, through reshapes — and its storage.
    let per_row_codes = |v: Ssa| -> Option<(usize, GroupScaled)> {
        let mut v = v;
        while let Some(r) = def.get(&v).filter(|o| o.kind == OpKind::TtReshape) {
            v = r.operands[0];
        }
        let read = def.get(&v).filter(|o| {
            matches!(
                o.kind,
                OpKind::TtDescriptorLoad | OpKind::TtDescriptorGather
            )
        })?;
        let desc = def
            .get(read.operands.first()?)
            .filter(|o| o.kind == OpKind::TtMakeTensorDescriptor)?;
        let p = params
            .iter()
            .position(|a| Some(a) == desc.operands.first())?;
        let s = storage(p)?;
        (s.activations == Activations::DynamicPerRow).then_some((p, s))
    };

    let mut edits: Vec<(walk::OpPath, Vec<Op>)> = Vec::new();
    let mut quantized: HashMap<(Block, Ssa), Quantized> = HashMap::new();
    let mut claimed: Vec<Ssa> = Vec::new();
    for path in &paths {
        let Some(dot) = walk::at(module, path)
            .filter(|o| o.kind == OpKind::TtDot)
            .cloned()
        else {
            continue;
        };
        let Some(m) = claim(&def, &sole, &per_row_codes, &dot)? else {
            continue;
        };
        claimed.push(dot.results[0]);
        let mut run = Vec::new();
        let key = (block_of(path), m.a);
        let q = match quantized.get(&key) {
            Some(q) => *q,
            None => {
                let q = quantize(module, m.a, &m.a_dims, m.codes_elem, &mut run);
                quantized.insert(key, q);
                q
            }
        };
        let [t, dq, ob] = ["kernel", "codes_out", "row_scales"].map(|h| module.fresh_named(h));
        let mut trans = Op::new(OpKind::TtTrans)
            .with_result(t, tensor(&m.t_dims, m.codes_elem))
            .with_operands([m.c]);
        if let Some(order) = m.order {
            trans = trans.with_attr(AttrKey::Order, order);
        }
        let mut contraction = dot.clone();
        contraction.results = vec![dq];
        contraction.operands[0] = q.codes;
        contraction.operands[1] = t;
        run.extend([
            trans,
            contraction,
            Op::new(OpKind::TtBroadcast)
                .with_result(ob, tensor(&m.d_dims, DType::F16))
                .with_operands([q.scale_col]),
            Op::new(OpKind::ArithMulf)
                .with_result(dot.results[0], tensor(&m.d_dims, DType::F16))
                .with_operands([dq, ob]),
        ]);
        edits.push((path.clone(), run));
        for v in [m.t, m.x] {
            if let Some(p) = at.get(&v) {
                edits.push((p.clone(), Vec::new()));
            }
        }
    }
    // Any other contraction that reaches such a parameter's codes reads them at their value.
    for path in &paths {
        let Some(dot) = walk::at(module, path).filter(|o| o.kind == OpKind::TtDot) else {
            continue;
        };
        if claimed.contains(&dot.results[0]) {
            continue;
        }
        let mut seen = Vec::new();
        let mut todo: Vec<Ssa> = dot.operands.clone();
        while let Some(v) = todo.pop() {
            if seen.contains(&v) {
                continue;
            }
            seen.push(v);
            if let Some((p, _)) = per_row_codes(v) {
                return Err(Refusal::new(
                    PASS,
                    format!(
                        "a contraction reads parameter {p}, whose activations are quantized per \
                         row, at its value: the contraction it states is `tt.dot(a, \
                         tt.trans(arith.extf(codes)), zeros)`, the codes a load or gather of it \
                         through reshapes, the transpose swapping the last two axes"
                    ),
                ));
            }
            if let Some(o) = def.get(&v).filter(|o| {
                matches!(
                    o.kind,
                    OpKind::TtTrans
                        | OpKind::TtReshape
                        | OpKind::ArithExtf
                        | OpKind::ArithMulf
                        | OpKind::TtBroadcast
                        | OpKind::TtExpandDims
                )
            }) {
                todo.extend(o.operands.iter().copied());
            }
        }
    }
    walk::splice_many(module, edits);
    Ok(())
}

/// The contraction a `tt.dot` states against a parameter whose activations are quantized per row.
struct Claim {
    /// The activation `[.., m, k]` and its dims.
    a: Ssa,
    a_dims: Vec<i64>,
    /// The codes the widen reads, the transpose's order, and the transposed codes' dims.
    c: Ssa,
    codes_elem: DType,
    order: Option<Attr>,
    t_dims: Vec<i64>,
    /// The output's dims.
    d_dims: Vec<i64>,
    /// The ops the rewrite removes: the transpose, the widen.
    t: Ssa,
    x: Ssa,
}

/// The contraction `dot` states, when its kernel is the transposed widen of a per-row parameter's
/// codes and its chain closes; an error when it reads such codes and a link is wrong.
fn claim(
    def: &HashMap<Ssa, Op>,
    sole: &impl Fn(Ssa) -> bool,
    per_row_codes: &impl Fn(Ssa) -> Option<(usize, GroupScaled)>,
    dot: &Op,
) -> Result<Option<Claim>> {
    let [a, t, acc] = dot.operands[..] else {
        return Ok(None);
    };
    let Some(tr) = def.get(&t).filter(|o| o.kind == OpKind::TtTrans) else {
        return Ok(None);
    };
    let x = tr.operands[0];
    let Some(ext) = def.get(&x).filter(|o| o.kind == OpKind::ArithExtf) else {
        return Ok(None);
    };
    let c = ext.operands[0];
    let Some((p, storage)) = per_row_codes(c) else {
        return Ok(None);
    };
    let refuse = |what: &str| {
        Err(Refusal::new(
            PASS,
            format!(
                "a contraction against parameter {p}, whose activations are quantized per row, \
                 {what}"
            ),
        ))
    };
    let ty = |v: Ssa| def.get(&v).and_then(Op::result_type).cloned();
    let (Some(aty), Some(cty), Some(tty), Some(dty)) =
        (ty(a), ty(c), ty(t), dot.result_type().cloned())
    else {
        return refuse("states an operand of no type");
    };
    let (Some(a_dims), Some(t_dims), Some(d_dims)) = (
        aty.dims().map(<[i64]>::to_vec),
        tty.dims().map(<[i64]>::to_vec),
        dty.dims().map(<[i64]>::to_vec),
    ) else {
        return refuse("states an operand of no shape");
    };
    let rank = a_dims.len();
    let swaps = match tr.attr(&AttrKey::Order) {
        Some(Attr::IntList(o)) => {
            rank >= 2
                && o.len() == rank
                && o.iter().enumerate().all(|(i, &v)| {
                    let (i, r) = (i as i64, rank as i64);
                    v == if i == r - 2 {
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
    if !swaps {
        return refuse("transposes its codes other than by swapping their last two axes");
    }
    let zero = def.get(&acc).is_some_and(|c| {
        c.kind == OpKind::ArithConstant
            && matches!(c.attr(&AttrKey::Value), Some(Attr::SplatFloat(f)) if f.is_zero())
    });
    if !zero {
        return refuse("accumulates onto a value other than zeros");
    }
    if !(sole(t) && sole(x)) {
        return refuse("reads its widened codes in another op too");
    }
    // The codes are the parameter's: their float is the one its storage states, which is the
    // float the activation is quantized to.
    let codes_elem = match (storage.codes, cty.elem()) {
        (FloatKind::F8E4M3FN, Some(DType::Fp8E4m3)) => DType::Fp8E4m3,
        _ => return refuse("reads codes at a float its storage does not state"),
    };
    if aty.elem() != Some(DType::F16) || dty.elem() != Some(DType::F16) {
        return refuse("contracts an activation or into an output that is not f16");
    }
    Ok(Some(Claim {
        a,
        a_dims,
        c,
        codes_elem,
        order: tr.attr(&AttrKey::Order).cloned(),
        t_dims,
        d_dims,
        t,
        x,
    }))
}

fn tensor(dims: &[i64], elem: DType) -> IrType {
    IrType::Tensor {
        dims: dims.to_vec().into(),
        elem,
    }
}

fn splat(module: &mut Module, dims: &[i64], v: f32, run: &mut Vec<Op>) -> Ssa {
    let s = module.fresh();
    run.push(
        Op::new(OpKind::ArithConstant)
            .with_result(s, tensor(dims, DType::F16))
            .with_attr(AttrKey::Value, Attr::SplatFloat(FloatBits::f16_from_f32(v))),
    );
    s
}

/// The per-row quantization of `a` (`[.., m, k]` f16) to `codes`, pushed onto `run`: the law of
/// [`ktir_core::codec::e4m3_row_scale`], each row divided by its scale, saturated at the codes'
/// largest finite value and cast.
fn quantize(
    module: &mut Module,
    a: Ssa,
    dims: &[i64],
    codes: DType,
    run: &mut Vec<Op>,
) -> Quantized {
    use ktir_core::codec::{E4M3_FMAX, E4M3_INV_FMAX, E4M3_ROW_AMAX_FLOOR};
    let rank = dims.len();
    let rows = &dims[..rank - 1];
    let col: Vec<i64> = rows.iter().copied().chain([1]).collect();
    let [
        abs,
        amax,
        floored,
        scale,
        scale_col,
        spread,
        divided,
        low,
        high,
        q,
    ] = [
        "magnitude",
        "row_max",
        "row_max_floored",
        "row_scale",
        "row_scale_col",
        "row_scale_spread",
        "scaled",
        "saturated_low",
        "saturated",
        "codes",
    ]
    .map(|h| module.fresh_named(h));
    let (acc_a, acc_b, acc) = (module.fresh(), module.fresh(), module.fresh());
    run.push(
        Op::new(OpKind::MathAbsf)
            .with_result(abs, tensor(dims, DType::F16))
            .with_operands([a]),
    );
    run.push(
        Op::new(OpKind::TtReduce)
            .with_result(amax, tensor(rows, DType::F16))
            .with_operands([abs])
            .with_attr(AttrKey::Axis, Attr::Int(rank as i64 - 1))
            .with_region(Region {
                args: vec![
                    (acc_a, IrType::Scalar(DType::F16)),
                    (acc_b, IrType::Scalar(DType::F16)),
                ],
                ops: vec![
                    Op::new(OpKind::ArithMaxnumf)
                        .with_result(acc, IrType::Scalar(DType::F16))
                        .with_operands([acc_a, acc_b]),
                    Op::new(OpKind::TtReduceReturn).with_operands([acc]),
                ],
            }),
    );
    let floor = splat(module, rows, E4M3_ROW_AMAX_FLOOR, run);
    run.push(
        Op::new(OpKind::ArithMaxnumf)
            .with_result(floored, tensor(rows, DType::F16))
            .with_operands([amax, floor]),
    );
    let inv = splat(module, rows, E4M3_INV_FMAX, run);
    run.push(
        Op::new(OpKind::ArithMulf)
            .with_result(scale, tensor(rows, DType::F16))
            .with_operands([floored, inv]),
    );
    run.push(
        Op::new(OpKind::TtExpandDims)
            .with_result(scale_col, tensor(&col, DType::F16))
            .with_operands([scale])
            .with_attr(AttrKey::Axis, Attr::Int(rank as i64 - 1)),
    );
    run.push(
        Op::new(OpKind::TtBroadcast)
            .with_result(spread, tensor(dims, DType::F16))
            .with_operands([scale_col]),
    );
    run.push(
        Op::new(OpKind::ArithDivf)
            .with_result(divided, tensor(dims, DType::F16))
            .with_operands([a, spread]),
    );
    let lo = splat(module, dims, -E4M3_FMAX, run);
    run.push(
        Op::new(OpKind::ArithMaxnumf)
            .with_result(low, tensor(dims, DType::F16))
            .with_operands([divided, lo]),
    );
    let hi = splat(module, dims, E4M3_FMAX, run);
    run.push(
        Op::new(OpKind::ArithMinnumf)
            .with_result(high, tensor(dims, DType::F16))
            .with_operands([low, hi]),
    );
    run.push(
        Op::new(OpKind::ArithTruncf)
            .with_result(q, tensor(dims, codes))
            .with_operands([high]),
    );
    Quantized {
        codes: q,
        scale_col,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{parse, print};
    use triton_frontend::ttir::ParamIx;

    /// A kernel over the per-channel e4m3 parameters `%w` and `%v` (block arguments 0 and 1, their
    /// scales 2 and 3) read as `activations`, its body `body`. `%w`'s one expert of `[128, 64]`
    /// codes is `%c`; the activation `%a [1, 4, 64]` and `%zero`/`%acc [1, 4, 128]` are stated here.
    fn kernel(body: &str, activations: Activations) -> Module {
        let src = format!(
            "\
module {{
  tt.func public @k(%w: !tt.ptr<f8E4M3FN>, %v: !tt.ptr<f8E4M3FN>, %ws: !tt.ptr<f16>, %vs: !tt.ptr<f16>) attributes {{noinline = false}} {{
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %e = arith.constant 4 : i32
    %row = arith.constant 8192 : i32
    %row64 = arith.constant 8192 : i64
    %w_desc = tt.make_tensor_descriptor %w, [%e, %row], [%row64, %one] : <f8E4M3FN>, <1x8192xf8E4M3FN>
    %v_desc = tt.make_tensor_descriptor %v, [%e, %row], [%row64, %one] : <f8E4M3FN>, <1x8192xf8E4M3FN>
    %rows = tt.descriptor_load %w_desc[%z, %z] : !tt.tensordesc<1x8192xf8E4M3FN> -> tensor<1x8192xf8E4M3FN>
    %c = tt.reshape %rows : tensor<1x8192xf8E4M3FN> -> tensor<1x128x64xf8E4M3FN>
    %a = arith.constant dense<1.000000e+00> : tensor<1x4x64xf16>
    %zero = arith.constant dense<0.000000e+00> : tensor<1x4x128xf16>
    %acc = arith.constant dense<1.000000e+00> : tensor<1x4x128xf16>
{body}
    tt.return
  }}
}}
"
        );
        let mut m = parse::parse(&src).unwrap_or_else(|e| panic!("{e:?}"));
        let storage = GroupScaled {
            codes: FloatKind::F8E4M3FN,
            value: FloatKind::F16,
            group: std::num::NonZeroU32::new(64).unwrap(),
            activations,
        };
        m.args = vec![
            KernelArg::Param(ParamIx(0)),
            KernelArg::Param(ParamIx(1)),
            KernelArg::Scale {
                of: ParamIx(0),
                storage,
            },
            KernelArg::Scale {
                of: ParamIx(1),
                storage,
            },
        ];
        m
    }

    /// `%w`'s codes widened and transposed — the contraction's kernel, all but the contraction.
    const KERNEL: &str = "\
    %x = arith.extf %c : tensor<1x128x64xf8E4M3FN> to tensor<1x128x64xf16>
    %t = tt.trans %x {order = array<i32: 0, 2, 1>} : tensor<1x128x64xf16> -> tensor<1x64x128xf16>";

    const CONTRACTION: &str = "    %d = tt.dot %a, %t, %zero : tensor<1x4x128xf16>";

    fn ops(m: &Module) -> &[Op] {
        &m.kernel().unwrap().regions[0].ops
    }

    fn count(m: &Module, kind: &str) -> usize {
        m.census()
            .iter()
            .find(|(k, _)| k == kind)
            .map_or(0, |(_, v)| *v)
    }

    fn rewritten(body: &str) -> Module {
        let mut m = kernel(body, Activations::DynamicPerRow);
        run(&mut m).unwrap_or_else(|e| panic!("{e:?}"));
        m
    }

    fn unchanged(mut m: Module) {
        let before = print::print(&m);
        run(&mut m).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(before, print::print(&m), "the contraction is not claimed");
    }

    fn refused(body: &str) -> String {
        let mut m = kernel(body, Activations::DynamicPerRow);
        run(&mut m)
            .expect_err("the contraction reads per-row codes and a link is wrong")
            .message
    }

    #[test]
    fn a_contraction_against_per_row_codes_contracts_the_activations_codes() {
        let m = rewritten(&format!("{KERNEL}\n{CONTRACTION}"));
        let ops = ops(&m);
        let one = |k: OpKind| {
            let mut it = ops.iter().filter(|o| o.kind == k);
            let o = it.next().unwrap_or_else(|| panic!("no {k:?}"));
            assert!(it.next().is_none(), "one {k:?}");
            o
        };
        let c = ops
            .iter()
            .find(|o| o.kind == OpKind::TtReshape)
            .unwrap()
            .results[0];
        let (q, t, dot) = (
            one(OpKind::ArithTruncf),
            one(OpKind::TtTrans),
            one(OpKind::TtDot),
        );
        let mul = ops.iter().rfind(|o| o.kind == OpKind::ArithMulf).unwrap();
        assert_eq!(count(&m, "arith.extf"), 0, "the widen goes");
        assert_eq!(t.operands, vec![c], "the kernel is the codes, transposed");
        assert_eq!(t.result_type().and_then(IrType::elem), Some(DType::Fp8E4m3));
        assert_eq!(
            q.result_type().and_then(IrType::elem),
            Some(DType::Fp8E4m3),
            "the activation is cast to the codes' float"
        );
        assert_eq!(dot.operands[0], q.results[0]);
        assert_eq!(dot.operands[1], t.results[0]);
        assert_eq!(
            mul.operands[0], dot.results[0],
            "the output is scaled by its rows' scales"
        );
        let d = m
            .hints
            .iter()
            .find(|(_, n)| n.as_str() == "d")
            .map(|(s, _)| *s);
        assert_eq!(
            mul.results.first().copied(),
            d,
            "the contraction's value keeps its name"
        );
        let reduce = one(OpKind::TtReduce);
        assert_eq!(reduce.attr(&AttrKey::Axis).and_then(Attr::as_int), Some(2));
        assert_eq!(
            reduce.result_type().and_then(IrType::dims),
            Some(&[1, 4][..]),
            "one scale a row"
        );
        assert_eq!(count(&m, "arith.divf"), 1);
        assert_eq!(
            count(&m, "arith.minnumf"),
            1,
            "saturated at the codes' largest finite"
        );
    }

    #[test]
    fn an_activation_two_contractions_read_is_quantized_once() {
        let m = rewritten(&format!(
            "{KERNEL}\n{CONTRACTION}
    %vrows = tt.descriptor_load %v_desc[%z, %z] : !tt.tensordesc<1x8192xf8E4M3FN> -> tensor<1x8192xf8E4M3FN>
    %vc = tt.reshape %vrows : tensor<1x8192xf8E4M3FN> -> tensor<1x128x64xf8E4M3FN>
    %vx = arith.extf %vc : tensor<1x128x64xf8E4M3FN> to tensor<1x128x64xf16>
    %vt = tt.trans %vx {{order = array<i32: 0, 2, 1>}} : tensor<1x128x64xf16> -> tensor<1x64x128xf16>
    %vd = tt.dot %a, %vt, %zero : tensor<1x4x128xf16>"
        ));
        assert_eq!(count(&m, "tt.dot"), 2);
        assert_eq!(count(&m, "arith.truncf"), 1, "one quantization of `%a`");
        assert_eq!(count(&m, "tt.reduce"), 1);
        let q = ops(&m)
            .iter()
            .find(|o| o.kind == OpKind::ArithTruncf)
            .unwrap()
            .results[0];
        assert!(
            ops(&m)
                .iter()
                .filter(|o| o.kind == OpKind::TtDot)
                .all(|d| d.operands[0] == q)
        );
    }

    #[test]
    fn a_parameter_read_at_its_value_is_left_as_it_is() {
        unchanged(kernel(
            &format!("{KERNEL}\n{CONTRACTION}"),
            Activations::AtValue,
        ));
    }

    #[test]
    fn an_unscaled_parameter_is_left_as_it_is() {
        let mut m = kernel(
            &format!("{KERNEL}\n{CONTRACTION}"),
            Activations::DynamicPerRow,
        );
        m.args = (0..4).map(|i| KernelArg::Param(ParamIx(i))).collect();
        unchanged(m);
    }

    #[test]
    fn a_contraction_onto_an_accumulator_is_refused() {
        let e = refused(&format!(
            "{KERNEL}\n    %d = tt.dot %a, %t, %acc : tensor<1x4x128xf16>"
        ));
        assert!(e.contains("accumulates"), "{e}");
    }

    #[test]
    fn widened_codes_read_twice_are_refused() {
        let e = refused(&format!(
            "{KERNEL}\n{CONTRACTION}\n    %n = arith.negf %x : tensor<1x128x64xf16>"
        ));
        assert!(e.contains("another op"), "{e}");
    }

    #[test]
    fn codes_contracted_at_their_value_through_another_chain_are_refused() {
        let e = refused(
            "\
    %x = arith.extf %c : tensor<1x128x64xf8E4M3FN> to tensor<1x128x64xf16>
    %two = arith.constant dense<2.000000e+00> : tensor<1x128x64xf16>
    %p = arith.mulf %x, %two : tensor<1x128x64xf16>
    %t = tt.trans %p {order = array<i32: 0, 2, 1>} : tensor<1x128x64xf16> -> tensor<1x64x128xf16>
    %d = tt.dot %a, %t, %zero : tensor<1x4x128xf16>",
        );
        assert!(e.contains("at its value"), "{e}");
    }

    /// The neighbour: the parameter's own scale, spread along the contraction axis, moves onto the
    /// output first ([`crate::passes::scale_contractions`]); this pass then claims the kernel the
    /// move left, and the channel scale reads the codes contraction's scaled output.
    #[test]
    fn the_channel_scale_moved_onto_the_output_stays_after_the_rows_scale() {
        let mut m = kernel(
            "\
    %x = arith.extf %c : tensor<1x128x64xf8E4M3FN> to tensor<1x128x64xf16>
    %s = arith.constant dense<3.000000e+00> : tensor<1x128xf16>
    %se = tt.expand_dims %s {axis = 2 : i32} : tensor<1x128xf16> -> tensor<1x128x1xf16>
    %sb = tt.broadcast %se : tensor<1x128x1xf16> -> tensor<1x128x64xf16>
    %p = arith.mulf %x, %sb : tensor<1x128x64xf16>
    %t = tt.trans %p {order = array<i32: 0, 2, 1>} : tensor<1x128x64xf16> -> tensor<1x64x128xf16>
    %d = tt.dot %a, %t, %zero : tensor<1x4x128xf16>",
            Activations::DynamicPerRow,
        );
        crate::passes::scale_contractions::run(&mut m).unwrap_or_else(|e| panic!("{e:?}"));
        run(&mut m).unwrap_or_else(|e| panic!("{e:?}"));
        let ops = ops(&m);
        let dot = ops.iter().position(|o| o.kind == OpKind::TtDot).unwrap();
        let muls: Vec<usize> = ops
            .iter()
            .enumerate()
            .filter(|(i, o)| *i > dot && o.kind == OpKind::ArithMulf)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(muls.len(), 2, "the rows' scale, then the channels'");
        assert_eq!(ops[muls[0]].operands[0], ops[dot].results[0]);
        assert_eq!(ops[muls[1]].operands[0], ops[muls[0]].results[0]);
        assert_eq!(count(&m, "arith.extf"), 0);
    }
}
