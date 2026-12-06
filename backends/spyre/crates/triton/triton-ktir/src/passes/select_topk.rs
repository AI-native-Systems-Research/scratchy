// SPDX-License-Identifier: Apache-2.0
//! ⭐ A ROW TOP-K STATED AS ITS ROUNDS IS THE DEVICE'S TOP-K PAIR, AND THIS IS ITS SELECTION.
//!
//! The device computes each row's `k` largest in one op pair (`topk.ddl`: `topkvalue`, `topkindex`),
//! descending, ties to the LOWER index — `torch.topk`'s order, measured element-exact on the card
//! (`topk_probe`, 0000:9f:00.0, 2026-12-03). Triton has no top-k with indices, so a kernel states
//! it as its rounds. Over `x [R, N]`, the lanes `L = arange(0, N)` and the slots `S = arange(0, K)`
//! held as floats, with `taken` starting at zeros:
//!
//! ```text
//!   for r in 0..K:
//!       free  = taken == 0
//!       m     = max(where(free, x, -inf), 1)                    the round's value
//!       i     = min(where(free, where(x == m[:, None], L, F), F), 1)   its lowest lane, F ≥ N
//!       vals  = where(S == r, m[:, None], vals)                 slot r
//!       idxs  = where(S == r, i[:, None], idxs)
//!       taken = where(L == i[:, None], c, taken)                c ≠ 0
//! ```
//!
//! Round `r` takes the largest value among the lanes not yet taken, and the lowest such lane
//! holding it, into slot `r`: exactly the device pair's slot `r`. The first round's `free` is
//! `zeros == 0`, a constant the front end folds away, so that round reads `x` unmasked. The rounds are read off the
//! program as Triton writes them (each fp16 reduction widened to fp32, the compares over the exact
//! widenings), and the stored values and indices become
//!
//! ```text
//!   %v = ktdp.topk_values(%x)  : tensor<RxKxf16>
//!   %i = ktdp.topk_indices(%x) : tensor<RxKxf16>
//! ```
//!
//! each widened back to the type the rounds held it at. Either may be absent, when the program
//! reads only the other.
//!
//! A program may write no slot and read the lanes the rounds took instead: the last marking,
//! through `where(taken == c, v, fill)` at the marking's own `c`. That is the device's
//! `keepbyindex` over the pair's indices, `K` the rounds run:
//!
//! ```text
//!   %i = ktdp.topk_indices(%x)                     : tensor<RxKxf16>
//!   %o = ktdp.keep_by_index(%v, %i) {value = fill} : tensor<RxNxf16>
//! ```
//!
//! # THE FOLD LAW
//!
//! It is stated over ops and values only. `L` and `S` are proven to be the ramps (`tt.make_range`
//! from 0, cast to the element type), which is why this runs FIRST in `make_ktir`, before
//! [`super::stage_lane_ramps`] makes them loads of a staged buffer. Every constant is pinned to the
//! device op's definition: `-inf` for the taken lanes, a lane fill of at least `N`, a taken mark
//! other than the zero `free` compares against, and round `r` writing slot `r`. Every interior
//! value has its readers inside the chain, since the fold destroys it. The interiors are the
//! values the rounds compute from `x`; the ramps, their spreads and the slot compares `S == r`
//! read no value of the chain, so they are its CONSTANTS, not its interiors — the same in every
//! trip of an unrolled walk, which the front end's CSE shares between the trips' chains. The fold
//! leaves them, and they die with their last reader. A chain that does not
//! close — a round that writes another slot, the highest lane among equals, a value read outside
//! the chain, fewer rounds than slots — is LEFT UNCLAIMED and lowers op by op.
//!
//! The card measured finite values; `x` is the program's own values, and a row holding a NaN has
//! no measured device order.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::Result;
use crate::ir::*;
use crate::passes::walk::{self, OpPath};

/// Select every row top-k the program states as its rounds.
pub fn run(module: &mut Module) -> Result<()> {
    let chains = {
        let prog = Prog::of(module);
        prog.chains()
    };
    if chains.is_empty() {
        return Ok(());
    }
    let mut edits: Vec<(OpPath, Vec<Op>)> = Vec::new();
    let mut erased: BTreeSet<OpPath> = BTreeSet::new();
    for c in chains {
        for (out, kind) in [
            (c.values, OpKind::KtdpTopkValues),
            (c.indices, OpKind::KtdpTopkIndices),
        ] {
            let Some((path, ty)) = out else { continue };
            let elem = ty.elem().expect("a slot write is a tensor");
            let dims = ty.dims().expect("a slot write is a tensor").to_vec();
            let result = walk::at(module, &path).expect("path").results[0];
            let at_x = IrType::Tensor {
                dims: dims.clone().into(),
                elem: c.x_elem,
            };
            let ops = if elem == c.x_elem {
                vec![Op::new(kind).with_result(result, at_x).with_operands([c.x])]
            } else {
                let narrow = module.fresh_named("topk");
                vec![
                    Op::new(kind).with_result(narrow, at_x).with_operands([c.x]),
                    Op::new(OpKind::ArithExtf)
                        .with_result(result, ty.clone())
                        .with_operands([narrow]),
                ]
            };
            erased.insert(path.clone());
            edits.push((path, ops));
        }
        // The keep: the lanes the rounds took, as the pair's indices, and the values kept there.
        if let Some(kp) = c.keep {
            let rows = kp.ty.dims().expect("a keep is a tensor")[0];
            let lanes = module.fresh_named("topk");
            let at_lanes = IrType::Tensor {
                dims: vec![rows, kp.slots].into(),
                elem: c.x_elem,
            };
            let result = walk::at(module, &kp.path).expect("path").results[0];
            let ops = vec![
                Op::new(OpKind::KtdpTopkIndices)
                    .with_result(lanes, at_lanes)
                    .with_operands([c.x]),
                Op::new(OpKind::KtdpKeepByIndex)
                    .with_result(result, kp.ty)
                    .with_operands([kp.values, lanes])
                    .with_attr(AttrKey::Value, kp.fill),
            ];
            erased.insert(kp.path.clone());
            edits.push((kp.path, ops));
        }
        for p in &c.interiors {
            if erased.insert(p.clone()) {
                edits.push((p.clone(), Vec::new()));
            }
        }
    }
    walk::splice_many(module, edits);
    // The ramps, the widened `x` and the seeds the rounds alone read are dead now.
    super::canonicalize::dce(module);
    Ok(())
}

/// One closed chain: its `x`, and the slot writes it replaces with their result types.
struct Chain {
    x: Ssa,
    x_elem: DType,
    values: Option<(OpPath, IrType)>,
    indices: Option<(OpPath, IrType)>,
    /// The keep of the rounds' last marking, which it replaces.
    keep: Option<Kept>,
    /// Every other op of the chain, each read only inside it.
    interiors: Vec<OpPath>,
}

/// The keep a closed chain replaces: its op and result type, the values it keeps, its fill, and
/// the slots the rounds took.
struct Kept {
    path: OpPath,
    ty: IrType,
    values: Ssa,
    fill: Attr,
    slots: i64,
}

/// One round, read backward from its lane minimum.
struct Round {
    x: Ssa,
    lanes: i64,
    /// The round's `[R]` value and lane, as the rounds hold them.
    m: Ssa,
    i: Ssa,
    /// `None` for the first round, whose `free` compares two zeros.
    taken_in: Option<Ssa>,
    ops: Vec<Ssa>,
}

/// A slot write `where(S == r, v[:, None], prev)`.
struct Write {
    slot: f64,
    slots: i64,
    prev: Ssa,
    result: Ssa,
    ops: Vec<Ssa>,
}

/// The marking of the round's lane, `where(L == i[:, None], c, taken)`.
struct Mark {
    c: f64,
    taken_prev: Ssa,
    result: Ssa,
    ops: Vec<Ssa>,
}

/// A read of the last marking, `where(taken == c, v, fill)`: `v` at the lanes the rounds took,
/// `fill` at every other.
struct Keep {
    c: f64,
    values: Ssa,
    fill: Attr,
    result: Ssa,
    ops: Vec<Ssa>,
}

struct Prog<'m> {
    ops: Vec<(OpPath, &'m Op)>,
    def: HashMap<Ssa, usize>,
    readers: HashMap<Ssa, Vec<usize>>,
}

impl<'m> Prog<'m> {
    fn of(module: &'m Module) -> Prog<'m> {
        let ops: Vec<(OpPath, &Op)> = walk::paths(module)
            .into_iter()
            .map(|p| {
                let o = walk::at(module, &p).expect("path");
                (p, o)
            })
            .collect();
        let mut def = HashMap::new();
        let mut readers: HashMap<Ssa, Vec<usize>> = HashMap::new();
        for (i, (_, o)) in ops.iter().enumerate() {
            for r in &o.results {
                def.insert(*r, i);
            }
            for v in &o.operands {
                readers.entry(*v).or_default().push(i);
            }
        }
        Prog { ops, def, readers }
    }

    fn op(&self, v: Ssa) -> Option<&'m Op> {
        self.def.get(&v).map(|&i| self.ops[i].1)
    }

    fn is(&self, v: Ssa, kind: &OpKind) -> Option<&'m Op> {
        self.op(v).filter(|o| &o.kind == kind)
    }

    /// The value a splat constant holds.
    fn splat(&self, v: Ssa) -> Option<f64> {
        match self.is(v, &OpKind::ArithConstant)?.attr(&AttrKey::Value)? {
            Attr::SplatFloat(b) => Some(b.as_f64()),
            _ => None,
        }
    }

    /// `v` with an exact widening peeled, and the widening's own value when there was one.
    fn narrow(&self, v: Ssa) -> (Ssa, Option<Ssa>) {
        match self.is(v, &OpKind::ArithExtf) {
            Some(o) => (o.operands[0], Some(v)),
            None => (v, None),
        }
    }

    /// `v` with a narrowing peeled, and the narrowing's own value when there was one. Exact over a
    /// round's value or lane: each is one of the row's own values, or a lane its type holds.
    fn widened(&self, v: Ssa) -> (Ssa, Option<Ssa>) {
        match self.is(v, &OpKind::ArithTruncf) {
            Some(o) => (o.operands[0], Some(v)),
            None => (v, None),
        }
    }

    /// `cmpf oeq`'s two operands.
    fn equal(&self, v: Ssa) -> Option<(Ssa, Ssa)> {
        let o = self.is(v, &OpKind::ArithCmpf)?;
        (o.attr(&AttrKey::Predicate) == Some(&Attr::Str("oeq".into())) && o.operands.len() == 2)
            .then(|| (o.operands[0], o.operands[1]))
    }

    /// `select`'s condition, true value and false value.
    fn select(&self, v: Ssa) -> Option<(Ssa, Ssa, Ssa)> {
        let o = self.is(v, &OpKind::ArithSelect)?;
        match o.operands[..] {
            [c, t, f] => Some((c, t, f)),
            _ => None,
        }
    }

    /// A last-axis reduction of a rank-2 value by `combine`: its operand.
    fn row_reduce(&self, v: Ssa, combine: &OpKind) -> Option<Ssa> {
        let o = self.is(v, &OpKind::TtReduce)?;
        if o.attr(&AttrKey::Axis) != Some(&Attr::Int(1)) {
            return None;
        }
        let body = &o.regions.first()?.ops;
        let combines = body
            .iter()
            .filter(|b| b.kind != OpKind::TtReduceReturn)
            .count()
            == 1
            && body.iter().any(|b| &b.kind == combine);
        combines.then(|| o.operands[0])
    }

    /// `v` as one value per row, spread along the row: `broadcast(expand_dims(r, 1))`. The row
    /// vector and the two ops.
    fn per_row(&self, v: Ssa) -> Option<(Ssa, [Ssa; 2])> {
        let b = self.is(v, &OpKind::TtBroadcast)?;
        let e = self.is(b.operands[0], &OpKind::TtExpandDims)?;
        (e.attr(&AttrKey::Axis) == Some(&Attr::Int(1))).then(|| (e.operands[0], [v, b.operands[0]]))
    }

    /// `v` as the ramp `0..n` along the last axis, cast to a float (a widening and a broadcast
    /// down the rows allowed): `n`. A constant of the chain (THE FOLD LAW), so it names no ops.
    fn ramp(&self, v: Ssa) -> Option<i64> {
        let mut v = v;
        if self.is(v, &OpKind::TtBroadcast).is_some() {
            v = self.op(v)?.operands[0];
        }
        let (v, _) = self.narrow(v);
        super::lane_ramp::float_ramp(|s| self.op(s), v)
    }

    /// One round, read backward from its lane minimum `i`.
    fn round(&self, i: Ssa) -> Option<Round> {
        let mut ops = vec![i];
        let (s2, w2) = self.narrow(self.row_reduce(i, &OpKind::ArithMinnumf)?);
        ops.extend(w2);
        ops.push(s2);
        // A later round masks the lanes taken (`where(free, where(hit, L, F), F)`); the first takes
        // from every lane, and its `free` — `zeros == 0` — is the constant the front end folds
        // away (`CmpFOp::fold`, `SelectOp::fold`), leaving `where(hit, L, F)`.
        let (c, v, fill) = self.select(s2)?;
        let (free, hit, lanes_b, fills) = match self.select(v) {
            Some((hit, lanes_b, fill1)) => {
                ops.push(v);
                (Some(c), hit, lanes_b, [fill, fill1])
            }
            None => (None, c, v, [fill, fill]),
        };
        let lanes = self.ramp(lanes_b)?;
        for f in fills {
            if self.splat(f)? < lanes as f64 {
                return None;
            }
        }
        // `x == m[:, None]`, over the exact widening of `x`.
        let (a, b) = self.equal(hit)?;
        ops.push(hit);
        let ((xw, spread), m) = [(a, b), (b, a)]
            .into_iter()
            .find_map(|(xw, s)| self.per_row(s).map(|(m, so)| ((xw, so), m)))?;
        ops.extend(spread);
        let (m, wm) = self.widened(m);
        ops.extend(wm);
        let (x, _) = self.narrow(xw);
        // `m = max(where(free, x, -inf), 1)` — at the first round, `max(x, 1)`.
        let (cand, wc) = self.narrow(self.row_reduce(m, &OpKind::ArithMaxnumf)?);
        ops.push(m);
        ops.extend(wc);
        let taken_in = match free {
            None => {
                if cand != x {
                    return None;
                }
                None
            }
            Some(free) => {
                let (free_c, cx, neg) = self.select(cand)?;
                ops.push(cand);
                if free_c != free || cx != x || self.splat(neg)? != f64::NEG_INFINITY {
                    return None;
                }
                // `free = taken == 0`, over the marking of the round before.
                let (t, z) = self.equal(free)?;
                ops.push(free);
                if self.splat(z)? != 0.0 || self.splat(t).is_some() {
                    return None;
                }
                let (taken, wt) = self.narrow(t);
                ops.extend(wt);
                Some(taken)
            }
        };
        let x_ty = self.op(x)?.result_type()?;
        (x_ty.dims()?.len() == 2 && x_ty.dims()?[1] == lanes).then_some(())?;
        Some(Round {
            x,
            lanes,
            m,
            i,
            taken_in,
            ops,
        })
    }

    /// The slot write of `v`'s row vector, if `w` is one.
    fn write(&self, w: Ssa) -> Option<(Ssa, Write)> {
        let (cond, spread, prev) = self.select(w)?;
        let (v, spread_ops) = self.per_row(spread)?;
        let (v, wv) = self.widened(v);
        let mut ops: Vec<Ssa> = wv.into_iter().collect();
        // The slot compare, spread down the rows when there is more than one: a constant of the
        // chain (THE FOLD LAW), so not among its ops.
        let compare = match self.is(cond, &OpKind::TtBroadcast) {
            Some(c) => c.operands[0],
            None => cond,
        };
        let (a, b) = self.equal(compare)?;
        let (slots, slot) = [(a, b), (b, a)]
            .into_iter()
            .find_map(|(s, k)| Some((self.ramp(s)?, self.splat(k)?)))?;
        ops.extend(spread_ops);
        Some((
            v,
            Write {
                slot,
                slots,
                prev,
                result: w,
                ops,
            },
        ))
    }

    /// The marking of lane `i`, if `t` is one.
    fn mark(&self, t: Ssa, lanes: i64) -> Option<(Ssa, Mark)> {
        let (cond, c, taken_prev) = self.select(t)?;
        let c = self.splat(c)?;
        if c == 0.0 {
            return None;
        }
        let (a, b) = self.equal(cond)?;
        let (n, (i, spread)) = [(a, b), (b, a)]
            .into_iter()
            .find_map(|(l, s)| Some((self.ramp(l)?, self.per_row(s)?)))?;
        if n != lanes {
            return None;
        }
        let (i, wi) = self.widened(i);
        let mut ops = vec![t, cond];
        ops.extend(wi);
        ops.extend(spread);
        Some((
            i,
            Mark {
                c,
                taken_prev,
                result: t,
                ops,
            },
        ))
    }

    /// The keep of the marking `taken`, if `w` is one: `where(taken == c, v, fill)`, the marking
    /// over its exact widening, `c` and `fill` splat constants.
    fn keep(&self, w: Ssa) -> Option<(Ssa, Keep)> {
        let (cond, values, fill) = self.select(w)?;
        let (a, b) = self.equal(cond)?;
        let (t, c) = [(a, b), (b, a)].into_iter().find_map(|(t, c)| {
            let c = self.splat(c)?;
            self.splat(t).is_none().then_some((t, c))
        })?;
        self.splat(fill)?;
        let fill = self
            .is(fill, &OpKind::ArithConstant)?
            .attr(&AttrKey::Value)?
            .clone();
        let (taken, wt) = self.narrow(t);
        let mut ops = vec![cond];
        ops.extend(wt);
        Some((
            taken,
            Keep {
                c,
                values,
                fill,
                result: w,
                ops,
            },
        ))
    }

    fn chains(&self) -> Vec<Chain> {
        let mut rounds: Vec<Round> = Vec::new();
        let mut writes: HashMap<Ssa, Vec<Write>> = HashMap::new();
        let mut marks: HashMap<Ssa, Mark> = HashMap::new();
        let mut keeps: HashMap<Ssa, Vec<Keep>> = HashMap::new();
        for (_, o) in &self.ops {
            let Some(r) = o.result() else { continue };
            if let Some(round) = self.round(r) {
                rounds.push(round);
            }
            if let Some((v, w)) = self.write(r) {
                writes.entry(v).or_default().push(w);
            }
            if let Some((t, k)) = self.keep(r) {
                keeps.entry(t).or_default().push(k);
            }
        }
        let lanes: HashSet<i64> = rounds.iter().map(|r| r.lanes).collect();
        for (_, o) in &self.ops {
            for &n in &lanes {
                if let Some((i, mk)) = o.result().and_then(|t| self.mark(t, n)) {
                    marks.insert(i, mk);
                }
            }
        }
        rounds
            .iter()
            .filter(|r| r.taken_in.is_none())
            .filter_map(|first| self.chain(first, &rounds, &writes, &marks, &keeps))
            .collect()
    }

    /// The whole chain from its first round, or `None` where it does not close.
    fn chain(
        &self,
        first: &Round,
        rounds: &[Round],
        writes: &HashMap<Ssa, Vec<Write>>,
        marks: &HashMap<Ssa, Mark>,
        keeps: &HashMap<Ssa, Vec<Keep>>,
    ) -> Option<Chain> {
        let x = first.x;
        let mut ops: Vec<Ssa> = Vec::new();
        let (mut vals, mut idxs): (Option<Ssa>, Option<Ssa>) = (None, None);
        let (mut v_seen, mut i_seen) = (0usize, 0usize);
        let mut slots: Option<i64> = None;
        let mut round = first;
        let mut r = 0usize;
        let mut keep: Option<&Keep> = None;
        loop {
            if round.x != x || round.lanes != first.lanes {
                return None;
            }
            ops.extend(&round.ops);
            for (src, out, seen) in [
                (round.m, &mut vals, &mut v_seen),
                (round.i, &mut idxs, &mut i_seen),
            ] {
                let Some(ws) = writes.get(&src) else { continue };
                let [w] = &ws[..] else { return None };
                if w.slot != r as f64 || *slots.get_or_insert(w.slots) != w.slots {
                    return None;
                }
                if let Some(prev) = *out {
                    if w.prev != prev {
                        return None;
                    }
                    ops.push(prev);
                }
                ops.extend(&w.ops);
                *out = Some(w.result);
                *seen += 1;
            }
            // The next round's `free` reads the marking of this round's lane, which marks the
            // lanes this round's own `free` read as taken: the zeros, at the first round.
            let Some(mark) = marks.get(&round.i) else {
                break;
            };
            let continues = match round.taken_in {
                Some(t) => mark.taken_prev == t,
                None => self.splat(mark.taken_prev) == Some(0.0),
            };
            if !continues {
                break;
            }
            let Some(next) = rounds.iter().find(|n| n.taken_in == Some(mark.result)) else {
                // The last round's marking: the lanes every round took, read by one keep at the
                // marking's own constant, or by nothing the rounds can close in.
                if let Some([kp]) = keeps.get(&mark.result).map(Vec::as_slice)
                    && kp.c == mark.c
                {
                    ops.extend(&mark.ops);
                    ops.extend(&kp.ops);
                    keep = Some(kp);
                }
                break;
            };
            ops.extend(&mark.ops);
            round = next;
            r += 1;
        }
        let rounds_run = r + 1;
        // The slots: the writes' own, or — where the rounds write none and close in a keep — one
        // a round.
        let k = match (slots, keep) {
            (Some(k), _) => k,
            (None, Some(_)) => rounds_run as i64,
            (None, None) => return None,
        };
        // Every slot written, in order, by one value chain and one index chain at most.
        if rounds_run as i64 != k
            || (v_seen != 0 && v_seen != rounds_run)
            || (i_seen != 0 && i_seen != rounds_run)
            || (v_seen == 0 && i_seen == 0 && keep.is_none())
        {
            return None;
        }
        // The pair is admitted at fp16, and runs at the slot count the door lowers it at.
        let x_elem = self.op(x)?.result_type()?.elem()?;
        let word = ktir_core::dtypes::DType::F16.bytes_per_elem() as u64;
        let (n, k) = (u32::try_from(first.lanes).ok()?, u32::try_from(k).ok()?);
        if x_elem != DType::F16 || ktir_core::ddl_binds::topk_slots(n, k, word).is_none() {
            return None;
        }
        // The keep keeps fp16 rows of the rounds' own shape (`keepbyindex`, admitted at fp16).
        if let Some(kp) = keep {
            let (vt, xt) = (
                self.op(kp.values)?.result_type()?,
                self.op(x)?.result_type()?,
            );
            if vt.elem()? != DType::F16 || vt.dims()? != xt.dims()? {
                return None;
            }
        }
        // The chain's own ops, and every interior read only by them. The slot writes' final
        // results and the keep's are the chain's outputs; everything else is destroyed.
        let outs: HashSet<Ssa> = vals
            .iter()
            .chain(idxs.iter())
            .chain(keep.map(|kp| &kp.result))
            .copied()
            .collect();
        let interior: HashSet<Ssa> = ops.iter().copied().filter(|v| !outs.contains(v)).collect();
        let chain_ops: HashSet<usize> = ops
            .iter()
            .chain(outs.iter())
            .filter_map(|v| self.def.get(v).copied())
            .collect();
        let closed = interior.iter().all(|v| {
            self.readers
                .get(v)
                .is_none_or(|rs| rs.iter().all(|i| chain_ops.contains(i)))
        });
        if !closed {
            return None;
        }
        let at = |v: Ssa| -> Option<(OpPath, IrType)> {
            let i = *self.def.get(&v)?;
            Some((self.ops[i].0.clone(), self.ops[i].1.result_type()?.clone()))
        };
        let interiors = interior
            .iter()
            .filter_map(|v| self.def.get(v).map(|&i| self.ops[i].0.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Some(Chain {
            x,
            x_elem,
            values: match vals {
                Some(v) => Some(at(v)?),
                None => None,
            },
            indices: match idxs {
                Some(v) => Some(at(v)?),
                None => None,
            },
            keep: match keep {
                Some(kp) => {
                    let (path, ty) = at(kp.result)?;
                    Some(Kept {
                        path,
                        ty,
                        values: kp.values,
                        fill: kp.fill.clone(),
                        slots: i64::from(k),
                    })
                }
                None => None,
            },
            interiors,
        })
    }
}
