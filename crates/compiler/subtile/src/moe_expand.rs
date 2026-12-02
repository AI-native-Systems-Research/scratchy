// SPDX-License-Identifier: Apache-2.0
//! THE MoE BLOCK'S OP CHAIN, STATED ONCE.
//!
//! A MoE block is its math as ops: the router's top-k picks, the score transforms, the chosen
//! experts' projections over `(token, expert)` pair rows, and their weighted sum. This module is
//! the one statement of that chain. A front end pushes it straight into its op list for a block
//! it states op by op ([`route_top_k`], [`experts`]); a block it states as ONE node
//! ([`SubOp::Moe`]) reaches the targets as that node, and a target that does not realize the node
//! as one kernel expands it here, into the same chain ([`expand_moe`]). A target that binds the
//! node itself never calls the expansion.
//!
//! The expansion keeps the node's construct: every op of the chain carries the node's
//! [`Expansion`], so a target fences the block's steps as one, as it fences a block pushed op by
//! op.

use crate::extent::{DimId, Extent};
use crate::handoff::{EmbedState, Expansion, LoweredDecode};
use crate::lower::{ArchOp, ColsDim, ExpertWeight, InputRef, LoweringInput, OpDesc};
use crate::subtile_ir::{ExpertBody, ExpertProj, MoeExperts, MoeOperand, MoeRoute, SubOp, TopK};

/// Where a MoE chain's ops land, each pushed after the last: a front end's op list, or an
/// expansion's.
pub trait OpSink {
    /// Push `op` reading `inputs`, the dim of its width `cols`; its index.
    fn push_desc(&mut self, op: ArchOp, inputs: Vec<InputRef>, cols: ColsDim) -> usize;

    /// Push `op`, whose width is an operand's or the compiler's.
    fn push_op(&mut self, op: ArchOp, inputs: Vec<InputRef>) -> usize {
        assert!(
            !op.carries_cols(),
            "{} carries its own width: push it with the dim of it",
            op.name()
        );
        self.push_desc(op, inputs, ColsDim::Derived)
    }

    /// Push `op`, which carries its own width, `cols`.
    fn push_own(&mut self, op: ArchOp, inputs: Vec<InputRef>, cols: DimId) -> usize {
        self.push_desc(op, inputs, ColsDim::Of(cols))
    }

    /// Push `op` over earlier ops of the list.
    fn push(&mut self, op: ArchOp, inputs: &[usize]) -> usize {
        self.push_op(op, inputs.iter().map(|&i| InputRef::Op(i)).collect())
    }
}

/// Each row's `k` highest-scoring experts, from the router's `logits`.
pub fn route_top_k(s: &mut impl OpSink, logits: InputRef, k: TopK, top_k: Extent) -> usize {
    let sorted = s.push_op(SubOp::RouteArgsort, vec![logits]);
    s.push_own(
        SubOp::RouteTopK { k },
        vec![InputRef::Op(sorted)],
        top_k.dim(),
    )
}

/// The expert half: the `(token, expert)` pairs of `x` sorted by expert, projected by `bank` and
/// activated as the expert body says, projected back, restored to token order, summed by
/// `scores`. Returns the sum.
///
/// `bank` resolves one projection's WEIGHT and SCALE sources — the two are separate launch
/// tensors (a bundle holds both), so an affine or fp8 bank's matmul binds them as operands 2 and
/// 3. A dense bank has no scale: its matmul binds the weight alone, as operand 2.
pub fn experts(
    s: &mut impl OpSink,
    x: InputRef,
    indices: usize,
    scores: usize,
    bank: &dyn Fn(ExpertProj) -> (InputRef, InputRef),
    e: &MoeExperts,
) -> usize {
    let (b, pairs) = (&e.bank, e.pairs());
    let (k, weight, bundle) = (b.k, b.weight, b.bundle);
    let matmul = |proj, n| SubOp::ExpertMatmul {
        proj,
        n,
        k,
        weight,
        bundle,
    };
    let sort = SubOp::ExpertSort {
        experts: b.experts,
        k,
        bundle,
    };
    let (inter, hidden) = (b.inter, b.hidden);
    let (inter_pairs, hidden_pairs) = (pairs.inter.dim(), pairs.hidden.dim());
    let sorted = s.push_own(sort, vec![x, InputRef::Op(indices)], hidden_pairs);
    let rows = |r: usize, w: InputRef, sc: InputRef| match weight {
        ExpertWeight::Affine(_) | ExpertWeight::Fp8Dynamic => {
            vec![InputRef::Op(r), InputRef::Op(sorted), w, sc]
        }
        ExpertWeight::Dense => vec![InputRef::Op(r), InputRef::Op(sorted), w],
    };
    let act = match b.body {
        ExpertBody::Gated(act) => {
            let (gw, gs) = bank(ExpertProj::Gate);
            let gate = matmul(ExpertProj::Gate, inter.len());
            let gate = s.push_own(gate, rows(sorted, gw, gs), inter_pairs);
            let (uw, us) = bank(ExpertProj::Up);
            let up = matmul(ExpertProj::Up, inter.len());
            let up = s.push_own(up, rows(sorted, uw, us), inter_pairs);
            s.push(SubOp::ExpertGatedAct { act }, &[gate, up])
        }
        ExpertBody::Ungated(act) => {
            let (uw, us) = bank(ExpertProj::Up);
            let up = matmul(ExpertProj::Up, inter.len());
            let up = s.push_own(up, rows(sorted, uw, us), inter_pairs);
            s.push(SubOp::ExpertAct { act }, &[up])
        }
    };
    let (dw, ds) = bank(ExpertProj::Down);
    let down = matmul(ExpertProj::Down, hidden.len());
    let down = s.push_own(down, rows(act, dw, ds), hidden_pairs);
    let tokens = s.push(SubOp::ExpertUnsort, &[down, sorted]);
    let combine = SubOp::ExpertCombine {
        hidden: hidden.len(),
        shared: b.shared,
    };
    s.push_own(
        combine,
        vec![InputRef::Op(tokens), InputRef::Op(scores)],
        hidden.dim(),
    )
}

/// A [`SubOp::Moe`] node's chain, over its operands `inputs` (each as the sink reads it):
/// `route` from its logits, then its experts. Returns the sum.
pub fn moe(
    s: &mut impl OpSink,
    inputs: &[InputRef],
    experts: &MoeExperts,
    route: MoeRoute,
) -> usize {
    let at = |k: usize| inputs[k];
    let logits = at(MoeOperand::LOGITS);
    let b = &experts.bank;
    let (indices, scores) = match route {
        MoeRoute::SoftmaxOfTopK {
            logit_scale,
            router,
        } => {
            let indices = route_top_k(s, logits, b.k, b.top_k);
            let gather = vec![logits, InputRef::Op(indices)];
            let scores = s.push_op(SubOp::RouteGatherScores, gather);
            let scale = SubOp::RouteScale { scale: logit_scale };
            let scores = s.push(scale, &[scores]);
            let scores = s.push(SubOp::RouteSoftmax, &[scores]);
            let scale = SubOp::RouteExpertScale { router };
            let (sc, i) = (InputRef::Op(scores), InputRef::Op(indices));
            let per_expert = at(MoeOperand::EXPERT_SCALE);
            (indices, s.push_op(scale, vec![sc, i, per_expert]))
        }
    };
    let bank = |proj| {
        let (w, sc) = MoeOperand::bank(proj);
        (at(w), at(sc))
    };
    self::experts(s, at(MoeOperand::X), indices, scores, &bank, experts)
}

/// The expanded op list under construction.
struct Expanded {
    ops: Vec<OpDesc>,
    tiles: Vec<Option<(u32, u8)>>,
    expansion: Vec<Option<Expansion>>,
}

/// An expansion's sink: every op it pushes at the node's rows and in the node's construct.
struct Chain<'a> {
    out: &'a mut Expanded,
    m: Extent,
    expansion: Option<Expansion>,
}

impl OpSink for Chain<'_> {
    fn push_desc(&mut self, op: ArchOp, inputs: Vec<InputRef>, cols: ColsDim) -> usize {
        let m = self.m;
        self.out.ops.push(OpDesc {
            op,
            m,
            inputs,
            cols,
        });
        self.out.tiles.push(None);
        self.out.expansion.push(self.expansion);
        self.out.ops.len() - 1
    }
}

/// `l` with every [`SubOp::Moe`] node replaced by its op chain ([`moe`]): the chain's ops in the
/// node's construct, at its rows, the node's tile on the chain's sum, and every later reader of
/// the node reading that sum. A tape with no node comes back as it was.
pub fn expand_moe<E: EmbedState>(l: &LoweredDecode<E>) -> LoweredDecode<E> {
    let ops = &l.input.ops;
    if !ops.iter().any(|od| matches!(od.op, SubOp::Moe { .. })) {
        return l.clone();
    }
    let mut x = Expanded {
        ops: Vec::with_capacity(ops.len()),
        tiles: Vec::with_capacity(ops.len()),
        expansion: Vec::with_capacity(ops.len()),
    };
    // Each source op's index in the expanded list: itself, or the sum its node's chain ends in.
    let mut at = vec![0; ops.len()];
    for (i, od) in ops.iter().enumerate() {
        let inputs: Vec<InputRef> = (od.inputs.iter())
            .map(|r| match *r {
                InputRef::Op(j) => InputRef::Op(at[j]),
                InputRef::Ext(e) => InputRef::Ext(e),
            })
            .collect();
        at[i] = match od.op {
            SubOp::Moe { experts, route } => {
                let mut chain = Chain {
                    out: &mut x,
                    m: od.m,
                    expansion: l.op_expansion[i],
                };
                let sum = moe(&mut chain, &inputs, &experts, route);
                x.tiles[sum] = l.op_tiles[i];
                sum
            }
            op => {
                x.ops.push(OpDesc {
                    op,
                    m: od.m,
                    inputs,
                    cols: od.cols,
                });
                x.tiles.push(l.op_tiles[i]);
                x.expansion.push(l.op_expansion[i]);
                x.ops.len() - 1
            }
        };
    }
    l.with_ops(
        LoweringInput {
            sources: l.input.sources.clone(),
            dims: l.input.dims.clone(),
            ops: x.ops,
            result: at[l.input.result],
            exported: l.input.exported.map(|e| at[e]),
        },
        x.tiles,
        (l.norm_gain_add_tiles.iter())
            .map(|(op, tile)| (at[*op], *tile))
            .collect(),
        x.expansion,
        (l.unnamed_reads.iter())
            .map(|(w, r)| (at[*w], at[*r]))
            .collect(),
    )
}

/// ⭐ A ROUTER'S PRE-NORM AND ITS PROJECTION ARE THE PLAIN OPS THEY ARE — for a target that
/// realizes a MoE node as one kernel taking the router's logits (the reference's boundary), so
/// the router reaches it as its own ops: `RouterNorm { eps }` is `rmsnorm(x, router.scale)`, an
/// `RmsNorm` at the scale convention (the gain is the router's learned scale itself, as every
/// target's router norm reads it), and `RouterLogits { experts }` is the dense matmul `x ·
/// W_router`, its width the expert count. The op list keeps its indices; every other fact of the
/// tape is carried as it is.
pub fn router_as_plain_ops<E: EmbedState>(l: &LoweredDecode<E>) -> LoweredDecode<E> {
    let ops = (l.input.ops.iter())
        .map(|od| {
            let op = match od.op {
                SubOp::RouterNorm { eps, .. } => SubOp::RmsNorm {
                    eps,
                    gain: crate::subtile_ir::GainConvention::Scale,
                },
                SubOp::RouterLogits { experts, .. } => SubOp::MatmulTile {
                    n: experts.get(),
                    weight: crate::lower::GemmWeight::Dense,
                },
                op => op,
            };
            OpDesc { op, ..od.clone() }
        })
        .collect();
    l.with_ops(
        LoweringInput {
            ops,
            ..l.input.clone()
        },
        l.op_tiles.clone(),
        l.norm_gain_add_tiles.clone(),
        l.op_expansion.clone(),
        l.unnamed_reads.clone(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::front_end_lowered;
    use crate::handoff::ExpansionId;
    use crate::subtile_ir::{
        EwKind, ExpertBundle, GatedAct, MoeBank, NumExperts, RouterBundle, SharedExpertBound,
        SourceShape,
    };
    use InputRef::{Ext, Op};

    const H: u32 = 64;
    const E: u32 = 8;
    const K: u32 = 2;
    const I: u32 = 32;
    const SCALE: f32 = 0.125;

    fn bank(weight: ExpertWeight) -> MoeExperts {
        let nz = |n| std::num::NonZeroU32::new(n).expect("non-zero");
        let bank = MoeBank {
            experts: NumExperts::new(nz(E)),
            k: TopK::new(nz(K)),
            top_k: Extent::lit(K),
            inter: Extent::lit(I),
            hidden: Extent::lit(H),
            weight,
            bundle: ExpertBundle::SwitchGlu,
            body: ExpertBody::Gated(GatedAct::Gelu),
            shared: SharedExpertBound(None),
        };
        MoeExperts::new(bank, |a, b| Extent::lit(a.len() * b.len()))
    }

    /// `[x, router, per-expert scale, gate w, gate s, up w, up s, down w, down s]` sources; the
    /// router's logits, the node, and a residual add reading the node — the node in construct 0,
    /// a norm gain and an unnamed read naming the add.
    fn block(m: u32, weight: ExpertWeight) -> LoweredDecode {
        let lit = SourceShape::lit;
        let sources = vec![
            lit(m, H),
            lit(H, E),
            lit(1, E),
            lit(E * I, H),
            lit(E * I, 1),
            lit(E * I, H),
            lit(E * I, 1),
            lit(E * H, I),
            lit(E * H, 1),
        ];
        let nz = |n| std::num::NonZeroU32::new(n).expect("non-zero");
        let router = RouterBundle::Gemma;
        let logits = SubOp::RouterLogits {
            experts: NumExperts::new(nz(E)),
            router,
        };
        let moe = SubOp::Moe {
            experts: bank(weight),
            route: MoeRoute::SoftmaxOfTopK {
                logit_scale: SCALE,
                router,
            },
        };
        let sources_of = |proj| {
            let (w, s) = MoeOperand::bank(proj);
            (Ext(w), Ext(s))
        };
        let ops = vec![
            OpDesc::literal(logits, m, vec![Ext(0), Ext(1)]),
            OpDesc::literal(
                moe,
                m,
                MoeOperand::inputs(Ext(0), Op(0), Ext(2), sources_of),
            ),
            OpDesc::literal(SubOp::Elementwise(EwKind::Add), m, vec![Op(1), Ext(0)]),
        ];
        let mut l = front_end_lowered(LoweringInput {
            sources,
            dims: crate::extent::Dims::default(),
            ops,
            result: 2,
            exported: Some(1),
        });
        let construct = Some(Expansion {
            id: ExpansionId(0),
            guard: None,
        });
        l.op_expansion = vec![construct, construct, None];
        l.norm_gain_add_tiles = std::collections::HashMap::from([(2, 100)]);
        l.unnamed_reads = vec![(1, 2)];
        l
    }

    /// The node becomes its chain in place — the route off the logits, the bank, the sum — every
    /// step in the node's construct and at its rows, the node's tile on the sum, and every
    /// reader of the node (an op, the export, a norm gain, an unnamed read) reading the sum.
    #[test]
    fn a_moe_node_expands_to_its_chain_in_place() {
        let dense = expand_moe(&block(3, ExpertWeight::Dense));
        let names: Vec<_> = dense.input.ops.iter().map(|od| od.op.name()).collect();
        assert_eq!(
            names,
            [
                "RouterLogits",
                "RouteArgsort",
                "RouteTopK",
                "RouteGatherScores",
                "RouteScale",
                "RouteSoftmax",
                "RouteExpertScale",
                "ExpertSort",
                "ExpertMatmul",
                "ExpertMatmul",
                "ExpertGatedAct",
                "ExpertMatmul",
                "ExpertUnsort",
                "ExpertCombine",
                "Add",
            ]
        );
        let inputs: Vec<_> = dense.input.ops.iter().map(|od| od.inputs.clone()).collect();
        assert_eq!(
            inputs,
            [
                vec![Ext(0), Ext(1)],
                vec![Op(0)],
                vec![Op(1)],
                vec![Op(0), Op(2)],
                vec![Op(3)],
                vec![Op(4)],
                vec![Op(5), Op(2), Ext(2)],
                vec![Ext(0), Op(2)],
                vec![Op(7), Op(7), Ext(3)],
                vec![Op(7), Op(7), Ext(5)],
                vec![Op(8), Op(9)],
                vec![Op(10), Op(7), Ext(7)],
                vec![Op(11), Op(7)],
                vec![Op(12), Op(6)],
                vec![Op(13), Ext(0)],
            ]
        );
        assert_eq!(dense.input.ops[4].op, SubOp::RouteScale { scale: SCALE });
        assert!(dense.input.ops.iter().all(|od| od.m == Extent::lit(3)));
        let construct = Some(Expansion {
            id: ExpansionId(0),
            guard: None,
        });
        assert!(dense.op_expansion[..14].iter().all(|e| *e == construct));
        assert_eq!(dense.op_expansion[14], None);
        // The fixture's tiles are each op's index: the node's (1) lands on the sum.
        let tiles: Vec<_> = (dense.op_tiles.iter()).map(|t| t.map(|(t, _)| t)).collect();
        let mut want = vec![None; 15];
        (want[0], want[13], want[14]) = (Some(0), Some(1), Some(2));
        assert_eq!(tiles, want);
        assert_eq!((dense.input.result, dense.input.exported), (14, Some(13)));
        assert_eq!(dense.norm_gain_add_tiles[&14], 100);
        assert_eq!(dense.unnamed_reads, [(13, 14)]);
        // An fp8 bank's matmuls also bind each projection's scale.
        let fp8 = expand_moe(&block(1, ExpertWeight::Fp8Dynamic));
        let mm = |l: &LoweredDecode, i: usize| l.input.ops[i].inputs.clone();
        assert_eq!(mm(&fp8, 8), [Op(7), Op(7), Ext(3), Ext(4)]);
        assert_eq!(mm(&fp8, 9), [Op(7), Op(7), Ext(5), Ext(6)]);
        assert_eq!(mm(&fp8, 11), [Op(10), Op(7), Ext(7), Ext(8)]);
    }

    /// A tape with no node comes back as it was.
    #[test]
    fn a_tape_without_a_node_is_unchanged() {
        let l = expand_moe(&block(1, ExpertWeight::Dense));
        let again = expand_moe(&l);
        assert_eq!(
            format!("{:?}", again.input.ops),
            format!("{:?}", l.input.ops)
        );
        assert_eq!(again.op_tiles, l.op_tiles);
        assert_eq!(again.op_expansion, l.op_expansion);
    }
}
