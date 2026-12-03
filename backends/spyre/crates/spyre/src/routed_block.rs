//! ⭐ THE ROUTED-EXPERTS BLOCK AS ONE NODE — spyre's one row of the shared fold pass
//! ([`scratchy_subtile::tape_folding`]), and its verdicts carried onto this crate's graph.
//!
//! Spyre runs a routed-experts block as one program (`kernels/moe.py`), so its fold table holds one
//! row: [`FoldPattern::RoutedBlock`], at the routing kinds that kernel computes. The pass reads the
//! forward's own op list, one step per op (the graph lowered untiled, as metal's is); the walk
//! lowers spyre's tiled, silu-fused graph, so each verdict is carried over by source op through
//! [`fuse_silu_mul_indexed`]'s own re-indexing and [`SubtileIR::op_output`]'s provenance. A step
//! the fold absorbed lowers nothing; the combine that drives it lowers the block.

use std::collections::{BTreeMap, BTreeSet};

use scratchy_subtile::handoff::{EmbedState, LoweredDecode};
use scratchy_subtile::ops::SubOpKind;
use scratchy_subtile::subtile_ir::{RopeForm, SubtileIR, SubtileId, ValidatedGraph, lower_region};
use scratchy_subtile::subtile_tape::lower_dag_to_tape;
use scratchy_subtile::tape_folding::{
    FoldPattern, FusedShape, FusionTable, ModelFoldFacts, ROUTE_TAIL_STAGES, fold_tape,
};

/// The commands spyre's fold table names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpyreFusion {
    /// A routed-experts block, run by `kernels/moe.py`.
    RoutedBlock,
}

/// The block `kernels/moe.py` computes: top-k of the router logits (argsort, the last `k`), their
/// gather, `RouteScale`, a softmax over the `k`, `RouteExpertScale`; the gated experts; the combine.
const ROUTED_BLOCK: FoldPattern<SpyreFusion> = {
    use SubOpKind as K;
    FoldPattern::RoutedBlock {
        combine: K::ExpertCombine,
        unsort: K::ExpertUnsort,
        matmul: K::ExpertMatmul,
        act: K::ExpertGatedAct,
        sort: K::ExpertSort,
        top_k: K::RouteTopK,
        argsort: K::RouteArgsort,
        gather: K::RouteGatherScores,
        scores: [
            Some(K::RouteScale),
            Some(K::RouteSoftmax),
            Some(K::RouteExpertScale),
            None,
        ],
        kernel: SpyreFusion::RoutedBlock,
    }
};

/// Spyre's fusions, as declared data.
pub const SPYRE_FUSIONS: FusionTable<SpyreFusion> = FusionTable {
    counted: &[],
    sweeps: &[&[ROUTED_BLOCK]],
    rows: None,
};

/// The block pattern reads no model fact.
const FACTS: ModelFoldFacts = ModelFoldFacts {
    fold_projections: false,
    matvec_ends: false,
    matvec_norms: false,
    row_programs: false,
    hidden_out: false,
};

/// One folded block's steps in this crate's graph, by role (the driver is the combine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedBlockNodes {
    pub argsort: SubtileId,
    pub top_k: SubtileId,
    pub gather: SubtileId,
    pub scores: [Option<SubtileId>; ROUTE_TAIL_STAGES],
    pub sort: SubtileId,
    pub gate: SubtileId,
    pub up: SubtileId,
    pub act: SubtileId,
    pub down: SubtileId,
    pub unsort: SubtileId,
}

/// Every folded block of a graph: by its driving combine, and the set of the steps it absorbed.
#[derive(Clone, Debug, Default)]
pub struct RoutedBlocks {
    by_driver: BTreeMap<SubtileId, RoutedBlockNodes>,
    absorbed: BTreeSet<SubtileId>,
}

impl RoutedBlocks {
    /// The fold of `lowered`'s forward, carried onto `ir` — the graph lowered from
    /// `fuse_silu_mul_indexed(&lowered.input)`, whose re-indexing `fused_index` is.
    pub fn of<E: EmbedState, F: RopeForm>(
        lowered: &LoweredDecode<E>,
        fused_index: &[Option<usize>],
        ir: &SubtileIR<F>,
    ) -> Result<Self, String> {
        let graph = lower_region(&lowered.input, std::num::NonZeroU32::MAX);
        let valid = ValidatedGraph::new(&graph)
            .map_err(|e| format!("the routed-block fold's untiled graph is invalid: {e:?}"))?;
        let tape = lower_dag_to_tape(&valid);
        let folds = fold_tape(&graph, &tape, lowered, &SPYRE_FUSIONS, FACTS)
            .map_err(|e| format!("the routed-block fold refused the forward: {e}"))?;
        // A source op of the forward → the node of `ir` writing its output.
        let node_of = |op: usize| -> Result<SubtileId, String> {
            let fused = fused_index
                .get(op)
                .copied()
                .flatten()
                .ok_or_else(|| format!("op {op} of a routed block has no op in the fused forward"))?;
            let tensor = *ir
                .op_output
                .get(fused)
                .ok_or_else(|| format!("fused op {fused} states no output in the graph"))?;
            let mut writers = ir.nodes.iter().filter(|n| n.output.tensor == tensor);
            match (writers.next(), writers.next()) {
                (Some(n), None) => Ok(n.id),
                _ => Err(format!(
                    "op {op} of a routed block is not ONE node of the graph: a block's steps are \
                     whole ops"
                )),
            }
        };
        let mut blocks = RoutedBlocks::default();
        for (driver, fusion) in folds.fusions() {
            let FusedShape::RoutedBlock {
                argsort,
                top_k,
                gather,
                scores,
                sort,
                gate,
                up,
                act,
                down,
                unsort,
            } = fusion.shape
            else {
                continue;
            };
            let node = |slot| -> Result<SubtileId, String> {
                let op = folds
                    .source_op(slot)
                    .ok_or_else(|| "a folded step states no source op".to_string())?;
                node_of(op)
            };
            let mut score_nodes = [None; ROUTE_TAIL_STAGES];
            for (n, s) in scores.iter().enumerate() {
                score_nodes[n] = s.map(node).transpose()?;
            }
            let nodes = RoutedBlockNodes {
                argsort: node(argsort)?,
                top_k: node(top_k)?,
                gather: node(gather)?,
                scores: score_nodes,
                sort: node(sort)?,
                gate: node(gate)?,
                up: node(up)?,
                act: node(act)?,
                down: node(down)?,
                unsort: node(unsort)?,
            };
            let mut inner = vec![
                nodes.argsort,
                nodes.top_k,
                nodes.gather,
                nodes.sort,
                nodes.gate,
                nodes.up,
                nodes.act,
                nodes.down,
                nodes.unsort,
            ];
            inner.extend(nodes.scores.iter().flatten());
            blocks.absorbed.extend(inner);
            blocks.by_driver.insert(node(driver)?, nodes);
        }
        Ok(blocks)
    }

    /// Whether a fold took `node` into a block: it lowers nothing of its own.
    pub fn absorbs(&self, node: SubtileId) -> bool {
        self.absorbed.contains(&node)
    }

    /// The block `node` drives, when it is a folded block's combine.
    pub fn driven_by(&self, node: SubtileId) -> Option<&RoutedBlockNodes> {
        self.by_driver.get(&node)
    }
}
