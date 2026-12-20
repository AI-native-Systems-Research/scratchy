//! ⭐ THE ROUTED-EXPERTS BLOCK AS ONE PROGRAM — spyre runs a routed-experts block as one program
//! (`kernels/moe.py`), so its lowering finds each block's steps in the forward and lowers them
//! together.
//!
//! A block is found from its combine, back along the forward's own operand edges (`BlockOps::at`):
//! the routing `kernels/moe.py` computes, the gated experts, the combine. Its steps are carried
//! onto this crate's graph by [`SubtileIR::op_output`]'s provenance. A step a block holds lowers
//! nothing; the combine that drives it lowers the block.

use std::collections::{BTreeMap, BTreeSet};

use ktir_superdsc::superdsc_error::SuperDscError;
use scratchy_subtile::extent::Extent;
use scratchy_subtile::lower::{InputRef, LoweringInput};
use scratchy_subtile::ops::SubOpKind;
use scratchy_subtile::subtile_ir::{
    RopeForm, SubOp, SubtileIR, SubtileId, TensorId, TensorShape, insert_sources,
};
use scratchy_subtile::tape_folding::ROUTE_TAIL_STAGES;
use scratchy_triton_splice::{
    RoutedBankTensors, RoutedBlockGeometry, RoutedBlockTensors, RoutedParameter, RoutedParameters,
};

/// ⭐ THE ROUTER'S NORM AND PROJECTION, STATED AS THE PLAIN OPS THEY ARE — the block's kernel takes
/// the router logits in (the reference's boundary), so the two router ops ahead of it lower as
/// what each op's own definition says it is: `RouterNorm` is `rmsnorm(x, router.scale)`, an RMS
/// norm at the `Scale` gain (gemma's `(1 + w)` does not apply to it), and `RouterLogits` is
/// `x · W_router` against its `[hidden, experts]` projection, a matmul `experts` wide. Its weight is
/// dense: its two operands state no scale (an fp8 weight states one), and spyre has no affine row.
/// Every other node keeps its op. Run on the graph before any lowering reads it, so nothing past
/// here sees a router op.
pub fn plain_router_ops<F: RopeForm>(ir: &mut SubtileIR<F>) {
    for n in &mut ir.nodes {
        let plain = match n.op {
            SubOp::RouterNorm { eps, .. } => SubOp::RmsNorm {
                eps,
                gain: scratchy_subtile::subtile_ir::GainConvention::Scale,
            },
            SubOp::RouterLogits { experts, .. } => SubOp::MatmulTile {
                n: experts.get(),
                weight: scratchy_subtile::lower::GemmWeight::DENSE,
            },
            _ => continue,
        };
        n.op = plain;
    }
}

/// The forward's ops as a block is read off them: each op's operands, its kind, and the node of
/// this crate's graph that computes it.
struct ForwardOps<'a, F: RopeForm> {
    forward: &'a LoweringInput,
    ir: &'a SubtileIR<F>,
    /// An op-output tensor → the nodes of `ir` writing it.
    writers: BTreeMap<TensorId, Vec<SubtileId>>,
    /// How many operand edges of the forward read each op.
    readers: Vec<usize>,
}

impl<'a, F: RopeForm> ForwardOps<'a, F> {
    fn new(forward: &'a LoweringInput, ir: &'a SubtileIR<F>) -> Self {
        let mut writers: BTreeMap<TensorId, Vec<SubtileId>> = BTreeMap::new();
        for n in &ir.nodes {
            writers.entry(n.output.tensor).or_default().push(n.id);
        }
        let mut readers = vec![0usize; forward.ops.len()];
        for op in &forward.ops {
            for input in &op.inputs {
                if let InputRef::Op(p) = *input {
                    readers[p] += 1;
                }
            }
        }
        Self {
            forward,
            ir,
            writers,
            readers,
        }
    }

    /// The nodes of the graph computing op `op`.
    fn nodes(&self, op: usize) -> &[SubtileId] {
        self.ir
            .op_output
            .get(op)
            .and_then(|t| self.writers.get(t))
            .map_or(&[], Vec::as_slice)
    }

    /// Op `op`'s kind.
    fn kind(&self, op: usize) -> Option<SubOpKind> {
        self.nodes(op)
            .first()
            .map(|id| self.ir.nodes[id.index()].op.kind())
    }

    /// The one node computing op `op`: a block's steps are whole ops.
    fn node(&self, op: usize) -> Result<SubtileId, String> {
        match self.nodes(op) {
            [one] => Ok(*one),
            _ => Err(format!(
                "op {op} of a routed block is not ONE node of the graph: a block's steps are \
                 whole ops"
            )),
        }
    }

    /// The op producing operand `k` of `j`, when an op produces it.
    fn in_op(&self, j: usize, k: usize) -> Option<usize> {
        match self.forward.ops[j].inputs.get(k) {
            Some(InputRef::Op(p)) => Some(*p),
            _ => None,
        }
    }

    /// The op at operand `k` of `j`, when it is of `kind`.
    fn at(&self, j: usize, k: usize, kind: SubOpKind) -> Option<usize> {
        self.in_op(j, k).filter(|&p| self.kind(p) == Some(kind))
    }

    /// How many of `c`'s operands `p` produces.
    fn edges(&self, c: usize, p: usize) -> usize {
        self.forward.ops[c]
            .inputs
            .iter()
            .filter(|x| matches!(x, InputRef::Op(q) if *q == p))
            .count()
    }
}

/// One block's steps as ops of the forward, by role (the driver is the combine).
struct BlockOps {
    argsort: usize,
    top_k: usize,
    gather: usize,
    scores: [Option<usize>; ROUTE_TAIL_STAGES],
    sort: usize,
    gate: usize,
    up: usize,
    act: usize,
    down: usize,
    unsort: usize,
}

impl BlockOps {
    /// The score stages `kernels/moe.py` computes between the gather and the combine, in order:
    /// `RouteScale`, a softmax over the picks, `RouteExpertScale`.
    const SCORES: [SubOpKind; 3] = [
        SubOpKind::RouteScale,
        SubOpKind::RouteSoftmax,
        SubOpKind::RouteExpertScale,
    ];

    /// The block the combine `combine` drives — the block `kernels/moe.py` computes: top-k of the
    /// router logits (argsort, the last `k`), their gather, the score stages; the gated experts;
    /// the combine — each role at the operand that states it, of the kind it is, and every reader
    /// of every step a step of the block. `None` when `combine` drives no such block.
    fn at<F: RopeForm>(ops: &ForwardOps<'_, F>, combine: usize) -> Option<Self> {
        use SubOpKind as K;
        let unsort = ops.at(combine, 0, K::ExpertUnsort)?;
        let down = ops.at(unsort, 0, K::ExpertMatmul)?;
        let sort = ops.at(unsort, 1, K::ExpertSort)?;
        let act = ops.at(down, 0, K::ExpertGatedAct)?;
        let gate = ops.at(act, 0, K::ExpertMatmul)?;
        let up = ops.at(act, 1, K::ExpertMatmul)?;
        // Every projection reads the one sort, as its operand 1 (the routing the pair rows carry);
        // the gate and up read it as their operand 0 too (their rows).
        let reads_sort = |j: usize, k: usize| ops.in_op(j, k) == Some(sort);
        if !(reads_sort(down, 1)
            && reads_sort(gate, 0)
            && reads_sort(gate, 1)
            && reads_sort(up, 0)
            && reads_sort(up, 1))
        {
            return None;
        }
        let top_k = ops.at(sort, 1, K::RouteTopK)?;
        let argsort = ops.at(top_k, 0, K::RouteArgsort)?;
        let logits = ops.in_op(argsort, 0);
        // The scores: back from the combine's operand 1 through the stages, last first.
        let mut scores = [None; ROUTE_TAIL_STAGES];
        let mut cur = ops.in_op(combine, 1);
        for (n, &kind) in Self::SCORES.iter().enumerate().rev() {
            let c = cur.filter(|&c| ops.kind(c) == Some(kind))?;
            // Each stage's operands past its 0th: the picks, or a weight.
            if ops.forward.ops[c]
                .inputs
                .iter()
                .skip(1)
                .any(|x| matches!(x, InputRef::Op(q) if *q != top_k))
            {
                return None;
            }
            scores[n] = Some(c);
            cur = ops.in_op(c, 0);
        }
        let gather = cur.filter(|&c| ops.kind(c) == Some(K::RouteGatherScores))?;
        if ops.in_op(gather, 0) != logits || ops.in_op(gather, 1) != Some(top_k) {
            return None;
        }
        let block = Self {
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
        };
        // ⛔ EVERY READER INSIDE: each step's every operand edge comes from a step of the block,
        // and no step is the forward's result.
        let inner = block.inner();
        for &p in &inner {
            let edges: usize = inner
                .iter()
                .chain(std::iter::once(&combine))
                .map(|&c| ops.edges(c, p))
                .sum();
            if edges != ops.readers[p] || p == ops.forward.result {
                return None;
            }
        }
        Some(block)
    }

    /// Every step of the block but its combine.
    fn inner(&self) -> Vec<usize> {
        let mut inner = vec![
            self.argsort,
            self.top_k,
            self.gather,
            self.sort,
            self.gate,
            self.up,
            self.act,
            self.down,
            self.unsort,
        ];
        inner.extend(self.scores.iter().flatten());
        inner
    }
}

/// One routed block's steps in this crate's graph, by role (the driver is the combine).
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

/// One routed block: its steps by role, and its kernel's geometry — read off those steps and its
/// expert group chosen ([`scratchy_triton_splice::RoutedBlockGeometry::grouped`]) once, when the
/// block was found.
#[derive(Clone, Copy, Debug)]
pub struct RoutedBlock {
    pub nodes: RoutedBlockNodes,
    pub geometry: RoutedBlockGeometry,
}

/// Every routed block of a graph: by its driving combine, and the set of the steps it absorbed —
/// and, once [`RoutedBlocks::mint`] ran, each block's minted buffers.
#[derive(Clone, Debug, Default)]
pub struct RoutedBlocks {
    by_driver: BTreeMap<SubtileId, RoutedBlock>,
    absorbed: BTreeSet<SubtileId>,
    minted: BTreeMap<SubtileId, MintedBuffers>,
    load_consts: Vec<(u32, crate::wiring::LoadConst)>,
}

/// A graph and the routed blocks found in it — one fact, since the blocks are verdicts
/// about this graph's own nodes and minted sources: a lowering takes both or neither.
#[derive(Clone, Copy, Debug)]
pub struct FoldedGraph<'a, F: RopeForm> {
    pub ir: &'a SubtileIR<F>,
    pub blocks: &'a RoutedBlocks,
}

/// A block's kernel buffers the graph holds as sources: its compiler's buffers in the kernel's
/// parameter order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MintedBuffers {
    pub compiler_buffers: Vec<TensorId>,
}

impl RoutedBlocks {
    /// The routed blocks of `ir` — the graph lowered from `forward` — each found from its combine
    /// (`BlockOps::at`) and carried onto `ir`'s own nodes.
    pub fn of<F: RopeForm>(forward: &LoweringInput, ir: &SubtileIR<F>) -> Result<Self, String> {
        let ops = ForwardOps::new(forward, ir);
        let mut blocks = RoutedBlocks::default();
        // Each geometry's group, searched once: a block's verdict is its geometry's alone (its rows
        // and its shape), never its layer's, so every block of one geometry takes the first's.
        let mut verdicts: Vec<(RoutedBlockGeometry, RoutedBlockGeometry)> = Vec::new();
        for combine in 0..forward.ops.len() {
            if ops.kind(combine) != Some(SubOpKind::ExpertCombine) {
                continue;
            }
            let Some(block) = BlockOps::at(&ops, combine) else {
                continue;
            };
            let mut score_nodes = [None; ROUTE_TAIL_STAGES];
            for (n, s) in block.scores.iter().enumerate() {
                score_nodes[n] = s.map(|op| ops.node(op)).transpose()?;
            }
            let nodes = RoutedBlockNodes {
                argsort: ops.node(block.argsort)?,
                top_k: ops.node(block.top_k)?,
                gather: ops.node(block.gather)?,
                scores: score_nodes,
                sort: ops.node(block.sort)?,
                gate: ops.node(block.gate)?,
                up: ops.node(block.up)?,
                act: ops.node(block.act)?,
                down: ops.node(block.down)?,
                unsort: ops.node(block.unsort)?,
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
            let driver = ops.node(combine)?;
            let stated = Self::geometry(ir, driver, &nodes)?;
            let geometry = match verdicts.iter().find(|(s, _)| *s == stated) {
                Some(&(_, grouped)) => grouped,
                None => {
                    let grouped = stated.grouped()?;
                    verdicts.push((stated, grouped));
                    grouped
                }
            };
            blocks
                .by_driver
                .insert(driver, RoutedBlock { nodes, geometry });
        }
        Ok(blocks)
    }

    /// The geometry of the block `nodes` drives at `driver`: each constexpr off the step that states
    /// it — the combine's rows and width, the gate projection's width, the sort's experts and top-k,
    /// `RouteScale`'s constant — at one expert a trip, before [`RoutedBlocks::of`] chooses its group.
    fn geometry<F: RopeForm>(
        ir: &SubtileIR<F>,
        driver: SubtileId,
        nodes: &RoutedBlockNodes,
    ) -> Result<RoutedBlockGeometry, String> {
        let op = |id: SubtileId| &ir.nodes[id.index()].op;
        let combine = &ir.nodes[driver.index()];
        let SubOp::ExpertCombine { hidden, .. } = combine.op else {
            return Err("a routed block's driver is not its combine".to_string());
        };
        let SubOp::ExpertMatmul { n: inter, .. } = *op(nodes.gate) else {
            return Err("a routed block's gate is not an expert projection".to_string());
        };
        let weight = |id: SubtileId, role: &str| match *op(id) {
            SubOp::ExpertMatmul { weight, .. } => {
                scratchy_triton_splice::RoutedBankForm::of(weight)
                    .map_err(|e| format!("a routed block's {role} bank: {e}"))
            }
            _ => Err(format!(
                "a routed block's {role} is not an expert projection"
            )),
        };
        let banks = scratchy_triton_splice::RoutedBanks {
            gate: weight(nodes.gate, "gate")?,
            up: weight(nodes.up, "up")?,
            down: weight(nodes.down, "down")?,
        };
        let SubOp::ExpertSort { experts, k, .. } = *op(nodes.sort) else {
            return Err("a routed block's sort is not an expert sort".to_string());
        };
        let route_scale = nodes
            .scores
            .iter()
            .flatten()
            .find_map(|&s| match *op(s) {
                SubOp::RouteScale { scale } => Some(scale),
                _ => None,
            })
            .ok_or_else(|| "a routed block's scores state no RouteScale".to_string())?;
        // The DSL states the projection widths as bare counts; a geometry is not an empty one.
        let nz = |n: u32, what: &str| {
            std::num::NonZeroU32::new(n)
                .ok_or_else(|| format!("a routed block states an empty {what}"))
        };
        Ok(RoutedBlockGeometry {
            tokens: combine.output.region.rows.len(),
            hidden: nz(hidden, "hidden width")?,
            inter: nz(inter, "intermediate width")?,
            experts,
            top_k: k,
            route_scale,
            group: scratchy_triton_splice::ExpertGroup::ONE,
            banks,
        })
    }

    /// ⭐ THE BLOCKS' KERNEL BUFFERS, MINTED — each distinct geometry's route scratch (the
    /// persistent form's) and compiler buffers, inserted as sources once ([`insert_sources`]) at the
    /// frames the door reads those parameters at (the kernel's own regions), every block of the
    /// geometry binding the one set: their contents are the geometry's, and a scratch each launch
    /// overwrites. Each minted source's load constant is recorded ([`Self::load_consts`]).
    pub fn mint<F: RopeForm>(&mut self, ir: &mut SubtileIR<F>) -> Result<(), String> {
        use crate::wiring::LoadConst;
        // The kernel's own parameters past the seven the graph states: their frames and kinds.
        let mut geometries: Vec<RoutedBlockGeometry> = Vec::new();
        let mut of_driver: Vec<(SubtileId, usize)> = Vec::new();
        for (&driver, block) in &self.by_driver {
            let g = block.geometry;
            let at = match geometries.iter().position(|x| *x == g) {
                Some(i) => i,
                None => {
                    geometries.push(g);
                    geometries.len() - 1
                }
            };
            of_driver.push((driver, at));
        }
        let mut shapes: Vec<TensorShape> = Vec::new();
        let mut kinds: Vec<LoadConst> = Vec::new();
        let mut layout: Vec<usize> = Vec::new();
        for &g in &geometries {
            let consts = compiler_buffer_consts(g)?;
            layout.push(consts.len());
            for (shape, kind) in consts {
                shapes.push(shape);
                kinds.push(kind);
            }
        }
        let tids = insert_sources(ir, shapes);
        let mut next = 0usize;
        let mut sets: Vec<MintedBuffers> = Vec::new();
        for &n in &layout {
            let compiler_buffers = tids[next..next + n].to_vec();
            next += n;
            sets.push(MintedBuffers { compiler_buffers });
        }
        for (driver, at) in of_driver {
            self.minted.insert(driver, sets[at].clone());
        }
        self.load_consts = tids
            .iter()
            .zip(kinds)
            .map(|(t, k)| (t.index() as u32, k))
            .collect();
        Ok(())
    }

    /// The graph tensors the block `nodes` (driven at `driver`) binds as its kernel's stated
    /// operands, each off the step that states it — the one reading every consumer of a block's
    /// operands takes.
    pub fn operands<'a, F: RopeForm>(
        ir: &'a SubtileIR<F>,
        driver: SubtileId,
        nodes: &RoutedBlockNodes,
    ) -> Result<RoutedBlockTensors<'a>, String> {
        let input = |id: SubtileId, k: usize| {
            ir.nodes[id.index()].inputs.get(k).ok_or_else(|| {
                format!(
                    "the routed block's step {} states no operand {k}",
                    id.index()
                )
            })
        };
        let expert_scale = nodes
            .scores
            .iter()
            .flatten()
            .copied()
            .find(|s| matches!(ir.nodes[s.index()].op, SubOp::RouteExpertScale { .. }))
            .ok_or_else(|| "a routed block's scores state no RouteExpertScale".to_string())?;
        // A bank's bundle and the scales its weight type places
        // (`scratchy_subtile::lower::ExpertWeight::scale_operand`).
        let bank = |id: SubtileId| {
            let SubOp::ExpertMatmul { weight, .. } = ir.nodes[id.index()].op else {
                return Err(format!(
                    "the routed block's step {} is not an expert projection",
                    id.index()
                ));
            };
            Ok(RoutedBankTensors {
                bundle: input(id, 2)?,
                scales: weight.scale_operand().map(|k| input(id, k)).transpose()?,
            })
        };
        Ok(RoutedBlockTensors {
            x: input(nodes.sort, 0)?,
            logits: input(nodes.argsort, 0)?,
            gate: bank(nodes.gate)?,
            up: bank(nodes.up)?,
            down: bank(nodes.down)?,
            per_expert_scale: input(expert_scale, 2)?,
            out: &ir.nodes[driver.index()].output,
        })
    }

    /// ⭐ EVERY FOLDED BLOCK'S BANKS ALLOCATED ROW-OUTERMOST, through the splice's one allocation
    /// ([`scratchy_triton_splice::allocate_routed_block_banks`]) against the block's own kernel.
    pub fn allocate_banks<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
        layout: &ktir_superdsc::placement::BundleLayout,
    ) -> Result<(), String> {
        for (&driver, block) in &self.by_driver {
            let g = block.geometry;
            let node = scratchy_triton_splice::routed_block_kernel(g)
                .and_then(|k| k.program())
                .map_err(|e| format!("the routed block at {g:?}: {e}"))?;
            let tensors = Self::operands(ir, driver, &block.nodes)?;
            scratchy_triton_splice::allocate_routed_block_banks(
                &node,
                g,
                |p| {
                    tensors
                        .parameter(p)
                        .map(|t| t.tensor.index() as u32)
                        .ok_or_else(|| {
                            format!("the routed block at {g:?}: {p:?} states no graph tensor")
                        })
                },
                layout,
            )?;
        }
        Ok(())
    }

    /// ⭐ EVERY BLOCK'S STATED OPERANDS AT THE FORMAT ITS KERNEL STATES THEM
    /// ([`scratchy_triton_splice::routed_parameter_df`]) — each operand, and each bank's scales
    /// where its weight type states them: the census every spliced kernel's operands are sized by,
    /// so a bank is reserved at the bytes its allocation reads its elements at. A deeper refusal
    /// (an operand's step in the graph) is carried verbatim.
    pub fn operand_dfs<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
    ) -> Result<Vec<(u32, ktir_superdsc::superdsc_opspec::Df)>, SuperDscError> {
        use scratchy_triton_splice::RoutedParameter;
        let mut dfs = Vec::new();
        for (&driver, block) in &self.by_driver {
            let g = block.geometry;
            let tensors = Self::operands(ir, driver, &block.nodes).map_err(SuperDscError)?;
            for op in scratchy_triton_splice::ROUTED_BLOCK_OPERANDS {
                let scales = tensors
                    .scales(op)
                    .map(|r| (r, RoutedParameter::Scale(op)));
                for (region, p) in std::iter::once((tensors.get(op), RoutedParameter::Operand(op)))
                    .chain(scales)
                {
                    // A stated operand's parameter, never a compiler buffer's — which states no
                    // operand type — so its format is stated.
                    let Some(df) = scratchy_triton_splice::routed_parameter_df(g, p) else {
                        continue;
                    };
                    dfs.push((region.tensor.index() as u32, df));
                }
            }
        }
        Ok(dfs)
    }

    /// The tensors every routed block allocates as rows of kernel blocks
    /// ([`Self::allocate_banks`]) — the same operands, read the same way — each with its rows as
    /// the checkpoint states them and as the block's kernel binds them
    /// ([`scratchy_triton_splice::RoutedBlockGeometry::bank_rows`]). THE ONE MINT of a bank: each
    /// is minted only over a tensor that is its stated rows, and a tensor that is not is refused
    /// here, naming both — so every reader of a bank's stated frame reads its tensor's elements.
    pub fn banks<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
    ) -> Result<BTreeMap<u32, scratchy_triton_splice::BankRows>, String> {
        let mut banks = BTreeMap::new();
        for (&driver, block) in &self.by_driver {
            let g = block.geometry;
            let tensors = Self::operands(ir, driver, &block.nodes)?;
            for op in scratchy_triton_splice::ROUTED_BLOCK_OPERANDS {
                // An operand that is no bank states no rows; a bank is every one of its
                // kernel's whole-row gathers.
                let Some(rows) = g.bank_rows(op)? else {
                    continue;
                };
                // The bank's codes as their stated rows, and its per-channel scales where its weight
                // type states them: one value per stated row, the `[E·n, 1]` column the tape binds.
                let (r, c) = rows.stated_shape();
                let codes = (tensors.get(op), rows, (r, u64::from(c.get())), "bank");
                let scales = tensors
                    .scales(op)
                    .map(|s| (s, rows.channels(), (r, 1), "scales"));
                for (region, rows, stated, what) in std::iter::once(codes).chain(scales) {
                    let tid = region.tensor.index() as u32;
                    let t = &ir.tensors[tid as usize];
                    if (t.rows.len() as u64, t.cols.len() as u64) != stated {
                        return Err(format!(
                            "the routed block at {g:?}: `{}`'s {what} (t{tid}) is [{}, {}], but \
                             its {} experts' stated rows are [{}, {}]",
                            op.name(),
                            t.rows.len(),
                            t.cols.len(),
                            rows.experts(),
                            stated.0,
                            stated.1
                        ));
                    }
                    banks.insert(tid, rows);
                }
            }
        }
        Ok(banks)
    }

    /// Each minted source's load constant ([`Self::mint`]): the entries `load_consts_of_ir` lists
    /// beside the graph's own.
    pub fn load_consts(&self) -> &[(u32, crate::wiring::LoadConst)] {
        &self.load_consts
    }

    /// The buffers minted for the block `driver` drives.
    pub fn minted(&self, driver: SubtileId) -> Option<&MintedBuffers> {
        self.minted.get(&driver)
    }

    /// How many routed blocks the graph has.
    pub fn count(&self) -> usize {
        self.by_driver.len()
    }

    /// Each block's geometry, its expert group chosen, in driver order.
    pub fn geometries(&self) -> impl Iterator<Item = RoutedBlockGeometry> + '_ {
        self.by_driver.values().map(|b| b.geometry)
    }

    /// How many steps the blocks absorbed.
    pub fn absorbed_count(&self) -> usize {
        self.absorbed.len()
    }

    /// Whether a block absorbed `node`: it lowers nothing of its own.
    pub fn absorbs(&self, node: SubtileId) -> bool {
        self.absorbed.contains(&node)
    }

    /// The block `node` drives, when it is a routed block's combine.
    pub fn driven_by(&self, node: SubtileId) -> Option<&RoutedBlock> {
        self.by_driver.get(&node)
    }
}

/// ⭐ A BLOCK'S COMPILER BUFFERS AS ITS CALLER STAGES THEM — each buffer the kernel at `g` appended to
/// its parameters, in their order, as the graph's source shape and its load constant, at the frame
/// the door reads that parameter at (the kernel's own region of it). [`RoutedBlocks::mint`] inserts
/// these; a test that runs the kernel on its own stages the same.
pub fn compiler_buffer_consts(
    g: RoutedBlockGeometry,
) -> Result<Vec<(TensorShape, crate::wiring::LoadConst)>, String> {
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let k = scratchy_triton_splice::routed_block_kernel(g)
        .map_err(|e| format!("the routed block at {g:?}: {e}"))?;
    let node = k
        .program()
        .map_err(|e| format!("the routed block at {g:?}: {e}"))?;
    let regions = lk::regions(&node).map_err(|e| format!("{e:?}"))?;
    let frame = |param: usize| -> Result<(u32, u32), String> {
        let tid = node
            .bindings
            .get(param)
            .ok_or_else(|| format!("the routed block's kernel has no parameter {param}"))?
            .get();
        regions
            .iter()
            .find(|r| r.tid == tid)
            .map(|r| (r.v_rows.get(), r.v_cols.get()))
            .ok_or_else(|| format!("the routed block's parameter {param} states no region"))
    };
    let module = scratchy_triton_splice::compile_kernel(k.src, &k.spec, &[1])?;
    RoutedParameters::compiled(&k, &module)
        .map_err(|e| e.to_string())?
        .iter()
        .enumerate()
        .filter_map(|(at, p)| match p {
            RoutedParameter::Compiler(b) => Some((at, b)),
            RoutedParameter::Operand(_) | RoutedParameter::Scale(_) => None,
        })
        .map(|(at, b)| {
            let (rows, cols) = frame(at)?;
            Ok((
                TensorShape {
                    rows: Extent::lit(rows),
                    cols: Extent::lit(cols),
                },
                crate::wiring::LoadConst::CompilerBuffer {
                    contents: b.contents(),
                    rows,
                    cols,
                },
            ))
        })
        .collect()
}
