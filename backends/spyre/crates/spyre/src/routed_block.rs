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

use scratchy_subtile::extent::Extent;
use scratchy_subtile::handoff::{EmbedState, LoweredDecode};
use scratchy_subtile::ops::SubOpKind;
use scratchy_subtile::subtile_ir::{
    RopeForm, SubOp, SubtileIR, SubtileId, TensorId, TensorShape, ValidatedGraph, insert_sources,
    lower_region,
};
use scratchy_subtile::subtile_tape::lower_dag_to_tape;
use scratchy_subtile::tape_folding::{
    FoldPattern, FusedShape, FusionTable, ModelFoldFacts, ROUTE_TAIL_STAGES, fold_tape,
};
use scratchy_triton_splice::{RoutedBlockGeometry, RoutedBlockTensors};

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
                weight: scratchy_subtile::lower::GemmWeight::Dense,
            },
            _ => continue,
        };
        n.op = plain;
    }
}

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

/// One folded block: its steps by role, and its kernel's geometry — read off those steps and its
/// expert group chosen ([`scratchy_triton_splice::RoutedBlockGeometry::grouped`]) once, when the
/// fold took it.
#[derive(Clone, Copy, Debug)]
pub struct RoutedBlock {
    pub nodes: RoutedBlockNodes,
    pub geometry: RoutedBlockGeometry,
}

/// Every folded block of a graph: by its driving combine, and the set of the steps it absorbed —
/// and, once [`RoutedBlocks::mint`] ran, each block's minted buffers.
#[derive(Clone, Debug, Default)]
pub struct RoutedBlocks {
    by_driver: BTreeMap<SubtileId, RoutedBlock>,
    absorbed: BTreeSet<SubtileId>,
    minted: BTreeMap<SubtileId, MintedBuffers>,
    load_consts: Vec<(u32, crate::wiring::LoadConst)>,
}

/// A graph and the routed blocks the fold took in it — one fact, since the blocks are verdicts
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
            let fused = fused_index.get(op).copied().flatten().ok_or_else(|| {
                format!("op {op} of a routed block has no op in the fused forward")
            })?;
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
        // Each geometry's group, searched once: a block's verdict is its geometry's alone (its rows
        // and its shape), never its layer's, so every block of one geometry takes the first's.
        let mut verdicts: Vec<(RoutedBlockGeometry, RoutedBlockGeometry)> = Vec::new();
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
            let driver = node(driver)?;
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
        Ok(RoutedBlockGeometry {
            tokens: combine.output.region.rows.len(),
            hidden,
            inter,
            experts: experts.get(),
            top_k: k.get(),
            route_scale,
            group: scratchy_triton_splice::ExpertGroup::ONE,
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
        Ok(RoutedBlockTensors {
            x: input(nodes.sort, 0)?,
            logits: input(nodes.argsort, 0)?,
            gate: input(nodes.gate, 2)?,
            up: input(nodes.up, 2)?,
            down: input(nodes.down, 2)?,
            per_expert_scale: input(expert_scale, 2)?,
            out: &ir.nodes[driver.index()].output,
        })
    }

    /// ⭐ EVERY FOLDED BLOCK'S BANKS ALLOCATED AS ROWS OF KERNEL BLOCKS, through the splice's one allocation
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
                |op| Ok(tensors.get(op).tensor.index() as u32),
                layout,
            )?;
        }
        Ok(())
    }

    /// The tensors every folded block allocates as rows of kernel blocks
    /// ([`Self::allocate_banks`]) — the same operands, read the same way — each with its rows as
    /// the checkpoint states them and as the block's kernel binds them
    /// ([`scratchy_triton_splice::RoutedBlockGeometry::bank_rows`]). A bank whose tensor is not
    /// its stated rows is refused at the bake, naming both.
    pub fn banks<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
    ) -> Result<BTreeMap<u32, scratchy_triton_splice::BankRows>, String> {
        let mut banks = BTreeMap::new();
        for (&driver, block) in &self.by_driver {
            let g = block.geometry;
            let tensors = Self::operands(ir, driver, &block.nodes)?;
            for op in scratchy_triton_splice::ROUTED_BLOCK_ROW_GATHERED {
                let tid = tensors.get(op).tensor.index() as u32;
                let rows = g.bank_rows(op)?.ok_or_else(|| {
                    format!(
                        "the routed block at {g:?}: `{}` states no bank rows",
                        op.name()
                    )
                })?;
                let t = &ir.tensors[tid as usize];
                let (r, c) = rows.stated_shape();
                let stated = (r, u64::from(c.get()));
                if (t.rows.len() as u64, t.cols.len() as u64) != stated {
                    return Err(format!(
                        "the routed block at {g:?}: bank `{}` (t{tid}) is [{}, {}], but its \
                         {} experts' stated rows are [{}, {}]",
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

    /// How many blocks the fold took.
    pub fn count(&self) -> usize {
        self.by_driver.len()
    }

    /// Each block's geometry, its expert group chosen, in driver order.
    pub fn geometries(&self) -> impl Iterator<Item = RoutedBlockGeometry> + '_ {
        self.by_driver.values().map(|b| b.geometry)
    }

    /// How many steps the fold's blocks absorbed.
    pub fn absorbed_count(&self) -> usize {
        self.absorbed.len()
    }

    /// Whether a fold took `node` into a block: it lowers nothing of its own.
    pub fn absorbs(&self, node: SubtileId) -> bool {
        self.absorbed.contains(&node)
    }

    /// The block `node` drives, when it is a folded block's combine.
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
    let node = scratchy_triton_splice::routed_block_kernel(g)
        .and_then(|k| k.program())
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
    let first = scratchy_triton_splice::ROUTED_BLOCK_OPERANDS.len();
    scratchy_triton_splice::routed_block_compiler_buffers(g)?
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let (rows, cols) = frame(first + i)?;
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
