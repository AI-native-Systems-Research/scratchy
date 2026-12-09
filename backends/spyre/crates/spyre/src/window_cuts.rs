//! ⭐ THE RECEIVE-WINDOW CUT OF EVERY COLLECTIVE OF A GRAPH — the window law
//! ([`ktir_superdsc::collective::ForwardCuts`]) applied to the graph's own launch units.
//!
//! A card plays a forward as its launch tape's units: the prefix, one layer body per layer — the
//! SAME body for every layer of a class — and the suffix. A collective's cut is its seat in the
//! unit that plays it, so it is read here off the one tape the forward is launched by
//! ([`launch_tape`]), and every layer's copy of a body's collective takes the body's cut: the
//! node lowering asks for a node's cut and gets the same answer from the rolled producer and from
//! the wiring, so a program and its wiring cannot name different blocks.

use ktir_superdsc::collective::{ForwardCuts, WindowCut};
use scratchy_subtile::subtile_ir::{RopeForm, SubtileIR, SubtileNode, ValidatedGraph};
use scratchy_subtile::subtile_tape::{
    Instr, SubtileTape, lower_dag_to_tape, reroll_layer_classes, reroll_subtile_tape,
};

/// ⭐ THE TAPE A GRAPH'S FORWARD IS LAUNCHED BY: its layers rolled by class
/// (`reroll_layer_classes` — a hybrid-attention model's sliding and global layers are two bodies,
/// each a fraction of the welded cell), or welded when the class roll does not apply
/// (`reroll_subtile_tape`, every single-class model's). ONE derivation: the bake lowers this
/// tape, and the window cuts are numbered by this tape's units. `Err` is the graph's own
/// validation error.
pub fn launch_tape<F: RopeForm>(ir: &SubtileIR<F>) -> Result<SubtileTape, String> {
    let valid = ValidatedGraph::new(ir)?;
    let unrolled = lower_dag_to_tape(&valid);
    Ok(reroll_layer_classes(&unrolled, ir).unwrap_or_else(|| reroll_subtile_tape(&unrolled, ir)))
}

/// The cut of every collective node of one graph, by node. Empty for a graph of no collective
/// (every one-rank build).
pub(crate) struct WindowCuts(std::collections::HashMap<usize, WindowCut>);

/// One launch unit's collectives in play order, each as every node that is that step.
type Unit = Vec<Vec<usize>>;

impl WindowCuts {
    /// The cuts of `ir`'s collectives when `ir` is played un-rolled, node by node: one unit, in
    /// node order ([`ForwardCuts::unrolled`]). What every walk of a graph that is not a card's
    /// forward reads — the un-rolled lowering, and a walk that lowers a node for a fact no cut
    /// changes (the bundle's scalar registry, the sampler's staggered sources).
    pub(crate) fn unrolled<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        let unit: Unit = Self::collectives(ir).map(|node| vec![node]).collect();
        Self::seated(std::iter::once(&unit), &ForwardCuts::unrolled(unit.len()))
    }

    /// The cuts of `ir`'s collectives when `ir` is launched by `tape`, its own
    /// [`launch_tape`]: each by its seat in the unit of `tape` that plays it, every layer's
    /// copy of a body's collective at the body's cut. `Err` names why the forward has none
    /// ([`ktir_superdsc::collective::CutRefusal`]).
    pub(crate) fn launched_by<F: RopeForm>(
        tape: &SubtileTape,
        ir: &SubtileIR<F>,
    ) -> Result<Self, String> {
        let is_collective =
            |node: usize| crate::lower_subtile_tape_to_superdsc::is_collective(&ir.nodes[node].op);
        // The walk's own routing (`lower_subtile_tape_to_ktir`): ahead of the first loop is the
        // prefix, a loop is a body, past a loop is the suffix. A step outside a loop is its own
        // node; a step inside one is every layer's copy of it.
        let (mut prefix, mut bodies, mut suffix): (Unit, Vec<Unit>, Unit) = Default::default();
        let mut in_loop = false;
        for instr in tape.instrs() {
            match instr {
                Instr::OpenLoop { .. } => {
                    bodies.push(Unit::new());
                    in_loop = true;
                }
                Instr::CloseLoop { .. } => in_loop = false,
                Instr::Compute {
                    node,
                    per_layer_out,
                    ..
                } if is_collective(node.index()) => {
                    let copies: Vec<usize> = if per_layer_out.is_empty() {
                        vec![node.index()]
                    } else {
                        per_layer_out.iter().map(|n| n.index()).collect()
                    };
                    match (in_loop, bodies.last_mut()) {
                        (_, None) => prefix.push(copies),
                        (true, Some(body)) => body.push(copies),
                        (false, Some(_)) => suffix.push(copies),
                    }
                }
                Instr::Compute { .. } | Instr::AllocSlot { .. } | Instr::FreeSlot { .. } => {}
            }
        }
        let held: Vec<usize> = bodies.iter().map(Vec::len).collect();
        let cuts = ForwardCuts::of(prefix.len(), &held, suffix.len()).map_err(|refusal| {
            format!(
                "the forward's collectives have no receive-window cuts ({} in the prefix, \
                 {held:?} in the layer bodies, {} in the suffix): {refusal}",
                prefix.len(),
                suffix.len()
            )
        })?;
        Ok(Self::seated(
            std::iter::once(&prefix)
                .chain(bodies.iter())
                .chain(std::iter::once(&suffix)),
            &cuts,
        ))
    }

    /// [`Self::launched_by`] `ir`'s own [`launch_tape`] — for a walk of the launched graph that
    /// holds no tape (the wiring). A graph of no collective derives no tape.
    pub(crate) fn of_launch_tape<F: RopeForm>(ir: &SubtileIR<F>) -> Result<Self, String> {
        if Self::collectives(ir).next().is_none() {
            return Ok(Self(Default::default()));
        }
        let tape = launch_tape(ir).map_err(|e| {
            format!("the graph has no launch tape to seat its collectives' window cuts by: {e}")
        })?;
        Self::launched_by(&tape, ir)
    }

    /// `ir`'s collective nodes, in node order.
    fn collectives<F: RopeForm>(ir: &SubtileIR<F>) -> impl Iterator<Item = usize> + '_ {
        ir.nodes
            .iter()
            .filter(|n| crate::lower_subtile_tape_to_superdsc::is_collective(&n.op))
            .map(|n| n.id.index())
    }

    /// Each node of `units` at its seat's cut: `cuts` holds one cut per collective of each unit,
    /// in the units' own order.
    fn seated<'a>(units: impl Iterator<Item = &'a Unit>, cuts: &ForwardCuts) -> Self {
        let mut by_node = std::collections::HashMap::new();
        for (unit, unit_cuts) in units.zip(cuts.units()) {
            for (copies, cut) in unit.iter().zip(unit_cuts) {
                for &node in copies {
                    by_node.insert(node, *cut);
                }
            }
        }
        Self(by_node)
    }

    /// The cut collective `node` uses: its send lands there and its consume reads there, on every
    /// rank and in every bundle that carries the node.
    pub(crate) fn of_node<F: RopeForm>(&self, node: &SubtileNode<F>) -> Result<WindowCut, String> {
        self.0.get(&node.id.index()).copied().ok_or_else(|| {
            format!(
                "collective s{} is a step of no launch unit, so it has no receive-window cut",
                node.id.index()
            )
        })
    }
}
