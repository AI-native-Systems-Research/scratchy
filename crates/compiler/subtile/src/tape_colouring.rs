// SPDX-License-Identifier: Apache-2.0
//! THE TAPE COLOURER — which arena buffer each tape step's output lives in.
//!
//! The tape mints a fresh SSA [`SlotId`] per `Compute`. A target realises those slots in an arena
//! of COLOURS, and two slots may share a colour only if their live ranges are disjoint. A target's
//! kernels add constraints the tape cannot express: a kernel that writes over an operand needs that
//! operand's colour, a fused command writes where the step it absorbed lived, and the embedded
//! hidden IS colour 0. Those are target facts, handed in as a [`ColourFacts`] table and a
//! [`FoldFacts`] record. The linear scan that honours them is the same for every target.
//!
//! The rules:
//! - order = tape order, and a step's position is its level: a buffer whose last reader is at
//!   position `L` is reusable only from `L + 1` on;
//! - an output that shares storage with an upstream step takes that owner's colour (chains
//!   resolve), and every read of it extends the OWNER's live range;
//! - a fold's column window of another step's buffer is that buffer: it takes its colour, though
//!   the buffer comes later on the tape, where the command writing the window runs no earlier;
//! - a step reading the colour-zero source at its pinned operand writes that buffer: colour 0;
//! - free colours return to a pool keyed by the output's `(rows, cols)` and are handed out
//!   smallest first;
//! - the inputs of a step that reads ACROSS its input stay live through that step;
//! - a step a fold absorbed reads its operands where its driver's fused command runs;
//! - a buffer a fused command reads beside its operands stays live through that command;
//! - a step a fold computes in an EARLIER step's command — its epilogue, or absorbed into it — is
//!   written there: its colour is taken at that step, free of everything live then;
//! - the result's colour is never reused;
//! - a two-output step's second buffer gets its own colour, never reused;
//! - the finished colouring is checked: two non-aliased holders of one colour must be live at
//!   disjoint times.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::handoff::SourceBinding;
use crate::subtile_ir::{SubOp, SubtileIR, TensorId};
use crate::subtile_tape::{SlotId, SubtileTape};
use crate::tape_steps::{Operand, OperandIx, StepPos, TapeReadError, read_steps};

/// An arena colour: the buffer a slot is realised in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Colour(u32);

impl Colour {
    /// The colour-zero source's buffer.
    pub const ZERO: Self = Self(0);

    pub const fn index(self) -> u32 {
        self.0
    }
}

/// How many colours a colouring uses: colours `0..count`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourCount(u32);

impl ColourCount {
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Where a step's output buffer lives relative to its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputAlias {
    /// A fresh buffer.
    Fresh,
    /// The kernel writes over this operand, or publishes a view of it — unconditionally.
    Operand(OperandIx),
    /// A norm a fold made absorb other steps writes over the first absorbed step's
    /// [`ColourRule::delta_when_absorbed`] operand; a fresh buffer when that step declares none.
    AbsorbedDelta,
    /// The identity when the op's constant scale is exactly 1.0 — then it IS this operand.
    UnitScale(OperandIx),
    /// In place on this operand. Inside a normed-rope fold group the operand sits behind
    /// views and norms, and the alias peels back through every [`Peel::Through`] producer to
    /// the raw projection.
    PeeledWhenNormed(OperandIx),
}

/// Whether a normed rope's alias peels back through this op, and via which operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peel {
    Stop,
    Through(OperandIx),
}

/// How long a step's inputs must stay live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// Until the step's position.
    Pointwise,
    /// Through the step's own def: the kernel reads across its whole input.
    Across,
}

/// How many buffers a step writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outputs {
    One,
    Two,
}

/// Where a step's output lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// In an arena colour.
    Arena,
    /// Outside the arena — the target places it itself (routing tables, expert pair rows). It
    /// takes no colour, and it CARRIES the arena values it was computed from: they stay live until
    /// every reader of it has run, since at some bake points it is only a view of them.
    OffArena,
}

/// What a target declares about one op's buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourRule {
    pub output: OutputAlias,
    pub reads: Reads,
    pub outputs: Outputs,
    pub residency: Residency,
    pub peel: Peel,
    /// When this operand reads the colour-zero source, the kernel writes that buffer: colour 0.
    pub pinned_on: Option<OperandIx>,
    /// When a fold absorbs this step into an [`OutputAlias::AbsorbedDelta`] norm, the norm's
    /// output is this operand.
    pub delta_when_absorbed: Option<OperandIx>,
}

impl ColourRule {
    /// A fresh output buffer read pointwise: no constraint beyond liveness.
    pub const FRESH: Self = Self {
        output: OutputAlias::Fresh,
        reads: Reads::Pointwise,
        outputs: Outputs::One,
        residency: Residency::Arena,
        peel: Peel::Stop,
        pinned_on: None,
        delta_when_absorbed: None,
    };

    pub const fn output(self, output: OutputAlias) -> Self {
        Self { output, ..self }
    }

    pub const fn off_arena(self) -> Self {
        Self {
            residency: Residency::OffArena,
            ..self
        }
    }

    pub const fn reads_across(self) -> Self {
        Self {
            reads: Reads::Across,
            ..self
        }
    }

    pub const fn two_outputs(self) -> Self {
        Self {
            outputs: Outputs::Two,
            ..self
        }
    }

    pub const fn peel_through(self, k: u8) -> Self {
        Self {
            peel: Peel::Through(OperandIx(k)),
            ..self
        }
    }

    pub const fn pinned_on(self, k: u8) -> Self {
        Self {
            pinned_on: Some(OperandIx(k)),
            ..self
        }
    }

    pub const fn delta_when_absorbed(self, k: u8) -> Self {
        Self {
            delta_when_absorbed: Some(OperandIx(k)),
            ..self
        }
    }

    /// The operand the kernel writes over UNCONDITIONALLY — the one an emitter binds as both
    /// input and output.
    pub const fn in_place_operand(self) -> Option<OperandIx> {
        match self.output {
            OutputAlias::Operand(k) => Some(k),
            _ => None,
        }
    }
}

/// A target's colouring facts: its per-op rule table and the source whose buffer IS colour 0.
pub struct ColourFacts {
    pub rule: fn(&SubOp) -> ColourRule,
    pub colour_zero: SourceBinding,
}

/// A target's fold decisions, as tape facts. The colourer reads folds; it never makes them.
#[derive(Clone, Debug, Default)]
pub struct FoldFacts {
    /// `absorbed[a] = w`: step `a` is computed inside step `w`'s fused command.
    pub absorbed: BTreeMap<SlotId, SlotId>,
    /// `epilogue[e] = w`: step `e`'s buffer is written by step `w`'s fused command.
    pub epilogue: BTreeMap<SlotId, SlotId>,
    /// `windows[a] = o`: step `a`'s output is a column window of step `o`'s buffer, so it has no
    /// buffer of its own: it takes `o`'s colour, and a read of it is a read of `o`'s buffer.
    pub windows: BTreeMap<SlotId, SlotId>,
    /// Steps leading a normed-rope fold; with every step absorbed into them, one group each.
    pub normed_rope: BTreeSet<SlotId>,
    /// `reads[w]`: the steps whose buffers step `w`'s fused command reads beside its own operands.
    pub reads: BTreeMap<SlotId, Vec<SlotId>>,
}

/// The colour of every slot the tape writes.
#[derive(Clone, Debug)]
pub struct TapeColouring {
    by_slot: HashMap<SlotId, (Colour, Option<Colour>)>,
    count: ColourCount,
    result: Colour,
    /// The `(rows, cols)` of every colour the scan minted: its largest holder's.
    colour_shape: HashMap<Colour, (u32, u32)>,
}

impl TapeColouring {
    /// The colour of the buffer `slot` is written into.
    pub fn colour_of(&self, slot: SlotId) -> Option<Colour> {
        self.by_slot.get(&slot).map(|(c, _)| *c)
    }

    /// The colour of a two-output step's second buffer.
    pub fn second_colour_of(&self, slot: SlotId) -> Option<Colour> {
        self.by_slot.get(&slot).and_then(|(_, c)| *c)
    }

    pub fn count(&self) -> ColourCount {
        self.count
    }

    /// The colour holding the forward's result.
    pub fn result(&self) -> Colour {
        self.result
    }

    /// The `(rows, cols)` of the largest value colour `c` holds, which sizes it: a colour is
    /// reused by any value, and grows to one larger than it. A two-output step's second colour
    /// has the shape its op states ([`SubOp::second_output_shape`]); it is never reused. `None`
    /// for colour 0, which is the colour-zero source's buffer and sized by that source, and for a
    /// second colour whose op states no second shape.
    pub fn shape_of(&self, c: Colour) -> Option<(u32, u32)> {
        self.colour_shape.get(&c).copied()
    }
}

/// A holder of a colour: the step defining it, its op, and its last use.
#[derive(Clone, Copy, Debug)]
pub struct Holder {
    pub step: StepPos,
    pub op: &'static str,
    pub last: StepPos,
}

/// Why a tape could not be coloured.
#[derive(Clone, Debug)]
pub enum ColourError {
    /// The tape could not be read as steps.
    Tape(TapeReadError),
    /// A fold fact names a slot no step writes.
    FoldNamesNoStep,
    /// A unit-scale identity was declared for an op with no constant scale.
    NotAScale { step: StepPos, op: &'static str },
    /// A normed rope's peel did not reach a raw projection within its bound.
    PeelRunaway { step: StepPos, op: &'static str },
    /// Alias chains close on themselves.
    AliasCycle { step: StepPos, op: &'static str },
    /// Absorbed steps whose drivers absorb each other round.
    AbsorbCycle { step: StepPos, op: &'static str },
    /// An alias's owner comes later on the tape, so it had no colour yet.
    AliasUncoloured { step: StepPos, op: &'static str },
    /// No step writes the graph's result.
    ResultUnwritten,
    /// The forward's result is declared off the arena, where no colour can hold it.
    OffArenaResult { step: StepPos, op: &'static str },
    /// One colour held by two live values at once.
    Overlap {
        colour: Colour,
        first: Holder,
        second: Holder,
    },
    /// A two-output step's second shape reads operand `operand`, and the step has no such
    /// operand. A validated graph gives every op its registry arity, so only a tape built around
    /// the validator reaches this.
    MissingOperand {
        step: StepPos,
        op: &'static str,
        operand: OperandIx,
    },
}

impl std::fmt::Display for ColourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tape(e) => write!(f, "{e}"),
            Self::FoldNamesNoStep => write!(f, "a fold fact names a slot no step writes"),
            Self::NotAScale { step, op } => {
                write!(
                    f,
                    "{step} ({op}) is declared a unit-scale identity but has no scale"
                )
            }
            Self::PeelRunaway { step, op } => write!(f, "{step} ({op}): rope alias peel runaway"),
            Self::AliasCycle { step, op } => write!(f, "{step} ({op}): alias cycle"),
            Self::AbsorbCycle { step, op } => write!(f, "{step} ({op}): absorb cycle"),
            Self::AliasUncoloured { step, op } => {
                write!(f, "{step} ({op}): alias target uncolored")
            }
            Self::ResultUnwritten => write!(f, "no step writes the forward's result"),
            Self::OffArenaResult { step, op } => {
                write!(f, "{step} ({op}) writes the forward's result off the arena")
            }
            Self::Overlap {
                colour,
                first,
                second,
            } => write!(
                f,
                "colour {} is held by {} ({}, live to {}) and {} ({}, live to {}) AT THE SAME \
                 TIME — one kernel would write over a buffer the other still owns",
                colour.0, first.step, first.op, first.last, second.step, second.op, second.last,
            ),
            Self::MissingOperand { step, op, operand } => write!(
                f,
                "{step} ({op}) has no operand {operand}, which its second output's shape reads"
            ),
        }
    }
}

struct Step<'a> {
    writes: SlotId,
    op: &'a SubOp,
    rule: ColourRule,
    operands: Vec<Operand>,
    shape: (u32, u32),
    output: TensorId,
}

/// The longest chain of views and norms a normed rope peels through.
const PEEL_BOUND: usize = 8;

/// Colour the unrolled `tape` of `graph` under a target's `facts` and `folds`.
///
/// The rule table is keyed on each step's node op; `bindings` is parallel to the graph's sources.
pub fn colour_tape(
    graph: &SubtileIR,
    tape: &SubtileTape,
    bindings: &[SourceBinding],
    folds: &FoldFacts,
    facts: &ColourFacts,
) -> Result<TapeColouring, ColourError> {
    let steps = steps_of(graph, tape, facts)?;
    let n = steps.len();
    let name = |p: usize| steps[p].op.name();
    let pos = |p: usize| StepPos(p as u32);
    let in_step = |p: usize, k: OperandIx| match steps[p].operands.get(k.index()) {
        Some(Operand::Step(q)) => Some(*q),
        _ => None,
    };

    let pos_of: HashMap<SlotId, usize> = (0..n).map(|p| (steps[p].writes, p)).collect();
    let at = |s: &SlotId| pos_of.get(s).copied().ok_or(ColourError::FoldNamesNoStep);
    let mut absorbed_into: Vec<Option<usize>> = vec![None; n];
    for (a, w) in &folds.absorbed {
        absorbed_into[at(a)?] = Some(at(w)?);
    }
    let mut normed_rope: HashSet<usize> = HashSet::new();
    for w in &folds.normed_rope {
        let w = at(w)?;
        normed_rope.insert(w);
        normed_rope.extend((0..n).filter(|a| absorbed_into[*a] == Some(w)));
    }

    let mut window_of: Vec<Option<usize>> = vec![None; n];
    for (a, o) in &folds.windows {
        window_of[at(a)?] = Some(at(o)?);
    }

    // Storage alias per step: `Some(q)` = step p's output IS step q's buffer (or a window of it).
    let alias_of = (0..n)
        .map(|p| match steps[p].rule.output {
            _ if window_of[p].is_some() => Ok(window_of[p]),
            OutputAlias::Fresh => Ok(None),
            OutputAlias::Operand(k) => Ok(in_step(p, k)),
            // The FIRST step (tape order) a fold absorbed into this one.
            OutputAlias::AbsorbedDelta => {
                Ok((0..n).find(|a| absorbed_into[*a] == Some(p)).and_then(|a| {
                    steps[a]
                        .rule
                        .delta_when_absorbed
                        .and_then(|k| in_step(a, k))
                }))
            }
            OutputAlias::UnitScale(k) => match steps[p].op {
                SubOp::ScalarMul { scale } if *scale == 1.0 => Ok(in_step(p, k)),
                SubOp::ScalarMul { .. } => Ok(None),
                _ => Err(ColourError::NotAScale {
                    step: pos(p),
                    op: name(p),
                }),
            },
            OutputAlias::PeeledWhenNormed(k) if normed_rope.contains(&p) => {
                let mut cur = in_step(p, k);
                let mut hops = 0;
                while let Some(q) = cur {
                    let Peel::Through(via) = steps[q].rule.peel else {
                        break;
                    };
                    hops += 1;
                    if hops >= PEEL_BOUND {
                        return Err(ColourError::PeelRunaway {
                            step: pos(p),
                            op: name(p),
                        });
                    }
                    match in_step(q, via) {
                        Some(r) => cur = Some(r),
                        None => break,
                    }
                }
                Ok(cur)
            }
            OutputAlias::PeeledWhenNormed(k) => Ok(in_step(p, k)),
        })
        .collect::<Result<Vec<Option<usize>>, ColourError>>()?;

    // The step whose buffer each step's output resolves to.
    let mut owner: Vec<usize> = Vec::with_capacity(n);
    for p in 0..n {
        let mut o = p;
        let mut hops = 0;
        while let Some(q) = alias_of[o] {
            o = q;
            hops += 1;
            if hops > n {
                return Err(ColourError::AliasCycle {
                    step: pos(p),
                    op: name(p),
                });
            }
        }
        owner.push(o);
    }

    let pinned: Vec<bool> = steps
        .iter()
        .map(|s| {
            s.rule.pinned_on.is_some_and(|k| {
                matches!(s.operands.get(k.index()), Some(Operand::Source(t))
                    if bindings.get(t.index()) == Some(&facts.colour_zero))
            })
        })
        .collect();

    // The arena owners each off-arena step carries: its arena operands', and what its off-arena
    // operands carry.
    let off = |p: usize| steps[p].rule.residency == Residency::OffArena;
    let mut carried: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for p in (0..n).filter(|p| off(*p)) {
        for operand in &steps[p].operands {
            if let Operand::Step(q) = operand {
                let from = if off(*q) {
                    carried[*q].clone()
                } else {
                    BTreeSet::from([owner[*q]])
                };
                carried[p].extend(from);
            }
        }
    }

    // Where each step's reads happen: an absorbed step's where the command computing it runs — its
    // driver's, or, when a later fold absorbed that driver too, the last driver's down the chain.
    let mut runs_at: Vec<usize> = (0..n).collect();
    for (p, at) in runs_at.iter_mut().enumerate() {
        let mut hops = 0;
        while let Some(w) = absorbed_into[*at] {
            *at = w;
            hops += 1;
            if hops > n {
                return Err(ColourError::AbsorbCycle {
                    step: pos(p),
                    op: name(p),
                });
            }
        }
    }
    // An epilogue reads where its driver's command runs too — later, when the driver comes after.
    for (e, w) in &folds.epilogue {
        let (e, w) = (at(e)?, at(w)?);
        runs_at[e] = runs_at[e].max(runs_at[w]);
    }

    // Last use per OWNER, at step granularity; a read of an off-arena value reads what it carries,
    // and an absorbed step reads where its command runs.
    let mut last_use: Vec<usize> = (0..n).collect();
    for (step, s) in steps.iter().enumerate() {
        let r = runs_at[step].max(step);
        for operand in &s.operands {
            if let Operand::Step(q) = operand {
                let own = BTreeSet::from([owner[*q]]);
                for &o in if off(*q) { &carried[*q] } else { &own } {
                    last_use[o] = last_use[o].max(r);
                }
            }
        }
    }

    // A fused command's further reads, where it runs.
    for (w, read) in &folds.reads {
        let step = at(w)?;
        let r = runs_at[step].max(step);
        for q in read {
            let q = at(q)?;
            let own = BTreeSet::from([owner[q]]);
            for &o in if off(q) { &carried[q] } else { &own } {
                last_use[o] = last_use[o].max(r);
            }
        }
    }

    let result_step = steps
        .iter()
        .rposition(|s| s.output == graph.result)
        .ok_or(ColourError::ResultUnwritten)?;
    let result_owner = owner[result_step];
    if off(result_owner) {
        return Err(ColourError::OffArenaResult {
            step: pos(result_owner),
            op: name(result_owner),
        });
    }

    // Where each step's buffer is first written: its own position, or the earlier command a fold
    // computes it in.
    let mut def_at: Vec<usize> = (0..n).collect();
    for (e, w) in &folds.epilogue {
        let (e, w) = (at(e)?, at(w)?);
        def_at[e] = def_at[e].min(w);
    }
    for (p, w) in absorbed_into.iter().enumerate() {
        if let Some(w) = *w {
            def_at[p] = def_at[p].min(w);
        }
    }
    let mut defined_at: Vec<Vec<usize>> = vec![Vec::new(); n];
    for p in (0..n).filter(|p| !off(*p)) {
        defined_at[def_at[p]].push(p);
    }

    // The barriers the reads already place. A step read by a later command is written, no earlier
    // than where its buffer is first written, by a command before the reading one: a barrier lies
    // between them whatever the colouring. `fenced[a]` is the earliest command by which some such
    // write at or after `a` has been fenced from its read.
    let cmd = |p: usize| runs_at[p].max(p);
    let mut fenced: Vec<usize> = vec![usize::MAX; n + 1];
    let mut fence = |y: usize, x: usize| {
        if cmd(y) < cmd(x) {
            fenced[def_at[y]] = fenced[def_at[y]].min(cmd(x));
        }
    };
    for (x, s) in steps.iter().enumerate() {
        for o in &s.operands {
            if let Operand::Step(y) = o {
                fence(*y, x);
            }
        }
    }
    for (w, read) in &folds.reads {
        let w = at(w)?;
        for q in read {
            fence(at(q)?, w);
        }
    }
    for a in (0..n).rev() {
        fenced[a] = fenced[a].min(fenced[a + 1]);
    }

    // Whether `q`'s alias chain passes through a window ([`FoldFacts::windows`]).
    let windowed = |q: usize| {
        let mut p = Some(q);
        while let Some(x) = p {
            if window_of[x].is_some() {
                return true;
            }
            p = alias_of[x];
        }
        false
    };
    // A window of a later buffer is written where its command runs: never before that buffer is.
    for p in (0..n).filter(|&p| window_of[p].is_some()) {
        if runs_at[p].max(p) < def_at[owner[p]] {
            return Err(ColourError::AliasUncoloured {
                step: pos(p),
                op: name(p),
            });
        }
    }
    let mut later: Vec<usize> = Vec::new();

    // Linear scan. A freed colour is taken by the next value defined, whatever its shape, that a
    // barrier the reads place already separates from the colour's last holder and every command
    // that read it — so the reuse adds no barrier: the smallest such colour that holds it, else the
    // largest, grown to it; a new colour only when none is free. The arena is the sum of its
    // colours' largest values, so a value takes the free bytes it fits before any are added.
    let mut active: Vec<(usize, Colour, usize)> = Vec::new(); // (last use, colour, owner)
    // Each free colour's last holder.
    let mut free: BTreeMap<Colour, usize> = BTreeMap::new();
    let mut colour_shape: HashMap<Colour, (u32, u32)> = HashMap::new();
    let elements = |(rows, cols): (u32, u32)| u64::from(rows) * u64::from(cols);
    let mut colour: Vec<Option<Colour>> = vec![None; n];
    let mut next = Colour::ZERO.0 + 1;
    for p in 0..n {
        let held: HashSet<usize> = match steps[p].rule.reads {
            Reads::Across => steps[p]
                .operands
                .iter()
                .filter_map(|o| match o {
                    Operand::Step(q) => Some(owner[*q]),
                    Operand::Source(_) => None,
                })
                .collect(),
            Reads::Pointwise => HashSet::new(),
        };
        active.retain(|&(lu, c, o)| {
            if lu < p && !held.contains(&o) && o != result_owner {
                free.insert(c, o);
                false
            } else {
                true
            }
        });

        for &q in &defined_at[p] {
            if pinned[owner[q]] || pinned[q] {
                colour[q] = Some(Colour::ZERO);
                continue;
            }
            if alias_of[q].is_some() {
                match colour[owner[q]] {
                    Some(c) => colour[q] = Some(c),
                    // A window of a buffer defined later: its command writes it there.
                    None if windowed(q) => later.push(q),
                    None => {
                        return Err(ColourError::AliasUncoloured {
                            step: pos(q),
                            op: name(q),
                        });
                    }
                }
                continue;
            }
            let shape = steps[q].shape;
            let held = |c: &Colour| elements(colour_shape[c]);
            // A barrier the reads place lies after the holder's last command and by `q`'s first.
            let ordered = |o: usize| fenced[cmd(o).max(last_use[o])] <= def_at[q];
            let takeable: Vec<Colour> = (free.iter())
                .filter(|&(_, &o)| ordered(o))
                .map(|(&c, _)| c)
                .collect();
            let fits = (takeable.iter())
                .filter(|c| held(c) >= elements(shape))
                .min_by_key(|c| (held(c), **c));
            let grows = || (takeable.iter()).max_by_key(|c| (held(c), std::cmp::Reverse(**c)));
            let c = match fits.or_else(grows).copied() {
                Some(c) => {
                    free.remove(&c);
                    if held(&c) < elements(shape) {
                        colour_shape.insert(c, shape);
                    }
                    c
                }
                None => {
                    let c = Colour(next);
                    next += 1;
                    colour_shape.insert(c, shape);
                    c
                }
            };
            colour[q] = Some(c);
            active.push((last_use[q], c, q));
        }
    }

    for q in later {
        colour[q] = Some(colour[owner[q]].ok_or(ColourError::AliasUncoloured {
            step: pos(q),
            op: name(q),
        })?);
    }

    // The invariant the arena rests on, checked on the FINISHED colouring: two values may share a
    // colour only if their live ranges are disjoint. A colouring that overlaps two live values is
    // equally wrong in every emission from it, so no downstream comparison can see it.
    let mut by_colour: BTreeMap<Colour, Vec<(usize, usize)>> = BTreeMap::new();
    for p in 0..n {
        if alias_of[p].is_some() || pinned[p] || pinned[owner[p]] {
            continue;
        }
        if let Some(c) = colour[p]
            && c != Colour::ZERO
        {
            by_colour
                .entry(c)
                .or_default()
                .push((def_at[p], last_use[p]));
        }
    }
    if let Some((c, (a, a_last), (b, b_last))) = first_overlap(by_colour) {
        let holder = |s: usize, last: usize| Holder {
            step: pos(s),
            op: name(s),
            last: pos(last),
        };
        return Err(ColourError::Overlap {
            colour: c,
            first: holder(a, a_last),
            second: holder(b, b_last),
        });
    }

    // A second output is a distinct allocation with no tracked lifetime: never reused. Its shape
    // is the op's (`SubOp::second_output_shape`), recorded for the arena; minted after the scan,
    // it never enters a free pool, so recording it moves no colouring.
    // A missing operand is refused, not sized: the first one `second_output_shape` asks for is
    // recorded, and the step fails after the call.
    let operand_shape = |s: &Step<'_>, k: usize, missing: &std::cell::Cell<Option<usize>>| match s
        .operands
        .get(k)
    {
        Some(Operand::Step(q)) => steps[*q].shape,
        Some(Operand::Source(t)) => {
            let shape = graph.shape(*t);
            (shape.rows.len(), shape.cols.len())
        }
        None => {
            missing.set(missing.get().or(Some(k)));
            (0, 0)
        }
    };
    let mut by_slot = HashMap::with_capacity(n);
    for (p, (s, c)) in steps.iter().zip(&colour).enumerate() {
        let Some(c) = *c else { continue };
        let second = if s.rule.outputs == Outputs::Two {
            let second = Colour(next);
            next += 1;
            let missing = std::cell::Cell::new(None);
            let shape =
                s.op.second_output_shape(s.shape, |k| operand_shape(s, k, &missing));
            if let Some(k) = missing.get() {
                return Err(ColourError::MissingOperand {
                    step: pos(p),
                    op: name(p),
                    operand: OperandIx(k as u8),
                });
            }
            if let Some(shape) = shape {
                colour_shape.insert(second, shape);
            }
            Some(second)
        } else {
            None
        };
        by_slot.insert(s.writes, (c, second));
    }

    // Colours numbered largest first. A model's tapes share the arena's slots, each slot sized by
    // the largest colour any tape gives it, so each tape's large colours take the same low slots.
    let size = |c: &Colour| colour_shape.get(c).map_or(0, |&s| elements(s));
    let mut by_size: Vec<Colour> = (Colour::ZERO.0 + 1..next).map(Colour).collect();
    by_size.sort_by_key(|c| (std::cmp::Reverse(size(c)), *c));
    let renumbered: HashMap<Colour, Colour> = (by_size.into_iter().zip(1..))
        .map(|(c, i)| (c, Colour(i)))
        .chain([(Colour::ZERO, Colour::ZERO)])
        .collect();
    let to = |c: Colour| renumbered[&c];
    Ok(TapeColouring {
        by_slot: (by_slot.into_iter())
            .map(|(slot, (c, second))| (slot, (to(c), second.map(to))))
            .collect(),
        count: ColourCount(next),
        result: to(colour[result_owner].expect("the scan colours every step")),
        colour_shape: (colour_shape.into_iter())
            .map(|(c, shape)| (to(c), shape))
            .collect(),
    })
}

/// The first colour two holders `(def, last use)` hold at once, with the two holders in def order.
type Overlap = (Colour, (usize, usize), (usize, usize));

fn first_overlap(by_colour: BTreeMap<Colour, Vec<(usize, usize)>>) -> Option<Overlap> {
    by_colour.into_iter().find_map(|(c, mut v)| {
        v.sort_unstable();
        v.windows(2)
            .find(|w| w[0].1 >= w[1].0)
            .map(|w| (c, w[0], w[1]))
    })
}

/// The tape's steps in order, each with its op, rule, operands and output shape.
fn steps_of<'a>(
    graph: &'a SubtileIR,
    tape: &SubtileTape,
    facts: &ColourFacts,
) -> Result<Vec<Step<'a>>, ColourError> {
    let steps = read_steps(graph, tape).map_err(ColourError::Tape)?;
    Ok(steps
        .into_iter()
        .map(|s| {
            let shape = graph.shape(s.output);
            Step {
                writes: s.writes,
                op: s.op,
                rule: (facts.rule)(s.op),
                operands: s.operands,
                shape: (shape.rows.len(), shape.cols.len()),
                output: s.output,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::Dims;
    use crate::lower::{ArchOp, GemmWeight, InputRef, LoweringInput, OpDesc};
    use crate::subtile_ir::{
        EwKind, GainConvention, RowScale, SourceShape, ValidatedGraph, lower_region,
    };
    use crate::subtile_tape::{Instr, lower_dag_to_tape};
    use InputRef::{Ext, Op};
    use scratchy_ir::model_facts::HeadDim;

    /// A neutral rule table covering every pattern kind.
    fn rule(op: &SubOp) -> ColourRule {
        use OutputAlias as A;
        use SubOp as O;
        const FRESH: ColourRule = ColourRule::FRESH;
        match op {
            O::Reshape { .. } => FRESH.output(A::Operand(OperandIx(0))).peel_through(0),
            O::Elementwise(EwKind::Add) => FRESH
                .output(A::Operand(OperandIx(1)))
                .pinned_on(1)
                .delta_when_absorbed(0),
            O::Elementwise(EwKind::Gelu) => FRESH.output(A::Operand(OperandIx(0))),
            O::RmsNorm { .. } => FRESH.output(A::AbsorbedDelta).peel_through(0),
            O::ScalarMul { .. } => FRESH.output(A::UnitScale(OperandIx(0))).pinned_on(0),
            O::RopeRotate { .. } => FRESH.output(A::PeeledWhenNormed(OperandIx(0))),
            O::MatmulTile { .. } => FRESH.reads_across(),
            // A MoE block keeps everything but its weighted sum off the arena.
            O::ExpertCombine { .. } => FRESH,
            _ if matches!(op, expansion_ops!()) => FRESH.off_arena(),
            _ => FRESH,
        }
    }

    const ADD: ArchOp = SubOp::Elementwise(EwKind::Add);
    const MUL: ArchOp = SubOp::Elementwise(EwKind::Mul);
    const NORM: ArchOp = SubOp::RmsNorm {
        eps: 1e-6,
        gain: GainConvention::Scale,
    };

    const FACTS: ColourFacts = ColourFacts {
        rule,
        colour_zero: SourceBinding::EmbeddedHidden,
    };

    fn gemm(n: u32, inputs: Vec<InputRef>) -> OpDesc {
        let weight = GemmWeight::DENSE;
        OpDesc::literal(SubOp::MatmulTile { n, weight }, 1, inputs)
    }

    fn op(op: ArchOp, m: u32, inputs: Vec<InputRef>) -> OpDesc {
        OpDesc::literal(op, m, inputs)
    }

    fn weights(n: usize) -> Vec<SourceBinding> {
        (0..n as u32)
            .map(|id| SourceBinding::Weight { id, index: None })
            .collect()
    }

    /// Colour `ops` over `sources`; the folds are built from the slot each op's step writes.
    fn colour(
        sources: &[(u32, u32)],
        bindings: Vec<SourceBinding>,
        ops: Vec<OpDesc>,
        folds: impl Fn(&[SlotId]) -> FoldFacts,
    ) -> Result<(Vec<u32>, TapeColouring), ColourError> {
        let (per_op, c) = coloured(sources, bindings, ops, folds)?;
        Ok((per_op.into_iter().map(Option::unwrap).collect(), c))
    }

    /// [`colour`], with `None` for a step off the arena.
    fn coloured(
        sources: &[(u32, u32)],
        bindings: Vec<SourceBinding>,
        ops: Vec<OpDesc>,
        folds: impl Fn(&[SlotId]) -> FoldFacts,
    ) -> Result<(Vec<Option<u32>>, TapeColouring), ColourError> {
        let input = LoweringInput {
            dims: Dims::default(),
            sources: sources
                .iter()
                .map(|&(rows, cols)| SourceShape::lit(rows, cols))
                .collect(),
            result: ops.len() - 1,
            exported: None,
            ops,
        };
        let graph = lower_region(&input, std::num::NonZeroU32::MAX);
        let tape = lower_dag_to_tape(&ValidatedGraph::new(&graph).expect("a valid fixture"));
        let slots: Vec<SlotId> = tape
            .instrs()
            .iter()
            .filter_map(|i| match i {
                Instr::Compute { writes, .. } => Some(*writes),
                _ => None,
            })
            .collect();
        let c = colour_tape(&graph, &tape, &bindings, &folds(&slots), &FACTS)?;
        let per_op = slots
            .iter()
            .map(|s| c.colour_of(*s).map(Colour::index))
            .collect();
        Ok((per_op, c))
    }

    fn no_folds(_: &[SlotId]) -> FoldFacts {
        FoldFacts::default()
    }

    #[test]
    fn an_in_place_kernel_shares_its_operand_colour() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(SubOp::Elementwise(EwKind::Gelu), 1, vec![Op(0)]),
            gemm(64, vec![Op(1), Ext(1)]),
        ];
        let (c, _) = colour(&[(1, 64), (64, 64)], weights(2), ops, no_folds).unwrap();
        assert_eq!(c, [1, 1, 2]);
    }

    #[test]
    fn a_fold_makes_the_norm_write_over_the_absorbed_delta() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Ext(0), Ext(1)]),
                op(ADD, 1, vec![Op(0), Op(1)]),
                op(NORM, 1, vec![Op(2), Ext(2)]),
                op(MUL, 1, vec![Op(3), Op(0)]),
            ]
        };
        let src = [(1, 64), (64, 64), (1, 64)];
        let (unfolded, _) = colour(&src, weights(3), ops(), no_folds).unwrap();
        let (folded, _) = colour(&src, weights(3), ops(), |s| FoldFacts {
            absorbed: [(s[2], s[3])].into(),
            ..FoldFacts::default()
        })
        .unwrap();
        // The add writes over its residual either way; only the fold moves the norm.
        assert_eq!(unfolded[2], unfolded[1]);
        assert_eq!(folded[2], folded[1]);
        assert_ne!(unfolded[3], unfolded[0]);
        assert_eq!(folded[3], folded[0]);
    }

    #[test]
    fn a_scale_is_an_alias_only_at_exactly_one() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(SubOp::ScalarMul { scale: 1.0 }, 1, vec![Op(0)]),
            op(SubOp::ScalarMul { scale: 0.5 }, 1, vec![Op(0)]),
            op(MUL, 1, vec![Op(1), Op(2)]),
        ];
        let (c, _) = colour(&[(1, 64), (64, 64)], weights(2), ops, no_folds).unwrap();
        assert_eq!(c[1], c[0]);
        assert_ne!(c[2], c[0]);
    }

    #[test]
    fn writers_over_the_colour_zero_source_are_colour_zero() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(ADD, 1, vec![Op(0), Ext(0)]),
            gemm(64, vec![Op(1), Ext(1)]),
            op(ADD, 1, vec![Op(2), Op(1)]),
            gemm(64, vec![Op(3), Ext(1)]),
        ];
        let bindings = vec![
            SourceBinding::EmbeddedHidden,
            SourceBinding::Weight { id: 0, index: None },
        ];
        let (c, _) = colour(&[(1, 64), (64, 64)], bindings, ops, no_folds).unwrap();
        assert_eq!((c[1], c[3]), (0, 0));
        assert_ne!(c[0], 0);
    }

    #[test]
    fn a_free_colour_is_reused_by_any_value_and_only_after_its_last_read() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Op(0), Ext(1)]),
            gemm(128, vec![Op(1), Ext(2)]),
            gemm(64, vec![Op(2), Ext(3)]),
        ];
        let src = [(1, 64), (64, 64), (64, 128), (128, 64)];
        let (c, colouring) = colour(&src, weights(4), ops, no_folds).unwrap();
        // Op 1 reads op 0 last, so it cannot take op 0's colour; op 2, wider, takes op 0's freed
        // colour, which grows to it; op 3 takes op 1's, the one free.
        assert_eq!(c, [1, 2, 1, 2]);
        assert_eq!(colouring.count().get(), 3);
        assert_eq!(colouring.result().index(), 2);
        assert_eq!(colouring.shape_of(Colour(1)), Some((1, 128)));
    }

    /// Colours are numbered largest first, so every tape of a model gives its largest values the
    /// same low slots of the arena they share.
    #[test]
    fn colours_are_numbered_largest_first() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(128, vec![Op(0), Ext(2)]),
        ];
        let src = [(1, 64), (64, 64), (64, 128)];
        let (c, colouring) = colour(&src, weights(3), ops, no_folds).unwrap();
        // Op 1, the wider, is minted second and numbered first.
        assert_eq!(c, [2, 1]);
        assert_eq!(colouring.shape_of(Colour(1)), Some((1, 128)));
        assert_eq!(colouring.shape_of(Colour(2)), Some((1, 64)));
        assert_eq!(colouring.result().index(), 1);
    }

    /// A value takes the smallest free colour that holds it; where none holds it, the largest free
    /// colour grows to it.
    #[test]
    fn a_value_takes_the_smallest_free_colour_that_holds_it() {
        let ops = vec![
            gemm(128, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Ext(0), Ext(2)]),
            gemm(32, vec![Op(0), Ext(3)]),
            gemm(64, vec![Op(2), Ext(4)]),
            op(MUL, 1, vec![Op(1), Op(3)]),
            gemm(64, vec![Op(4), Ext(2)]),
        ];
        let src = [(1, 64), (64, 128), (64, 64), (128, 32), (32, 64)];
        let (c, colouring) = colour(&src, weights(5), ops, no_folds).unwrap();
        // Op 3 takes op 0's freed 128-wide colour; the product, with only op 2's 32-wide colour
        // free, grows it; op 5 takes op 1's 64-wide colour over op 3's 128.
        assert_eq!(c, [1, 2, 3, 1, 3, 2]);
        assert_eq!(colouring.count().get(), 4);
        assert_eq!(colouring.shape_of(Colour(3)), Some((1, 64)));
        assert_eq!(colouring.shape_of(Colour(1)), Some((1, 128)));
    }

    /// A freed colour is taken only by a value a barrier the reads already place separates from
    /// every command that wrote or read the colour's last holder: one that might run beside them
    /// waits for a new colour, so the reuse adds no barrier.
    #[test]
    fn a_colour_is_taken_only_past_a_barrier_the_reads_place() {
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Op(0), Ext(1)]),
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Op(2), Ext(1)]),
            op(MUL, 1, vec![Op(1), Op(3)]),
        ];
        let (c, _) = colour(&[(1, 64), (64, 64)], weights(2), ops, no_folds).unwrap();
        // Op 2 reads no step: it may run beside op 1, op 0's reader, so it takes a new colour.
        // Op 3 reads op 2: the barrier before it follows op 1, so it takes op 0's colour, though
        // it reads nothing op 1 wrote.
        assert_eq!(c, [1, 2, 3, 1, 3]);
    }

    /// A fused command reads its absorbed steps' operands where it runs: a step between them may
    /// not take an operand's colour, though no unfused step reads it any more.
    #[test]
    fn an_absorbed_steps_operand_stays_live_to_its_driver() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Op(0), Ext(1)]),
                gemm(64, vec![Op(1), Ext(1)]),
                op(MUL, 1, vec![Op(1), Op(2)]),
            ]
        };
        let src = [(1, 64), (64, 64)];
        // Unfused, op 0's last reader is op 1, which op 2 reads, so op 2 takes its colour.
        let (c, _) = colour(&src, weights(2), ops(), no_folds).unwrap();
        assert_eq!(c[2], c[0]);
        // Op 1 inside op 3's command reads op 0 at op 3.
        let absorbed = |s: &[SlotId]| FoldFacts {
            absorbed: [(s[1], s[3])].into(),
            ..FoldFacts::default()
        };
        let (c, _) = colour(&src, weights(2), ops(), absorbed).unwrap();
        assert_ne!(c[2], c[0]);
    }

    /// An epilogue is written by its driver's command, so its colour is taken there: never the
    /// colour of a value the driver still reads, though the epilogue's own step comes after it.
    #[test]
    fn an_epilogue_takes_its_colour_where_its_driver_writes_it() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Op(0), Ext(1)]),
                op(SubOp::Elementwise(EwKind::BiasAdd), 1, vec![Op(1), Ext(2)]),
            ]
        };
        let src = [(1, 64), (64, 64), (1, 64)];
        // Unfused, op 0's last reader is op 1, so op 2 takes its colour.
        let (c, _) = colour(&src, weights(3), ops(), no_folds).unwrap();
        assert_eq!(c[2], c[0]);
        // Op 1's command writes op 2's buffer while it reads op 0.
        let epilogue = |s: &[SlotId]| FoldFacts {
            epilogue: [(s[2], s[1])].into(),
            ..FoldFacts::default()
        };
        let (c, _) = colour(&src, weights(3), ops(), epilogue).unwrap();
        assert_ne!(c[2], c[0]);
    }

    /// A window of a later step's buffer is that buffer: it takes the later step's colour, and
    /// no colour of its own; a window of a step written before it a reader of that step's buffer.
    #[test]
    fn a_window_takes_its_owners_colour() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                op(
                    SubOp::SliceCols {
                        offset: 0,
                        cols: 32,
                    },
                    1,
                    vec![Op(0)],
                ),
                op(SubOp::Elementwise(EwKind::Silu), 1, vec![Op(1)]),
                gemm(32, vec![Ext(0), Ext(2)]),
                op(
                    SubOp::Concat {
                        left: 32,
                        right: 32,
                    },
                    1,
                    vec![Op(2), Op(3)],
                ),
            ]
        };
        let src = [(1, 64), (64, 64), (64, 32)];
        let (plain, _) = colour(&src, weights(3), ops(), no_folds).unwrap();
        // The slice and the activation each a buffer of their own.
        assert_ne!(plain[1], plain[0]);
        assert_ne!(plain[2], plain[4]);
        // The slice reads its row in place; the activation lands in the concat's window, computed
        // where the concat's command runs.
        let windows = |s: &[SlotId]| FoldFacts {
            absorbed: [(s[1], s[4]), (s[2], s[4])].into(),
            windows: [(s[1], s[0]), (s[2], s[4])].into(),
            ..FoldFacts::default()
        };
        let (c, _) = colour(&src, weights(3), ops(), windows).unwrap();
        assert_eq!((c[1], c[2]), (c[0], c[4]));
        // The concat's command reads the slice's row: the row stays live through it.
        assert_ne!(c[4], c[0]);
    }

    /// A step absorbed into a driver that a later fold absorbed in turn reads its operands where
    /// the last driver's command runs.
    #[test]
    fn an_absorbed_steps_operand_stays_live_to_the_last_driver_down_its_chain() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Op(0), Ext(1)]),
                gemm(32, vec![Ext(0), Ext(2)]),
                gemm(64, vec![Op(2), Ext(3)]),
                op(MUL, 1, vec![Op(1), Op(3)]),
            ]
        };
        let src = [(1, 64), (64, 64), (64, 32), (32, 64)];
        let folds = |chain: &'static [(usize, usize)]| {
            move |s: &[SlotId]| FoldFacts {
                absorbed: chain.iter().map(|&(a, w)| (s[a], s[w])).collect(),
                ..FoldFacts::default()
            }
        };
        // Op 1 inside op 2's command: op 0 is read at op 2, and op 3 takes its colour after.
        let (c, _) = colour(&src, weights(4), ops(), folds(&[(1, 2)])).unwrap();
        assert_eq!(c[3], c[0]);
        // Op 2 inside op 4's in turn: op 0 is read at op 4, so op 3 may not write over it.
        let (c, _) = colour(&src, weights(4), ops(), folds(&[(1, 2), (2, 4)])).unwrap();
        assert_ne!(c[3], c[0]);
    }

    #[test]
    fn a_normed_rope_peels_to_the_raw_projection_and_an_unfused_one_does_not() {
        let ops = || {
            let k = |k| std::num::NonZeroU32::new(k).unwrap();
            let view = |rows, cols| SubOp::Reshape { rows, cols };
            // The per-head chain as the bridge mints it at decode (m = 1 throughout —
            // `desc.m` is the TOKEN count, and the row scale rides the tensors):
            // `[1, 128] → [1·2, 64] → norm → [1, 128]`.
            vec![
                gemm(128, vec![Ext(0), Ext(1)]),
                op(view(RowScale::Times(k(2)), 64), 1, vec![Op(0)]),
                op(NORM, 1, vec![Op(1), Ext(2)]),
                op(view(RowScale::Times(k(1)), 128), 1, vec![Op(2)]),
                op(
                    SubOp::rope_rotate(HeadDim::new(64)),
                    1,
                    vec![Op(3), Ext(3), Ext(4)],
                ),
            ]
        };
        let src = [(1, 128), (128, 128), (1, 64), (1, 64), (1, 64)];
        let (direct, _) = colour(&src, weights(5), ops(), no_folds).unwrap();
        let (peeled, _) = colour(&src, weights(5), ops(), |s| FoldFacts {
            normed_rope: [s[4]].into(),
            ..FoldFacts::default()
        })
        .unwrap();
        assert_eq!(direct[4], direct[2]);
        assert_eq!(peeled[4], peeled[0]);
        assert_ne!(peeled[0], peeled[2]);
    }

    /// Every colour reports its largest holder's shape; colour 0 and a second colour report none.
    #[test]
    fn shape_of_is_each_colours_value_shape() {
        // The neutral table, with the product declared two-output.
        fn two_output_rule(op: &SubOp) -> ColourRule {
            match op {
                SubOp::Elementwise(EwKind::Mul) => ColourRule::FRESH.two_outputs(),
                _ => rule(op),
            }
        }
        let facts = ColourFacts {
            rule: two_output_rule,
            colour_zero: SourceBinding::EmbeddedHidden,
        };
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(ADD, 1, vec![Op(0), Ext(0)]),
            gemm(128, vec![Op(1), Ext(2)]),
            op(MUL, 1, vec![Op(2), Op(2)]),
            gemm(64, vec![Op(3), Ext(3)]),
            gemm(128, vec![Op(4), Ext(2)]),
        ];
        let input = LoweringInput {
            dims: Dims::default(),
            sources: [(1, 64), (64, 64), (64, 128), (128, 64)]
                .iter()
                .map(|&(rows, cols)| SourceShape::lit(rows, cols))
                .collect(),
            result: ops.len() - 1,
            exported: None,
            ops,
        };
        let mut bindings = weights(4);
        bindings[0] = SourceBinding::EmbeddedHidden;
        let graph = lower_region(&input, std::num::NonZeroU32::MAX);
        let tape = lower_dag_to_tape(&ValidatedGraph::new(&graph).expect("a valid fixture"));
        let c = colour_tape(&graph, &tape, &bindings, &FoldFacts::default(), &facts).unwrap();
        let steps: Vec<(SlotId, &SubOp, (u32, u32))> = (tape.instrs().iter())
            .filter_map(|i| match i {
                Instr::Compute { node, writes, .. } => {
                    let node = &graph.nodes[node.index()];
                    let shape = graph.shape(node.output.tensor);
                    Some((*writes, &node.op, (shape.rows.len(), shape.cols.len())))
                }
                _ => None,
            })
            .collect();
        let mut largest: BTreeMap<Colour, (u32, u32)> = BTreeMap::new();
        for &(slot, op, shape) in &steps {
            let colour = c.colour_of(slot).unwrap();
            if matches!(op, SubOp::Elementwise(EwKind::Add)) {
                // Written over the colour-zero source.
                assert_eq!(colour, Colour::ZERO);
            } else {
                let held = largest.entry(colour).or_insert(shape);
                if shape.0 * shape.1 > held.0 * held.1 {
                    *held = shape;
                }
            }
        }
        for (&colour, &shape) in &largest {
            assert_eq!(c.shape_of(colour), Some(shape), "{colour:?}");
        }
        // The first `[1, 128]` projection grows the first projection's freed `[1, 64]` colour to
        // its shape; the last `[1, 64]` takes it back, and the last `[1, 128]` the product's.
        let colours: Vec<u32> = steps
            .iter()
            .map(|s| c.colour_of(s.0).unwrap().index())
            .collect();
        assert_eq!(colours, [1, 0, 1, 2, 1, 2]);
        assert_eq!(c.shape_of(Colour(1)), Some((1, 128)));
        assert_eq!(c.shape_of(Colour::ZERO), None);
        let second = c
            .second_colour_of(steps[3].0)
            .expect("the product writes two buffers");
        assert_eq!(c.shape_of(second), None);
    }

    /// A `GateSplit`'s second colour, the gate, has the query's shape `[M, half_cols]`, and is
    /// a colour of its own that no other value takes.
    #[test]
    fn a_gate_splits_second_colour_has_the_querys_shape() {
        fn gate_rule(op: &SubOp) -> ColourRule {
            match op {
                SubOp::GateSplit { .. } => ColourRule::FRESH.reads_across().two_outputs(),
                _ => rule(op),
            }
        }
        let facts = ColourFacts {
            rule: gate_rule,
            colour_zero: SourceBinding::EmbeddedHidden,
        };
        let (m, half) = (4, 128);
        let ops = vec![
            OpDesc::literal(
                SubOp::MatmulTile {
                    n: 2 * half,
                    weight: GemmWeight::DENSE,
                },
                m,
                vec![Ext(0), Ext(1)],
            ),
            op(SubOp::GateSplit { half_cols: half }, m, vec![Op(0)]),
            op(SubOp::GateApply, m, vec![Op(1), Op(1)]),
        ];
        let input = LoweringInput {
            dims: Dims::default(),
            sources: [(m, 64), (64, 2 * half)]
                .iter()
                .map(|&(rows, cols)| SourceShape::lit(rows, cols))
                .collect(),
            result: ops.len() - 1,
            exported: None,
            ops,
        };
        let mut bindings = weights(2);
        bindings[0] = SourceBinding::EmbeddedHidden;
        let graph = lower_region(&input, std::num::NonZeroU32::MAX);
        let tape = lower_dag_to_tape(&ValidatedGraph::new(&graph).expect("a valid fixture"));
        let c = colour_tape(&graph, &tape, &bindings, &FoldFacts::default(), &facts).unwrap();
        let slots: Vec<SlotId> = (tape.instrs().iter())
            .filter_map(|i| match i {
                Instr::Compute { writes, .. } => Some(*writes),
                _ => None,
            })
            .collect();
        let split = slots[1];
        let gate = c
            .second_colour_of(split)
            .expect("the split writes two buffers");
        assert_eq!(c.shape_of(gate), Some((m, half)));
        assert_eq!(c.shape_of(c.colour_of(split).unwrap()), Some((m, half)));
        for &s in &slots {
            assert_ne!(c.colour_of(s), Some(gate), "the gate's colour is its own");
        }
        assert_eq!(c.count().get(), gate.index() + 1, "the gate is minted last");
    }

    #[test]
    fn a_colour_held_by_two_live_values_is_refused() {
        let held = |v: Vec<(usize, usize)>| BTreeMap::from([(Colour(1), v)]);
        assert_eq!(first_overlap(held(vec![(0, 1), (2, 3)])), None);
        assert_eq!(
            first_overlap(held(vec![(2, 5), (0, 2)])),
            Some((Colour(1), (0, 2), (2, 5)))
        );
    }

    /// A routed block over `x = gemm(..)`: logits, top-k, scores, sorted pair rows, one expert
    /// projection, the weighted sum, then a projection of it. `x` is read by the router and the
    /// sort only — off-arena steps both.
    fn moe_block(tail: bool) -> (Vec<(u32, u32)>, Vec<OpDesc>) {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{
            ExpertBundle, ExpertProj, NumExperts, RouterBundle, SharedExpertBound, TopK,
        };
        let nz = |n| std::num::NonZeroU32::new(n).unwrap();
        let (experts, k, bundle) = (
            NumExperts::new(nz(4)),
            TopK::new(nz(2)),
            ExpertBundle::Fused,
        );
        let weight =
            ExpertWeight::mint(crate::lower::test_schemes::uint_grouped(4, 64), 64, 64).unwrap();
        let proj = ExpertProj::Gate;
        let router = RouterBundle::Fused;
        let (sort, combine) = (
            SubOp::ExpertSort { experts, k, bundle },
            SubOp::ExpertCombine {
                hidden: 64,
                shared: SharedExpertBound(None),
            },
        );
        let mut ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(
                SubOp::RouterLogits { experts, router },
                1,
                vec![Op(0), Ext(2)],
            ),
            op(SubOp::RouteArgsort, 1, vec![Op(1)]),
            op(SubOp::RouteTopK { k }, 1, vec![Op(2)]),
            op(SubOp::RouteGatherScores, 1, vec![Op(1), Op(3)]),
            op(sort, 1, vec![Op(0), Op(3)]),
            op(
                SubOp::ExpertMatmul {
                    proj,
                    n: 64,
                    k,
                    weight,
                    bundle,
                },
                1,
                vec![Op(5), Op(5), Ext(2)],
            ),
            op(combine, 1, vec![Op(6), Op(4)]),
        ];
        if tail {
            ops.push(gemm(64, vec![Op(7), Ext(1)]));
        }
        (vec![(1, 64), (64, 64), (1, 1)], ops)
    }

    #[test]
    fn an_off_arena_value_takes_no_colour_and_keeps_what_it_was_computed_from_live() {
        let (src, ops) = moe_block(true);
        let (c, colouring) = coloured(&src, weights(3), ops, no_folds).unwrap();
        assert_eq!(c[1..7], [None; 6]);
        // `x`'s last direct reader is the sort, but the sum reads what the sort carries: without
        // the carrier the sum would take `x`'s colour while the gathered pair rows still view it.
        assert_eq!((c[0], c[7], c[8]), (Some(1), Some(2), Some(1)));
        assert_eq!(colouring.count().get(), 3);
    }

    #[test]
    fn an_off_arena_result_is_refused() {
        let (src, mut ops) = moe_block(false);
        ops.pop();
        let refused = coloured(&src, weights(3), ops, no_folds);
        assert!(matches!(refused, Err(ColourError::OffArenaResult { .. })));
    }

    #[test]
    fn an_arena_step_aliasing_an_off_arena_value_is_refused() {
        let (src, mut ops) = moe_block(false);
        // A view over the pair rows: its buffer would be one the arena never allocated.
        let view = SubOp::Reshape {
            rows: RowScale::Times(std::num::NonZeroU32::new(1).unwrap()),
            cols: 128,
        };
        ops.push(op(view, 1, vec![Op(5)]));
        ops.push(gemm(64, vec![Op(7), Ext(1)]));
        let refused = coloured(&src, weights(3), ops, no_folds);
        assert!(matches!(refused, Err(ColourError::AliasUncoloured { .. })));
    }

    /// A two-output step whose second shape reads an operand the step does not have is refused,
    /// naming the step and the operand, rather than sized `(0, 0)`. The validator never lets such
    /// a graph through, so the tape is built by hand around it: a `VisionRope` (whose second
    /// output is operand 1's shape) given only its operand 0.
    #[test]
    fn a_second_output_reading_a_missing_operand_is_refused() {
        use crate::subtile_tape::{ComputeInputBuild, TapeBuilder};
        fn two_output_rope(op: &SubOp) -> ColourRule {
            match op {
                SubOp::VisionRope => ColourRule::FRESH.reads_across().two_outputs(),
                _ => rule(op),
            }
        }
        let facts = ColourFacts {
            rule: two_output_rope,
            colour_zero: SourceBinding::EmbeddedHidden,
        };
        let input = LoweringInput {
            dims: Dims::default(),
            sources: [(1, 64), (64, 64), (1, 64)]
                .iter()
                .map(|&(rows, cols)| SourceShape::lit(rows, cols))
                .collect(),
            result: 1,
            exported: None,
            ops: vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                op(SubOp::VisionRope, 1, vec![Op(0), Ext(2)]),
            ],
        };
        let mut bindings = weights(3);
        bindings[0] = SourceBinding::EmbeddedHidden;
        let graph = lower_region(&input, std::num::NonZeroU32::MAX);
        let external = |r: &crate::subtile_ir::TensorRegion| ComputeInputBuild::External {
            tensor: r.tensor,
            region: r.region,
            per_layer: Vec::new(),
        };
        let (mm, rope) = (&graph.nodes[0], &graph.nodes[1]);
        let mut b = TapeBuilder::new();
        let slot = b.alloc_slot();
        let product = b.compute_to(
            mm.id,
            slot,
            &[external(&mm.inputs[0]), external(&mm.inputs[1])],
        );
        let slot = b.alloc_slot();
        let _ = b.compute_to(
            rope.id,
            slot,
            &[ComputeInputBuild::Computed(vec![&product])],
        );
        let tape = b.finish();
        let got = colour_tape(&graph, &tape, &bindings, &FoldFacts::default(), &facts);
        let Err(e @ ColourError::MissingOperand { op, operand, .. }) = got else {
            panic!("expected MissingOperand, got {got:?}");
        };
        assert_eq!((op, operand), ("VisionRope", OperandIx(1)));
        let msg = e.to_string();
        assert!(
            msg.contains("VisionRope") && msg.contains("operand 1"),
            "{msg}"
        );
    }
}
