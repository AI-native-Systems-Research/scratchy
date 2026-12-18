// SPDX-License-Identifier: Apache-2.0
//! METAL'S STEP RECORDS, BUILT FROM THE SHARED TAPE.
//!
//! One record per SOURCE OP, read off the UNROLLED tape: a step's operands are the tape's
//! dataflow (the step that wrote the slot, or a graph source), its role is the shared fold pass's
//! (`tape_folding` under `op_abi::METAL_FUSIONS`), and its buffers are the shared colourer's
//! (`tape_colouring` under `op_abi::METAL_COLOUR_FACTS`) projected onto the canonical tiles
//! ([`OpColours`]). The record's command, weight site and hazard signature are metal's opcode
//! lowering: which kernel a step or fold becomes, which slots it binds, which weights it reads.
//!
//! [`assemble`] then lays the records out along a walk of the tape's items — rolled, unrolled or
//! peeled — with the layer loops the shared re-roll found, and [`hazard_fences`] fences the result.
//! [`proves`] is the check that a rolled layout is the unrolled program.

use std::collections::{BTreeMap, HashMap, HashSet};

pub use scratchy_subtile::handoff::ArenaValue;
use scratchy_subtile::handoff::{
    ExpansionId, LoweredDecode, SlotMap, SourceBinding, TileId, WeightKind, WeightSlot,
};
use scratchy_subtile::kv_codec::CodecGuard;
use scratchy_subtile::lower::{ExpertWeight, GemmWeight, InputRef};
use scratchy_subtile::subtile_ir::{
    AttnMask, DraftConvStage, EwKind, ExpertBody, ExpertBundle, ExpertProj, GainConvention,
    RowScale, SubOp, SubtileIR, SubtileId,
};
use scratchy_subtile::subtile_tape::SlotId;
use scratchy_subtile::tape_colouring::{Colour, ColourCount, Residency, TapeColouring};
use scratchy_subtile::tape_folding::{
    ConcatPart, FusedShape, Fusion, ROW_PROGRAM_STEPS, StepOperand, StepRole, TapeFolds,
};
use scratchy_target_metal::from_tape::{StepInput, TapeItem};
use scratchy_target_metal::op_abi::{
    GuardRun, METAL_ELIDABLE, MetalFusion, MoeWrite, metal_colour_rule, metal_guard_gates,
    moe_write, rope_append_weight_site,
};
use scratchy_target_metal::steel_paged::SteelPagedHead;
use scratchy_target_metal::tape::codes::{Codes, CodesFormat};
use scratchy_target_metal::tape::kernel_constants::KeyWindow;
use scratchy_target_metal::tape::lowered::{Fence, PlayLive, RuntimeGate};
use scratchy_target_metal::tape::quantized::QmmN;
use scratchy_target_metal::tape::step::{
    self as st, ArenaSlotIdx as Slot, HiddenSize as W, IntermediateSize as Inter, LayerId,
    MetalStep, MoeRegion, MoeRows, MoeStep, PackedBits as Bits, PackedGroupSize as Gs,
    RowsPerToken as Rows, StepRow, UnaryAct as Act,
};

use crate::canonical::MetalStepFacts;

/// The row of Metal's gemm kernels a weight runs on, at the facts its kernel is built at.
#[derive(Clone, Copy)]
enum GemmRow {
    Dense,
    Packed { group_size: Gs, bits: Bits },
}

/// Why a record could not be built, naming the source op when one is at fault.
#[derive(Debug)]
pub struct StepRefusal {
    op: Option<(usize, &'static str)>,
    why: Refused,
}

/// What about an op (or the canonical) metal's step records cannot express.
#[derive(Debug)]
pub enum Refused {
    NoFirstNorm,
    NoTapeStep,
    NoColour,
    NoTile,
    Uncoloured {
        tile: u32,
        slot: u8,
    },
    Clobbers {
        operand: u8,
        mine: Slot,
        theirs: Slot,
    },
    MissingOperand(u8),
    NotAStep(u8),
    NotASource(u8),
    /// An activation operand bound to a source other than the embedded hidden.
    ForeignActivation(u8),
    PerLayerOperand(u8),
    UnwrittenSlot(u8),
    NoWeight,
    NotAWeight(usize),
    /// A gemm weight stored at a scheme no row of Metal's gemm kernels computes.
    NoGemmRow(scratchy_subtile::lower::Scheme),
    KvBias(String),
    KvBiasFromLayer {
        projection: LayerId,
        rope: LayerId,
    },
    BiasUpstream(&'static str),
    /// A fold member the folds kept (a Mean, Sub, Silu, query rotation or KV encode on its own).
    Escaped,
    /// A Mul whose activation no gated fold absorbed.
    NoGatedFold,
    /// A pre-fused SiluMul; metal folds Silu into Mul itself.
    SplitSiluMul,
    /// A tile-level decomposition (split-K combine, two-phase norm); metal lowers whole ops.
    TileLevel,
    NoFoldedRotate,
    FusionShape,
    OutOfDomain {
        field: &'static str,
        value: u8,
    },
    GainAddSharers {
        tile: u32,
    },
    LoopUnbalanced,
    /// A MoE block missing an op its geometry is read from.
    IncompleteMoeBlock,
    /// An off-arena operand whose producer writes no scratch region.
    NoRegion,
    /// A MoE softmax over a region that holds no scores.
    SoftmaxOver(MoeRegion),
    /// A fused MoE bundle's shared expert, which no DSL subtree declares and metal has no tail for.
    UndeclaredSharedExpert {
        base: String,
    },
    /// An expert bank stored at a scheme no row of Metal's expert kernels computes. The front end
    /// never hands metal one (its call sites state `EXPERT_KERNEL_ROWS`); refused should one arrive.
    NoExpertRow(scratchy_subtile::lower::Scheme),
    /// Every step of the construct may drop its commands or not run, so its fence can land on
    /// none: no step of it runs always, and no two run under complementary guards.
    GroupNeverRuns(ExpansionId),
    /// A KV codec step whose construct holds no KV writer to read its operands off.
    CodecUnanchored,
    /// A sample-rows step whose construct holds no matmul.
    NoSampledMatmul,
    /// The minted token draw: a spliced device kernel metal never mints, so a
    /// metal tape carries no Sample node by construction — one that does is a wiring bug named
    /// here, not a missing lowering to write.
    DeviceSampler,
    /// The float8 KV cache's quantize: metal stores no float8 cache (`MetalKvCodec::of` refuses a
    /// float8 model at build), so a metal tape carries no KvQuantize node by construction — one that
    /// does is a wiring bug named here.
    Fp8KvCache,
    /// A device-side chain mint's cross-step pair — metal's pick never left the host, so
    /// there is no metal lowering to write; a node here is a wiring bug (a chain-minted
    /// graph handed to the metal tape), never a missing kernel.
    ChainedHead,
    /// A collective: metal runs one rank, where tensor parallelism weaves none in, so a node
    /// here is a sharded forward handed to the metal tape — a wiring bug, never a missing kernel.
    Collective,
    /// A per-head matmul whose `cols`-wide input row splits into no `heads` equal parts holding
    /// its `k` dotted lanes each ([`scratchy_target_metal::tape::step::HeadLanes`]).
    HeadLanes {
        k: u32,
        cols: u32,
        heads: u32,
    },
}

impl std::fmt::Display for StepRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.op {
            Some((i, name)) => write!(f, "op {i} ({name}): {:?}", self.why),
            None => write!(f, "{:?}", self.why),
        }
    }
}

fn canonical_refusal(why: Refused) -> StepRefusal {
    StepRefusal { op: None, why }
}

/// The UNROLLED tape by source op: the slot each op's step writes, the node it performs, and its
/// operands resolved to the op that wrote each slot or the source it reads. Every source op has
/// its step.
pub struct UnrolledSteps {
    slot: Vec<SlotId>,
    node: Vec<SubtileId>,
    args: Vec<Vec<InputRef>>,
    op_of: HashMap<SlotId, usize>,
}

impl UnrolledSteps {
    pub fn read(l: &LoweredDecode, unrolled: &[TapeItem]) -> Result<Self, StepRefusal> {
        let n = l.input.ops.len();
        let no = |j: usize, why| StepRefusal {
            op: Some((j, l.input.ops[j].op.name())),
            why,
        };
        let mut at: Vec<Option<(SlotId, SubtileId)>> = vec![None; n];
        let (mut args, mut op_of) = (vec![Vec::new(); n], HashMap::new());
        for item in unrolled {
            let TapeItem::Step(s) = item else { continue };
            let j = s.source_op.0;
            let no = |why| no(j, why);
            let mut a = Vec::with_capacity(s.inputs.len());
            for (k, input) in s.inputs.iter().enumerate() {
                a.push(match input {
                    StepInput::Slot(w) => InputRef::Op(
                        *op_of
                            .get(w)
                            .ok_or_else(|| no(Refused::UnwrittenSlot(k as u8)))?,
                    ),
                    StepInput::Source(t) => InputRef::Ext(t.index()),
                    StepInput::PerLayerSource { .. } => {
                        return Err(no(Refused::PerLayerOperand(k as u8)));
                    }
                });
            }
            op_of.insert(s.writes, j);
            at[j] = Some((s.writes, s.node));
            args[j] = a;
        }
        let at = at
            .into_iter()
            .enumerate()
            .map(|(j, a)| a.ok_or_else(|| no(j, Refused::NoTapeStep)));
        let (slot, node) = at.collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
        Ok(Self {
            slot,
            node,
            args,
            op_of,
        })
    }
}

/// THE COLOUR AUTHORITY: the shared colouring projected onto the canonical `(tile, output)` keys.
///
/// ⛔ RESOLVE EVERY COLOUR THROUGH THIS, NOT BY `SlotId`. Two ops realising one tile share its
/// entry, and the later op's colour stands (the arena sizing reads the same map); the folded
/// `(w + offset)` gain adds are tiles no step writes and take their norm's colour, fill only.
pub struct OpColours {
    arena: SlotMap,
    by_tile: BTreeMap<(u32, u8), u32>,
    count: ColourCount,
    result: Colour,
}

impl OpColours {
    pub fn project(
        l: &LoweredDecode,
        steps: &UnrolledSteps,
        colouring: &TapeColouring,
    ) -> Result<Self, StepRefusal> {
        let no = |i: usize, why| StepRefusal {
            op: Some((i, l.input.ops[i].op.name())),
            why,
        };
        let colour = |i: usize| {
            let c = colouring.colour_of(steps.slot[i]);
            c.map(Colour::index).ok_or_else(|| no(i, Refused::NoColour))
        };
        let mut arena = SlotMap::new();
        for (i, t) in l.op_tiles.iter().enumerate() {
            let Some((tile, out)) = *t else { continue };
            arena.insert_at(TileId(tile), out, colour(i)?);
            if let Some(c2) = colouring.second_colour_of(steps.slot[i]) {
                arena.insert_at(TileId(tile), out + 1, c2.index());
            }
        }
        // ⛔ ASCENDING NORM ORDER, AND SHARERS MUST AGREE. The fill used to walk a `HashMap`, so
        // two norms sharing a gain tile with different colours would have emitted a different
        // stream per process; one order, and a refusal where order would matter.
        let mut gains: Vec<(usize, u32)> = l
            .norm_gain_add_tiles
            .iter()
            .map(|(o, t)| (*o, *t))
            .collect();
        gains.sort_unstable();
        let mut filled: BTreeMap<u32, u32> = BTreeMap::new();
        for (op, tile) in gains {
            let carried = arena
                .entries()
                .any(|((t, s), _)| *t == TileId(tile) && *s == 0);
            if carried && !filled.contains_key(&tile) {
                continue;
            }
            let c = colour(op)?;
            match filled.insert(tile, c) {
                Some(prev) if prev != c => return Err(no(op, Refused::GainAddSharers { tile })),
                _ => arena.insert_at(TileId(tile), 0, c),
            }
        }
        let by_tile = arena.entries().map(|((t, s), c)| ((t.0, *s), *c)).collect();
        Ok(Self {
            arena,
            by_tile,
            count: colouring.count(),
            result: colouring.result(),
        })
    }

    fn at(&self, tile: u32, slot: u8) -> Result<Slot, Refused> {
        let c = self.by_tile.get(&(tile, slot));
        c.map(|c| Slot(*c))
            .ok_or(Refused::Uncoloured { tile, slot })
    }

    /// The colour of op `i`'s output.
    fn of(&self, l: &LoweredDecode, i: usize) -> Result<Slot, Refused> {
        let (tile, out) = l.op_tiles[i].ok_or(Refused::NoTile)?;
        self.at(tile, out)
    }

    /// The colour of a two-output op's second buffer (GateSplit's gate, VisionRope's k).
    fn second(&self, l: &LoweredDecode, i: usize) -> Result<Slot, Refused> {
        let (tile, _) = l.op_tiles[i].ok_or(Refused::NoTile)?;
        self.at(tile, 1)
    }

    pub fn arena(&self) -> &SlotMap {
        &self.arena
    }

    pub fn count(&self) -> ColourCount {
        self.count
    }

    pub fn result(&self) -> Colour {
        self.result
    }

    /// Every row's final hidden state: the vocabulary projection's activation (its sampled rows
    /// put it back), or the result of a forward that ends without one.
    pub fn hidden(&self, l: &LoweredDecode) -> Result<Slot, StepRefusal> {
        match l.input.hidden() {
            Some(j) => {
                let why = |why| StepRefusal {
                    op: Some((j, l.input.ops[j].op.name())),
                    why,
                };
                self.of(l, j).map_err(why)
            }
            None => Ok(Slot(self.result.index())),
        }
    }
}

/// A KV codec step's writer: its layer, class and weight site.
type CodecWriter = (LayerId, AttnMask, Vec<WeightSlot>);

/// Which arena buffers and KV layers a row touches — what the barrier walk fences on.
#[derive(Clone, Debug, Default)]
pub struct HazardSig {
    reads: Vec<Slot>,
    writes: Vec<Slot>,
    kv_w: Option<LayerId>,
    kv_r: Option<LayerId>,
    /// The slots its KV write reads, when narrower than `reads`: a rope append's K and V, not the
    /// Q it rotates beside them. `None`: every slot it reads.
    kv_w_reads: Option<Vec<Slot>>,
    /// It writes a recurrent state its forward outlives (a Gated-DeltaNet or Mamba-2 layer's).
    state_w: bool,
    /// The op scratch (`moe_scratch`) — ONE location, shared by every MoE step and GDN.
    op_scratch: Access,
    /// The KV codec's staging buffer — ONE location, written by every stage, read by a coded
    /// attention.
    codec_staging: Access,
    /// A DFlash2 drafter's context window (`draft_window_store`, `draft_window_load`) — ONE
    /// location, the lanes' windows: written by a commit's store, read by the load after it.
    draft_window: Access,
    /// The construct the row was expanded from: its rows fence as one.
    group: Option<ExpansionId>,
    /// A view or a loop marker: dispatches nothing, fences nothing, and is not bookkept.
    metadata: bool,
    /// It computes the forward's result (the result op's row, or a row of its construct): what a
    /// play of the result alone reads.
    result: bool,
}

/// How a row touches a location, ordered by how much it conflicts with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum Access {
    #[default]
    Untouched,
    Read,
    /// Written (and read).
    Write,
}

/// One source op's record.
#[derive(Clone)]
struct Emission {
    step: MetalStep,
    /// The runtime gate every command of the row runs under.
    gate: Option<RuntimeGate>,
    /// A MoE's step with its routed-expert widths NOT repacked (see [`MoeBits`]).
    raw: Option<MetalStep>,
    sig: HazardSig,
    sites: Vec<WeightSlot>,
    /// The arena operands its step names: what each slot its commands bind holds.
    operands: Vec<RowOperand>,
    /// The DSL weights its op reads ([`Recording::read`]).
    weights: Vec<WeightRead>,
    lm_head: bool,
}

/// An expert projection's record parts: its step, its step at its op's uniform width when the
/// quantization declares the layer's widths (see [`MoeBits`]), the arena slots its rows read, and
/// its weight.
struct ExpertRecord {
    step: st::ExpertMatmul,
    raw: Option<st::ExpertMatmul>,
    reads: Vec<Slot>,
    weight: (WeightKind, usize),
    /// The gain of the norm its rows pass through, when it normalizes them.
    norm: Vec<WeightSlot>,
}

/// Two steps one command runs, `first` then `then`, touching what either touches: `first`'s KV
/// write, `then`'s KV read and group.
fn joined(first: HazardSig, then: HazardSig) -> HazardSig {
    let (r, a) = (first, then);
    HazardSig {
        reads: [r.reads, a.reads].concat(),
        writes: [r.writes, a.writes].concat(),
        kv_w: r.kv_w.or(a.kv_w),
        kv_r: a.kv_r.or(r.kv_r),
        kv_w_reads: r.kv_w_reads.or(a.kv_w_reads),
        state_w: r.state_w || a.state_w,
        op_scratch: r.op_scratch.max(a.op_scratch),
        codec_staging: r.codec_staging.max(a.codec_staging),
        draft_window: r.draft_window.max(a.draft_window),
        group: a.group,
        metadata: false,
        result: r.result || a.result,
    }
}

/// A decode attention running its KV writer's record (`MetalFusion::RopedAttention`): both steps,
/// touching what either touches, the writer's weight sources first.
fn roped_attention(rope: Emission, attention: Emission) -> Emission {
    let sig = joined(rope.sig, attention.sig);
    let step = MetalStep::RopedAttention(Box::new(st::RopedAttention {
        writer: rope.step,
        attention: attention.step,
        writer_sources: rope.sites.len(),
    }));
    Emission {
        step,
        gate: attention.gate,
        raw: None,
        sig,
        sites: [rope.sites, attention.sites].concat(),
        operands: [rope.operands, attention.operands].concat(),
        weights: [rope.weights, attention.weights].concat(),
        lm_head: false,
    }
}

fn em(step: MetalStep, reads: &[Slot], writes: &[Slot], sites: Vec<WeightSlot>) -> Emission {
    let sig = HazardSig {
        reads: reads.to_vec(),
        writes: writes.to_vec(),
        ..HazardSig::default()
    };
    Emission {
        step,
        gate: None,
        raw: None,
        sig,
        sites,
        operands: Vec::new(),
        weights: Vec::new(),
        lm_head: false,
    }
}

/// One concat part's command: its step, what it reads and writes besides the concat's rows, and its
/// weight's site.
struct PartEmission {
    step: st::ConcatPartStep,
    reads: Option<Slot>,
    writes: Vec<Slot>,
    sites: Vec<WeightSlot>,
}

impl PartEmission {
    fn reading(step: st::ConcatPartStep, input: Slot, sites: Vec<WeightSlot>) -> Self {
        Self {
            step,
            reads: Some(input),
            writes: Vec::new(),
            sites,
        }
    }
}

/// Every source op's record, plus the head rows the embedded hidden needs.
pub struct StepRecords {
    head: Vec<Emission>,
    per_op: Vec<Option<Emission>>,
}

/// Everything one canonical's records are built from.
pub struct Recording<'a> {
    pub l: &'a LoweredDecode,
    pub graph: &'a SubtileIR,
    pub steps: &'a UnrolledSteps,
    pub colours: &'a OpColours,
    pub folds: &'a TapeFolds<MetalFusion>,
    pub facts: &'a MetalStepFacts<'a>,
    pub hidden: W,
    /// The canonical's rows: its codec guards' realization.
    pub bucket_m: u32,
    /// The arena operands the op being recorded has named so far: each slot its step reads or
    /// writes, and the value the colouring holds there. Drained into the op's row.
    pub named: std::cell::RefCell<Vec<RowOperand>>,
    /// The DSL weights the op being recorded reads, each with the site that binds it: read off its
    /// own operand's binding (a weight, its scale, or a bundle's tensor), before its site's base or
    /// any lookup of it. Drained into the op's row.
    pub read: std::cell::RefCell<Vec<WeightRead>>,
}

/// A DSL weight (`WeightId`) an op reads, with the site — the weight family — it reads it through.
pub type WeightRead = (WeightSlot, u32);

/// An arena operand of a step row: the slot its command binds, and the value held there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowOperand {
    pub slot: Slot,
    pub value: ArenaValue,
}

impl Recording<'_> {
    /// `slot`, noted as the op being recorded naming tile `tile`'s output `out` there.
    fn named(&self, slot: Slot, tile: u32, out: u8) -> Slot {
        let value = ArenaValue::Tile { tile, out };
        self.named.borrow_mut().push(RowOperand { slot, value });
        slot
    }

    pub fn records(&self) -> Result<StepRecords, StepRefusal> {
        self.alias_invariant()?;
        // A construct fences as one, on its first row: some row of it must always run — one never
        // elided nor guarded, or one of two under complementary guards.
        let mut groups: BTreeMap<ExpansionId, Vec<Option<CodecGuard>>> = BTreeMap::new();
        for (i, e) in self.l.op_expansion.iter().enumerate() {
            if let Some(e) = e {
                let guards = groups.entry(e.id).or_default();
                if !METAL_ELIDABLE.contains(&self.op(i).kind()) {
                    guards.push(e.guard);
                }
            }
        }
        let runs = |g: &[Option<CodecGuard>]| {
            let covered = |n: CodecGuard| g.contains(&Some(n));
            g.iter()
                .any(|x| x.is_none_or(|x| x.negation().is_some_and(covered)))
        };
        if let Some((g, _)) = groups.iter().find(|(_, guards)| !runs(guards)) {
            return Err(canonical_refusal(Refused::GroupNeverRuns(*g)));
        }
        let (head, skip) = self.head()?;
        // Each op's row holds the arena operands its recording named.
        let per_op = (0..self.l.input.ops.len())
            .map(|i| {
                self.named.borrow_mut().clear();
                self.read.borrow_mut().clear();
                let e = self.record(i, skip)?;
                let operands = std::mem::take(&mut *self.named.borrow_mut());
                let weights = std::mem::take(&mut *self.read.borrow_mut());
                Ok(e.map(|e| Emission {
                    operands,
                    weights,
                    ..e
                }))
            })
            .collect::<Result<_, _>>()?;
        Ok(StepRecords { head, per_op })
    }

    /// The op source op `i`'s step performs: its tape node's.
    fn op(&self, i: usize) -> &SubOp {
        &self.graph.nodes[self.steps.node[i].index()].op
    }

    /// The width of the rows source op `i` writes: its output tensor's columns.
    fn width(&self, i: usize) -> st::ActivationWidth {
        st::ActivationWidth::of_cols(self.graph.shape(self.graph.op_output[i]).cols.len())
    }

    /// The rows op `i`'s output holds a token: `k` past a per-head view (`[m·k, w]`), else 1. A
    /// view folding tokens together (the vision merger's `[m / k, w]`) divides the bucket's rows
    /// instead, through the lowering's divisor (its `Reshape` step's).
    fn rows_per_token(&self, i: usize) -> Rows {
        let rows = self.graph.shape(self.graph.op_output[i]).rows.len();
        Rows((rows / self.l.input.ops[i].m.len()).max(1))
    }

    fn no(&self, i: usize, why: Refused) -> StepRefusal {
        StepRefusal {
            op: Some((i, self.op(i).name())),
            why,
        }
    }

    fn arg(&self, i: usize, k: u8) -> Result<InputRef, StepRefusal> {
        let a = self.steps.args[i].get(k as usize).copied();
        a.ok_or_else(|| self.no(i, Refused::MissingOperand(k)))
    }

    /// Operand `k` of `i`, which must be a step's output: the producing source op.
    fn step_arg(&self, i: usize, k: u8) -> Result<usize, StepRefusal> {
        match self.arg(i, k)? {
            InputRef::Op(a) => Ok(a),
            InputRef::Ext(_) => Err(self.no(i, Refused::NotAStep(k))),
        }
    }

    /// Operand `k` of `i`, which must be a graph source.
    fn source_arg(&self, i: usize, k: u8) -> Result<usize, StepRefusal> {
        match self.arg(i, k)? {
            InputRef::Ext(e) => Ok(e),
            InputRef::Op(_) => Err(self.no(i, Refused::NotASource(k))),
        }
    }

    fn colour(&self, i: usize) -> Result<Slot, StepRefusal> {
        let slot = self.colours.of(self.l, i).map_err(|w| self.no(i, w))?;
        Ok(match self.l.op_tiles[i] {
            Some((tile, out)) => self.named(slot, tile, out),
            None => slot,
        })
    }

    fn second(&self, i: usize) -> Result<Slot, StepRefusal> {
        let slot = self.colours.second(self.l, i).map_err(|w| self.no(i, w))?;
        Ok(match self.l.op_tiles[i] {
            Some((tile, _)) => self.named(slot, tile, 1),
            None => slot,
        })
    }

    /// Where `i`'s gain `(w + offset)` add lives, when its gain routes through one.
    fn gain_add(&self, i: usize) -> Result<Option<Slot>, StepRefusal> {
        let tile = self.l.norm_gain_add_tiles.get(&i);
        tile.map(|&t| {
            let slot = self.colours.at(t, 0).map_err(|w| self.no(i, w))?;
            Ok(self.named(slot, t, 0))
        })
        .transpose()
    }

    /// The buffer activation operand `k` of `i` reads: its producer's colour, or colour 0 for
    /// the embedded hidden (N12: no other source is an activation).
    fn read(&self, i: usize, k: u8) -> Result<Slot, StepRefusal> {
        match self.arg(i, k)? {
            InputRef::Op(a) => self.colour(a),
            InputRef::Ext(e) => self.embedded(i, k, e),
        }
    }

    fn embedded(&self, i: usize, k: u8, e: usize) -> Result<Slot, StepRefusal> {
        match self.l.bindings()[e] {
            SourceBinding::EmbeddedHidden => Ok(self.embedded_hidden(e)),
            _ => Err(self.no(i, Refused::ForeignActivation(k))),
        }
    }

    /// Colour 0, noted as holding source `e`, the embedded hidden.
    fn embedded_hidden(&self, e: usize) -> Slot {
        let value = ArenaValue::Source(e as u32);
        self.named.borrow_mut().push(RowOperand {
            slot: Slot(0),
            value,
        });
        Slot(0)
    }

    /// The operand a fold names, read as an activation.
    fn read_operand(&self, i: usize, o: StepOperand) -> Result<Slot, StepRefusal> {
        self.read(self.op_at(i, o.step)?, o.operand.0)
    }

    /// The source a fold's weight operand names.
    fn source_operand(&self, i: usize, o: StepOperand) -> Result<usize, StepRefusal> {
        self.source_arg(self.op_at(i, o.step)?, o.operand.0)
    }

    /// The source op whose step writes `slot`.
    fn op_at(&self, i: usize, slot: SlotId) -> Result<usize, StepRefusal> {
        let j = self.steps.op_of.get(&slot).copied();
        j.ok_or_else(|| self.no(i, Refused::NoTapeStep))
    }

    /// `i`'s first operand bound to a weight.
    fn weight(&self, i: usize) -> Option<usize> {
        self.steps.args[i].iter().find_map(|r| match r {
            InputRef::Ext(e)
                if matches!(
                    self.l.bindings()[*e],
                    SourceBinding::Weight { .. }
                        | SourceBinding::WeightScale { .. }
                        | SourceBinding::BundleTensor { .. }
                ) =>
            {
                Some(*e)
            }
            _ => None,
        })
    }

    /// The row of Metal's gemm kernels that computes matmul `i`'s `weight`: the dense row, or the
    /// MLX-affine one at the weight's code width and group.
    fn gemm_row(&self, i: usize, weight: GemmWeight) -> Result<GemmRow, StepRefusal> {
        let scheme = *weight.scheme();
        if scratchy_tensors::stored::Row::DENSE.accepts(&scheme) {
            return Ok(GemmRow::Dense);
        }
        match CodesFormat::Affine.instantiate(&scheme) {
            Some(codes) => Ok(GemmRow::Packed {
                group_size: codes.group(),
                bits: codes.bits(),
            }),
            None => Err(self.no(i, Refused::NoGemmRow(scheme))),
        }
    }

    /// The codes expert bank `weight` of op `i` is stored at, as the first of Metal's packed-code
    /// families whose row computes its scheme reads them.
    fn expert_codes(&self, i: usize, weight: ExpertWeight) -> Result<Codes, StepRefusal> {
        let scheme = *weight.scheme();
        CodesFormat::first_of(&scheme).ok_or_else(|| self.no(i, Refused::NoExpertRow(scheme)))
    }

    /// How per-head matmul `i`'s `weight` blocks are stored.
    fn head_weight(&self, i: usize, weight: GemmWeight) -> Result<st::HeadWeight, StepRefusal> {
        Ok(match self.gemm_row(i, weight)? {
            GemmRow::Dense => st::HeadWeight::Dense,
            GemmRow::Packed { group_size, bits } => st::HeadWeight::Packed { group_size, bits },
        })
    }

    fn weight_of(&self, i: usize) -> Result<usize, StepRefusal> {
        self.weight(i).ok_or_else(|| self.no(i, Refused::NoWeight))
    }

    /// A weight's layer: its unroll index, else 0.
    fn layer(&self, e: usize) -> LayerId {
        match &self.l.bindings()[e] {
            SourceBinding::Weight { index, .. }
            | SourceBinding::WeightScale { index, .. }
            | SourceBinding::BundleTensor { index, .. } => LayerId(index.map_or(0, |u| u.0 as u32)),
            _ => LayerId(0),
        }
    }

    /// The layer of `i`'s weight, or 0 when it has none.
    fn weight_layer(&self, i: usize) -> LayerId {
        self.weight(i).map_or(LayerId(0), |e| self.layer(e))
    }

    /// A weight's accessor base: its family's at its layer ([`MetalStepFacts::families`], the base
    /// the weights struct names its field by). A `BundleTensor` binding names the BUNDLE — the
    /// tensor inside it resolves by `WeightTensor` at command lowering, so the base is the
    /// bundle's own.
    fn base(&self, i: usize, e: usize) -> Result<String, StepRefusal> {
        match &self.l.bindings()[e] {
            SourceBinding::Weight { id, index }
            | SourceBinding::WeightScale { id, index }
            | SourceBinding::BundleTensor { id, index, .. } => {
                Ok(self.facts.families.base(*id, *index))
            }
            _ => Err(self.no(i, Refused::NotAWeight(e))),
        }
    }

    fn site(&self, i: usize, kind: WeightKind, e: usize) -> Result<Vec<WeightSlot>, StepRefusal> {
        let base = self.read_base(i, kind.clone(), e)?;
        Ok(vec![WeightSlot { kind, base }])
    }

    /// Gemm op `i`'s site for its weight operand `e`, a linear.
    fn gemm_site(&self, i: usize, e: usize) -> Result<Vec<WeightSlot>, StepRefusal> {
        match *self.op(i) {
            SubOp::MatmulTile { .. } | SubOp::HeadMatmul { .. } => {
                self.site(i, WeightKind::Linear, e)
            }
            _ => Err(self.no(i, Refused::FusionShape)),
        }
    }

    /// Weight operand `e`'s base ([`Self::base`]), noted as op `i` reading its DSL weight through a
    /// site of `kind`.
    fn read_base(&self, i: usize, kind: WeightKind, e: usize) -> Result<String, StepRefusal> {
        let base = self.base(i, e)?;
        self.read_through(i, kind, e, &base)?;
        Ok(base)
    }

    /// Note op `i` reading weight operand `e`'s DSL weight through the site `(kind, base)` — a
    /// site of its own base, or one it shares with another weight (a packed pair's).
    fn read_through(
        &self,
        i: usize,
        kind: WeightKind,
        e: usize,
        base: &str,
    ) -> Result<(), StepRefusal> {
        let id = self.weight_id(i, e)?;
        let site = WeightSlot {
            kind,
            base: base.to_string(),
        };
        self.read.borrow_mut().push((site, id));
        Ok(())
    }

    /// The DSL weight weight operand `e` binds — a plain weight, its scale, or one tensor of a
    /// bundle (the bundle's own weight).
    fn weight_id(&self, i: usize, e: usize) -> Result<u32, StepRefusal> {
        match self.l.bindings()[e] {
            SourceBinding::Weight { id, .. }
            | SourceBinding::WeightScale { id, .. }
            | SourceBinding::BundleTensor { id, .. } => Ok(id),
            _ => Err(self.no(i, Refused::NotAWeight(e))),
        }
    }

    /// The rotary table a rope reads: the sliding class's when any operand binds a local cos/sin.
    fn rotary(&self, i: usize) -> WeightSlot {
        let local = self.steps.args[i].iter().any(|r| match r {
            InputRef::Ext(e) => matches!(
                self.l.bindings()[*e],
                SourceBinding::Cos { local: true } | SourceBinding::Sin { local: true }
            ),
            InputRef::Op(_) => false,
        });
        let base = if local { "rotary_local" } else { "rotary" };
        WeightSlot {
            kind: WeightKind::CosSin,
            base: base.to_string(),
        }
    }

    /// The additive offset the KV operand produced by `op` carries into the cache of `layer`,
    /// and — for a bias — the producing projection's accessor, which the writer's weight site
    /// must hold (`op_abi::rope_append_weight_site`).
    fn kv_offset(
        &self,
        i: usize,
        op: usize,
        layer: LayerId,
    ) -> Result<(st::KvOffset, Option<WeightSlot>), StepRefusal> {
        let bias = scratchy_subtile::lower::kv_operand_bias(&self.l.input.ops, op);
        let Some(gemm) = bias.map_err(|e| self.no(i, Refused::KvBias(e)))? else {
            return Ok((st::KvOffset::Centered, None));
        };
        let e = self.weight_of(gemm)?;
        let projection = self.layer(e);
        if projection != layer {
            return Err(self.no(
                i,
                Refused::KvBiasFromLayer {
                    projection,
                    rope: layer,
                },
            ));
        }
        let linear = WeightSlot {
            kind: WeightKind::Linear,
            base: self.read_base(gemm, WeightKind::Linear, e)?,
        };
        Ok((st::KvOffset::LinearBias, Some(linear)))
    }

    /// The ops of the construct op `i` was expanded from.
    fn group(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let g = self.l.op_expansion[i].map(|e| e.id);
        let of = move |j: &usize| g.is_some() && self.l.op_expansion[*j].map(|e| e.id) == g;
        (0..self.l.input.ops.len()).filter(of)
    }

    /// The geometry of the MoE block op `i` is a step of, read off the block's own ops. The up
    /// projection — the one every expert body has — states the expert width and storage.
    fn block(&self, i: usize) -> Result<st::MoeBlock, StepRefusal> {
        let (mut experts, mut k, mut inter, mut hidden) = (None, None, None, None);
        let (mut router, mut bundle, mut input) = (None, None, st::RouterInput::Raw);
        let (mut codes, mut gate, mut up, mut down) = (None, None, None, None);
        let mut router_in = None;
        for j in self.group(i) {
            match *self.op(j) {
                SubOp::RouterNorm { .. } => input = st::RouterInput::PreNormed,
                SubOp::RouterLogits {
                    experts: e,
                    router: r,
                } => {
                    (experts, router) = (Some(st::NumExperts(e.get())), Some(r));
                    router_in = Some(self.operand_width(j, 0)?);
                }
                SubOp::RouteTopK { k: t } => k = Some(st::TopK(t.get())),
                SubOp::ExpertMatmul {
                    proj,
                    n,
                    weight,
                    bundle: b,
                    ..
                } => {
                    let bank = self.expert_codes(j, weight)?;
                    let width = Some(self.expert_matmul(j)?.step.width.bits());
                    match proj {
                        ExpertProj::Gate => gate = width,
                        ExpertProj::Up => {
                            (inter, bundle) = (Some(Inter(n)), Some(b));
                            (codes, up) = (Some(bank), width);
                        }
                        ExpertProj::Down => down = width,
                    }
                }
                SubOp::ExpertCombine { hidden: h, .. } => hidden = Some(W(h)),
                _ => {}
            }
        }
        let no = || self.no(i, Refused::IncompleteMoeBlock);
        Ok(st::MoeBlock {
            experts: experts.ok_or_else(no)?,
            top_k: k.ok_or_else(no)?,
            inter: inter.ok_or_else(no)?,
            hidden: hidden.ok_or_else(no)?,
            router_in: router_in.ok_or_else(no)?,
            router: router.ok_or_else(no)?,
            bundle: bundle.ok_or_else(no)?,
            input,
            quant: st::ExpertQuant {
                codes: codes.ok_or_else(no)?,
                widths: st::ExpertWidths {
                    gate,
                    up: up.ok_or_else(no)?,
                    down: down.ok_or_else(no)?,
                },
            },
        })
    }

    /// The width of op `i`'s operand `k` rows: a step's output, or a source's columns.
    fn operand_width(&self, i: usize, k: u8) -> Result<W, StepRefusal> {
        match self.arg(i, k)? {
            InputRef::Op(a) => Ok(W(self.graph.shape(self.graph.op_output[a]).cols.len())),
            InputRef::Ext(e) => Ok(W(self.l.input.sources[e].cols.len())),
        }
    }

    /// The expert body of the MoE block op `i` is a step of: its activation's.
    fn expert_body(&self, i: usize) -> Result<ExpertBody, StepRefusal> {
        self.group(i)
            .find_map(|j| match *self.op(j) {
                SubOp::ExpertGatedAct { act } => Some(ExpertBody::Gated(act)),
                SubOp::ExpertAct { act } => Some(ExpertBody::Ungated(act)),
                _ => None,
            })
            .ok_or_else(|| self.no(i, Refused::IncompleteMoeBlock))
    }

    /// A KV codec step's writer — the KV writer of `encode`'s construct, `encode` being the
    /// step's `KvEncode` — as the writer's own record states it. Its class is its attention's.
    /// The writer facts of codec step `i`'s packed operand `k`: its writer's, or — read with no
    /// writer of this forward's (a drafter reading its target's coded KV, its prefix source in
    /// place of the encode) — the cache's layer, the class of the attention reading it, a centred
    /// cache, and the rotary site.
    fn codec_operand(&self, i: usize, k: u8) -> Result<CodecWriter, StepRefusal> {
        let e = match self.arg(i, k) {
            Ok(InputRef::Ext(e)) => e,
            _ => return self.codec_writer(i, self.step_arg(i, k)?),
        };
        let no = || self.no(i, Refused::CodecUnanchored);
        let layer = match self.l.bindings()[e] {
            SourceBinding::PrefixK { layer } | SourceBinding::PrefixV { layer } => layer,
            _ => return Err(no()),
        };
        let reads = |od: &scratchy_subtile::lower::OpDesc| {
            od.inputs.len() == 3 && od.inputs[1..].contains(&InputRef::Ext(e))
        };
        let class = (self.l.input.ops.iter())
            .find_map(|od| match od.op {
                SubOp::AttnDecode { mask, .. } if reads(od) => Some(mask),
                _ => None,
            })
            .ok_or_else(no)?;
        let layer = LayerId(layer as u32);
        Ok((layer, class, vec![self.rotary(i)]))
    }

    fn codec_writer(&self, i: usize, encode: usize) -> Result<CodecWriter, StepRefusal> {
        let rope = |j: &usize| {
            matches!(
                self.op(*j),
                SubOp::RopeAppend { .. } | SubOp::KvAppend { .. }
            )
        };
        let no = || self.no(i, Refused::CodecUnanchored);
        let w = self.group(encode).find(rope).ok_or_else(no)?;
        // The writer's command — its last fold's — whether it runs it or the attention does.
        let f = self
            .folds
            .driven(self.steps.slot[w])
            .last()
            .ok_or_else(no)?;
        let e = self.fused(w, f)?;
        let (layer, class) = match e.step {
            MetalStep::RopeAppend(.., l, c, _, _, _)
            | MetalStep::RopeAppendNormed(.., l, c, _)
            | MetalStep::KvAppend(_, _, l, c, _, _) => (l, c),
            _ => return Err(no()),
        };
        Ok((layer, class, e.sites))
    }

    /// The scratch region the off-arena value op `j` writes (`op_abi::moe_write`).
    fn region(&self, j: usize) -> Result<MoeRegion, StepRefusal> {
        match moe_write(self.op(j)) {
            Some(MoeWrite::Region(r)) => Ok(r),
            Some(MoeWrite::OverOperand(k)) => self.region(self.step_arg(j, k.0)?),
            Some(MoeWrite::Arena) | None => Err(self.no(j, Refused::NoRegion)),
        }
    }

    /// The RMSNorm op `i` folded in as its operand `k` (`FusedShape::NormedMatvec`): the norm's
    /// own input, the norm, and its gain's site.
    fn folded_norm(
        &self,
        i: usize,
        k: u8,
    ) -> Result<Option<(Slot, st::RowNorm, Vec<WeightSlot>)>, StepRefusal> {
        let InputRef::Op(a) = self.arg(i, k)? else {
            return Ok(None);
        };
        let norm = FusedShape::NormedMatvec {
            norm: self.steps.slot[a],
        };
        let driven = self.folds.driven(self.steps.slot[i]);
        let SubOp::RmsNorm { eps, gain } = *self.op(a) else {
            return Ok(None);
        };
        if !driven.iter().any(|f| f.shape == norm) {
            return Ok(None);
        }
        let rows = st::RowNorm {
            layer: self.weight_layer(a),
            eps: st::Eps(eps),
            offset: offset(gain),
        };
        let site = self.site(a, WeightKind::RmsNorm, self.weight_of(a)?)?;
        Ok(Some((self.read(a, 0)?, rows, site)))
    }

    /// Where MoE op `i`'s operand `k` rows are, the arena slots that reads, and the gain site of
    /// the norm it applies to them: the token rows (through the expert sort, which a gathered bake
    /// elides — its readers bind what it views), the rows of a norm it folded in, which it
    /// normalizes as it loads them, or a scratch region.
    fn moe_rows(
        &self,
        i: usize,
        k: u8,
    ) -> Result<(MoeRows, Vec<Slot>, Vec<WeightSlot>), StepRefusal> {
        if let Some((s, norm, site)) = self.folded_norm(i, k)? {
            return Ok((MoeRows::Normed(s, norm), vec![s], site));
        }
        let a = match self.arg(i, k)? {
            InputRef::Op(a) if metal_colour_rule(self.op(a)).residency == Residency::OffArena => a,
            _ => {
                let s = self.read(i, k)?;
                return Ok((MoeRows::Tokens(s), vec![s], Vec::new()));
            }
        };
        match self.region(a)? {
            MoeRegion::SortedRows => self.moe_rows(a, 0),
            r => Ok((MoeRows::Scratch(r), Vec::new(), Vec::new())),
        }
    }

    /// Expert projection op `j`'s record parts.
    fn expert_matmul(&self, j: usize) -> Result<ExpertRecord, StepRefusal> {
        let SubOp::ExpertMatmul {
            proj,
            weight,
            bundle,
            ..
        } = *self.op(j)
        else {
            return Err(self.no(j, Refused::FusionShape));
        };
        let codes = self.expert_codes(j, weight)?;
        let ((rows, reads, norm), e) = (self.moe_rows(j, 0)?, self.source_arg(j, 2)?);
        let (group_size, op_bits) = (codes.group(), codes.bits());
        let layer = self.layer(e);
        let at = |width| st::ExpertMatmul {
            rows,
            layer,
            proj,
            group_size,
            width,
        };
        let raw = at(st::ExpertWidth::OpUniform(op_bits));
        // A shared-fused projection's own width, as the quantization declares it per layer.
        let declared = match bundle {
            ExpertBundle::SharedFused => self.facts.moe_expert_bits,
            ExpertBundle::SwitchGlu | ExpertBundle::Fused | ExpertBundle::GptOss => None,
        };
        let step = match declared {
            None => raw,
            Some(w) => {
                let widths = w(self.weight_id(j, e)?, layer, self.expert_body(j)?);
                let own = match proj {
                    ExpertProj::Gate => widths[0],
                    ExpertProj::Up => widths[1],
                    ExpertProj::Down => widths[2],
                };
                at(st::ExpertWidth::Declared(own.unwrap_or(op_bits)))
            }
        };
        Ok(ExpertRecord {
            step,
            raw: declared.map(|_| raw),
            reads,
            weight: (bundle.weight_kind(), e),
            norm,
        })
    }

    /// Single-owner rule: a DSL-declared `<base>.shared_expert` subtree owns the shared expert of
    /// combine op `i`'s block; metal has no fused tail for one it does not.
    fn shared_expert_owned(&self, i: usize) -> Result<(), StepRefusal> {
        let SubOp::ExpertCombine { shared, .. } = *self.op(i) else {
            return Err(self.no(i, Refused::FusionShape));
        };
        if shared.0.is_some() {
            let bank = self
                .group(i)
                .find(|j| matches!(self.op(*j), SubOp::ExpertMatmul { .. }));
            let bank = bank.ok_or_else(|| self.no(i, Refused::IncompleteMoeBlock))?;
            let e = self.source_arg(bank, 2)?;
            if !self
                .facts
                .shared_expert_banks
                .contains(&self.weight_id(bank, e)?)
            {
                let base = self.base(bank, e)?;
                return Err(self.no(i, Refused::UndeclaredSharedExpert { base }));
            }
        }
        Ok(())
    }

    /// A MoE step's record: the block's step, its arena reads and writes, and its weight.
    fn moe(
        &self,
        i: usize,
        step: MoeStep,
        reads: &[Slot],
        writes: &[Slot],
        weight: Option<(WeightKind, usize)>,
    ) -> Result<Emission, StepRefusal> {
        let site = match weight {
            Some((kind, e)) => self.site(i, kind, e)?,
            None => Vec::new(),
        };
        self.moe_site(i, step, reads, writes, site)
    }

    /// [`Self::moe`] with an explicit weight site — a step that reads more than one weight of
    /// one bundle (the route command's correction bias and per-expert scale).
    fn moe_site(
        &self,
        i: usize,
        step: MoeStep,
        reads: &[Slot],
        writes: &[Slot],
        site: Vec<WeightSlot>,
    ) -> Result<Emission, StepRefusal> {
        let mut e = em(MetalStep::Moe(self.block(i)?, step), reads, writes, site);
        e.sig.op_scratch = match moe_write(self.op(i)) {
            Some(MoeWrite::Arena) => Access::Read,
            _ => Access::Write,
        };
        Ok(e)
    }

    /// THE declared-alias invariant, checked once against the real colouring. `metal_colour_rule`
    /// says which operand a kernel writes over; the colourer must have given that operand and the
    /// op ONE buffer, or the kernel clobbers a buffer another op still owns — garbage tokens far
    /// from the cause (the failure that once cost a vocab-sized slot on gemma-class logits).
    fn alias_invariant(&self) -> Result<(), StepRefusal> {
        for i in 0..self.l.input.ops.len() {
            let Some(k) = metal_colour_rule(self.op(i)).in_place_operand() else {
                continue;
            };
            let (Some(InputRef::Op(src)), Ok(mine)) = (
                self.steps.args[i].get(k.index()).copied(),
                self.colours.of(self.l, i),
            ) else {
                continue;
            };
            if let Ok(theirs) = self.colours.of(self.l, src)
                && mine != theirs
            {
                let operand = k.0;
                return Err(self.no(
                    i,
                    Refused::Clobbers {
                        operand,
                        mine,
                        theirs,
                    },
                ));
            }
        }
        Ok(())
    }

    /// The head: the embedded hidden becomes the embed rows (and granite's embed multiplier,
    /// which sits between the embed and the splice). Returns the rows and the op they absorbed.
    fn head(&self) -> Result<(Vec<Emission>, Option<usize>), StepRefusal> {
        let ops = 0..self.l.input.ops.len();
        let norm = |i: usize| matches!(self.op(i), SubOp::RmsNorm { .. });
        if !ops.clone().any(norm) {
            return Err(canonical_refusal(Refused::NoFirstNorm));
        }
        let Some(e) = self.l.embed_row().map(|r| r.index()) else {
            return Ok((Vec::new(), None));
        };
        // Each head row's arena operands, as it names them.
        let row = |e: Emission| Emission {
            operands: std::mem::take(&mut *self.named.borrow_mut()),
            weights: std::mem::take(&mut *self.read.borrow_mut()),
            ..e
        };
        self.named.borrow_mut().clear();
        self.read.borrow_mut().clear();
        let zero = self.embedded_hidden(e);
        let base = self.facts.embed_base.to_string();
        // The embedding table's rows: a drafter reading its target's table writes its target's.
        let width = st::ActivationWidth::of_cols(self.l.input.sources[e].cols.len());
        let embed = match self.facts.embed_quant {
            Some((gs, bits)) => MetalStep::PackedEmbed(zero, gs, bits, width),
            None => MetalStep::Embed(zero, width),
        };
        let kind = WeightKind::Embedding;
        let mut rows = vec![row(em(
            embed,
            &[],
            &[zero],
            vec![WeightSlot { kind, base }],
        ))];
        let mut skip = None;
        if let Some(i0) = ops.clone().find(|i| !norm(*i))
            && let SubOp::ScalarMul { scale } = *self.op(i0)
            && matches!(self.steps.args[i0].first(), Some(InputRef::Ext(_)))
        {
            skip = Some(i0);
            // An identity multiply emits nothing.
            if scale != 1.0 {
                let (zero, out) = (self.embedded_hidden(e), self.colour(i0)?);
                let step = MetalStep::ScalarMul(zero, out, st::Scale(scale), self.width(i0));
                rows.push(row(em(step, &[zero], &[out], Vec::new())));
            }
        }
        let zero = self.embedded_hidden(e);
        rows.push(row(em(
            MetalStep::SpliceMmEmbeds(zero),
            &[zero],
            &[zero],
            Vec::new(),
        )));
        Ok((rows, skip))
    }

    /// Source op `i`'s record: nothing when a fold computes it elsewhere or it is elided.
    fn record(&self, i: usize, head: Option<usize>) -> Result<Option<Emission>, StepRefusal> {
        let mut e = match self.folds.role(self.steps.slot[i]) {
            StepRole::Absorbed { .. } | StepRole::Epilogue { .. } => None,
            _ if head == Some(i) => None,
            StepRole::Drives(f) => Some(self.fused(i, f)?),
            StepRole::Kept => self.kept(i)?,
        };
        if let Some(e) = &mut e {
            e.lm_head = self.lm_head(i);
            e.sig.result = self.result(i);
            if let Some(x) = self.l.op_expansion[i] {
                e.sig.group = Some(x.id);
                match x.guard.map(|g| metal_guard_gates(self.bucket_m).gate(g)) {
                    None => {}
                    Some(GuardRun::Gated(gate)) => e.gate = gate,
                    Some(GuardRun::Dropped) => return Ok(None),
                }
            }
        }
        Ok(e)
    }

    /// Whether op `i`'s row computes the forward's result: the result op's own row, the fold
    /// writing the result when it is that fold's epilogue, or a row of the result's construct.
    fn result(&self, i: usize) -> bool {
        let r = self.l.input.result;
        let writes_it = match self.folds.role(self.steps.slot[r]) {
            StepRole::Epilogue { of } => self.steps.slot[i] == of,
            _ => i == r,
        };
        let id = |j: usize| self.l.op_expansion[j].map(|e| e.id);
        writes_it || (id(r).is_some() && id(i) == id(r))
    }

    /// The lm_head half: the forward's result matmul, and the sampled rows around it (the
    /// result's construct).
    fn lm_head(&self, i: usize) -> bool {
        let r = self.l.input.result;
        let id = |j: usize| self.l.op_expansion[j].map(|e| e.id);
        (i == r && matches!(self.op(i), SubOp::MatmulTile { .. }))
            || (id(r).is_some() && id(i) == id(r))
    }

    /// A fold's command: the kernel the fold names, over the steps its shape names.
    fn fused(&self, i: usize, f: &Fusion<MetalFusion>) -> Result<Emission, StepRefusal> {
        use FusedShape as Sh;
        use MetalFusion as F;
        match (f.kernel, f.shape) {
            (F::RopeAppend, Sh::Sibling { sibling }) => self.rope(i, self.op_at(i, sibling)?),
            (
                F::RopeAppendNormed,
                Sh::NormedRope {
                    q,
                    k,
                    v,
                    q_gain,
                    k_gain,
                },
            ) => {
                let (layer, class) = self.rope_fields(i)?;
                let [q, k, v] = [
                    self.colour(self.op_at(i, q)?)?,
                    self.colour(self.op_at(i, k)?)?,
                    self.colour(self.op_at(i, v)?)?,
                ];
                let mut sites = Vec::new();
                for g in [q_gain, k_gain].into_iter().flatten() {
                    let e = self.source_operand(i, g)?;
                    sites.push(WeightSlot {
                        kind: WeightKind::RmsNorm,
                        base: self.read_base(i, WeightKind::RmsNorm, e)?,
                    });
                }
                sites.push(self.rotary(i));
                let pool = st::KvWrite::Pool;
                let step = MetalStep::RopeAppendNormed(q, k, v, q, k, v, layer, class, pool);
                let mut e = em(step, &[q, k, v], &[q, k, v], sites);
                e.sig.kv_w = Some(layer);
                e.sig.kv_w_reads = Some(vec![k, v]);
                Ok(e)
            }
            (F::MeanSubRmsNorm | F::MeanSubRmsNormBiasAdd, Sh::CentredNorm { sub, bias, .. }) => {
                let out = self.colour(i)?;
                // The Sub's x operand: the pre-centring value (the embedded hidden at layer 0).
                let input = self.read(self.op_at(i, sub)?, 0)?;
                let layer = self.weight_layer(i);
                let e = self.weight_of(i)?;
                match (f.kernel, bias) {
                    // The bias-carrying LayerNorm accessor (vision); the bias rides its bundle, and
                    // the command writes the BiasAdd's buffer.
                    (F::MeanSubRmsNormBiasAdd, Some(b)) => {
                        let out = self.colour(self.op_at(i, b)?)?;
                        let step =
                            MetalStep::MeanSubRmsNormBiasAdd(input, out, layer, self.width(i));
                        Ok(em(
                            step,
                            &[input],
                            &[out],
                            self.site(i, WeightKind::LayerNorm, e)?,
                        ))
                    }
                    // The gain is an `RmsNorm` source like every other norm's.
                    (F::MeanSubRmsNorm, None) => {
                        let step = MetalStep::MeanSubRmsNorm(input, out, layer, self.width(i));
                        Ok(em(
                            step,
                            &[input],
                            &[out],
                            self.site(i, WeightKind::RmsNorm, e)?,
                        ))
                    }
                    _ => Err(self.no(i, Refused::FusionShape)),
                }
            }
            // `residual += delta; delta = rmsnorm(residual)`: the residual accumulates in place at
            // arg1, the normed value lands over arg0.
            (F::FusedAddRmsNorm, Sh::ResidualNorm { add }) => {
                let out = self.colour(i)?;
                let add = self.op_at(i, add)?;
                let x = self.colour(self.step_arg(add, 0)?)?;
                let res = self.read(add, 1)?;
                let layer = self.weight_layer(i);
                let step = match *self.op(i) {
                    SubOp::RmsNorm {
                        gain: g @ GainConvention::OnePlusScale,
                        ..
                    } => MetalStep::FusedAddRmsNormWithOffset(x, res, layer, offset(g)),
                    _ => MetalStep::FusedAddRmsNorm(x, res, layer, self.hidden, Rows(1)),
                };
                let site = self.site(i, WeightKind::RmsNorm, self.weight_of(i)?)?;
                let writes: Vec<Slot> = [res, out].into_iter().chain(self.gain_add(i)?).collect();
                Ok(em(step, &[x, res], &writes, site))
            }
            (
                F::SiluMul | F::GeluMul | F::FusedGateUpSiluMul | F::FusedGateUpGeluMul,
                Sh::Gated { .. },
            ) => self.gated(i, f.kernel),
            // `out = (rmsnorm(delta) + residual) * layer_scalar`.
            (
                F::NormAddScalarMul,
                Sh::NormAddScale {
                    delta,
                    residual,
                    gain,
                    scale,
                    ..
                },
            ) => {
                let out = self.colour(i)?;
                let delta = self.colour(self.op_at(i, delta)?)?;
                let res = self.read_operand(i, residual)?;
                let (gain, scale) = (
                    self.source_operand(i, gain)?,
                    self.source_operand(i, scale)?,
                );
                let step =
                    MetalStep::NormAddScalarMul(delta, res, out, self.layer(scale), self.hidden);
                let norm = |e| self.site(i, WeightKind::RmsNorm, e);
                let sites = [norm(gain)?, norm(scale)?].concat();
                Ok(em(step, &[delta, res], &[res, out], sites))
            }
            // `out = rmsnorm(delta) + residual`, the norm's own epsilon and gain convention.
            (
                F::NormAdd,
                Sh::NormAdd {
                    norm,
                    delta,
                    residual,
                    gain,
                },
            ) => {
                let nrm = self.op_at(i, norm)?;
                let SubOp::RmsNorm { eps, gain: g } = *self.op(nrm) else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                let (out, x, res) = (
                    self.colour(i)?,
                    self.read_operand(i, delta)?,
                    self.read_operand(i, residual)?,
                );
                let e = self.source_operand(i, gain)?;
                let rows = st::RowNorm {
                    layer: self.layer(e),
                    eps: st::Eps(eps),
                    offset: offset(g),
                };
                let step = MetalStep::NormAdd(x, res, out, rows, self.hidden);
                let site = self.site(i, WeightKind::RmsNorm, e)?;
                Ok(em(step, &[x, res], &[out], site))
            }
            // The gate and up projections and `act(gate) * up`: the up reads the gate's rows and
            // layer, at the gate's group size.
            (F::MoeGateUpAct, Sh::ExpertGated { gate, up }) => {
                let SubOp::ExpertGatedAct { act } = *self.op(i) else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                let g = self.expert_matmul(self.op_at(i, gate)?)?;
                let u = self.expert_matmul(self.op_at(i, up)?)?;
                let shared = |x: &st::ExpertMatmul| (x.rows, x.layer, x.group_size);
                if shared(&g.step) != shared(&u.step) {
                    return Err(self.no(i, Refused::FusionShape));
                }
                let (routing, router) = self.routing(i)?;
                let step = MoeStep::GateUpAct(g.step, u.step.width, act, routing);
                let mut e = self.moe(i, step, &g.reads, &[], Some(g.weight))?;
                e.sites.extend(router);
                e.sites.extend(g.norm);
                if g.raw.is_some() || u.raw.is_some() {
                    let (gr, ur) = (g.raw.unwrap_or(g.step), u.raw.unwrap_or(u.step));
                    let raw = MoeStep::GateUpAct(gr, ur.width, act, routing);
                    e.raw = Some(MetalStep::Moe(self.block(i)?, raw));
                }
                Ok(e)
            }
            // An ungated expert's one in-projection and its activation.
            (F::MoeUpAct, Sh::ExpertUngated { up }) => {
                let SubOp::ExpertAct { act } = *self.op(i) else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                let u = self.expert_matmul(self.op_at(i, up)?)?;
                let (routing, router) = self.routing(i)?;
                let step = MoeStep::UpAct(u.step, act, routing);
                let mut e = self.moe(i, step, &u.reads, &[], Some(u.weight))?;
                e.sites.extend(router);
                e.sites.extend(u.norm);
                if let Some(raw) = u.raw {
                    let raw = MoeStep::UpAct(raw, act, routing);
                    e.raw = Some(MetalStep::Moe(self.block(i)?, raw));
                }
                Ok(e)
            }
            // The down projection, its unsort and the combine into the combine's buffer. The
            // command writes the down rows into the op scratch before it combines them.
            (F::MoeDownCombine, Sh::ExpertCombined { down, .. }) => {
                self.shared_expert_owned(i)?;
                let d = self.expert_matmul(self.op_at(i, down)?)?;
                let out = self.colour(i)?;
                let step = MoeStep::DownCombine(d.step, out, st::CombineEnds::default());
                let mut e = self.moe(i, step, &d.reads, &[out], Some(d.weight))?;
                e.sig.op_scratch = Access::Write;
                if let Some(raw) = d.raw {
                    let raw = MoeStep::DownCombine(raw, out, st::CombineEnds::default());
                    e.raw = Some(MetalStep::Moe(self.block(i)?, raw));
                }
                Ok(e)
            }
            // A gated command routing each of its tokens itself: the expert fold it extends.
            (F::MoeRouted, Sh::Routed { .. }) => {
                let driven = self.folds.driven(self.steps.slot[i]);
                let expert = driven.iter().rev().find(|f| f.kernel != F::MoeRouted);
                self.fused(i, expert.ok_or_else(|| self.no(i, Refused::FusionShape))?)
            }
            // The routing, as the program its folded steps spell.
            (F::MoeRoute, Sh::Route { .. }) => {
                let (program, weights) = self.route_program(i, f.shape)?;
                let site = weights
                    .iter()
                    .map(|&(ref kind, e)| self.site(i, kind.clone(), e))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .flatten()
                    .collect();
                self.moe_site(i, MoeStep::Route(program), &[], &[], site)
            }
            (F::NormedQmv | F::NormedRouter, Sh::NormedMatvec { .. })
            | (F::QmvEpilogue, Sh::MatvecEpilogue { .. }) => {
                let kept = self.kept(i)?;
                kept.ok_or_else(|| self.no(i, Refused::FusionShape))
            }
            (F::RowProgram, Sh::RowProgram { steps }) => self.row_program(i, &steps),
            (F::ConcatParts, Sh::ConcatParts { parts }) => self.concat_parts(i, parts),
            // The attention's own record, running its writer's — the writer's last fold's.
            (F::RopedAttention, Sh::RopedAttention { writer }) => {
                let w = self.op_at(i, writer)?;
                let shape = || self.no(i, Refused::FusionShape);
                let last = self.folds.driven(writer).last().ok_or_else(shape)?;
                let rope = self.fused(w, last)?;
                let attention = self.kept(i)?.ok_or_else(shape)?;
                Ok(roped_attention(rope, attention))
            }
            // The key-window attention's decompressed own rows: its attention over the prefix and
            // its output matmul, then the step's own rows' queries, keys and values (through the
            // query embedding's weight and the output matmul's) and their attention, at the rows of
            // Metal's tables the fold took it at. It reads the query embedding's input beside its
            // operands, and its writer's key rows and its values (its operands 3 and 4).
            (
                F::DecompressedOwnRows,
                Sh::DecompressedOwnRows {
                    query,
                    embed,
                    unembed,
                    widths,
                    taken,
                },
            ) => {
                let shape = || self.no(i, Refused::FusionShape);
                let (q_op, e, u) = (
                    self.op_at(i, query)?,
                    self.op_at(i, embed)?,
                    self.op_at(i, unembed)?,
                );
                let attention = self.kept(i)?.ok_or_else(shape)?;
                let output = self.kept(u)?.ok_or_else(shape)?;
                let (
                    MetalStep::KeyWindowAttention(q, attended, layer, window),
                    MetalStep::HeadMatmul(om),
                ) = (attention.step, output.step)
                else {
                    return Err(shape());
                };
                let query = self.colour(q_op)?;
                let ew = self.weight_of(e)?;
                let embed_site = self.gemm_site(e, ew)?;
                let step = MetalStep::DecompressedOwnRows(Box::new(st::DecompressedOwnRows {
                    q,
                    attended,
                    layer,
                    window,
                    query,
                    key_rows: self.read(i, 3)?,
                    widths,
                    output: st::OwnRowsOutput {
                        input: om.input,
                        output: om.output,
                        layer: om.layer,
                        heads: om.heads,
                        lanes: om.lanes,
                        n: om.n,
                    },
                    values: QmmN::at(taken.values),
                    keys: QmmN::at(taken.keys),
                    head: SteelPagedHead::at(taken.head),
                    embed: self.layer(ew),
                }));
                let group = attention.sig.group;
                let mut sig = joined(attention.sig, output.sig);
                sig.group = group;
                // It rotates each head's rot window of the query in place, the query's last use.
                sig.reads.push(query);
                sig.writes.push(query);
                // Its own rows' queries, keys, values and log-sum-exps pass through the op scratch.
                sig.op_scratch = Access::Write;
                Ok(Emission {
                    step,
                    gate: attention.gate,
                    raw: None,
                    sig,
                    sites: [output.sites, embed_site].concat(),
                    operands: [attention.operands, output.operands].concat(),
                    weights: [attention.weights, output.weights].concat(),
                    lm_head: false,
                })
            }
            // The combine's command — its expert fold's — computing the shared expert's gated rows
            // and the residual add as it stores each row, into the chain's last buffer.
            (
                F::CombineEpilogue,
                Sh::MatvecEpilogue {
                    gate_scale, add, ..
                },
            ) => {
                let shape = || self.no(i, Refused::FusionShape);
                let driven = self.folds.driven(self.steps.slot[i]);
                let base = driven.len().checked_sub(2).map(|b| &driven[b]);
                let mut e = self.fused(i, base.ok_or_else(shape)?)?;
                let mut ends = st::CombineEnds::default();
                let mut reads = Vec::new();
                if let Some((_, [shared, g])) = gate_scale {
                    let pair = (self.read_operand(i, shared)?, self.read_operand(i, g)?);
                    reads.extend([pair.0, pair.1]);
                    ends.gate_scale = Some(pair);
                }
                if let Some((_, residual)) = add {
                    reads.push(self.read_operand(i, residual)?);
                    ends.residual = true;
                }
                let last = add.map(|(a, _)| a).or(gate_scale.map(|(c, _)| c));
                let out = self.colour(self.op_at(i, last.ok_or_else(shape)?)?)?;
                let with = |step: &MetalStep| match step {
                    MetalStep::Moe(b, MoeStep::DownCombine(d, _, _)) => {
                        Ok(MetalStep::Moe(*b, MoeStep::DownCombine(*d, out, ends)))
                    }
                    _ => Err(shape()),
                };
                e.step = with(&e.step)?;
                e.raw = e.raw.as_ref().map(with).transpose()?;
                e.sig.reads.extend(reads);
                e.sig.writes = vec![out];
                Ok(e)
            }
            // The writer's command — its earlier fold's, else its own — writing the packed store too.
            (F::KvEncoded, Sh::Encoded { .. }) => {
                let driven = self.folds.driven(self.steps.slot[i]);
                let mut e = match driven.len().checked_sub(2).map(|b| &driven[b]) {
                    Some(base) => self.fused(i, base)?,
                    None => self
                        .kept(i)?
                        .ok_or_else(|| self.no(i, Refused::FusionShape))?,
                };
                let packed = st::KvWrite::PoolAndPacked;
                e.step = match e.step {
                    MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, c, o, _, r) => {
                        MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, c, o, packed, r)
                    }
                    MetalStep::RopeAppendNormed(q, k, v, qo, ko, vo, l, c, _) => {
                        MetalStep::RopeAppendNormed(q, k, v, qo, ko, vo, l, c, packed)
                    }
                    MetalStep::KvAppend(k, v, l, c, o, _) => {
                        MetalStep::KvAppend(k, v, l, c, o, packed)
                    }
                    _ => return Err(self.no(i, Refused::FusionShape)),
                };
                Ok(e)
            }
            _ => Err(self.no(i, Refused::FusionShape)),
        }
    }

    /// The routing program top-k step `i`'s route fold `route` spells, with the router weights it
    /// reads — the per-expert scale's bundle and, on a sigmoid pre, the F32 correction bias's.
    fn route_program(
        &self,
        i: usize,
        route: FusedShape,
    ) -> Result<(st::RouteProgram, Vec<(WeightKind, usize)>), StepRefusal> {
        let FusedShape::Route {
            pre,
            tail: [scale, post, expert_scale, post_scale],
            ..
        } = route
        else {
            return Err(self.no(i, Refused::FusionShape));
        };
        let op = |s| -> Result<(usize, &SubOp), StepRefusal> {
            let j = self.op_at(i, s)?;
            Ok((j, self.op(j)))
        };
        let mut weights = Vec::new();
        // The pre's kind, with the layer whose router bundle holds the F32 correction bias.
        let pre = match pre.map(op).transpose()? {
            None => st::RoutePre::None,
            Some((_, SubOp::RouteSoftmax)) => st::RoutePre::Softmax,
            Some((j, &SubOp::RouteSigmoidBias { router })) => {
                let e = self.source_arg(j, 1)?;
                weights.push((router.weight_kind(), e));
                st::RoutePre::SigmoidBias(self.layer(e))
            }
            Some((j, &SubOp::RouteBias { router })) => {
                let e = self.source_arg(j, 1)?;
                weights.push((router.weight_kind(), e));
                st::RoutePre::Bias(self.layer(e))
            }
            Some(_) => return Err(self.no(i, Refused::FusionShape)),
        };
        let scale_of = |s: Option<SlotId>| match s.map(op).transpose()? {
            None => Ok(None),
            Some((_, &SubOp::RouteScale { scale })) => Ok(Some(st::Scale(scale))),
            Some(_) => Err(self.no(i, Refused::FusionShape)),
        };
        let (scale, post_scale) = (scale_of(scale)?, scale_of(post_scale)?);
        let post = match post.map(op).transpose()? {
            None => st::RoutePost::None,
            Some((_, SubOp::RouteSoftmax)) => st::RoutePost::Softmax,
            Some((_, SubOp::RouteRenorm)) => st::RoutePost::Renorm,
            Some(_) => return Err(self.no(i, Refused::FusionShape)),
        };
        let expert_scale = match expert_scale.map(op).transpose()? {
            None => None,
            Some((j, &SubOp::RouteExpertScale { router })) => {
                let e = self.source_arg(j, 2)?;
                weights.push((router.weight_kind(), e));
                Some(self.layer(e))
            }
            Some(_) => return Err(self.no(i, Refused::FusionShape)),
        };
        let program = st::RouteProgram {
            pre,
            scale,
            post,
            expert_scale,
            post_scale,
        };
        Ok((program, weights))
    }

    /// The routing expert command `i` computes itself (`MetalFusion::MoeRouted`), if it does, with
    /// the site of the router weight it reads.
    fn routing(
        &self,
        i: usize,
    ) -> Result<(Option<st::RouteProgram>, Vec<WeightSlot>), StepRefusal> {
        let driven = self.folds.driven(self.steps.slot[i]);
        let Some(top_k) = driven.iter().find_map(|f| match f.shape {
            FusedShape::Routed { top_k } => Some(top_k),
            _ => None,
        }) else {
            return Ok((None, Vec::new()));
        };
        let t = self.op_at(i, top_k)?;
        let route = self.folds.driven(top_k).iter().find_map(|f| match f.shape {
            FusedShape::Route { .. } => Some(f.shape),
            _ => None,
        });
        let route = route.ok_or_else(|| self.no(i, Refused::FusionShape))?;
        let (program, weights) = self.route_program(t, route)?;
        let site = weights
            .iter()
            .map(|&(ref kind, e)| self.site(t, kind.clone(), e))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect();
        Ok((Some(program), site))
    }

    /// A row program over its `steps` (tape order, the driver `i` last): each external row loaded
    /// once, a register per step, and a store of every step read outside the program — the driver,
    /// and the members the fold made its epilogues.
    fn row_program(
        &self,
        i: usize,
        steps: &[Option<SlotId>; ROW_PROGRAM_STEPS],
    ) -> Result<Emission, StepRefusal> {
        use st::RowInstr as R;
        let members = steps.iter().flatten().map(|s| self.op_at(i, *s));
        let members = members.collect::<Result<Vec<usize>, _>>()?;
        let no = || self.no(i, Refused::FusionShape);
        let width = W(self.graph.shape(self.graph.op_output[i]).cols.len());
        let mut prog = st::RowProgram {
            instrs: [None; st::ROW_PROGRAM_INSTRS],
            inputs: [None; 4],
            outputs: [None; 3],
            gains: [None; 8],
            scalars: [None; 2],
            width,
        };
        let mut instrs: Vec<R> = Vec::new();
        let mut reg_of: HashMap<usize, u8> = HashMap::new();
        let mut loaded: Vec<(Slot, u8)> = Vec::new();
        let (mut next, mut sites) = (0u8, Vec::new());
        let (mut gains, mut scalars) = (0usize, 0usize);
        for &m in &members {
            // Operand `k` of `m` in a register: a member's, else its row loaded once.
            let mut operand =
                |k: u8, instrs: &mut Vec<R>, next: &mut u8| -> Result<u8, StepRefusal> {
                    if let InputRef::Op(a) = self.arg(m, k)?
                        && let Some(&r) = reg_of.get(&a)
                    {
                        return Ok(r);
                    }
                    let slot = self.read(m, k)?;
                    if let Some(&(_, r)) = loaded.iter().find(|(s, _)| *s == slot) {
                        return Ok(r);
                    }
                    let input = u8::try_from(loaded.len()).map_err(|_| no())?;
                    *prog.inputs.get_mut(usize::from(input)).ok_or_else(no)? = Some(slot);
                    instrs.push(R::Load { dst: *next, input });
                    loaded.push((slot, *next));
                    *next += 1;
                    Ok(*next - 1)
                };
            let a = operand(0, &mut instrs, &mut next)?;
            let add = matches!(self.op(m), SubOp::Elementwise(EwKind::Add));
            let b = if add {
                operand(1, &mut instrs, &mut next)?
            } else {
                a
            };
            let dst = next;
            let instr = match *self.op(m) {
                SubOp::Elementwise(EwKind::Add) => R::Add { dst, a, b },
                SubOp::RmsNorm { eps, gain } => {
                    let e = self.weight_of(m)?;
                    *prog.gains.get_mut(gains).ok_or_else(no)? = Some(self.layer(e));
                    sites.extend(self.site(m, WeightKind::RmsNorm, e)?);
                    gains += 1;
                    R::Norm {
                        dst,
                        a,
                        gain: (gains - 1) as u8,
                        eps: st::Eps(eps),
                        offset: offset(gain),
                    }
                }
                SubOp::ScalarWeightMul => {
                    let e = self.weight_of(m)?;
                    *prog.scalars.get_mut(scalars).ok_or_else(no)? = Some(self.layer(e));
                    sites.extend(self.site(m, WeightKind::RmsNorm, e)?);
                    scalars += 1;
                    R::ScaleWeight {
                        dst,
                        a,
                        scalar: (scalars - 1) as u8,
                    }
                }
                SubOp::ScalarMul { scale } => R::Scale {
                    dst,
                    a,
                    scale: st::Scale(scale),
                },
                _ => return Err(no()),
            };
            instrs.push(instr);
            reg_of.insert(m, dst);
            next += 1;
        }
        let mut writes = Vec::new();
        for &m in &members {
            let written = m == i
                || matches!(
                    self.folds.role(self.steps.slot[m]),
                    StepRole::Epilogue { .. }
                );
            if !written {
                continue;
            }
            let output = u8::try_from(writes.len()).map_err(|_| no())?;
            let slot = self.colour(m)?;
            *prog.outputs.get_mut(usize::from(output)).ok_or_else(no)? = Some(slot);
            instrs.push(R::Store {
                output,
                a: reg_of[&m],
            });
            writes.push(slot);
        }
        if instrs.len() > st::ROW_PROGRAM_INSTRS || usize::from(next) > st::ROW_PROGRAM_REGISTERS {
            return Err(no());
        }
        for (k, instr) in instrs.into_iter().enumerate() {
            prog.instrs[k] = Some(instr);
        }
        let reads: Vec<Slot> = loaded.iter().map(|(s, _)| *s).collect();
        Ok(em(
            MetalStep::RowProgram(Box::new(prog)),
            &reads,
            &writes,
            sites,
        ))
    }

    /// The layer the cache an attention reads belongs to, from its prefix K source.
    fn prefix_layer(&self, i: usize) -> Option<LayerId> {
        match self.arg(i, 1).ok()? {
            InputRef::Ext(e) => match self.l.bindings()[e] {
                SourceBinding::PrefixK { layer } => Some(LayerId(layer as u32)),
                _ => None,
            },
            InputRef::Op(_) => None,
        }
    }

    /// A query rotation no K-side writer folds (a model appending no K/V): the layer and class of
    /// the writer-less attention that reads it, when one does.
    fn query_only_rotate(&self, i: usize) -> Option<(LayerId, AttnMask)> {
        let ops = &self.l.input.ops;
        // The attention reads the rotation directly.
        let reads = |q: Option<&InputRef>| matches!(q, Some(&InputRef::Op(j)) if j == i);
        ops.iter().enumerate().find_map(|(j, od)| match od.op {
            SubOp::AttnDecode { mask, .. } if od.inputs.len() == 3 && reads(od.inputs.first()) => {
                Some((self.prefix_layer(j)?, mask))
            }
            _ => None,
        })
    }

    fn rope_fields(&self, i: usize) -> Result<(LayerId, AttnMask), StepRefusal> {
        match *self.op(i) {
            SubOp::RopeAppend { layer, attn, .. } => Ok((LayerId(layer), attn)),
            _ => Err(self.no(i, Refused::FusionShape)),
        }
    }

    /// The rope + paged KV write: q from the folded query rotation, k and v its own operands; each
    /// rot window a concat's part leaves it copied in from where it is.
    fn rope(&self, i: usize, rotate: usize) -> Result<Emission, StepRefusal> {
        let (layer, class) = self.rope_fields(i)?;
        let q_op = self.step_arg(rotate, 0)?;
        let q = self.colour(q_op)?;
        let (k_op, v_op) = (self.step_arg(i, 0)?, self.step_arg(i, 3)?);
        let (k, v) = (self.colour(k_op)?, self.colour(v_op)?);
        let (k_off, k_linear) = self.kv_offset(i, k_op, layer)?;
        let (v_off, v_linear) = self.kv_offset(i, v_op, layer)?;
        let offsets = st::KvOffsets { k: k_off, v: v_off };
        let pool = st::KvWrite::Pool;
        let sources = st::RotSources {
            q: self.rot_source(rotate, q_op)?,
            k: self.rot_source(i, k_op)?,
        };
        let from = [sources.q, sources.k]
            .into_iter()
            .flatten()
            .map(|s| s.input);
        let reads: Vec<Slot> = [q, k, v].into_iter().chain(from).collect();
        let step = MetalStep::RopeAppend(q, k, v, q, k, v, layer, class, offsets, pool, sources);
        let sites = rope_append_weight_site(self.rotary(i), k_linear, v_linear);
        let mut e = em(step, &reads, &[q, k, v], sites);
        e.sig.kv_w = Some(layer);
        e.sig.kv_w_reads = Some(vec![k, v]);
        Ok(e)
    }

    /// `mul(act(gate), up)`: the fused gate/up projection kernel when the projections folded,
    /// else the activation-multiply over the separately projected gate and up.
    fn gated(&self, i: usize, kernel: MetalFusion) -> Result<Emission, StepRefusal> {
        use MetalFusion as F;
        let act = self.step_arg(i, 0)?;
        let gate = self.step_arg(act, 0)?;
        let up = self.step_arg(i, 1)?;
        let out = self.colour(i)?;
        let (gate_slot, up_slot) = (self.colour(gate)?, self.colour(up)?);
        match kernel {
            F::FusedGateUpSiluMul | F::FusedGateUpGeluMul
                if matches!(self.matmul(gate, None)?.step, MetalStep::PackedQmm(_)) =>
            {
                // The gate matvec's command, writing the activation's rows; the up's weight after
                // the gate's.
                let (mut g, mut u) = (self.matmul(gate, None)?, self.matmul(up, None)?);
                let (MetalStep::PackedQmm(mut mm), MetalStep::PackedQmm(um)) = (g.step, u.step)
                else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                if (mm.input, mm.n, mm.k, mm.group_size, mm.bits)
                    != (um.input, um.n, um.k, um.group_size, um.bits)
                {
                    return Err(self.no(i, Refused::FusionShape));
                }
                mm.output = out;
                let act = match kernel {
                    F::FusedGateUpGeluMul => st::GatedAct::Gelu,
                    _ => st::GatedAct::Silu,
                };
                g.sites.append(&mut u.sites);
                Ok(em(
                    MetalStep::PackedGatedQmv(mm, act),
                    &[mm.input],
                    &[out],
                    g.sites,
                ))
            }
            F::FusedGateUpSiluMul | F::FusedGateUpGeluMul => {
                // The gate projection's input and weight layer carry the fused command.
                let input = self.read(gate, 0)?;
                let layer = self.weight_layer(gate);
                let step = match kernel {
                    F::FusedGateUpGeluMul => MetalStep::FusedGateUpGeluMul(input, out, layer),
                    _ => MetalStep::FusedGateUpSiluMul(input, out, layer),
                };
                // One packed site, read for both weights.
                let (eg, eu) = (self.weight_of(gate)?, self.weight_of(up)?);
                let base = format!("{}__fused__{}", self.base(gate, eg)?, self.base(up, eu)?);
                self.read_through(gate, WeightKind::Linear, eg, &base)?;
                self.read_through(up, WeightKind::Linear, eu, &base)?;
                let site = vec![WeightSlot {
                    kind: WeightKind::Linear,
                    base,
                }];
                Ok(em(step, &[input], &[gate_slot, up_slot, out], site))
            }
            F::GeluMul => {
                let step = MetalStep::GeluMul(gate_slot, up_slot, out);
                Ok(em(step, &[gate_slot, up_slot], &[out], Vec::new()))
            }
            // Over the product's own width: a shared expert's or a dense layer's, never the
            // model's one feed-forward width.
            _ => {
                let step = MetalStep::SiluMul(gate_slot, up_slot, out, Inter(self.width(i).get()));
                Ok(em(step, &[gate_slot, up_slot], &[out], Vec::new()))
            }
        }
    }

    /// An RMSNorm on its own: the first norm reads the embedded hidden; any other its operand's
    /// rows (a per-head norm's `[m·heads, head_dim]` view) at their true width.
    fn norm(&self, i: usize, gain: GainConvention) -> Result<Emission, StepRefusal> {
        let out = self.colour(i)?;
        let layer = self.weight_layer(i);
        let site = self.site(i, WeightKind::RmsNorm, self.weight_of(i)?)?;
        let (input, width, rows, writes) = match self.arg(i, 0)? {
            InputRef::Ext(e) => (self.embedded(i, 0, e)?, self.hidden, Rows(1), vec![out]),
            InputRef::Op(a) => {
                let width = W(self.graph.shape(self.graph.op_output[i]).cols.len());
                // The (w + offset) gain add rides the norm's writes, ahead of its output.
                let writes = self.gain_add(i)?.into_iter().chain([out]).collect();
                (self.colour(a)?, width, self.rows_per_token(i), writes)
            }
        };
        let step = match gain {
            GainConvention::OnePlusScale => {
                MetalStep::ScalarOffsetRmsNorm(input, out, layer, offset(gain), width, rows)
            }
            GainConvention::Scale => MetalStep::RmsNorm(input, out, layer, width, rows),
        };
        Ok(em(step, &[input], &writes, site))
    }

    /// A matmul, dense or MLX-affine — or a `step` of the sampled rows around one: the construct's
    /// matmul as it records alone, over this step's buffers. Every sampled step's site is the
    /// matmul's: each is realized from how the matmul lowers.
    fn matmul(&self, i: usize, step: Option<st::SampleRowsStep>) -> Result<Emission, StepRefusal> {
        use st::SampleRowsStep as R;
        let is_matmul = |j: &usize| matches!(self.op(*j), SubOp::MatmulTile { .. });
        let mm = match step {
            Some(_) => self.group(i).find(is_matmul),
            None => Some(i),
        };
        let mm = mm.ok_or_else(|| self.no(i, Refused::NoSampledMatmul))?;
        let SubOp::MatmulTile { n, weight } = *self.op(mm) else {
            return Err(self.no(i, Refused::FusionShape));
        };
        let (mut out, mut input, e) = (self.colour(mm)?, self.read(mm, 0)?, self.weight_of(mm)?);
        let layer = self.layer(e);
        let k = self.graph.tensors[e].rows.len();
        let (nd, kd) = (st::NDim(n), st::KDim(k));
        let mut site = self.site(mm, WeightKind::Linear, e)?;
        // What the matmul's folds put around its dot: the norm its input passes through (it reads
        // the norm's input and gain), and the residual add its rows feed (it writes the add's
        // buffer, which holds the residual).
        let (mut ends, mut reads) = (st::QmvEnds::default(), Vec::new());
        for f in self.folds.driven(self.steps.slot[mm]) {
            match f.shape {
                FusedShape::NormedMatvec { norm } => {
                    let nrm = self.op_at(mm, norm)?;
                    let SubOp::RmsNorm { eps, gain } = *self.op(nrm) else {
                        return Err(self.no(mm, Refused::FusionShape));
                    };
                    input = self.read(nrm, 0)?;
                    let layer = self.weight_layer(nrm);
                    let (eps, offset) = (st::Eps(eps), offset(gain));
                    ends.norm = Some(st::RowNorm { layer, eps, offset });
                    site.extend(self.site(nrm, WeightKind::RmsNorm, self.weight_of(nrm)?)?);
                }
                FusedShape::MatvecEpilogue {
                    bias,
                    scale,
                    gate_scale,
                    add,
                } => {
                    // A matvec's store computes no gate scale.
                    if gate_scale.is_some() {
                        return Err(self.no(mm, Refused::FusionShape));
                    }
                    ends.bias = bias.is_some();
                    if let Some(sc) = scale {
                        let SubOp::ScalarMul { scale } = *self.op(self.op_at(mm, sc)?) else {
                            return Err(self.no(mm, Refused::FusionShape));
                        };
                        ends.scale = Some(st::Scale(scale));
                    }
                    // The command writes the chain's last buffer: the add's, over the residual.
                    let last = add.map(|(a, _)| a).or(scale).or(bias);
                    let last = last.ok_or_else(|| self.no(mm, Refused::FusionShape))?;
                    out = self.colour(self.op_at(mm, last)?)?;
                    if let Some((_, residual)) = add {
                        reads.push(self.read_operand(mm, residual)?);
                        ends.residual = true;
                    }
                }
                _ => {}
            }
        }
        reads.insert(0, input);
        let plain = match self.gemm_row(mm, weight)? {
            GemmRow::Dense if ends == st::QmvEnds::default() => {
                MetalStep::Gemm(input, out, layer, nd, kd)
            }
            GemmRow::Dense => return Err(self.no(mm, Refused::FusionShape)),
            GemmRow::Packed { group_size, bits } => MetalStep::PackedQmm(st::PackedMatmul {
                input,
                output: out,
                layer,
                n: nd,
                k: kd,
                group_size,
                bits,
                vector_limit: st::QmvBatchLimit(affine_qmm_vector_limit(k, n)),
                ends,
            }),
        };
        let Some(step) = step else {
            return Ok(em(plain, &reads, &[out], site));
        };
        let sampled = match plain {
            MetalStep::PackedQmm(g) => st::SampledMatmul::Packed(g),
            MetalStep::Gemm(input, out, layer, n, k) => {
                st::SampledMatmul::Dense(input, out, layer, n, k)
            }
            _ => return Err(self.no(i, Refused::FusionShape)),
        };
        // The scatter puts the gathered activation back, or moves every row's logits' sampled
        // rows to the front.
        let (reads, writes): (&[Slot], &[Slot]) = match step {
            R::Gather => (&[input], &[input]),
            R::Matmul => (&[input], &[out]),
            R::Scatter => (&[input, out], &[input, out]),
            R::AllRows => (&[input, out], &[out]),
        };
        Ok(em(
            MetalStep::SampleRows(sampled, step),
            reads,
            writes,
            site,
        ))
    }

    /// Whether op `i` is of the logit tail the shared pass left over its sampled rows' construct
    /// ([`scratchy_subtile::sample_rows::sampled_logit_tail`]), whose rows are the sampled rows'
    /// logits alone.
    fn in_logit_tail(&self, i: usize) -> bool {
        scratchy_subtile::sample_rows::sampled_logit_tail(&self.l.input).contains(&i)
    }

    /// Per-head matmul `i`, writing `out`, with its weight's site.
    fn head_matmul(
        &self,
        i: usize,
        out: Slot,
    ) -> Result<(st::HeadMatmul, Vec<WeightSlot>), StepRefusal> {
        let SubOp::HeadMatmul {
            heads,
            k,
            n,
            weight,
        } = *self.op(i)
        else {
            return Err(self.no(i, Refused::FusionShape));
        };
        let input = self.read(i, 0)?;
        let in_cols = self.width(self.step_arg(i, 0)?).get();
        let e = self.weight_of(i)?;
        let weight = self.head_weight(i, weight)?;
        let lanes = st::HeadLanes::of(k, in_cols, heads.get()).ok_or_else(|| {
            self.no(
                i,
                Refused::HeadLanes {
                    k,
                    cols: in_cols,
                    heads: heads.get(),
                },
            )
        })?;
        let hm = st::HeadMatmul {
            input,
            output: out,
            layer: self.layer(e),
            heads: scratchy_target_metal::tape::ids::NumQHeads(heads.get()),
            lanes,
            n: st::NDim(n),
            weight,
        };
        Ok((hm, self.gemm_site(i, e)?))
    }

    /// Concat `i`'s parts, each into its window of the concat's rows
    /// ([`MetalFusion::ConcatParts`]).
    fn concat_parts(&self, i: usize, parts: [ConcatPart; 2]) -> Result<Emission, StepRefusal> {
        let SubOp::Concat { left, right } = *self.op(i) else {
            return Err(self.no(i, Refused::FusionShape));
        };
        let out = self.colour(i)?;
        let [first, second] = parts;
        let width = st::ActivationWidth::of_cols;
        let [left, right] = st::RowWindow::concat(width(left), width(right));
        let a = self.concat_part(i, out, (0, first), left)?;
        let b = self.concat_part(i, out, (1, second), right)?;
        let step = MetalStep::ConcatParts(Box::new(st::ConcatParts {
            out,
            rows: self.rows_per_token(i),
            parts: [a.step, b.step],
        }));
        let reads: Vec<Slot> = [a.reads, b.reads].into_iter().flatten().collect();
        let writes: Vec<Slot> = [a.writes, b.writes]
            .concat()
            .into_iter()
            .chain([out])
            .collect();
        Ok(em(step, &reads, &writes, [a.sites, b.sites].concat()))
    }

    /// Concat `i`'s operand `k` as it lands in its `window` of `out`'s rows.
    fn concat_part(
        &self,
        i: usize,
        out: Slot,
        (k, part): (u8, ConcatPart),
        window: st::RowWindow,
    ) -> Result<PartEmission, StepRefusal> {
        let copied = |input: Slot, from: u32, in_cols: st::ActivationWidth| {
            let step = st::ConcatPartStep::Copied {
                input,
                from: st::ColOffset(from),
                in_cols,
                window,
            };
            PartEmission::reading(step, input, Vec::new())
        };
        Ok(match part {
            ConcatPart::Copied => copied(self.read(i, k)?, 0, window.cols()),
            ConcatPart::Sliced { slice } => {
                let s = self.op_at(i, slice)?;
                let SubOp::SliceCols { offset, .. } = *self.op(s) else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                copied(self.read(s, 0)?, offset, self.width(self.step_arg(s, 0)?))
            }
            ConcatPart::Written { by } => {
                let (hm, site) = self.head_matmul(self.op_at(i, by)?, out)?;
                PartEmission::reading(st::ConcatPartStep::Written(hm, window), hm.input, site)
            }
            ConcatPart::Normed { norm, read } => {
                let n = self.op_at(i, norm)?;
                let SubOp::RmsNorm { gain, .. } = *self.op(n) else {
                    return Err(self.no(i, Refused::FusionShape));
                };
                let (input, read) = match read {
                    Some(slice) => self.window_read(i, slice)?,
                    None => (self.read(n, 0)?, st::RowWindow::whole(self.width(n))),
                };
                let gain = match gain {
                    GainConvention::Scale => st::NormGain::Scale,
                    GainConvention::OnePlusScale => st::NormGain::Offset(offset(gain)),
                };
                let step = st::ConcatPartStep::Normed {
                    input,
                    layer: self.weight_layer(n),
                    gain,
                    read,
                    window,
                };
                let site = self.site(n, WeightKind::RmsNorm, self.weight_of(n)?)?;
                let mut e = PartEmission::reading(step, input, site);
                // The (w + offset) gain add rides the norm's writes, ahead of its output.
                e.writes.extend(self.gain_add(n)?);
                e
            }
            ConcatPart::Rotated { .. } => PartEmission {
                step: st::ConcatPartStep::Rotated,
                reads: None,
                writes: Vec::new(),
                sites: Vec::new(),
            },
        })
    }

    /// The input a column slice `slice` (a step of `i`'s fold) takes its window of, and that
    /// window.
    fn window_read(&self, i: usize, slice: SlotId) -> Result<(Slot, st::RowWindow), StepRefusal> {
        let s = self.op_at(i, slice)?;
        let SubOp::SliceCols { offset, cols } = *self.op(s) else {
            return Err(self.no(i, Refused::FusionShape));
        };
        let row = self.width(self.step_arg(s, 0)?);
        let window = st::RowWindow::taken(
            st::ColOffset(offset),
            st::ActivationWidth::of_cols(cols),
            row,
        )
        .ok_or_else(|| self.no(i, Refused::FusionShape))?;
        Ok((self.read(s, 0)?, window))
    }

    /// The rot window rope `rope` copies into its operand `operand` from another row, where a
    /// concat's part is one ([`ConcatPart::Rotated`]).
    fn rot_source(
        &self,
        rope: usize,
        operand: usize,
    ) -> Result<Option<st::RotSource>, StepRefusal> {
        let mut at = operand;
        while let SubOp::Reshape { .. } = self.op(at) {
            at = self.step_arg(at, 0)?;
        }
        let rotated = (self.folds.driven(self.steps.slot[at]).iter()).find_map(|f| match f.shape {
            FusedShape::ConcatParts { parts } => parts.into_iter().find_map(|p| match p {
                ConcatPart::Rotated { slice, by } => Some((slice, by)),
                _ => None,
            }),
            _ => None,
        });
        let Some((slice, by)) = rotated else {
            return Ok(None);
        };
        if self.op_at(rope, by)? != rope {
            return Err(self.no(rope, Refused::FusionShape));
        }
        let (input, window) = self.window_read(rope, slice)?;
        Ok(Some(st::RotSource { input, window }))
    }

    /// A step no fold touches, lowered on its own.
    fn kept(&self, i: usize) -> Result<Option<Emission>, StepRefusal> {
        use EwKind as E;
        use MetalStep as S;
        use SubOp as L;
        let out = || self.colour(i);
        type Unary<'a> = &'a dyn Fn(Slot, Slot, st::ActivationWidth) -> MetalStep;
        let unary = |f: Unary| -> Result<Emission, StepRefusal> {
            let (input, out) = (self.read(i, 0)?, out()?);
            let step = f(input, out, self.width(i));
            Ok(em(step, &[input], &[out], Vec::new()))
        };
        Ok(Some(match *self.op(i) {
            // A view: no kernel runs, so the barrier walk neither fences on it nor bookkeeps it.
            L::Reshape { rows, .. } => {
                let (input, out) = (self.read(i, 0)?, out()?);
                let (mult, div) = match rows {
                    RowScale::Times(k) => (k.get(), 1),
                    RowScale::Over(k) => (1, k.get()),
                };
                let step = S::Reshape(input, out, Rows(mult), st::RowsDivisor(div));
                let mut e = em(step, &[input], &[out], Vec::new());
                e.sig.metadata = true;
                e
            }
            L::EmbeddingGather { indices_kind } => {
                let indices = match indices_kind {
                    0 => st::GatherIndices::WindowIndex,
                    1 => st::GatherIndices::ReverseIndices,
                    value => {
                        let field = "indices_kind";
                        return Err(self.no(i, Refused::OutOfDomain { field, value }));
                    }
                };
                let (input, out) = (self.read(i, 0)?, out()?);
                em(
                    S::EmbeddingGather(input, out, indices, self.width(i)),
                    &[input],
                    &[out],
                    Vec::new(),
                )
            }
            L::GateScale => {
                let ins = [self.read(i, 0)?, self.read(i, 1)?, self.read(i, 2)?];
                let out = out()?;
                em(
                    S::GateScale(ins[0], ins[1], ins[2], out),
                    &ins,
                    &[out],
                    Vec::new(),
                )
            }
            L::Concat { left, right } => {
                let (a, b, out) = (self.read(i, 0)?, self.read(i, 1)?, out()?);
                let (left, right) = (
                    st::ActivationWidth::of_cols(left),
                    st::ActivationWidth::of_cols(right),
                );
                em(
                    S::Concat(a, b, out, left, right, self.rows_per_token(i)),
                    &[a, b],
                    &[out],
                    Vec::new(),
                )
            }
            L::LoadRows { source, .. } => {
                em(S::LoadRows(out()?, source), &[], &[out()?], Vec::new())
            }
            L::Elementwise(E::Gelu) => unary(&|i, o, w| S::Activation(i, o, w, Act::GeluTanh))?,
            L::Elementwise(E::QuickGelu) => {
                unary(&|i, o, w| S::Activation(i, o, w, Act::QuickGelu))?
            }
            L::Elementwise(E::GeluErf) => unary(&|i, o, w| S::Activation(i, o, w, Act::GeluErf))?,
            L::Elementwise(E::Relu2) => unary(&|i, o, w| S::Activation(i, o, w, Act::Relu2))?,
            L::TanhSoftCap { .. } if self.in_logit_tail(i) => {
                unary(&|a, b, w| S::SampledLogits(a, b, st::LogitOp::SoftCap, w))?
            }
            L::TanhSoftCap { .. } => unary(&S::TanhSoftCap)?,
            L::RmsNorm { gain, .. } => self.norm(i, gain)?,
            L::MatmulTile { .. } => {
                let sampled = self
                    .group(i)
                    .any(|j| matches!(self.op(j), L::SampleRowsGather));
                self.matmul(i, sampled.then_some(st::SampleRowsStep::Matmul))?
            }
            L::SampleRowsGather => self.matmul(i, Some(st::SampleRowsStep::Gather))?,
            L::SampleRowsScatter => self.matmul(i, Some(st::SampleRowsStep::Scatter))?,
            L::AllRowsMatmul => self.matmul(i, Some(st::SampleRowsStep::AllRows))?,
            L::RopeAppend { .. } => return Err(self.no(i, Refused::NoFoldedRotate)),
            L::KvAppend { layer, attn, .. } => {
                let (k, v) = (self.read(i, 0)?, self.read(i, 1)?);
                let (k_op, v_op) = (self.step_arg(i, 0)?, self.step_arg(i, 1)?);
                let layer = LayerId(layer);
                // Each operand's offset, for a codec to remove (`kv_writer_codec` refuses one).
                let offsets = st::KvOffsets {
                    k: self.kv_offset(i, k_op, layer)?.0,
                    v: self.kv_offset(i, v_op, layer)?.0,
                };
                let pool = st::KvWrite::Pool;
                let mut e = em(
                    S::KvAppend(k, v, layer, attn, offsets, pool),
                    &[k, v],
                    &[k],
                    Vec::new(),
                );
                e.sig.kv_w = Some(layer);
                e
            }
            // A query's rotation alone — a model appending no K/V of its own: the rope step with no
            // write, at the layer and class of the attention that reads it.
            L::RopeRotate { .. } if self.query_only_rotate(i).is_some() => {
                let (layer, class) = self.query_only_rotate(i).expect("checked by the guard");
                let q = self.colour(self.step_arg(i, 0)?)?;
                let step = S::RopeAppend(
                    q,
                    q,
                    q,
                    q,
                    q,
                    q,
                    layer,
                    class,
                    st::KvOffsets::CENTERED,
                    st::KvWrite::None,
                    st::RotSources::default(),
                );
                em(step, &[q], &[q], vec![self.rotary(i)])
            }
            L::AttnDecode {
                attention, mask, ..
            } => {
                let out = out()?;
                let q = self.colour(self.step_arg(i, 0)?)?;
                // The layer comes from the KV writer whose cache it reads; an un-rotated writer's
                // cache is read as stored, with no rotary table; an attention appending nothing
                // reads its cache's layer off its prefix K source.
                let writer = self.step_arg(i, 3).ok();
                let (layer, rotated) = match writer.map(|w| *self.op(w)) {
                    Some(L::RopeAppend { layer, .. }) => (LayerId(layer), true),
                    Some(L::KvAppend { layer, .. }) => (LayerId(layer), false),
                    _ => (self.prefix_layer(i).unwrap_or(LayerId(0)), true),
                };
                // Prefill runs the paged kernel with K arriving pre-roped: no rotary. Decode's
                // CosSin is the GLOBAL rotary whatever the class (only the rope uses the local).
                // Both re-rope a span block's keys as the model's facts pair them.
                let rotary = || {
                    let base = "rotary".to_string();
                    let site = WeightSlot {
                        kind: WeightKind::CosSin,
                        base,
                    };
                    rotated.then_some(site).into_iter().collect::<Vec<_>>()
                };
                use AttnMask::{Causal, SlidingWindow as Sliding};
                // `Sliding` matches ANY window size — this dispatch cares only
                // about the CLASS (which kernel lowers), never the span.
                let window = KeyWindow::of(&attention.class(mask.class()));
                let multi = self.l.input.ops[i].m.len() > 1;
                let (step, sites) = match (window, multi, mask) {
                    // A class whose values its key rows hold attends through the key-window
                    // kernels, whatever its bucket.
                    (Some(window), true, _) => {
                        (S::KeyWindowAttention(q, out, layer, window), vec![])
                    }
                    (Some(window), false, _) => {
                        (S::KeyWindowAttention(q, out, layer, window), rotary())
                    }
                    (None, true, Sliding { .. }) => {
                        (S::SlidingAttentionPrefillPaged(q, out, layer), vec![])
                    }
                    (None, true, Causal) => (S::AttentionPrefillPaged(q, out, layer), vec![]),
                    (None, false, Sliding { .. }) => {
                        (S::SlidingAttentionViaCache(q, out, layer), rotary())
                    }
                    (None, false, Causal) => (S::AttentionViaCache(q, out, layer), rotary()),
                };
                // gpt-oss attention sinks: the 6-input form's TRAILING
                // weight input (arg 5) binds the per-layer
                // `[num_heads]` sink vector. The registry admits
                // exactly 6 for the even form, so a present 6th
                // operand that is not a weight source is a malformed
                // tape — refuse rather than silently drop the sinks.
                let sites = match self.arg(i, 5) {
                    Ok(InputRef::Ext(e)) => {
                        if !matches!(self.l.bindings()[e], SourceBinding::Weight { .. }) {
                            return Err(self.no(i, Refused::NotAWeight(e)));
                        }
                        let mut sites = sites;
                        sites.extend(self.site(i, WeightKind::AttnSinks, e)?);
                        sites
                    }
                    Ok(InputRef::Op(_)) => return Err(self.no(i, Refused::NotASource(5))),
                    Err(_) => sites,
                };
                let v = match self.arg(i, 4) {
                    Ok(InputRef::Op(v)) => self.colour(v).ok(),
                    _ => None,
                };
                let writer = writer.and_then(|w| self.colour(w).ok());
                let reads: Vec<Slot> = [Some(q), writer, v].into_iter().flatten().collect();
                let mut e = em(step, &reads, &[out], sites);
                e.sig.kv_r = Some(layer);
                // A coded attention reads its K/V staged, off decode steps.
                let staged = |j: usize| matches!(self.op(j), L::KvStage { .. });
                if self.group(i).any(staged) {
                    e.sig.codec_staging = Access::Read;
                }
                e
            }
            // The KV codec: each step's operands are its writer's, its site the writer's.
            L::KvStage { operand } => {
                let (layer, class, sites) = self.codec_operand(i, 0)?;
                let mut e = em(S::KvStage(operand, layer, class), &[], &[], sites);
                // The layer's packed store in, the staging buffer out.
                e.sig.kv_r = Some(layer);
                e.sig.codec_staging = Access::Write;
                e
            }
            L::AttnPackedKv => {
                // The layer's decode attention: its writer's layer and class.
                let (layer, class, mut sites) = self.codec_operand(i, 2)?;
                let (q, out) = (self.read(i, 0)?, out()?);
                // gpt-oss attention sinks: the twin's TRAILING weight input (arg 4 —
                // the attention's 6th operand, carried by the codec expansion) binds the
                // per-layer `[num_heads]` sink vector, exactly as the dense form's. The
                // registry admits exactly 5 for the trailing form, so a present 5th
                // operand that is not a weight source is a malformed tape — refuse
                // rather than silently drop the sinks.
                match self.arg(i, 4) {
                    Ok(InputRef::Ext(e)) => {
                        if !matches!(self.l.bindings()[e], SourceBinding::Weight { .. }) {
                            return Err(self.no(i, Refused::NotAWeight(e)));
                        }
                        sites.extend(self.site(i, WeightKind::AttnSinks, e)?);
                    }
                    Ok(InputRef::Op(_)) => return Err(self.no(i, Refused::NotASource(4))),
                    Err(_) => {}
                }
                let step = S::AttnPackedKv(q, out, layer, class);
                let mut e = em(step, &[q, out], &[out], sites);
                e.sig.kv_r = Some(layer);
                // A one-row full-attention decode may pass its partials through the op scratch
                // (`attention_decode_gqa_int8`).
                if class == AttnMask::Causal && self.l.input.ops[i].m.len() <= 1 {
                    e.sig.op_scratch = Access::Write;
                }
                e
            }
            L::Elementwise(E::Mul) => return Err(self.no(i, Refused::NoGatedFold)),
            L::SiluMul => return Err(self.no(i, Refused::SplitSiluMul)),
            // Identity — the op's buffer IS its operand's (in place by contract).
            L::ScalarMul { scale: 1.0 } => return Ok(None),
            L::ScalarMul { scale } if self.in_logit_tail(i) => {
                let op = st::LogitOp::Scale(st::Scale(scale));
                unary(&|a, b, w| S::SampledLogits(a, b, op, w))?
            }
            L::ScalarMul { scale } => unary(&|a, b, w| S::ScalarMul(a, b, st::Scale(scale), w))?,
            // The accessor is the UPSTREAM gemm's linear (the bias rides on it): base name, kind,
            // layer and storage all come from that gemm.
            L::Elementwise(E::BiasAdd) => {
                let out = out()?;
                let up = self.step_arg(i, 0)?;
                let input = self.colour(up)?;
                let L::MatmulTile { n, .. } = *self.op(up) else {
                    let upstream = self.op(up).name();
                    return Err(self.no(i, Refused::BiasUpstream(upstream)));
                };
                let e = self.weight_of(up)?;
                let layer = self.layer(e);
                let step = S::MetalBiasAdd(input, out, layer, st::NDim(n));
                em(
                    step,
                    &[input],
                    &[out],
                    self.site(up, WeightKind::Linear, e)?,
                )
            }
            // In place: `Add(delta, out)` accumulates into the out buffer, which aliases the other
            // operand.
            L::Elementwise(E::Add) => {
                let out = out()?;
                let (a, b) = (self.read(i, 0)?, self.read(i, 1)?);
                let other = if out == b { a } else { b };
                let step = S::Add(other, out, self.width(i));
                em(step, &[a, b], &[out], Vec::new())
            }
            L::ScalarWeightMul => {
                let (out, input, e) = (out()?, self.read(i, 0)?, self.weight_of(i)?);
                let step = S::ScalarWeightMul(input, out, self.layer(e));
                em(
                    step,
                    &[input],
                    &[out],
                    self.site(i, WeightKind::RmsNorm, e)?,
                )
            }
            L::GateSplit { .. } => {
                let (out, input, gate) = (out()?, self.read(i, 0)?, self.second(i)?);
                em(
                    S::GateSplit(input, out, gate),
                    &[input],
                    &[out, gate],
                    Vec::new(),
                )
            }
            // The gate came from a GateSplit's SECOND output.
            L::GateApply => {
                let (out, attn) = (out()?, self.read(i, 0)?);
                let gate = match self.arg(i, 1)? {
                    InputRef::Op(a) => self.second(a)?,
                    InputRef::Ext(e) => self.embedded(i, 1, e)?,
                };
                em(
                    S::GateApply(attn, gate, out),
                    &[attn, gate],
                    &[out],
                    Vec::new(),
                )
            }
            L::VisionRope => {
                let (q, k) = (self.read(i, 0)?, self.read(i, 1)?);
                let (q_out, k_out) = (out()?, self.second(i)?);
                em(
                    S::VisionRope(q, k, q_out, k_out),
                    &[q, k],
                    &[q_out, k_out],
                    Vec::new(),
                )
            }
            L::VarlenAttention { cu_kind } => {
                let out = out()?;
                let q = self.read(i, 0)?;
                // K roped by a VisionRope is that rope's SECOND output.
                let k = match self.arg(i, 1)? {
                    InputRef::Op(a) if matches!(self.op(a), L::VisionRope) => self.second(a)?,
                    _ => self.read(i, 1)?,
                };
                let v = self.read(i, 2)?;
                let segments = match cu_kind {
                    0 => st::CuSeqlens::Batch,
                    1 => st::CuSeqlens::VisionFull,
                    2 => st::CuSeqlens::VisionWindow,
                    value => {
                        let field = "cu_kind";
                        return Err(self.no(i, Refused::OutOfDomain { field, value }));
                    }
                };
                em(
                    S::VarlenAttention(q, k, v, out, segments),
                    &[q, k, v],
                    &[out],
                    Vec::new(),
                )
            }
            L::EncoderAttn { .. } => {
                let out = out()?;
                let [q, k, v] = [self.read(i, 0)?, self.read(i, 1)?, self.read(i, 2)?];
                em(
                    S::EncoderAttention(q, k, v, out),
                    &[q, k, v],
                    &[out],
                    Vec::new(),
                )
            }
            L::SliceCols { offset, cols } => {
                let (input, out) = (self.read(i, 0)?, out()?);
                let in_width = self.width(self.step_arg(i, 0)?);
                let step = S::SliceCols(
                    input,
                    out,
                    st::ColOffset(offset),
                    in_width,
                    st::ActivationWidth::of_cols(cols),
                    self.rows_per_token(i),
                );
                em(step, &[input], &[out], Vec::new())
            }
            L::HeadMatmul { .. } => {
                let out = out()?;
                let (hm, site) = self.head_matmul(i, out)?;
                em(S::HeadMatmul(hm), &[hm.input], &[out], site)
            }
            L::GatedDeltaNet => {
                let out = out()?;
                let ins = [
                    self.read(i, 0)?,
                    self.read(i, 1)?,
                    self.read(i, 2)?,
                    self.read(i, 3)?,
                ];
                let e = self.weight_of(i)?;
                let step = S::GatedDeltaNet(ins[0], ins[1], ins[2], ins[3], out, self.layer(e));
                let site = self.site(i, WeightKind::GatedDeltaNet, e)?;
                let mut e = em(step, &ins, &[out], site);
                // Its four commands pass their intermediates through the op scratch.
                e.sig.op_scratch = Access::Write;
                e.sig.state_w = true;
                e
            }
            // Splash's drafter. The ring is the drafter's KV: a context commit writes its layer's,
            // an attention reads it, so the barrier walk orders the two and the cache play keeps
            // the commit.
            L::CaptureHidden { slot, slots } => {
                let input = self.read(i, 0)?;
                let step = S::CaptureHidden(input, st::CaptureSlot { slot, slots });
                em(step, &[input], &[], Vec::new())
            }
            L::DraftConv { stage } => {
                let (input, dynamic, out) = (self.read(i, 0)?, self.read(i, 1)?, out()?);
                let base = self.source_arg(i, 2)?;
                let residual = match stage {
                    DraftConvStage::Prepare => None,
                    DraftConvStage::Residual => Some(self.read(i, 3)?),
                };
                let reads: Vec<Slot> = [input, dynamic].into_iter().chain(residual).collect();
                let step = S::DraftConv(st::DraftConv {
                    input,
                    dynamic,
                    residual,
                    output: out,
                    layer: self.layer(base),
                });
                em(
                    step,
                    &reads,
                    &[out],
                    self.site(i, WeightKind::Tensor, base)?,
                )
            }
            L::DraftAttention { layer, .. } => {
                let (qkv, out, layer) = (self.read(i, 0)?, out()?, LayerId(layer));
                let mut sites = self.site(i, WeightKind::RmsNorm, self.source_arg(i, 1)?)?;
                sites.extend(self.site(i, WeightKind::RmsNorm, self.source_arg(i, 2)?)?);
                sites.push(self.rotary(i));
                let mut e = em(S::DraftAttention(qkv, out, layer), &[qkv], &[out], sites);
                // Its grouped queries, block keys and values and split partials.
                e.sig.op_scratch = Access::Write;
                e.sig.kv_r = Some(layer);
                e
            }
            L::DraftContextKv { layer, .. } => {
                let (kv, layer) = (self.read(i, 0)?, LayerId(layer));
                let mut sites = self.site(i, WeightKind::RmsNorm, self.source_arg(i, 1)?)?;
                sites.push(self.rotary(i));
                let mut e = em(S::DraftContextKv(kv, layer), &[kv], &[], sites);
                e.sig.kv_w = Some(layer);
                e
            }
            // The window is ONE location, the lanes' windows. A store reads its context rows; a
            // load writes its rows over them, reading the window alone: in a rebuild, which plays
            // no store, nothing before it computes them.
            L::DraftWindowStore => {
                let context = self.read(i, 0)?;
                let mut e = em(S::DraftWindowStore(context), &[context], &[], Vec::new());
                e.sig.draft_window = Access::Write;
                e
            }
            L::DraftWindowLoad => {
                let context = self.read(i, 0)?;
                let mut e = em(S::DraftWindowLoad(context), &[], &[context], Vec::new());
                e.sig.draft_window = Access::Read;
                e
            }
            L::DraftSelect => {
                let (logits, selector) = (self.read(i, 0)?, self.read(i, 1)?);
                let mut sites = self.site(i, WeightKind::Tensor, self.source_arg(i, 2)?)?;
                sites.extend(self.site(i, WeightKind::Tensor, self.source_arg(i, 3)?)?);
                let step = S::DraftSelect(logits, selector);
                let mut e = em(step, &[logits, selector], &[], sites);
                // Its shard partials and edge tables.
                e.sig.op_scratch = Access::Write;
                e
            }
            L::Mamba2 { .. } => {
                let (out, zxbcdt) = (out()?, self.read(i, 0)?);
                let e = self.weight_of(i)?;
                let step = S::Mamba2(zxbcdt, out, self.layer(e));
                let site = self.site(i, WeightKind::GatedDeltaNet, e)?;
                let mut e = em(step, &[zxbcdt], &[out], site);
                // Its conv, scan and norm pass their intermediates through the op scratch.
                e.sig.op_scratch = Access::Write;
                e.sig.state_w = true;
                e
            }
            L::RouterNorm { eps, router } => {
                let (x, e) = (self.read(i, 0)?, self.source_arg(i, 1)?);
                let step = MoeStep::RouterNorm(x, self.layer(e), st::Eps(eps));
                self.moe(i, step, &[x], &[], Some((router.weight_kind(), e)))?
            }
            L::RouterLogits { router, .. } => {
                let e = self.source_arg(i, 1)?;
                // Its folded norm: an RMSNorm's rows normalize as it reads them; its own pre-norm
                // it reads the input of, normalizing it by the router's scale as it loads.
                let (mut rows, mut reads, sites) = self.moe_rows(i, 0)?;
                let mut norm = None;
                for f in self.folds.driven(self.steps.slot[i]) {
                    let FusedShape::NormedMatvec { norm: n } = f.shape else {
                        return Err(self.no(i, Refused::FusionShape));
                    };
                    match *self.op(self.op_at(i, n)?) {
                        SubOp::RouterNorm { eps, .. } => {
                            (rows, reads, _) = self.moe_rows(self.op_at(i, n)?, 0)?;
                            norm = Some(st::Eps(eps));
                        }
                        SubOp::RmsNorm { .. } => {}
                        _ => return Err(self.no(i, Refused::FusionShape)),
                    }
                }
                let step = MoeStep::RouterLogits(rows, self.layer(e), norm);
                let mut em = self.moe(i, step, &reads, &[], Some((router.weight_kind(), e)))?;
                em.sites.extend(sites);
                em
            }
            L::RouteSoftmax => {
                let scores = match self.region(self.step_arg(i, 0)?)? {
                    MoeRegion::RouterLogits => st::MoeScores::Router,
                    MoeRegion::TopKScores => st::MoeScores::TopK,
                    r => return Err(self.no(i, Refused::SoftmaxOver(r))),
                };
                self.moe(i, MoeStep::Softmax(scores), &[], &[], None)?
            }
            // Fold-only: the biased values order the top-k and the unbiased sigmoids are read
            // back as the scores — one buffer cannot hold both, so the pre runs inside the
            // route command (`RouteProgram::pre`). A sigmoid+bias left on its own escaped the
            // Route fold, which nothing lowers.
            L::RouteSigmoidBias { .. } => return Err(self.no(i, Refused::Escaped)),
            // Fold-only, gpt-oss's: the bias runs inside the route command
            // (`RouteProgram::pre`), which computes the biased keys on the fly and reads them
            // back the same way. One left on its own escaped the Route fold.
            L::RouteBias { .. } => return Err(self.no(i, Refused::Escaped)),
            L::RouteArgsort => self.moe(i, MoeStep::Argsort, &[], &[], None)?,
            L::RouteTopK { .. } => self.moe(i, MoeStep::TopK, &[], &[], None)?,
            L::RouteGatherScores => self.moe(i, MoeStep::GatherScores, &[], &[], None)?,
            L::RouteScale { scale } => {
                self.moe(i, MoeStep::Scale(st::Scale(scale)), &[], &[], None)?
            }
            L::RouteRenorm => self.moe(i, MoeStep::Renorm, &[], &[], None)?,
            L::RouteExpertScale { router } => {
                let e = self.source_arg(i, 2)?;
                let step = MoeStep::ExpertScale(self.layer(e));
                self.moe(i, step, &[], &[], Some((router.weight_kind(), e)))?
            }
            // A gathered bake's sort runs no command: its readers bind what it views — the rows
            // of a norm it folded in, which they normalize.
            L::ExpertSort { .. } => {
                let x = match self.folded_norm(i, 0)? {
                    Some((x, ..)) => x,
                    None => self.read(i, 0)?,
                };
                self.moe(i, MoeStep::Sort(x), &[x], &[], None)?
            }
            L::ExpertMatmul { .. } => {
                let x = self.expert_matmul(i)?;
                let step = MoeStep::ExpertMatmul(x.step);
                let mut em = self.moe(i, step, &x.reads, &[], Some(x.weight))?;
                em.sites.extend(x.norm);
                if let Some(raw) = x.raw {
                    em.raw = Some(MetalStep::Moe(self.block(i)?, MoeStep::ExpertMatmul(raw)));
                }
                em
            }
            L::ExpertGatedAct { act } => self.moe(i, MoeStep::GatedAct(act), &[], &[], None)?,
            L::ExpertAct { act } => self.moe(i, MoeStep::Act(act), &[], &[], None)?,
            L::ExpertUnsort => self.moe(i, MoeStep::Unsort, &[], &[], None)?,
            L::ExpertCombine { .. } => {
                self.shared_expert_owned(i)?;
                let out = out()?;
                self.moe(i, MoeStep::Combine(out), &[], &[out], None)?
            }
            // Standalone unit norm (the unfused rope path): over its operand's rows (a per-head
            // view's), at their width.
            L::RmsNormUnit { .. } => {
                let (out, a) = (out()?, self.step_arg(i, 0)?);
                let width = W(self.width(i).get());
                let input = self.colour(a)?;
                em(
                    S::RmsNormUnit(input, out, width, self.rows_per_token(i)),
                    &[input],
                    &[out],
                    Vec::new(),
                )
            }
            L::Mean
            | L::Elementwise(E::Sub | E::Silu)
            | L::RopeRotate { .. }
            | L::KvEncode { .. } => {
                return Err(self.no(i, Refused::Escaped));
            }
            L::SumReduce { .. } | L::RmsNormReduce { .. } | L::RmsNormApply { .. } => {
                return Err(self.no(i, Refused::TileLevel));
            }
            L::KvQuantize { .. } => {
                return Err(self.no(i, Refused::Fp8KvCache));
            }
            // The minted token draw is a device-sampler op; metal keeps the host pick. Reached
            // only by a wiring bug (a minted graph handed to the metal tape), and the refusal
            // names it as one instead of `todo!`-ing a lowering that must never exist.
            L::Sample { .. } => {
                return Err(self.no(i, Refused::DeviceSampler));
            }
            // The chained head's pair — a device-side chain mint's cross-step chain has no
            // metal lowering to write (metal's pick never left the host), so a node here
            // is the same wiring bug under the mint that constructs them.
            L::EmbedRowGather { .. } | L::ChainStage { .. } => {
                return Err(self.no(i, Refused::ChainedHead));
            }
            L::AllReduce | L::AllGather { .. } | L::ReduceScatter { .. } => {
                return Err(self.no(i, Refused::Collective));
            }
        }))
    }
}

/// The constant a `(1 + w)` gain adds to the stored weight.
fn offset(gain: GainConvention) -> st::GainOffset {
    st::GainOffset(gain.offset())
}

/// The MLX qmv batch limit for an affine-quantized matmul, from the target's table — fixed at M4
/// whatever the generation class the bake targets.
fn affine_qmm_vector_limit(k: u32, n: u32) -> u32 {
    use scratchy_target_metal::targets::AppleSiliconGen;
    scratchy_target_metal::quantized::get_qmv_batch_limit(k, n, AppleSiliconGen::M4)
}

/// Which MoE bits a layout carries: the repacked per-projection widths, or each op's raw width.
///
/// ⚠️ THE ASYMMETRY IS THE BASELINE'S: the rolled and unrolled layouts are repacked, a peeled
/// candidate is not — so on a quantized Qwen-MoE a peeled roll never proves.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MoeBits {
    Repacked,
    Raw,
}

/// A layout of the records: the backbone rows (loop markers included) and the lm_head rows,
/// each with its hazard signatures and weight sites.
pub struct Assembled {
    pub rows: Vec<StepRow>,
    sigs: Vec<HazardSig>,
    pub sites: Vec<Vec<WeightSlot>>,
    /// Per row, the arena operands its step names (a loop marker: none).
    pub operands: Vec<Vec<RowOperand>>,
    /// Per row, the DSL weights its op reads (a loop marker: none).
    pub weights: Vec<Vec<WeightRead>>,
    pub lm_rows: Vec<StepRow>,
    lm_sigs: Vec<HazardSig>,
    pub lm_sites: Vec<Vec<WeightSlot>>,
    pub lm_operands: Vec<Vec<RowOperand>>,
    pub lm_weights: Vec<Vec<WeightRead>>,
}

impl Assembled {
    /// The plays short of the whole forward that run each row ([`play_live`]): the backbone's
    /// rows, then the lm_head's, walked as ONE stream.
    pub fn play_live(&self) -> (Vec<PlayLive>, Vec<PlayLive>) {
        let rows: Vec<StepRow> = self.rows.iter().chain(&self.lm_rows).cloned().collect();
        let sigs: Vec<HazardSig> = self.sigs.iter().chain(&self.lm_sigs).cloned().collect();
        let mut live = play_live(&rows, &sigs);
        // The lm_head play runs the lm_head half, every row of it, and nothing of the backbone.
        let lm = (live.split_off(self.rows.len()).into_iter())
            .map(|l| PlayLive { lm_head: true, ..l })
            .collect();
        (live, lm)
    }

    /// The fences of the backbone and the lm_head, walked as ONE stream: the lm_head's
    /// first row fences against what the backbone left pending.
    pub fn flags(&self) -> (Vec<Fence>, Vec<Fence>) {
        let mut all = hazard_fences(self.sigs.iter().chain(&self.lm_sigs));
        let lm = all.split_off(self.sigs.len());
        (all, lm)
    }
}

/// Lay the records out along `items`: head rows first, each step's record at its position, a
/// `Loop` marker at each loop's opening once its body length is known.
pub fn assemble(
    items: &[TapeItem],
    records: &StepRecords,
    moe: MoeBits,
) -> Result<Assembled, StepRefusal> {
    let mut out = Assembled {
        rows: Vec::new(),
        sigs: Vec::new(),
        sites: Vec::new(),
        operands: Vec::new(),
        weights: Vec::new(),
        lm_rows: Vec::new(),
        lm_sigs: Vec::new(),
        lm_sites: Vec::new(),
        lm_operands: Vec::new(),
        lm_weights: Vec::new(),
    };
    let row = |e: &Emission| match (moe, &e.raw) {
        (MoeBits::Raw, Some(raw)) => StepRow::Step(raw.clone(), e.gate),
        _ => StepRow::Step(e.step.clone(), e.gate),
    };
    for e in &records.head {
        out.rows.push(row(e));
        out.sigs.push(e.sig.clone());
        out.sites.push(e.sites.clone());
        out.operands.push(e.operands.clone());
        out.weights.push(e.weights.clone());
    }
    // ⛔ A STACK, NOT AN `Option`: gemma-4 nests a loop over its five sliding layers inside the
    // loop over its six-layer cell.
    let mut open: Vec<(usize, u32, u32)> = Vec::new();
    for item in items {
        match item {
            TapeItem::OpenLoop { iters, stride, .. } => {
                open.push((out.rows.len(), *iters, *stride))
            }
            TapeItem::CloseLoop { .. } => {
                let (at, iters, stride) = open
                    .pop()
                    .ok_or(canonical_refusal(Refused::LoopUnbalanced))?;
                let body = out.rows.len() - at;
                if body > 0 {
                    let marker = StepRow::Loop {
                        iters: st::LoopIters(iters),
                        body: st::BodyLen(body as u32),
                        stride: st::LayerStride(stride),
                    };
                    out.rows.insert(at, marker);
                    let metadata = HazardSig {
                        metadata: true,
                        ..HazardSig::default()
                    };
                    out.sigs.insert(at, metadata);
                    out.sites.insert(at, Vec::new());
                    out.operands.insert(at, Vec::new());
                    out.weights.insert(at, Vec::new());
                }
            }
            TapeItem::Step(s) => {
                let Some(e) = &records.per_op[s.source_op.0] else {
                    continue;
                };
                let (rows, sigs, sites, operands, weights) = match e.lm_head {
                    true => (
                        &mut out.lm_rows,
                        &mut out.lm_sigs,
                        &mut out.lm_sites,
                        &mut out.lm_operands,
                        &mut out.lm_weights,
                    ),
                    false => (
                        &mut out.rows,
                        &mut out.sigs,
                        &mut out.sites,
                        &mut out.operands,
                        &mut out.weights,
                    ),
                };
                rows.push(row(e));
                sigs.push(e.sig.clone());
                sites.push(e.sites.clone());
                operands.push(e.operands.clone());
                weights.push(e.weights.clone());
            }
        }
    }
    Ok(out)
}

/// THE PLAYS SHORT OF THE WHOLE FORWARD: whether each row runs in a forward whose caller reads
/// only its cache writes (KV, recurrent state, a drafter's context window), in one whose caller
/// reads only its result, and in one that rebuilds a DFlash2 drafter's rings from its window
/// ([`PlayLive`]). Each is [`live_from`] its play's roots. A rebuild's window comes from outside
/// the forward (the prefix-cache state it restores, Splash `addContextRebuild`), so no row writing
/// it runs there: the rings' writers run from the window's load alone.
pub fn play_live(rows: &[StepRow], sigs: &[HazardSig]) -> Vec<PlayLive> {
    // The window's store and its load are each one play's alone: a commit's layers read the rows
    // its store took, exact, and a rebuild's the rows its load reads back.
    let window_w = |s: &HazardSig| s.draft_window == Access::Write;
    let window_r = |s: &HazardSig| s.draft_window == Access::Read;
    let cache_root = |s: &HazardSig| s.kv_w.is_some() || s.state_w || window_w(s);
    let cache_writes = live_from(rows, sigs, cache_root, window_r);
    let result = live_from(rows, sigs, |s| s.result, window_r);
    let rebuild = live_from(rows, sigs, |s| s.kv_w.is_some(), window_w);
    (cache_writes.into_iter().zip(result).zip(rebuild))
        .map(|((cache_writes, result), rebuild)| PlayLive {
            cache_writes,
            result,
            rebuild,
            lm_head: false,
        })
        .collect()
}

/// Whether each row runs in a play that reads what its `root` rows write. Walked backwards from
/// them: a row runs if it is a root, or writes a location a running row after it reads before
/// anything overwrites it. A KV writer that is no root but runs for its KV needs only what its
/// write reads (`kv_w_reads`: a rope append's K and V), so the Q it rotates — and the projection,
/// split and norm making it — run only if something else reads them. The op scratch and the codec
/// staging are one location each; a row writing one is taken to read it too.
///
/// A loop runs as a unit: whole if any of its rows (a nested loop's included) is a root or writes
/// a location a running row after the loop reads, else not at all. Its rows serve every iteration,
/// whose writes the last iteration's dead tail does not tell apart.
///
/// A `cut` row never runs, and what it writes is the play's input: a location only cut rows
/// write is read from outside the forward.
pub fn live_from(
    rows: &[StepRow],
    sigs: &[HazardSig],
    root: impl Fn(&HazardSig) -> bool,
    cut: impl Fn(&HazardSig) -> bool,
) -> Vec<bool> {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Loc {
        Slot(Slot),
        OpScratch,
        CodecStaging,
        DraftWindow,
    }
    let writes = |s: &HazardSig| -> Vec<Loc> {
        (s.writes.iter().map(|&w| Loc::Slot(w)))
            .chain((s.op_scratch == Access::Write).then_some(Loc::OpScratch))
            .chain((s.codec_staging == Access::Write).then_some(Loc::CodecStaging))
            .chain((s.draft_window == Access::Write).then_some(Loc::DraftWindow))
            .collect()
    };
    // The marker of the outermost loop holding each row: markers precede their bodies, so an
    // outer loop claims its rows before a loop nested in it.
    let mut outermost: Vec<Option<usize>> = vec![None; rows.len()];
    for (at, row) in rows.iter().enumerate() {
        if let StepRow::Loop { body, .. } = row {
            let end = (at + 1 + body.0 as usize).min(rows.len());
            (outermost[at + 1..end].iter_mut())
                .filter(|o| o.is_none())
                .for_each(|o| *o = Some(at));
        }
    }
    let shared = |a: Access, loc| (a != Access::Untouched).then_some(loc);
    let mut needed: HashSet<Loc> = HashSet::new();
    let mut live = vec![false; rows.len()];
    // Runs row `i`: what it writes is no longer needed before it, what it reads is.
    let run = |i: usize, whole: bool, needed: &mut HashSet<Loc>, live: &mut [bool]| {
        let s = &sigs[i];
        live[i] = true;
        writes(s).iter().for_each(|w| {
            needed.remove(w);
        });
        let reads = match (&s.kv_w_reads, whole) {
            (Some(kv), false) => kv.as_slice(),
            _ => s.reads.as_slice(),
        };
        needed.extend(reads.iter().map(|&r| Loc::Slot(r)));
        needed.extend(shared(s.op_scratch, Loc::OpScratch));
        needed.extend(shared(s.codec_staging, Loc::CodecStaging));
        needed.extend(shared(s.draft_window, Loc::DraftWindow));
    };
    let mut i = rows.len();
    while i > 0 {
        i -= 1;
        if let Some(marker) = outermost[i] {
            // `i` is the loop's last row: the walk meets it first.
            let body = marker + 1..=i;
            let runs = body.clone().any(|r| {
                let s = &sigs[r];
                !s.metadata && !cut(s) && (root(s) || writes(s).iter().any(|w| needed.contains(w)))
            });
            if runs {
                for r in body.rev().filter(|&r| !sigs[r].metadata && !cut(&sigs[r])) {
                    run(r, true, &mut needed, &mut live);
                }
            }
            i = marker;
            continue;
        }
        let s = &sigs[i];
        if s.metadata || cut(s) {
            continue;
        }
        let read = writes(s).iter().any(|w| needed.contains(w));
        if read || root(s) {
            run(i, read, &mut needed, &mut live);
        }
    }
    live
}

/// THE MTL4 fences: a row fences when it reads a buffer pending a write (RAW), writes one
/// pending a write or read (WAW/WAR), or touches a KV layer or the op scratch pending a
/// conflicting access. The first dispatch never fences; a fence clears everything pending;
/// metadata rows are invisible. The rows one construct expanded to (`HazardSig::group`) fence as
/// ONE: the first on the union of their accesses, every later one unconditionally.
///
/// The fence carries its hazard CLASS: RAW is [`Fence::Coherent`] (the reader must observe the
/// prior write through the caches), WAR/WAW are [`Fence::Ordered`] (ordering suffices — no one
/// reads what these order).
pub fn hazard_fences<'a>(sigs: impl Iterator<Item = &'a HazardSig>) -> Vec<Fence> {
    let sigs: Vec<&HazardSig> = sigs.collect();
    let mut pending = Pending::default();
    let (mut flags, mut first, mut i) = (Vec::with_capacity(sigs.len()), true, 0);
    while i < sigs.len() {
        if sigs[i].metadata {
            flags.push(Fence::None);
            i += 1;
            continue;
        }
        let g = sigs[i].group;
        let rest = sigs[i + 1..].iter();
        let end = i + 1 + rest.take_while(|s| g.is_some() && s.group == g).count();
        let need = (!first)
            .then(|| {
                sigs[i..end]
                    .iter()
                    .filter_map(|s| pending.conflicts(s))
                    .max()
            })
            .flatten();
        if need.is_some() {
            pending = Pending::default();
        }
        sigs[i..end].iter().for_each(|s| pending.add(s));
        first = false;
        flags.push(need.unwrap_or(Fence::None));
        // Intra-group later rows: the construct's own sub-commands (e.g. a
        // SplitK partial-writer → reduce pair) read what an earlier row of
        // the same construct wrote — RAW, so Coherent.
        flags.extend(std::iter::repeat_n(Fence::Coherent, end - i - 1));
        i = end;
    }
    flags
}

/// What the walk has seen written and read since the last fence.
#[derive(Default)]
struct Pending {
    w: HashSet<Slot>,
    r: HashSet<Slot>,
    kv_w: HashSet<LayerId>,
    kv_r: HashSet<LayerId>,
    op_scratch: Access,
    codec_staging: Access,
    draft_window: Access,
}

impl Pending {
    /// The fence class this row needs against what is pending, if any:
    /// `Some(Coherent)` when it READS a pending write (RAW — it must
    /// observe the write through the caches), `Some(Ordered)` when it
    /// only writes over pending state (WAW/WAR — ordering suffices).
    fn conflicts(&self, s: &HazardSig) -> Option<Fence> {
        // RAW: every read conflict needs the write visible.
        let raw = s.reads.iter().any(|x| self.w.contains(x))
            || s.kv_r.is_some_and(|l| self.kv_w.contains(&l))
            || (s.op_scratch == Access::Read && self.op_scratch == Access::Write)
            || (s.codec_staging == Access::Read && self.codec_staging == Access::Write)
            || (s.draft_window == Access::Read && self.draft_window == Access::Write);
        if raw {
            return Some(Fence::Coherent);
        }
        // WAW/WAR: writes over pending state, or a KV/scratch write over a
        // pending read or write. A scratch `Write` over a pending `Write` is
        // Coherent, not Ordered: `Access::Write` is "written (and read)" —
        // the row may read what the pending write left there.
        if s.op_scratch == Access::Write && self.op_scratch == Access::Write
            || s.codec_staging == Access::Write && self.codec_staging == Access::Write
            || s.draft_window == Access::Write && self.draft_window == Access::Write
        {
            return Some(Fence::Coherent);
        }
        let waw_war = s
            .writes
            .iter()
            .any(|x| self.w.contains(x) || self.r.contains(x))
            || s.kv_w
                .is_some_and(|l| self.kv_w.contains(&l) || self.kv_r.contains(&l))
            || (s.op_scratch == Access::Write && self.op_scratch == Access::Read)
            || (s.codec_staging == Access::Write && self.codec_staging == Access::Read)
            || (s.draft_window == Access::Write && self.draft_window == Access::Read);
        waw_war.then_some(Fence::Ordered)
    }

    fn add(&mut self, s: &HazardSig) {
        self.w.extend(s.writes.iter().copied());
        self.r.extend(s.reads.iter().copied());
        self.kv_w.extend(s.kv_w);
        self.kv_r.extend(s.kv_r);
        self.op_scratch = self.op_scratch.max(s.op_scratch);
        self.codec_staging = self.codec_staging.max(s.codec_staging);
        self.draft_window = self.draft_window.max(s.draft_window);
    }
}

/// THE ROLL PROOF: `candidate` with every loop expanded — a body row `i·stride` layers on per
/// iteration, nesting summed — must be exactly `unrolled`: rows, fences, and weight sites
/// (a rolled body binds the same source families every iteration; only the layer advances).
pub fn proves(
    candidate: &Assembled,
    flags: &[Fence],
    unrolled: &Assembled,
    unrolled_flags: &[Fence],
) -> Result<(), String> {
    fn expand(rows: &[StepRow], at: usize, base: u32, out: &mut Vec<(StepRow, usize)>) {
        let mut k = 0;
        while k < rows.len() {
            match &rows[k] {
                &StepRow::Loop {
                    iters,
                    body,
                    stride,
                } => {
                    let b = k + 1..k + 1 + body.0 as usize;
                    for it in 0..iters.0 {
                        expand(&rows[b.clone()], at + b.start, base + it * stride.0, out);
                    }
                    k = b.end;
                }
                StepRow::Step(s, gate) => {
                    out.push((StepRow::Step(s.clone().advanced(base), *gate), at + k));
                    k += 1;
                }
            }
        }
    }
    let mut expanded = Vec::new();
    expand(&candidate.rows, 0, 0, &mut expanded);
    if expanded.len() != unrolled.rows.len() {
        return Err(format!(
            "expanded len {} != original {}",
            expanded.len(),
            unrolled.rows.len()
        ));
    }
    for (i, ((a, _), b)) in expanded.iter().zip(&unrolled.rows).enumerate() {
        if a != b {
            return Err(format!("row {i}: original={b:?} expanded={a:?}"));
        }
    }
    for (i, ((_, k), b)) in expanded.iter().zip(unrolled_flags).enumerate() {
        if flags[*k] != *b {
            return Err(format!(
                "fence row {i}: original={b:?} expanded={:?}",
                flags[*k]
            ));
        }
    }
    for (i, ((_, k), b)) in expanded.iter().zip(&unrolled.sites).enumerate() {
        if candidate.sites[*k] != *b {
            let a = &candidate.sites[*k];
            return Err(format!("site row {i}: original={b:?} expanded={a:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(reads: &[u32], writes: &[u32], group: Option<u32>) -> HazardSig {
        HazardSig {
            reads: reads.iter().map(|s| Slot(*s)).collect(),
            writes: writes.iter().map(|s| Slot(*s)).collect(),
            group: group.map(ExpansionId),
            ..HazardSig::default()
        }
    }

    /// A construct's rows fence as ONE: the first on every member's accesses, the rest always.
    #[test]
    fn a_constructs_rows_fence_as_one() {
        use Fence::{Coherent, None as No};
        // Alone, row 1 has nothing pending to fence on; row 2 reads row 0's write.
        let alone = [
            sig(&[], &[1], None),
            sig(&[2], &[], None),
            sig(&[1], &[3], None),
        ];
        assert_eq!(hazard_fences(alone.iter()), [No, No, Coherent]);
        let one = [
            sig(&[], &[1], None),
            sig(&[2], &[], Some(0)),
            sig(&[1], &[3], Some(0)),
        ];
        // The group's first row fences Coherent (row 2's RAW is the union's
        // strongest conflict); the group's later rows read what the first
        // wrote — Coherent.
        assert_eq!(hazard_fences(one.iter()), [No, Coherent, Coherent]);
    }

    /// The op scratch is one location: a write fences on any pending access, a read on a write.
    #[test]
    fn the_op_scratch_is_one_location() {
        use Fence::{Coherent, None as No};
        let scratch = |op_scratch| HazardSig {
            op_scratch,
            ..HazardSig::default()
        };
        let rows = [Access::Read, Access::Read, Access::Write, Access::Read].map(scratch);
        // Write-after-read = Ordered; the read after that write = RAW = Coherent.
        assert_eq!(
            hazard_fences(rows.iter()),
            [No, No, Fence::Ordered, Coherent]
        );
    }

    fn cache_writes(rows: &[StepRow], sigs: &[HazardSig]) -> Vec<bool> {
        play_live(rows, sigs)
            .iter()
            .map(|p| p.cache_writes)
            .collect()
    }

    fn result(rows: &[StepRow], sigs: &[HazardSig]) -> Vec<bool> {
        play_live(rows, sigs).iter().map(|p| p.result).collect()
    }

    fn steps(n: usize) -> Vec<StepRow> {
        vec![StepRow::Step(MetalStep::SpliceMmEmbeds(Slot(0)), None); n]
    }

    fn marker() -> HazardSig {
        HazardSig {
            metadata: true,
            ..HazardSig::default()
        }
    }

    fn looped(iters: u32, body: u32) -> StepRow {
        StepRow::Loop {
            iters: st::LoopIters(iters),
            body: st::BodyLen(body),
            stride: st::LayerStride(1),
        }
    }

    /// A forward reading only its cache writes runs what they need and no more: the rope append
    /// writing the KV needs K and V — their projections, the norm and the projection under those —
    /// but not the Q it rotates beside them, its split, nor the attention and MLP after it. A row
    /// writing a recurrent state runs, and so do the rows its reads need.
    #[test]
    fn a_cache_only_forward_runs_what_its_cache_writes_need() {
        let rope = |q, k, v| HazardSig {
            kv_w: Some(LayerId(0)),
            kv_w_reads: Some(vec![Slot(k), Slot(v)]),
            ..sig(&[q, k, v], &[q, k, v], None)
        };
        // fc (0 -> 1); norm (1 -> 2); q, k, v projections (2 -> 3, 4, 5); q split (3 -> 6, 7);
        // the rope append (6, 4, 5); attention (6 -> 8); o projection (8 -> 9); MLP (9 -> 10).
        let sigs = [
            sig(&[0], &[1], None),
            sig(&[1], &[2], None),
            sig(&[2], &[3], None),
            sig(&[2], &[4], None),
            sig(&[2], &[5], None),
            sig(&[3], &[6, 7], None),
            rope(6, 4, 5),
            sig(&[6], &[8], None),
            sig(&[8], &[9], None),
            sig(&[9], &[10], None),
        ];
        let want = [
            true, true, false, true, true, false, true, false, false, false,
        ];
        assert_eq!(cache_writes(&steps(sigs.len()), &sigs), want);

        // A recurrent state's writer runs, with what it reads. Row 0's and row 3's writes are read
        // by nothing that runs.
        let state = HazardSig {
            state_w: true,
            ..sig(&[2], &[3], None)
        };
        let sigs = [
            sig(&[0], &[9], None),
            sig(&[1], &[2], None),
            state,
            sig(&[7], &[8], None),
        ];
        assert_eq!(
            cache_writes(&steps(sigs.len()), &sigs),
            [false, true, true, false]
        );
    }

    /// A loop runs as a unit: whole — every row of it, the Q a rope append in it rotates included
    /// — when one of its rows writes a cache or a location a running row after it reads; not at all
    /// when none does, though a row before it writes what it reads.
    #[test]
    fn a_loop_runs_whole_or_not_at_all() {
        let kv = HazardSig {
            kv_w: Some(LayerId(0)),
            kv_w_reads: Some(vec![Slot(3)]),
            ..sig(&[2, 3], &[], None)
        };
        // 0 -> 1 -> 2; a loop writing KV from 2 (2 -> 3, then its writer); 4 -> 5; a loop over 5
        // (5 -> 6 -> 5) no running row reads; 1 -> 7, its last read nowhere.
        let sigs = [
            sig(&[0], &[1], None),
            sig(&[1], &[2], None),
            marker(),
            sig(&[2], &[3], None),
            kv,
            sig(&[4], &[5], None),
            marker(),
            sig(&[5], &[6], None),
            sig(&[6], &[5], None),
            sig(&[1], &[7], None),
        ];
        let mut rows = steps(sigs.len());
        rows[2] = looped(2, 2);
        rows[6] = looped(3, 2);
        assert_eq!(
            cache_writes(&rows, &sigs),
            [
                true, true, false, true, true, false, false, false, false, false
            ]
        );
    }

    /// A forward reading only its result runs what the result needs — through a loop it reads —
    /// and no cache writer it does not read: Splash's drafter's block draft leaves its context
    /// loop's ring commit and the projection only that loop reads to the play of its cache writes,
    /// which runs them and nothing of the block.
    #[test]
    fn a_result_only_forward_runs_what_its_result_needs() {
        let commit = HazardSig {
            kv_w: Some(LayerId(0)),
            ..sig(&[2], &[], None)
        };
        let attention = HazardSig {
            kv_r: Some(LayerId(0)),
            ..sig(&[4], &[4], None)
        };
        let select = HazardSig {
            result: true,
            op_scratch: Access::Write,
            ..sig(&[5], &[], None)
        };
        // fc and norm over the target's rows (0 -> 1); the context loop (1 -> 2, its commit); the
        // embedding (3 -> 4); the block loop (4 -> 4, reading the ring); the head (4 -> 5); select.
        let sigs = [
            sig(&[0], &[1], None),
            marker(),
            sig(&[1], &[2], None),
            commit,
            sig(&[3], &[4], None),
            marker(),
            attention,
            sig(&[4], &[5], None),
            select,
        ];
        let mut rows = steps(sigs.len());
        rows[1] = looped(6, 2);
        rows[5] = looped(6, 1);
        assert_eq!(
            result(&rows, &sigs),
            [false, false, false, false, true, false, true, true, true]
        );
        assert_eq!(
            cache_writes(&rows, &sigs),
            [true, false, true, true, false, false, false, false, false]
        );
    }

    /// The class is the point: a WAW fence orders (Ordered), a RAW fence must
    /// observe the write through the caches (Coherent). Issue #295 — the
    /// m≥2 router NormedGemv read a just-written hidden state through an
    /// Ordered fence and saw stale bytes ~50% of runs.
    #[test]
    fn raw_fences_coherent_and_waw_orders() {
        use Fence::{Coherent, None as No, Ordered};
        let rows = [
            sig(&[], &[1], None), // writes slot 1
            sig(&[], &[1], None), // WAW on slot 1 → Ordered
            sig(&[1], &[], None), // RAW on slot 1 → Coherent
        ];
        assert_eq!(hazard_fences(rows.iter()), [No, Ordered, Coherent]);
    }
}
