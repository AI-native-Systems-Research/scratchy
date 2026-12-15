// SPDX-License-Identifier: Apache-2.0
//! PD-wavefront task **T2b** — the macro→wavefront bridge.
//!
//! Translate a decode FUF into a
//! [`scratchy_subtile::lower::LoweringInput`] and hand it to
//! [`scratchy_subtile::lower::lower`], so a real Llama-3.2-1B forward
//! flows through the host-validated subtile pipeline (DAG eval + tape
//! player + wavefront scheduler).
//!
//! This is the one piece that *cannot* be `cargo test`-ed on a Mac (the
//! macro crate's test suite is cuda-coupled), so it is kept deliberately
//! thin and mechanical: every structural decision it makes — embed
//! becomes a read-only `Source`, `rope_append` splits into a Q-side
//! `RopeRotate` + a K-side `RopeAppend` (the GPU cache-write) with the
//! un-roped V aliasing the V-proj output, `attention` reads the prefix KV
//! cache as `Source` segments + the new token as `Sub` edges, `lm_head` is
//! the result — is mirrored exactly
//! by the Mac-testable `full_forward_bit_exact` test in
//! `scratchy_subtile::lower`. The bridge resolves shapes and wires
//! edges; the decomposition *semantics* it targets are already proven
//! bit-exact vs `cpu_golden` there.
//!
//! Coarse granularity (one subtile per op) per the plan: split-K /
//! N-block tiling and the inter-op slicing it needs are layered on at
//! the scheduler, not here.
//!
//! Scope: the Llama-3.2 decode op set (`Embed`, `RmsNorm`, `Gemm`,
//! `RopeAppend`, `Attention`, `Silu`, `Mul`, `Add`). Anything else
//! (MoE, MLA, sliding-window / interleaved rope, vision, TP collectives)
//! is surfaced as [`BridgeError::UnsupportedOp`] — never silently
//! skipped. The drive treats any error as "no wavefront lowering for
//! this model" and continues; this never gates a normal build.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};

use scratchy_ir::model_facts::ModelFacts;
use scratchy_subtile::extent::{DimId, Dims, Extent};
use scratchy_subtile::handoff::{BundleTensor, Expansion, ExpansionId};
use scratchy_subtile::lower::{
    AffineInt4, ArchOp, ColsDim, ExpertQuant, ExpertWeight, GemmWeight, InputRef, LoweringInput,
    OpDesc,
};
use scratchy_subtile::subtile_ir::{
    AttnMask, DraftConvStage, EwKind, ExpertBody, ExpertBundle, ExpertProj, GainConvention,
    GatedAct, NumExperts, RopeFormTag, RouterBundle, RowScale, SharedExpertBound, SourceShape,
    SubOp, TopK,
};

use crate::classified::{ExternKind, OpKind, UnrollIndex};
use crate::config::ModelParams;
use crate::dim::{Dim, Shape, canonical_mul};
use crate::fuf::{Fuf, FufInput, FufNode, TileId};
use crate::quantization::StorageFormat;
use crate::shape::Inferred;
use crate::weight_vocab::{eval_shape_with, gemm_nk_from_fuf};

/// Why a FUF couldn't be lowered to a wavefront `LoweringInput`. Always
/// surfaced (logged by the drive), never papered over.
#[derive(Debug)]
pub enum BridgeError {
    /// FUF op kind outside the coarse Llama-3.2 decode set.
    UnsupportedOp { tile: TileId, op: OpKind },
    /// A tile's (or an upstream tile's) output didn't close to a
    /// concrete shape under `bounds`: a dim referenced a missing config
    /// bound.
    UnresolvedShape { tile: TileId, what: &'static str },
    /// A tile referenced a `(TileId, slot)` the walk hadn't produced —
    /// FUF not in ascending-id topological order, or a bad slot.
    DanglingInput { tile: TileId, dep: TileId, slot: u8 },
    /// An op's inputs didn't match the arity / kinds the bridge expects
    /// for that `OpKind`.
    MalformedOp {
        tile: TileId,
        op: OpKind,
        detail: &'static str,
    },
    /// A required model scalar (e.g. `rms_norm_eps`) was absent.
    MissingScalar { key: &'static str },
    /// A required integer bound (e.g. `head_dim`) was absent.
    MissingBound { key: &'static str },
    /// The graph holds an op that reads the model's attention facts (an attention, a rope, a
    /// draft ring op) but the model states no attention facts. Raised ONCE, at the bridge
    /// entry, before the walk — no per-arm presence check exists below it.
    NoAttentionFacts,
    /// A multi-head latent attention op in a graph whose model facts state no latent KV rows.
    NoLatentFacts { tile: TileId },
    /// The FUF produced no result op (empty, or the last tile wasn't a
    /// value-producing op).
    NoResult,
    /// The walk minted two embed rows ([`scratchy_subtile::handoff::TwoEmbedRows`]).
    TwoEmbedRows(scratchy_subtile::handoff::TwoEmbedRows),
    /// An RmsNorm's folded `w + offset` gain is neither the `w` nor the `(1 + w)` convention, and no
    /// kernel implements a third — rounding it to the nearest would scale every normalized
    /// activation by the wrong constant.
    UnknownGainConvention { tile: TileId, offset: f32 },
    /// A Gemm's weight carries a quantization `StorageFormat` the SDSC/wavefront lowering does not yet
    /// emit (fp8 needs the weight_scale wired as a 3rd Gemm input + 1-byte staging; int4/ggml unwired).
    /// A build-time refusal — NOT a silent mis-lower of a packed weight as dense fp16.
    UnsupportedWeight { tile: TileId, detail: &'static str },
    /// NO KERNEL takes this shape at all — not a gap in the bridge, a gap
    /// in the kernels. Distinct from
    /// [`Self::UnsupportedWeight`] because the two are handled
    /// differently: this one is TOLERATED the way the runtime-lowering
    /// path tolerated it (the preset bakes an empty variant list and
    /// the pool refuses at load), while a bridge gap must stay fatal
    /// or the front-end swap silently drops a tile.
    NoKernel { tile: TileId, detail: &'static str },
    /// A MoE's config declares an expert activation no expert body realizes.
    UnrealizedExpertActivation { tile: TileId, act: String },
}

impl BridgeError {
    /// See [`Self::NoKernel`].
    pub fn is_no_kernel(&self) -> bool {
        matches!(self, Self::NoKernel { .. })
    }
}

impl std::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedOp { tile, op } => {
                write!(
                    f,
                    "tile {} op {op:?} is outside the coarse decode set",
                    tile.get()
                )
            }
            Self::UnresolvedShape { tile, what } => {
                write!(
                    f,
                    "tile {} {what} did not close to a concrete shape",
                    tile.get()
                )
            }
            Self::DanglingInput { tile, dep, slot } => write!(
                f,
                "tile {} reads ({}, slot {}) which was not produced yet",
                tile.get(),
                dep.get(),
                slot
            ),
            Self::MalformedOp { tile, op, detail } => {
                write!(f, "tile {} op {op:?}: {detail}", tile.get())
            }
            Self::MissingScalar { key } => write!(f, "model scalar `{key}` missing"),
            Self::MissingBound { key } => write!(f, "config bound `{key}` missing"),
            Self::NoAttentionFacts => write!(
                f,
                "the graph has attention ops but the model states no attention facts"
            ),
            Self::NoLatentFacts { tile } => write!(
                f,
                "tile {}: a multi-head latent attention op, but the model facts state no latent \
                 KV rows",
                tile.get()
            ),
            Self::NoResult => write!(f, "FUF produced no result op"),
            Self::TwoEmbedRows(e) => write!(f, "{e}"),
            Self::UnknownGainConvention { tile, offset } => write!(
                f,
                "tile {} rmsnorm gain offset {offset} is neither the w nor the (1+w) convention, \
                 and no kernel implements a third",
                tile.get()
            ),
            Self::NoKernel { tile, detail } => {
                write!(f, "tile {}: {detail}", tile.get())
            }
            Self::UnrealizedExpertActivation { tile, act } => write!(
                f,
                "tile {} moe_block: the config declares expert activation `{act}`, which no \
                 expert body realizes (a gated `silu` bank or an ungated `relu2` one)",
                tile.get()
            ),
            Self::UnsupportedWeight { tile, detail } => {
                write!(
                    f,
                    "tile {} gemm weight scheme not lowered: {detail}",
                    tile.get()
                )
            }
        }
    }
}

impl std::error::Error for BridgeError {}

/// What real tensor each wavefront `Source` is bound to at run time —
/// parallel to [`LoweringInput::sources`]. The bridge anonymizes sources
/// to bare shapes; this manifest is how the Tier-B host executor (and
/// later the GPU tape player) maps `SourceId(i)` back to a concrete
/// buffer. `Weight` carries the raw [`crate::classified::WeightId`] +
/// unrolled index (resolve to a tensor name via the same `Program`).
pub use scratchy_subtile::handoff::{LoweredDecode, SourceBinding};

/// Lightweight stats for the macro-time dump.
#[derive(Debug, Clone)]
pub struct BridgeStats {
    pub fuf_tiles: usize,
    pub sources: usize,
    pub ops: usize,
    /// `(op kind name, count)`, sorted by name.
    pub op_histogram: Vec<(&'static str, usize)>,
    /// Source bindings bucketed: weights, prefix-KV pairs, and the
    /// fixed singletons (embed/cos/sin).
    pub weight_sources: usize,
    pub prefix_sources: usize,
}

/// One producer of a FUF `(tile, slot)`: either a wavefront op output,
/// or a graph `Source` (embed becomes a source; a `rope_append`'s
/// un-roped V slot aliases the V-proj op output, which is itself an
/// `Op`, so that case stays `Op` here).
#[derive(Clone, Copy)]
enum Producer {
    Op(usize),
    Ext(usize),
}

impl Producer {
    fn as_input_ref(self) -> InputRef {
        match self {
            Producer::Op(j) => InputRef::Op(j),
            Producer::Ext(e) => InputRef::Ext(e),
        }
    }
}

/// One wavefront `Source`: its shape, and the real tensor it is bound to.
struct BoundSource {
    shape: SourceShape,
    binding: SourceBinding,
}

/// Mutable bridge state threaded through the FUF walk.
struct Builder<'a> {
    fuf: &'a Fuf,
    inferred: &'a Inferred,
    model: &'a ModelParams,
    /// Folded `w + scalar` gain offsets, keyed by the ADD tile id.
    /// A consuming rmsnorm carries the value as `gain_offset`; the
    /// declared-offset case (kernel const) records 0.0.
    gain_offsets: HashMap<u32, f32>,
    /// Per rmsnorm OP index: the folded gain-Add's tile id.
    norm_gain_add_tiles: HashMap<usize, u32>,
    bounds: BTreeMap<String, u64>, // model bounds + num_tokens=1
    sources: Vec<BoundSource>,
    /// The dims every source's and op's extents name.
    dims: Dims,
    /// The token count `m`, of its bound `num_tokens`.
    tokens: Extent,
    ops: Vec<OpDesc>,
    /// FUF `(tile_id, slot)` → its producer in the wavefront graph.
    produced: HashMap<(u32, u8), Producer>,
    /// Dedup weight sources by `(WeightId, index)`.
    weight_src: HashMap<(u32, Option<UnrollIndex>), usize>,
    /// Shared cos / sin source indices, keyed by the rope's FULL column width
    /// (`heads * head_dim`). The rotary row is provided pre-tiled to that width
    /// by the host worker — the sendnn graph multiplies activations by it
    /// directly (an in-graph `Concat`-tile of an identical `[1, head_dim]` row
    /// crashes the DeepTools partitioner; see `guard_known_crash_patterns`).
    /// GQA needs two widths (Q: `n_q_heads*hd`, K: `n_kv_heads*hd`). The eval /
    /// every target's consumers read the first `head_dim` and broadcast, so a
    /// wider source is backward-compatible for them.
    cos_sin: BTreeMap<(u32, bool), (usize, usize)>,
    /// Prefix KV-cache source pair `(prefix_k, prefix_v)` per kv-cache
    /// extern index (one per layer).
    prefix: HashMap<(u64, u32), (usize, usize)>,
    eps: f32,
    m: u32,
    /// Whether a dense expert bank lowers or is refused ([`DenseExperts`]).
    dense_experts: DenseExperts,
    /// Modeled prefix length for the KV-cache `Source` rows (structural;
    /// the host eval / GPU player binds the real length at run time).
    prefix_len: u32,
    /// The pool `Source`'s rows — the context plus any extra rows
    /// ([`KvPool::rows`]); the prefix `Source` segments are pushed at this
    /// size, so a pool larger than its context bakes `Source`s that span
    /// it while `valid_len` stays the context.
    pool_rows: u32,
    /// Parallel to `ops`: the construct each op was expanded from.
    op_expansion: Vec<Option<Expansion>>,
    /// The construct being expanded, while its ops are pushed.
    expanding: Option<ExpansionId>,
    expansions: u32,
}

/// The expert half of a MoE block, which every router shares.
struct Experts {
    experts: NumExperts,
    k: TopK,
    /// `k`, of its bound.
    top_k: Extent,
    inter: Extent,
    hidden: Extent,
    weight: ExpertWeight,
    bundle: ExpertBundle,
    body: ExpertBody,
    shared: SharedExpertBound,
}

impl<'a> Builder<'a> {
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

    fn push_desc(&mut self, op: ArchOp, inputs: Vec<InputRef>, cols: ColsDim) -> usize {
        let idx = self.ops.len();
        self.ops.push(OpDesc {
            op,
            m: self.tokens,
            inputs,
            cols,
        });
        let guard = None;
        let expansion = self.expanding.map(|id| Expansion { id, guard });
        self.op_expansion.push(expansion);
        idx
    }

    fn push(&mut self, op: ArchOp, inputs: &[usize]) -> usize {
        self.push_op(op, inputs.iter().map(|&i| InputRef::Op(i)).collect())
    }

    /// Open the next construct's expansion: every op pushed until it closes shares its id.
    fn expand(&mut self) {
        self.expanding = Some(ExpansionId::new(self.expansions));
        self.expansions += 1;
    }

    /// Each row's `k` highest-scoring experts, from the router's `logits`.
    fn route_top_k(&mut self, logits: usize, k: TopK, top_k: Extent) -> usize {
        let sorted = self.push(SubOp::RouteArgsort, &[logits]);
        self.push_own(
            SubOp::RouteTopK { k },
            vec![InputRef::Op(sorted)],
            top_k.dim(),
        )
    }

    /// The expert half: the `(token, expert)` pairs of `x` sorted by expert, projected by
    /// `bank` and activated as the expert body says, projected back, restored to token order,
    /// summed by `scores`. Closes the expansion; returns the sum.
    ///
    /// `bank` resolves one projection's WEIGHT and SCALE sources — the two are separate
    /// launch tensors (a bundle holds both), so an affine or fp8 bank's matmul binds them as
    /// operands 2 and 3. A dense bank has no scale: its matmul binds the weight alone, as operand 2.
    fn experts(
        &mut self,
        x: InputRef,
        indices: usize,
        scores: usize,
        bank: &dyn Fn(ExpertProj) -> (InputRef, InputRef),
        e: Experts,
    ) -> usize {
        let (k, weight, bundle) = (e.k, e.weight, e.bundle);
        let matmul = |proj, n| SubOp::ExpertMatmul {
            proj,
            n,
            k,
            weight,
            bundle,
        };
        let sort = SubOp::ExpertSort {
            experts: e.experts,
            k,
            bundle,
        };
        let (inter, hidden) = (e.inter, e.hidden);
        let pairs_of = |me: &mut Self, w: Extent| me.product(w, e.top_k).dim();
        let (inter_pairs, hidden_pairs) = (pairs_of(self, inter), pairs_of(self, hidden));
        let pairs = self.push_own(sort, vec![x, InputRef::Op(indices)], hidden_pairs);
        let rows = |r: usize, w: InputRef, s: InputRef| match weight {
            ExpertWeight::Affine(_) | ExpertWeight::Fp8Dynamic => {
                vec![InputRef::Op(r), InputRef::Op(pairs), w, s]
            }
            ExpertWeight::Dense => vec![InputRef::Op(r), InputRef::Op(pairs), w],
        };
        let act = match e.body {
            ExpertBody::Gated(act) => {
                let (gw, gs) = bank(ExpertProj::Gate);
                let gate = matmul(ExpertProj::Gate, inter.len());
                let gate = self.push_own(gate, rows(pairs, gw, gs), inter_pairs);
                let (uw, us) = bank(ExpertProj::Up);
                let up = matmul(ExpertProj::Up, inter.len());
                let up = self.push_own(up, rows(pairs, uw, us), inter_pairs);
                self.push(SubOp::ExpertGatedAct { act }, &[gate, up])
            }
            ExpertBody::Ungated(act) => {
                let (uw, us) = bank(ExpertProj::Up);
                let up = matmul(ExpertProj::Up, inter.len());
                let up = self.push_own(up, rows(pairs, uw, us), inter_pairs);
                self.push(SubOp::ExpertAct { act }, &[up])
            }
        };
        let (dw, ds) = bank(ExpertProj::Down);
        let down = matmul(ExpertProj::Down, hidden.len());
        let down = self.push_own(down, rows(act, dw, ds), hidden_pairs);
        let tokens = self.push(SubOp::ExpertUnsort, &[down, pairs]);
        let combine = SubOp::ExpertCombine {
            hidden: hidden.len(),
            shared: e.shared,
        };
        let sum = self.push_own(
            combine,
            vec![InputRef::Op(tokens), InputRef::Op(scores)],
            hidden.dim(),
        );
        self.expanding = None;
        sum
    }

    /// The bound `key`'s extent: its value under the walk's bounds, of `Dim::Bound(key)`.
    fn bound(&mut self, key: &str) -> Option<Extent> {
        let n = *self.bounds.get(key)? as u32;
        Some(self.dims.extent(Dim::Bound(key.to_string()), n))
    }

    /// `dim`'s extent under the walk's bounds.
    fn extent(&mut self, dim: &Dim) -> Option<Extent> {
        let n = crate::weight_vocab::eval_dim_with(dim, &self.bounds)? as u32;
        Some(self.dims.extent(dim.clone(), n))
    }

    /// The extent `n` a typed fact or a config read states: of the first of `keys` the walk's
    /// bounds give that value, else the literal — the number is then a fact of its own.
    fn fact(&mut self, keys: &[&str], n: u32) -> Extent {
        for key in keys {
            if let Some(e) = self.bound(key).filter(|e| e.len() == n) {
                return e;
            }
        }
        Extent::lit(n)
    }

    /// The kv width `n` of `layer`'s cache: the extent its rotary writer's prefix source was
    /// pushed at, else the fact's own.
    fn kv_width(&mut self, layer: u64, n: u32) -> Extent {
        match self.prefix.get(&(layer, n)) {
            Some(&(pk, _)) => self.sources[pk].shape.cols,
            None => self.fact(&["kv_dim", "k_global_dim"], n),
        }
    }

    /// The rope head dim `n`'s extent, stated to the graph as its [`DimFact::HeadDim`].
    fn rope_head(&mut self, n: u32) -> Extent {
        let e = self.fact(&["head_dim", "global_head_dim"], n);
        self.dims
            .state(scratchy_subtile::extent::DimFact::HeadDim, e);
        e
    }

    /// `a · b`, the product's dim interned.
    fn product(&mut self, a: Extent, b: Extent) -> Extent {
        let dim = canonical_mul(vec![self.dims.dim(a.dim()), self.dims.dim(b.dim())]);
        self.dims.extent(dim, a.len() * b.len())
    }

    fn push_source(&mut self, rows: Extent, cols: Extent, binding: SourceBinding) -> usize {
        let e = self.sources.len();
        self.sources.push(BoundSource {
            shape: SourceShape { rows, cols },
            binding,
        });
        e
    }

    /// Resolve a Tile / Weight input to an `InputRef`. Externs and
    /// scalars are op-specific and must be handled by the caller.
    fn resolve(&mut self, tile: TileId, inp: &FufInput) -> Result<InputRef, BridgeError> {
        match inp {
            FufInput::Tile { id, slot } => match self.produced.get(&(id.get(), *slot)) {
                Some(p) => Ok(p.as_input_ref()),
                None => Err(BridgeError::DanglingInput {
                    tile,
                    dep: *id,
                    slot: *slot,
                }),
            },
            FufInput::Weight { id, index, .. } => {
                let e = self.weight_source(tile, id.get(), *index)?;
                Ok(InputRef::Ext(e))
            }
            FufInput::Extern { .. } => Err(BridgeError::MalformedOp {
                tile,
                op: self.fuf.get(tile).op,
                detail: "extern input not valid here",
            }),
            FufInput::Scalar(_) => Err(BridgeError::MalformedOp {
                tile,
                op: self.fuf.get(tile).op,
                detail: "scalar input not valid here",
            }),
        }
    }

    /// Get-or-create the dedup'd source for a weight reference.
    fn weight_source(
        &mut self,
        tile: TileId,
        id: u32,
        index: Option<UnrollIndex>,
    ) -> Result<usize, BridgeError> {
        if let Some(&e) = self.weight_src.get(&(id, index)) {
            return Ok(e);
        }
        let shape = self
            .inferred
            .weights
            .get(&crate::classified::WeightId::new(id))
            .ok_or(BridgeError::UnresolvedShape {
                tile,
                what: "weight (no inferred shape)",
            })?;
        let unresolved = BridgeError::UnresolvedShape {
            tile,
            what: "weight shape has unresolved dim",
        };
        let shape: Shape = shape.clone();
        let (rows, cols) = match shape.as_slice() {
            [n] => (Some(Extent::lit(1)), self.extent(n)),
            [r, c] => (self.extent(r), self.extent(c)),
            // Expert bundles are rank-3 `[experts, n, k]`; the tape
            // source is an opaque bundle — fold the leading dims.
            [e, r, c] => (
                self.extent(&canonical_mul(vec![e.clone(), r.clone()])),
                self.extent(c),
            ),
            other => {
                eprintln!("[to-wavefront] tile {} weight dims = {other:?}", tile.get());
                return Err(BridgeError::UnresolvedShape {
                    tile,
                    what: "weight rank not 1, 2 or 3",
                });
            }
        };
        let (Some(rows), Some(cols)) = (rows, cols) else {
            return Err(unresolved);
        };
        let e = self.push_source(rows, cols, SourceBinding::Weight { id, index });
        self.weight_src.insert((id, index), e);
        Ok(e)
    }

    /// The single Tile or Weight input matching `pred`, resolved.
    fn input_at(&mut self, tile: TileId, idx: usize) -> Result<InputRef, BridgeError> {
        let inp = self
            .fuf
            .get(tile)
            .inputs
            .get(idx)
            .ok_or(BridgeError::MalformedOp {
                tile,
                op: self.fuf.get(tile).op,
                detail: "missing input at expected index",
            })?
            .clone();
        self.resolve(tile, &inp)
    }

    /// The output width of one tile slot (its shape's last dim), resolved to a concrete
    /// integer, with its dim. Rank-1 shapes are treated as `[1, n]`.
    fn out_cols(
        &mut self,
        tile: TileId,
        slot: usize,
        what: &'static str,
    ) -> Result<Extent, BridgeError> {
        let node = self.fuf.get(tile);
        let shape = node
            .outputs
            .get(slot)
            .ok_or(BridgeError::UnresolvedShape { tile, what })?;
        eval_shape_with(shape, &self.bounds).ok_or(BridgeError::UnresolvedShape { tile, what })?;
        let last = shape
            .last()
            .ok_or(BridgeError::UnresolvedShape { tile, what })?;
        self.extent(last)
            .ok_or(BridgeError::UnresolvedShape { tile, what })
    }

    /// Shared cos / sin sources pre-tiled to the rope's full column width
    /// `cols` (`heads * head_dim`), memoized per width. The worker fills them by
    /// tiling the per-position rotary row across heads; the sendnn graph reads
    /// them whole (no in-graph `Concat`-tile, which crashes the partitioner).
    fn cos_sin(&mut self, cols: Extent, local: bool) -> (usize, usize) {
        if let Some(cs) = self.cos_sin.get(&(cols.len(), local)) {
            return *cs;
        }
        let cos = self.push_source(self.tokens, cols, SourceBinding::Cos { local });
        let sin = self.push_source(self.tokens, cols, SourceBinding::Sin { local });
        self.cos_sin.insert((cols.len(), local), (cos, sin));
        (cos, sin)
    }

    /// The per-layer prefix-KV source pair at the CALLING CLASS's kv width.
    ///
    /// ⭐ THE WIDTH IS AN ARGUMENT, NOT A MODEL FACT. A hybrid model (gemma-4) has TWO attention
    /// classes — its sliding layers run (nkvh=8, hd=256) and its global layers (nkvh=1, hd=512) —
    /// so "the model's kv width" does not exist; each call site passes its own class's, read off
    /// the same class geometry the `AttnDecode` it feeds gets. Memoized per `(layer, width)`:
    /// one layer's K and V caches share a width, and a second call from the SAME class finds its
    /// pair; a wrong pairing would be caught by the SubtileIR shape validator, which refuses a
    /// cache region wider than its source.
    fn prefix_for(&mut self, layer: u64, kvdim: Extent) -> (usize, usize) {
        if let Some(pp) = self.prefix.get(&(layer, kvdim.len())) {
            return *pp;
        }
        // The pool's rows are the bake's KV pool, a number of its own.
        let rows = Extent::lit(self.pool_rows);
        let pk = self.push_source(rows, kvdim, SourceBinding::PrefixK { layer });
        let pv = self.push_source(rows, kvdim, SourceBinding::PrefixV { layer });
        self.prefix.insert((layer, kvdim.len()), (pk, pv));
        (pk, pv)
    }
}

/// The sliding window extent every sliding-attention tile reads — the one
/// source every target already trusts (`model.bounds["sliding_window"]`).
/// A sliding tile on a model with no such bound is a config error, named
/// here so it cannot become a default window that silently attends the
/// wrong span.
fn sliding_window_bound(
    tile: TileId,
    model: &ModelParams,
    op: OpKind,
) -> Result<std::num::NonZeroU32, BridgeError> {
    Ok(
        std::num::NonZeroU32::new(model.bounds.get("sliding_window").copied().ok_or(
            BridgeError::MalformedOp {
                tile,
                op,
                detail: "a sliding-attention tile, but the model config carries no \
                         `sliding_window` bound",
            },
        )? as u32)
        .expect(
            "`sliding_window` = 0 is not a window; NonZeroU32::new returns None \
             only for 0, and a config with 0 is malformed",
        ),
    )
}

/// A per-head matmul's heads and each block's depth: its weight's `[heads, k, n_head]` shape.
fn head_blocks(
    tile: TileId,
    node: &FufNode,
    bounds: &BTreeMap<String, u64>,
    inferred: &Inferred,
) -> Result<(u32, u32), BridgeError> {
    let unresolved = BridgeError::UnresolvedShape {
        tile,
        what: "head_matmul weight blocks",
    };
    let Some(FufInput::Weight { id, .. }) = node.inputs.get(1) else {
        return Err(BridgeError::MalformedOp {
            tile,
            op: node.op,
            detail: "head_matmul's second input is not a weight",
        });
    };
    let shape = (inferred
        .weights
        .get(&crate::classified::WeightId::new(id.get())))
    .ok_or(unresolved)?;
    match eval_shape_with(shape, bounds).as_deref() {
        Some(&[heads, k, _]) => Ok((heads as u32, k as u32)),
        _ => Err(BridgeError::UnresolvedShape {
            tile,
            what: "head_matmul weight blocks",
        }),
    }
}

/// The storage scheme of the per-head weight at `node`'s input `idx`, its blocks `k` rows deep:
/// dense, or MLX-affine with groups that tile `k`.
fn head_weight(
    tile: TileId,
    node: &FufNode,
    idx: usize,
    k: u32,
) -> Result<GemmWeight, BridgeError> {
    match node.inputs.get(idx) {
        Some(FufInput::Weight { storage, .. }) => match storage {
            StorageFormat::Dense => Ok(GemmWeight::Dense),
            StorageFormat::Mlx(codes) if codes.is_affine() => {
                AffineInt4::mint(codes.bits(), codes.group(), k)
                    .map(|affine| GemmWeight::Affine { affine })
                    .ok_or(BridgeError::UnsupportedWeight {
                        tile,
                        detail: "per-head affine weight: bits unsupported, or group_size does not \
                             tile k",
                    })
            }
            _ => Err(BridgeError::UnsupportedWeight {
                tile,
                detail: "per-head weight: only dense and MLX-affine storage are lowered",
            }),
        },
        _ => Err(BridgeError::MalformedOp {
            tile,
            op: node.op,
            detail: "per-head matmul weight is not a weight input",
        }),
    }
}

/// Pull the kv-cache extern's layer index out of an attention /
/// rope_append input list. Returns the first `Extern{KvCache, Some(i)}`.
fn kv_cache_index(node: &FufNode) -> Option<u64> {
    node.inputs.iter().find_map(|inp| match inp {
        FufInput::Extern {
            kind: ExternKind::KvCache,
            index,
        } => index.map(|i| i.get()),
        _ => None,
    })
}

/// A MoE block's expert and top-k counts; a block routing to none is a malformed config.
fn moe_counts(tile: TileId, experts: u32, k: u32) -> Result<(NumExperts, TopK), BridgeError> {
    let nz = std::num::NonZeroU32::new;
    match (nz(experts), nz(k)) {
        (Some(e), Some(k)) => Ok((NumExperts::new(e), TopK::new(k))),
        _ => Err(BridgeError::UnresolvedShape {
            tile,
            what: "a MoE block with zero experts or zero top-k",
        }),
    }
}

/// The CONTEXT a decode/prefill bundle is baked against: the attention's
/// `valid_len` and the length-mask columns. A model's decode and prefill
/// bundles model the SAME on-device cache, so a build threads ONE value
/// to every [`lower_decode_to_wavefront`] call.
///
/// Encoded as a distinct `NonZeroU32` newtype so the context can never be
/// a bare placeholder — two states that both produced silent runtime failures are
/// now UNCONSTRUCTIBLE:
///   - `prefix_len = 0` made the SubtileIR prefix `Source` invalid (`NonZeroU32`
///     rules it out at the type level);
///   - a small literal capacity for the PREFILL bundle (the old
///     `else { 1 }`) baked a `[1, 1]` KTIR length mask, so the worker rejected
///     any prompt longer than one token (`positions 0..N exceed bundle prefix
///     capacity 1`). The context is no longer an arbitrary `u32` a caller can
///     set to `1` (or to an `m`/row count) — it is a `PrefixCapacity`, and every
///     bundle of one model receives the same one.
///
/// It is NOT the pool `Source`'s rows: the pool holds the context plus any
/// extra rows ([`KvPool`]), and only [`KvPool::rows`] states those.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCapacity(std::num::NonZeroU32);

/// Whether a [`lower_decode_to_wavefront`] caller's target realizes DENSE expert banks: a fact
/// about which banks the canonical's consumer has kernels for, never a target's name.
///
/// A dense MoE (its experts the checkpoint's own bf16 tensors, no affine storage) lowers to
/// [`ExpertWeight::Dense`] expert matmuls only under [`Self::Lower`]; under [`Self::Refuse`] the
/// bridge refuses it ([`BridgeError::NoKernel`]), as it always has. The `moe_block` and
/// `gemma_moe` banks read this: under [`Self::Refuse`] a Gemma bank with no affine storage keeps
/// its `(64, 4)` affine fallback. An fp8 bank lowers to [`ExpertWeight::Fp8Dynamic`] under
/// [`Self::Lower`] and as before under [`Self::Refuse`]. The gpt-oss bank is affine-only either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseExperts {
    /// The caller's target has no dense expert kernels: refuse a dense bank.
    Refuse,
    /// The caller's target has dense expert kernels: lower a dense bank.
    Lower,
}

impl PrefixCapacity {
    /// Wrap a proven-nonzero context. The caller holds the `NonZeroU32`, so
    /// there is no fallible/`unwrap` boundary here (the zero case is excluded by
    /// the argument type, not by a runtime check).
    pub const fn new(rows: std::num::NonZeroU32) -> Self {
        Self(rows)
    }
    /// The context: `valid_len`, the length-mask column width.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Pool rows beyond the context — memory the resident KV pool holds that
/// no baked context reaches. [`ExtraRows::NONE`] is today's every bake
/// (the pool IS the context); a pool sized by the card's tensor memory
/// states its extra rows here, never by inflating the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraRows(u32);

impl ExtraRows {
    /// No extra rows: the pool is exactly the context.
    pub const NONE: Self = Self(0);
    /// State the pool's rows beyond the context.
    pub const fn new(rows: u32) -> Self {
        Self(rows)
    }
    /// The extra rows.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The resident KV pool: the context every bundle is baked against, plus
/// the extra rows the pool holds beyond it. The pool holds the context by
/// construction (`rows = context + extra`, never zero), so a `Source`
/// sized by [`KvPool::rows`] always spans the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPool {
    context: PrefixCapacity,
    extra: ExtraRows,
}

impl KvPool {
    /// The pool whose rows are exactly the context — today's every bake.
    pub const fn at_context(context: PrefixCapacity) -> Self {
        Self {
            context,
            extra: ExtraRows::NONE,
        }
    }
    /// State the pool directly: a context plus the rows beyond it.
    pub const fn new(context: PrefixCapacity, extra: ExtraRows) -> Self {
        Self { context, extra }
    }
    /// The context: `valid_len`, the length-mask columns.
    pub const fn context(self) -> PrefixCapacity {
        self.context
    }
    /// The pool `Source`'s rows — the context plus the extra rows, nonzero
    /// by construction. THE ONE statement of the pool's rows: every
    /// `Source` and every size that spends the pool reads it here, never a
    /// second derivation.
    pub const fn rows(self) -> std::num::NonZeroU32 {
        self.context.0.saturating_add(self.extra.0)
    }
}

/// The one model the bridge lowers: its config params and its typed facts
/// travel together — they are the same model, and the bake holds both.
pub struct BridgeModel<'a> {
    pub params: &'a ModelParams,
    pub facts: &'a ModelFacts,
}

/// Translate a decode FUF into a wavefront `LoweringInput`.
///
/// `bounds` is the per-model integer bounds (tp-sharded if tp>1).
/// `pool` ([`KvPool`]) models the resident KV pool: its context is the
/// attention `Source` segments' valid rows and the length-mask columns
/// (structural only — the real length binds at run time); its rows are the
/// `Source` segments' baked size. The decode and prefill bundles of one
/// model MUST share one pool.
/// `experts` says whether the caller's target realizes dense expert banks ([`DenseExperts`]).
pub fn lower_decode_to_wavefront(
    fuf: &Fuf,
    inferred: &Inferred,
    bounds: &BTreeMap<String, u64>,
    model: &BridgeModel<'_>,
    pool: KvPool,
    num_tokens: u32,
    experts: DenseExperts,
) -> Result<LoweredDecode, BridgeError> {
    // The config params and the typed facts are ONE model — the bake holds them
    // together, so the bridge takes them together.
    let (model, facts) = (model.params, model.facts);
    // Unwrap the typed pool to the plain counts once, at the boundary: the
    // context is `valid_len` and the length-mask columns, the rows are the
    // prefix `Source` size. The rest of the bridge keeps using plain `u32`s.
    let prefix_len = pool.context().get();
    let pool_rows = pool.rows().get();
    // The SAME eps resolver codegen uses (rms_norm_eps →
    // layer_norm_eps → vision_norm_eps → the 1e-5 default) — one
    // source of truth, always resolvable.
    let eps = crate::codegen::rms_norm_eps(model);
    let mut b = bounds.clone();
    // num_tokens (= query rows m): 1 = decode, >1 = batched prefill. The op row
    // dim threads through OpDesc.m / the EmbeddedHidden + cos_sin sources, so
    // overriding the bound + m here yields a valid m-row graph.
    let m = num_tokens.max(1);
    b.insert("num_tokens".into(), m as u64);
    // ⭐ THE MODEL'S ATTENTION FACTS, one value from the bake's `ModelFacts`: its constructors
    // proved the GQA grouping and hold the softmax scale, so the ops this bridge mints carry only
    // their CLASS and every consumer reads the class's geometry off that one value. `None` is a
    // canonical without attention (a vision tower), which holds no op that reads it — and the
    // ONE presence check in this bridge refuses, by name, a graph that mixes the two. Below
    // this point every attention arm takes the value as proven ([`attn`]).
    let attention = facts.attention();
    let reads_attention_facts = |op: &OpKind| {
        matches!(
            op,
            OpKind::RopeAppend
                | OpKind::RopeAppendInterleaved
                | OpKind::KvAppend
                | OpKind::RopeQuery
                | OpKind::Attention
                | OpKind::SlidingAttention
                | OpKind::SinkAttention
                | OpKind::SinkSlidingAttention
                | OpKind::SharedAttention
                | OpKind::SharedSlidingAttention
                | OpKind::DraftAttention
                | OpKind::DraftContextKv
        )
    };
    if attention.is_none() && fuf.nodes.iter().any(|n| reads_attention_facts(&n.op)) {
        return Err(BridgeError::NoAttentionFacts);
    }
    // ⭐ THE ONE MINT. The presence check above is the one proof — a graph
    // holding an op that reads attention facts has them — so every attention
    // arm below takes the value as proven and stamps it into the op it mints.
    // A graph that states none (a tower-only canonical) mints no attention
    // op and never asks.
    let attn = || attention.ok_or(BridgeError::NoAttentionFacts);
    // The latent rows a multi-head latent attention caches its KV as: the facts' own geometry.
    let latent = attention.and_then(|a| a.latent());
    let mut dims = Dims::default();
    let tokens = dims.extent(Dim::Bound("num_tokens".into()), m);
    let mut bx = Builder {
        fuf,
        model,
        dims,
        tokens,
        gain_offsets: HashMap::new(),
        norm_gain_add_tiles: HashMap::new(),
        inferred,
        bounds: b,
        sources: Vec::new(),
        ops: Vec::new(),
        produced: HashMap::new(),
        weight_src: HashMap::new(),
        cos_sin: BTreeMap::new(),
        prefix: HashMap::new(),
        eps,
        m,
        dense_experts: experts,
        prefix_len,
        pool_rows,
        op_expansion: Vec::new(),
        expanding: None,
        expansions: 0,
    };

    // The result is the last value-producing op (the lm_head GEMM).
    let mut result: Option<usize> = None;
    // The op an `export_hidden` names: the hidden state the forward exports.
    let mut exported: Option<usize> = None;

    // Topological walk over `fuf.nodes`. The bridge's resolver looks
    // up each input's producer in `bx.produced`, so a tile must be
    // visited only AFTER every tile-input it references. A target's
    // post-fusion FUF happens to be stored in ascending-id topo order
    // (which is why the original `for node in &fuf.nodes` loop
    // sufficed), but cuda's fusion pass reorders ids — so we must
    // sort. Standard Kahn: unmet-input count per tile, queue of
    // ready tiles, process in order, decrement successors. Result is
    // a permutation of `fuf.nodes` that respects every tile→tile
    // edge regardless of how fusion happened to assign ids.
    let topo: Vec<TileId> = {
        let n = fuf.nodes.len();
        let mut indeg: Vec<u32> = vec![0; n];
        let mut succs: Vec<Vec<u32>> = vec![Vec::new(); n];
        for node in &fuf.nodes {
            let me = node.id.get() as usize;
            for inp in &node.inputs {
                if let FufInput::Tile { id, .. } = inp {
                    let dep = id.get() as usize;
                    indeg[me] += 1;
                    succs[dep].push(node.id.get());
                }
            }
        }
        let mut queue: std::collections::VecDeque<u32> =
            (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
        let mut out: Vec<TileId> = Vec::with_capacity(n);
        while let Some(t) = queue.pop_front() {
            out.push(TileId::new(t));
            for &s in &succs[t as usize] {
                indeg[s as usize] -= 1;
                if indeg[s as usize] == 0 {
                    queue.push_back(s);
                }
            }
        }
        if out.len() != n {
            // Cycle in the FUF — that's structurally impossible
            // (the FUF is a DAG built from straight-line DSL +
            // unrolled `for`), so surface it loudly.
            return Err(BridgeError::MalformedOp {
                tile: TileId::new(0),
                op: fuf.nodes[0].op,
                detail: "FUF has a cycle; cannot topologically order",
            });
        }
        out
    };

    for tile_id in topo {
        let node = fuf.get(tile_id);
        let tile = node.id;

        match node.op {
            // Embed is a host-side row gather, not a megakernel op: the
            // runtime supplies the embedded hidden state, so the embed
            // tile's output is a read-only graph Source.
            OpKind::Embed => {
                let cols = bx.out_cols(tile, 0, "embed output")?;
                let e = bx.push_source(bx.tokens, cols, SourceBinding::EmbeddedHidden);
                bx.produced.insert((tile.get(), 0), Producer::Ext(e));
            }
            // MmEmbedSplice is the multimodal placeholder splice the
            // tp-lowering pass inserts after every Embed to overwrite
            // placeholder positions with vision-encoder rows. For
            // text-only forwards (no `ctx.embed_patches`) it's a
            // runtime no-op — the megakernel sees its input slot
            // verbatim. Pass the upstream (Embed's output) through to
            // the splice's output slot so downstream tiles read the
            // same `EmbeddedHidden` source. No op is emitted
            // — this op is structurally absent from the megakernel.
            OpKind::MmEmbedSplice => {
                let upstream = bx.input_at(tile, 0)?;
                let producer = match upstream {
                    InputRef::Op(j) => Producer::Op(j),
                    InputRef::Ext(e) => Producer::Ext(e),
                };
                bx.produced.insert((tile.get(), 0), producer);
            }
            OpKind::RmsNorm => {
                let x = bx.input_at(tile, 0)?;
                // The gain input may route through a folded `w + scalar`
                // (Gemma's (1+w)); the fold recorded the offset per tile.
                let gain_tile = match node.inputs.get(1) {
                    Some(crate::fuf::FufInput::Tile { id, .. }) => Some(id.get()),
                    _ => None,
                };
                // Plus the model's declared zero-centred offset (`rms_norm_zero_centered` on a
                // dense checkpoint, `norm_weight_runtime_offset`): every norm's, carried on the
                // op like a DSL fold's so a fused norm kernel (row program, normed matvec) bakes
                // it as a standalone one does.
                let gain_offset = gain_tile
                    .and_then(|t| bx.gain_offsets.get(&t).copied())
                    .unwrap_or(0.0)
                    + crate::codegen::norm_weight_runtime_offset(bx.model);
                // The (1+w) convention is CARRIED, not dropped and not folded into the weights at
                // load: folding would make the loaded gain disagree with the checkpoint, so every
                // consumer that re-reads it (dumps, the numeric reference, a second target) would
                // see a different tensor.
                let gain = GainConvention::from_offset(gain_offset).ok_or(
                    BridgeError::UnknownGainConvention {
                        tile,
                        offset: gain_offset,
                    },
                )?;
                let w = bx.input_at(tile, 1)?;
                let idx = bx.push_op(SubOp::RmsNorm { eps, gain }, vec![x, w]);
                if gain_offset != 0.0
                    && let Some(t) = gain_tile
                {
                    bx.norm_gain_add_tiles.insert(idx, t);
                }
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Reshape => {
                // A VIEW: `[m, rows_mult*cols]` seen as `[m*rows_mult,
                // cols]` (qwen3 per-head qk-norm). The target shape
                // comes from the tile's inferred output at the walk's
                // bounds; rows must be a whole multiple of m.
                let x = bx.input_at(tile, 0)?;
                let dims = eval_shape_with(&node.outputs[0], &bx.bounds).ok_or(
                    BridgeError::UnresolvedShape {
                        tile,
                        what: "reshape target shape",
                    },
                )?;
                let (rows, cols) = match dims.as_slice() {
                    [r, c] => (*r as u32, *c as u32),
                    [c] => (1u32, *c as u32),
                    _ => {
                        return Err(BridgeError::UnresolvedShape {
                            tile,
                            what: "reshape rank not 1 or 2",
                        });
                    }
                };
                // rows = m * k or m / k: multiplying views (per-head)
                // have m | rows; the patch merger DIVIDES (rows | m).
                let factor = |k: u32| std::num::NonZeroU32::new(k);
                let rows = if rows != 0 && rows.is_multiple_of(bx.m) {
                    factor(rows / bx.m).map(RowScale::Times)
                } else if rows != 0 && bx.m.is_multiple_of(rows) {
                    factor(bx.m / rows).map(RowScale::Over)
                } else {
                    None
                }
                .ok_or(BridgeError::UnresolvedShape {
                    tile,
                    what: "reshape rows neither multiply nor divide num_tokens",
                })?;
                let width = bx.out_cols(tile, 0, "reshape target cols")?;
                let idx = bx.push_own(SubOp::Reshape { rows, cols }, vec![x], width.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::BiasAdd => {
                let x = bx.input_at(tile, 0)?;
                let b = bx.input_at(tile, 1)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::BiasAdd), vec![x, b]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Gemm => {
                let (n, k) = gemm_nk_from_fuf(fuf, node, &bx.bounds).ok_or(
                    BridgeError::UnresolvedShape {
                        tile,
                        what: "gemm n/k",
                    },
                )?;
                let n_extent = bx.out_cols(tile, 0, "gemm n")?;
                let act = bx.input_at(tile, 0)?;
                let w = bx.input_at(tile, 1)?;
                let _ = k; // k is now derived from in0_cols at lower-time
                // The weight's quantization scheme is KNOWN here at expansion time (`weight_storage_of`);
                // map it to the typed `GemmWeight` rather than laundering it through a bool. Dense is the
                // only scheme the SDSC/wavefront lowering emits today; fp8 needs the weight_scale wired as
                // a 3rd Gemm input + 1-byte staging (the coupled pass), and int4/ggml are unwired — refuse
                // at BUILD (guard) rather than mis-lower a packed weight as dense fp16.
                let weight = match crate::weight_vocab::weight_storage_of(node) {
                    None | Some(crate::quantization::StorageFormat::Dense) => GemmWeight::Dense,
                    // fp8 W8A8: the arity-3 branch in `lower_subtile_tape_to_superdsc` does the per-token
                    // qfp8ch quant + matmulfp8 (fp8×fp8→fp16) + `a_scale·w_scale` dequant. Feed it the
                    // per-channel `weight_scale` as the 3rd input; the worker loads the 1-byte weight + scale.
                    Some(crate::quantization::StorageFormat::Fp8 { .. }) => GemmWeight::Fp8Dynamic,
                    // MLX-affine packed weights — the format every 4-bit MLX checkpoint
                    // ships. `k` is the activation's column count, checked here against the
                    // group so a weight whose groups do not tile K cannot be lowered.
                    Some(crate::quantization::StorageFormat::Mlx(codes)) if codes.is_affine() => {
                        let affine = AffineInt4::mint(codes.bits(), codes.group(), k).ok_or(
                            BridgeError::UnsupportedWeight {
                                tile,
                                detail: "affine weight: bits unsupported, or group_size does \
                                         not tile k",
                            },
                        )?;
                        GemmWeight::Affine { affine }
                    }
                    Some(_) => {
                        return Err(BridgeError::UnsupportedWeight {
                            tile,
                            detail: "non-affine int4/ggml weight not yet lowered on the \
                                     SDSC/wavefront path",
                        });
                    }
                };
                // Dense = arity-2 `[act, W]`. fp8 = arity-3 `[act, W_fp8, w_scale]`: the scale sibling
                // reuses the weight's `(id, index)` (worker resolves `{prefix}.weight_scale`), shape `[1,n]`.
                let inputs = match weight {
                    GemmWeight::Fp8Dynamic => {
                        let we = match w {
                            InputRef::Ext(e) => e,
                            _ => {
                                return Err(BridgeError::UnsupportedWeight {
                                    tile,
                                    detail: "fp8 gemm weight input is not an external Weight source",
                                });
                            }
                        };
                        let (wid, widx) = match &bx.sources[we].binding {
                            SourceBinding::Weight { id, index } => (*id, *index),
                            _ => {
                                return Err(BridgeError::UnsupportedWeight {
                                    tile,
                                    detail: "fp8 gemm weight source is not a Weight binding",
                                });
                            }
                        };
                        let ws = bx.push_source(
                            Extent::lit(1),
                            n_extent,
                            SourceBinding::WeightScale {
                                id: wid,
                                index: widx,
                            },
                        );
                        vec![act, InputRef::Ext(we), InputRef::Ext(ws)]
                    }
                    _ => vec![act, w],
                };
                let idx = bx.push_own(SubOp::MatmulTile { n, weight }, inputs, n_extent.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // rope_append(q, k, v, positions, rotary, kv_cache[layer]) →
            // (q', k', v): the Q slot rotates in place (`RopeRotate`); the K
            // slot is the GPU cache-write `RopeAppend` (rotate K + write the
            // rotated K / un-rotated V to the paged cache for `layer`), so it
            // takes the un-roped V as a fourth input. The un-roped V (slot 2)
            // still aliases the V-proj output for the attention dataflow edge;
            // the serializer maps attention onto the runtime paged cache, so
            // the new K/V are NOT a separate cache round-trip.
            OpKind::RopeAppend | OpKind::RopeAppendInterleaved => {
                let q = bx.input_at(tile, 0)?;
                let k = bx.input_at(tile, 1)?;
                // slot 2 (v) is the third input's producer, aliased.
                let v_inp = node.inputs.get(2).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "rope_append missing v input",
                })?;
                let v = bx.resolve(tile, v_inp)?;
                let layer = kv_cache_index(node).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "rope_append missing kv_cache extern index",
                })? as u32;
                // Cos/sin pre-tiled to each rope's full width (GQA: Q and K
                // differ). The worker fills them; the sendnn graph multiplies by
                // them directly (no in-graph Concat-tile -> no partitioner crash).
                let q_cols = bx.out_cols(tile, 0, "rope q cols")?;
                let k_cols = bx.out_cols(tile, 1, "rope k cols")?;
                let local_rope = node.inputs.iter().any(|inp| {
                    matches!(
                        inp,
                        FufInput::Extern {
                            kind: ExternKind::RotaryLocal,
                            ..
                        }
                    )
                });
                // ⭐ THE HEAD DIM IS THE ROTARY CLASS'S OWN, NOT THE MODEL'S. A hybrid-attention
                // arch (gemma-4) binds TWO rotary externs: `rotary_local` names the BASE class
                // and plain `rotary` names the GLOBAL one (head_dim 512 where the base is 256).
                // This used to stamp the base's head dim on every rope node, so a global layer's
                // 512-wide head rotated as two 256-wide heads with a 256-half pairing — a
                // rotation the consumer's own geometry contradicts. The class selection mirrors
                // the attention arm's (`AttnMask::Causal ⇒ global`): the base class never has a
                // global twin (its geometry IS the model's), and the facts' global class equals
                // the base exactly when the two classes do.
                let attention = attn()?;
                let rope = if local_rope {
                    scratchy_subtile::subtile_ir::RopeClass::Base
                } else {
                    scratchy_subtile::subtile_ir::RopeClass::Global
                };
                let head_dim = rope.head_dim(attention);
                bx.rope_head(head_dim.get());
                let (cos_q, sin_q) = bx.cos_sin(q_cols, local_rope);
                let (cos_k, sin_k) = bx.cos_sin(k_cols, local_rope);
                // E.12 — RopeAppend writes rotated K and V into the
                // paged KV cache. Pull the per-layer PrefixK / PrefixV
                // source indices via the cached `prefix_for(layer, k_cols)`
                // helper (same indices Attention will receive later). The
                // WIDTH is this layer's own k-rope width — a hybrid model's
                // classes have different kv widths, so the cache the append
                // writes must be THIS class's.
                let (pk, pv) = bx.prefix_for(layer as u64, k_cols);
                let qi = bx.push_op(
                    SubOp::rope_rotate(head_dim),
                    vec![q, InputRef::Ext(cos_q), InputRef::Ext(sin_q)],
                );
                let pairing = match node.op {
                    OpKind::RopeAppendInterleaved => RopeFormTag::Interleaved,
                    _ => RopeFormTag::NeoX,
                };
                let ki = bx.push_op(
                    // `Causal` by default; the consuming attention arm backpatches
                    // `SlidingWindow` for sliding layers.
                    SubOp::rope_append(attention, rope, layer, AttnMask::Causal, pairing),
                    vec![
                        k,
                        InputRef::Ext(cos_k),
                        InputRef::Ext(sin_k),
                        v,
                        InputRef::Ext(pk),
                        InputRef::Ext(pv),
                    ],
                );
                bx.produced.insert((tile.get(), 0), Producer::Op(qi));
                bx.produced.insert((tile.get(), 1), Producer::Op(ki));
                bx.produced.insert(
                    (tile.get(), 2),
                    match v {
                        InputRef::Op(j) => Producer::Op(j),
                        InputRef::Ext(e) => Producer::Ext(e),
                    },
                );
            }
            // kv_append(k, v, kv_cache[layer]) → (k, v): the un-rotated KV
            // writer, `[K, V, K_cache, V_cache]`. Slot 0 is the writer (the
            // attention's new-K edge, as a rope writer's is); V passes
            // through aliasing its projection, as under rope_append.
            OpKind::KvAppend => {
                let attention = attn()?;
                let head_dim = attention.base().head_dim();
                let k = bx.input_at(tile, 0)?;
                let v = bx.input_at(tile, 1)?;
                let layer = kv_cache_index(node).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "kv_append missing kv_cache extern index",
                })? as u32;
                // The prefix cache at THIS layer's own K width — a hybrid
                // model's classes have different kv widths, so the cache the
                // append writes must be THIS class's (the same rule the rope
                // arm's `prefix_for(layer, k_cols)` follows).
                let k_cols = bx.out_cols(tile, 0, "kv_append k cols")?;
                let (pk, pv) = bx.prefix_for(layer as u64, k_cols);
                let ki = bx.push_op(
                    // `Causal` by default; the consuming attention arm backpatches
                    // `SlidingWindow` for sliding layers.
                    SubOp::kv_append(attention, head_dim, layer, AttnMask::Causal),
                    vec![k, v, InputRef::Ext(pk), InputRef::Ext(pv)],
                );
                bx.produced.insert((tile.get(), 0), Producer::Op(ki));
                bx.produced.insert(
                    (tile.get(), 1),
                    match v {
                        InputRef::Op(j) => Producer::Op(j),
                        InputRef::Ext(e) => Producer::Ext(e),
                    },
                );
            }
            // attention(q', k', v, kv_cache, block_table): AttnDecode
            // reading Q_rot, prefix-cache Source segments, then the new
            // token's (K_rot, V) as Sub edges.
            OpKind::Attention
            | OpKind::SlidingAttention
            | OpKind::SinkAttention
            | OpKind::SinkSlidingAttention => {
                let attention = attn()?;
                let is_sink = matches!(
                    node.op,
                    OpKind::SinkAttention | OpKind::SinkSlidingAttention
                );
                let q = bx.input_at(tile, 0)?;
                let k = bx.input_at(tile, 1)?;
                let v = bx.input_at(tile, 2)?;
                // gpt-oss attention sinks: the per-layer `[num_heads]`
                // weight at arg 3 rides to the kernel as a TRAILING
                // weight-source input — an extra softmax column, never
                // a (K, V) segment pair.
                let sinks = if is_sink {
                    let inp = node
                        .inputs
                        .get(3)
                        .cloned()
                        .ok_or(BridgeError::MalformedOp {
                            tile,
                            op: node.op,
                            detail: "sink_attention without a sinks weight input",
                        })?;
                    Some(bx.resolve(tile, &inp)?)
                } else {
                    None
                };
                let Some(layer) = kv_cache_index(node) else {
                    // Cache-less encoder form: attention(q, k, v).
                    if is_sink {
                        return Err(BridgeError::MalformedOp {
                            tile,
                            op: node.op,
                            detail: "sink attention requires a kv_cache — decoder-only op",
                        });
                    }
                    let k = bx.input_at(tile, 1)?;
                    let v = bx.input_at(tile, 2)?;
                    let width = bx.out_cols(tile, 0, "encoder attention cols")?;
                    let op = SubOp::EncoderAttn { attention };
                    let idx = bx.push_own(op, vec![q, k, v], width.dim());
                    bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                    result = Some(idx);
                    continue;
                };
                // valid_len = the modeled prefix-cache rows: the RopeAppend
                // above wrote the new token into the cache at decode_position,
                // so the cache `[prefix_len, kv]` already spans prefix ++ new
                // = `prefix_len` valid positions. The eval_node prefix slice
                // uses `valid_len - 1` (the read-only prefix rows; the new
                // row arrives via the separate k/v segments). The GPU mask
                // binds the real length from the runtime DecodePosition arg.
                let valid_len = bx.prefix_len;
                // ⭐ THE WINDOW SIZE, from the model's own bounds (the
                // helper's doc states the law). A placeholder `1` on the
                // causal arms never escapes the mask construction below.
                let window = if node.op.slides() {
                    sliding_window_bound(tile, bx.model, node.op)?
                } else {
                    // Causal: unused below; a placeholder value that never escapes.
                    std::num::NonZeroU32::MIN
                };
                let mask = match node.op.slides() {
                    true => AttnMask::SlidingWindow { window },
                    false => AttnMask::Causal,
                };
                // The class's geometry off the facts — Causal is the global class,
                // SlidingWindow the base (on a uniform model the two are equal).
                let geom = attention.class(mask.class());
                // The prefix cache at THIS layer's class width — a hybrid model's
                // sliding and global layers have different kv widths, and the cache
                // this attention reads is the one its own class's RopeAppend wrote.
                let kv_width = bx.kv_width(layer, geom.kv_width());
                let (pk, pv) = bx.prefix_for(layer, kv_width);
                if let AttnMask::SlidingWindow { window } = mask {
                    // The k-rope for a sliding layer targets the LOCAL
                    // geometry class.
                    if let InputRef::Op(ri) = k
                        && let SubOp::RopeAppend { attn, .. } | SubOp::KvAppend { attn, .. } =
                            &mut bx.ops[ri].op
                    {
                        *attn = AttnMask::SlidingWindow { window };
                    }
                }
                let mut attn_inputs = vec![q, InputRef::Ext(pk), InputRef::Ext(pv), k, v];
                if let Some(s) = sinks {
                    attn_inputs.push(s);
                }
                let width = bx.out_cols(tile, 0, "attention cols")?;
                let op = SubOp::attn_decode(attention, valid_len, mask);
                let idx = bx.push_own(op, attn_inputs, width.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // rope_query(q, positions, rotary): the query's rotation alone — no K, no cache write.
            OpKind::RopeQuery => {
                let head_dim = attn()?.base().head_dim();
                let q = bx.input_at(tile, 0)?;
                let q_cols = bx.out_cols(tile, 0, "rope_query q cols")?;
                let local_rope = node.inputs.iter().any(|inp| {
                    matches!(
                        inp,
                        FufInput::Extern {
                            kind: ExternKind::RotaryLocal,
                            ..
                        }
                    )
                });
                bx.rope_head(head_dim.get());
                let (cos_q, sin_q) = bx.cos_sin(q_cols, local_rope);
                let idx = bx.push_op(
                    SubOp::rope_rotate(head_dim),
                    vec![q, InputRef::Ext(cos_q), InputRef::Ext(sin_q)],
                );
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // shared_attention(q, kv_cache[layer], block_table): AttnDecode over the cache's
            // prefix segments alone — the step appends no K/V.
            OpKind::SharedAttention | OpKind::SharedSlidingAttention => {
                let attention = attn()?;
                let q = bx.input_at(tile, 0)?;
                let layer = kv_cache_index(node).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "shared attention missing kv_cache extern index",
                })?;
                // ⭐ THE WINDOW SIZE — the same bound the attention arm
                // reads (`sliding_window_bound`); a placeholder `1` on the
                // causal arm never escapes the mask construction below.
                let window = if matches!(node.op, OpKind::SharedSlidingAttention) {
                    sliding_window_bound(tile, bx.model, node.op)?
                } else {
                    // Causal: unused below; a placeholder value that never escapes.
                    std::num::NonZeroU32::MIN
                };
                let mask = match node.op {
                    OpKind::SharedSlidingAttention => AttnMask::SlidingWindow { window },
                    _ => AttnMask::Causal,
                };
                // The class's geometry off the facts — Causal is the global class,
                // SlidingWindow the base (on a uniform model the two are equal).
                let geom = attention.class(mask.class());
                // The prefix cache at THIS layer's class width — a hybrid
                // model's sliding and global layers have different kv widths,
                // and the cache this attention reads is its own class's.
                let kv_width = bx.kv_width(layer, geom.kv_width());
                let (pk, pv) = bx.prefix_for(layer, kv_width);
                let width = bx.out_cols(tile, 0, "shared attention cols")?;
                let idx = bx.push_own(
                    SubOp::attn_decode(attention, bx.prefix_len, mask),
                    vec![q, InputRef::Ext(pk), InputRef::Ext(pv)],
                    width.dim(),
                );
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // export_hidden(x): x itself, named the forward's exported hidden state.
            OpKind::ExportHidden => {
                let x = bx.input_at(tile, 0)?;
                let InputRef::Op(j) = x else {
                    return Err(BridgeError::MalformedOp {
                        tile,
                        op: node.op,
                        detail: "export_hidden of a source, not an op's output",
                    });
                };
                bx.produced.insert((tile.get(), 0), Producer::Op(j));
                exported = Some(j);
            }
            // capture_hidden(x): x's rows into its layer's block of the rows a drafter reads.
            // Unroll emits a body's nodes in program order, so the captures' ids ascend with their
            // layers: a capture's slot is its rank among them, its layer's place in
            // `draft_capture_layers`.
            OpKind::CaptureHidden => {
                let x = bx.input_at(tile, 0)?;
                let captures: Vec<TileId> = (fuf.nodes.iter())
                    .filter(|n| n.op == OpKind::CaptureHidden)
                    .map(|n| n.id)
                    .collect();
                let declared = (bx
                    .model
                    .layer_sets
                    .get(crate::draft_capture::DRAFT_CAPTURE_LAYERS))
                .map_or(0, |s| s.members().len());
                if captures.len() != declared {
                    return Err(BridgeError::MalformedOp {
                        tile,
                        op: node.op,
                        detail: "capture_hidden ran at a layer count other than \
                                 draft_capture_layers'",
                    });
                }
                let slot = captures.iter().filter(|&&c| c.get() < tile.get()).count() as u32;
                let slots = captures.len() as u32;
                let idx = bx.push_op(SubOp::CaptureHidden { slot, slots }, vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // draft_conv(x, dynamic, base[, residual]): one stage of Splash's dynamic convolution.
            OpKind::DraftConv => {
                let stage = match node.inputs.len() {
                    3 => DraftConvStage::Prepare,
                    _ => DraftConvStage::Residual,
                };
                let inputs = (0..node.inputs.len())
                    .map(|i| bx.input_at(tile, i))
                    .collect::<Result<Vec<_>, _>>()?;
                let idx = bx.push_op(SubOp::DraftConv { stage }, inputs);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // draft_attention(qkv, q_norm, k_norm, positions, rotary) and
            // draft_context_kv(kv, k_norm, positions, rotary): the drafter's ring ops at the layer
            // their norms index.
            OpKind::DraftAttention | OpKind::DraftContextKv => {
                let attention = attn()?;
                let head_dim = attention.base().head_dim();
                let layer = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Weight { index: Some(l), .. } => Some(l.get() as u32),
                        _ => None,
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: node.op,
                        detail: "draft ring op without a layer-indexed norm",
                    })?;
                let rotary = bx.rope_head(head_dim.get());
                let (cos, sin) = bx.cos_sin(rotary, false);
                let norms = match node.op {
                    OpKind::DraftAttention => 1..3,
                    _ => 1..2,
                };
                let mut inputs = vec![bx.input_at(tile, 0)?];
                for i in norms {
                    inputs.push(bx.input_at(tile, i)?);
                }
                inputs.extend([InputRef::Ext(cos), InputRef::Ext(sin)]);
                let idx = match node.op {
                    OpKind::DraftAttention => {
                        let width = bx.out_cols(tile, 0, "draft attention cols")?;
                        let op = SubOp::DraftAttention {
                            attention,
                            layer,
                            width: width.len(),
                        };
                        bx.push_own(op, inputs, width.dim())
                    }
                    _ => bx.push_op(SubOp::DraftContextKv { attention, layer }, inputs),
                };
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // draft_window_store(context, positions) and draft_window_load(context, positions):
            // the drafter's context window. Their positions are the forward's, a runtime binding.
            OpKind::DraftWindowStore | OpKind::DraftWindowLoad => {
                let context = bx.input_at(tile, 0)?;
                let op = match node.op {
                    OpKind::DraftWindowStore => SubOp::DraftWindowStore,
                    _ => SubOp::DraftWindowLoad,
                };
                let idx = bx.push_op(op, vec![context]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // draft_select(logits, selector, predecessor_codebook, successor_codebook).
            OpKind::DraftSelect => {
                let inputs = (0..4)
                    .map(|i| bx.input_at(tile, i))
                    .collect::<Result<Vec<_>, _>>()?;
                let idx = bx.push_op(SubOp::DraftSelect, inputs);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Silu => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::Silu), vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Gelu => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::Gelu), vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::RmsNormUnit => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::RmsNormUnit { eps }, vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::ScalarWeightMul => {
                let x = bx.input_at(tile, 0)?;
                let w = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Weight { .. } => Some(bx.resolve(tile, inp)),
                        _ => None,
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::ScalarWeightMul,
                        detail: "scalar_weight_mul without a weight input",
                    })??;
                let idx = bx.push_op(SubOp::ScalarWeightMul, vec![x, w]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Moe => {
                // The router's rows, and the experts' — a latent MoE's own (`moe_block(x,
                // latent, moe[layer])`), else the router's.
                let x = bx.input_at(tile, 0)?;
                let tiles = node
                    .inputs
                    .iter()
                    .filter(|i| matches!(i, FufInput::Tile { .. }));
                let expert_x = match tiles.count() {
                    2 => bx.input_at(tile, 1)?,
                    _ => x,
                };
                // The bundle is a STRUCT weight (`mlp[layer]` — router +
                // experts + optional shared under one base), not a
                // tensor: it has no inferred shape, so it gets an opaque
                // 1x1 source carrying only its binding identity.
                let w = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Weight { id, index, .. } => Some((id.get(), *index)),
                        _ => None,
                    })
                    .map(|(id, index)| {
                        let one = Extent::lit(1);
                        InputRef::Ext(bx.push_source(one, one, SourceBinding::Weight { id, index }))
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::Moe,
                        detail: "moe_block without a weight input",
                    })?;
                let b = &bx.bounds;
                // The routing is the one the config's spelling of its expert count names, and
                // the expert width the key that sizes it: the same derivation the bundle's roles
                // and loader read (`bundles::routed_experts` / `expert_width`). GLM-4 keeps
                // Qwen-style on-disk naming (switch_mlp + shared_experts).
                use crate::bundles::Routing;
                let (count_key, router_flavor) = crate::bundles::routed_experts(b)
                    .ok_or(BridgeError::MissingBound { key: "num_experts" })?;
                let num_experts = b[count_key] as u32;
                let top_k =
                    b.get("num_experts_per_tok")
                        .copied()
                        .ok_or(BridgeError::MissingBound {
                            key: "num_experts_per_tok",
                        })? as u32;
                let moe_inter = (crate::bundles::expert_width(b)).map(|k| b[k]).ok_or(
                    BridgeError::MissingBound {
                        key: "moe_intermediate_size",
                    },
                )? as u32;
                let shared_inter = b
                    .get("shared_expert_intermediate_size")
                    .copied()
                    .unwrap_or(0) as u32;
                let norm_topk = b.get("norm_topk_prob").copied().unwrap_or(0) != 0;
                // The experts' body is the config's declared activation's: never a default the
                // checkpoint did not state (a relu² bank read as gated SiLU computes garbage).
                let body =
                    crate::config::expert_body(&bx.model.expert_activation).map_err(|act| {
                        let act = act.to_string();
                        BridgeError::UnrealizedExpertActivation { tile, act }
                    })?;
                // noaux_tc's `routed_scaling_factor` multiplies the renormalized scores last
                // (mlx `group_expert_select`); 1.0 (GLM-4.5) is the identity and emits nothing.
                let routed_scale = bx
                    .model
                    .scalars
                    .get("routed_scaling_factor")
                    .map(|&f| f as f32)
                    .filter(|&f| f != 1.0);
                let weight = match (
                    crate::weight_vocab::weight_storage_of(node),
                    bx.dense_experts,
                ) {
                    (Some(crate::quantization::StorageFormat::Mlx(codes)), _)
                        if codes.is_affine() =>
                    {
                        ExpertWeight::Affine(ExpertQuant::of(*codes))
                    }
                    // Read as dense, an fp8 bank's bytes would be taken for bf16.
                    (Some(crate::quantization::StorageFormat::Fp8 { .. }), DenseExperts::Lower) => {
                        ExpertWeight::Fp8Dynamic
                    }
                    // Nor is a bank in another MLX format (MXFP4) dense: it lowers as the MLX
                    // bank it is, which a target without its kernels refuses in its own lowering.
                    (Some(crate::quantization::StorageFormat::Mlx(codes)), DenseExperts::Lower) => {
                        ExpertWeight::Affine(ExpertQuant::of(*codes))
                    }
                    (_, DenseExperts::Lower) => ExpertWeight::Dense,
                    (_, DenseExperts::Refuse) => {
                        return Err(BridgeError::NoKernel {
                            tile,
                            detail: "MoE without affine expert storage has no kernel \
                                     (no expert kernel takes dense expert storage)",
                        });
                    }
                };
                let (experts, k) = moe_counts(tile, num_experts, top_k)?;
                let count = bx.fact(&[count_key], num_experts);
                let top_k = bx.fact(&["num_experts_per_tok"], top_k);
                let inter = bx.fact(
                    crate::bundles::expert_width(&bx.bounds).as_slice(),
                    moe_inter,
                );
                // Qwen order: softmax over every expert, then top-k (renormalised when the
                // config says so); Mixtral: top-k, then softmax over the chosen; GLM-4 /
                // Nemotron-H: sigmoid+bias keys pick the top-k, the UNBIASED sigmoids gathered,
                // renormalised and scaled by the routed scaling factor.
                let (router, bundle) = match router_flavor {
                    Routing::SoftmaxThenTopK | Routing::CorrectedSigmoid => {
                        (RouterBundle::SharedFused, ExpertBundle::SharedFused)
                    }
                    Routing::TopKThenSoftmax => (RouterBundle::Fused, ExpertBundle::Fused),
                };
                bx.expand();
                let logits = SubOp::RouterLogits { experts, router };
                let lg = bx.push_own(logits, vec![x, w], count.dim());
                let shared = std::num::NonZeroU32::new(shared_inter)
                    .filter(|_| !matches!(router_flavor, Routing::TopKThenSoftmax));
                let lg = match router_flavor {
                    Routing::SoftmaxThenTopK => bx.push(SubOp::RouteSoftmax, &[lg]),
                    Routing::CorrectedSigmoid => bx.push_op(
                        SubOp::RouteSigmoidBias { router },
                        vec![InputRef::Op(lg), w],
                    ),
                    Routing::TopKThenSoftmax => lg,
                };
                let indices = bx.route_top_k(lg, k, top_k);
                let scores = bx.push(SubOp::RouteGatherScores, &[lg, indices]);
                let scores = match (router_flavor, norm_topk) {
                    (Routing::SoftmaxThenTopK, true) => bx.push(SubOp::RouteRenorm, &[scores]),
                    (Routing::SoftmaxThenTopK, false) => scores,
                    (Routing::CorrectedSigmoid, norm) => {
                        let scores = match norm {
                            true => bx.push(SubOp::RouteRenorm, &[scores]),
                            false => scores,
                        };
                        match routed_scale {
                            Some(scale) => bx.push(SubOp::RouteScale { scale }, &[scores]),
                            None => scores,
                        }
                    }
                    (Routing::TopKThenSoftmax, _) => bx.push(SubOp::RouteSoftmax, &[scores]),
                };
                let hidden = bx.out_cols(tile, 0, "moe_block output")?;
                let experts = Experts {
                    experts,
                    k,
                    top_k,
                    inter,
                    hidden,
                    weight,
                    bundle,
                    body,
                    shared: SharedExpertBound::new(shared),
                };
                // The fused MoE bundle is ONE source (its affine or fp8 scales resolve by
                // tensor role at the target, not as separate operands), so both of a
                // projection's weight operands bind it.
                let bank = &|_proj: ExpertProj| (w, w);
                let idx = bx.experts(expert_x, indices, scores, bank, experts);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GateSplit => {
                let x = bx.input_at(tile, 0)?;
                let cols = bx.out_cols(tile, 0, "gate_split q cols")?;
                let op = SubOp::GateSplit {
                    half_cols: cols.len(),
                };
                let idx = bx.push_own(op, vec![x], cols.dim());
                // TWO outputs: slot 0 = q, slot 1 = gate.
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                bx.produced.insert((tile.get(), 1), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GateApply => {
                let attn = bx.input_at(tile, 0)?;
                let gate = bx.input_at(tile, 1)?;
                let idx = bx.push_op(SubOp::GateApply, vec![attn, gate]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Concat => {
                let a = bx.input_at(tile, 0)?;
                let b = bx.input_at(tile, 1)?;
                let cols = bx.out_cols(tile, 0, "concat cols")?;
                let op = SubOp::Concat { cols: cols.len() };
                let idx = bx.push_own(op, vec![a, b], cols.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GateScale => {
                let routed = bx.input_at(tile, 0)?;
                let shared = bx.input_at(tile, 1)?;
                let g = bx.input_at(tile, 2)?;
                let idx = bx.push_op(SubOp::GateScale, vec![routed, shared, g]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // mla_split(kv_a) → (kv_latent, k_pe): two column windows of the compressed
            // projection, the latent then the shared rope key.
            OpKind::MlaSplit => {
                let x = bx.input_at(tile, 0)?;
                let latent = bx.out_cols(tile, 0, "mla_split latent cols")?;
                let rope = bx.out_cols(tile, 1, "mla_split k_pe cols")?;
                let a = bx.push_own(
                    SubOp::SliceCols {
                        offset: 0,
                        cols: latent.len(),
                    },
                    vec![x],
                    latent.dim(),
                );
                let b = bx.push_own(
                    SubOp::SliceCols {
                        offset: latent.len(),
                        cols: rope.len(),
                    },
                    vec![x],
                    rope.dim(),
                );
                bx.produced.insert((tile.get(), 0), Producer::Op(a));
                bx.produced.insert((tile.get(), 1), Producer::Op(b));
            }
            // mla_append(q, kv_latent, k_pe, positions, rotary, kv_cache[layer]) →
            // (q', kv_latent, k_pe'): the query's rotation, and the cache writer that rotates the
            // shared key and writes the token's latent row. The latent passes through, aliasing
            // its producer, as rope_append's V does.
            OpKind::MlaAppend => {
                let mla = latent.ok_or(BridgeError::NoLatentFacts { tile })?;
                let q = bx.input_at(tile, 0)?;
                let latent_inp = node.inputs.get(1).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "mla_append missing kv_latent input",
                })?;
                let latent = bx.resolve(tile, latent_inp)?;
                let k_pe = bx.input_at(tile, 2)?;
                let layer = kv_cache_index(node).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "mla_append missing kv_cache extern index",
                })? as u32;
                let qi = bx.push_op(SubOp::MlaRopeQ { mla }, vec![q]);
                let ki = bx.push_op(SubOp::MlaAppend { mla, layer }, vec![latent, k_pe]);
                bx.produced.insert((tile.get(), 0), Producer::Op(qi));
                bx.produced.insert(
                    (tile.get(), 1),
                    match latent {
                        InputRef::Op(j) => Producer::Op(j),
                        InputRef::Ext(e) => Producer::Ext(e),
                    },
                );
                bx.produced.insert((tile.get(), 2), Producer::Op(ki));
            }
            // mla_attention(q_latent, q', k_pe', kv_cache[layer], block_table): the attention over
            // the layer's cached latent rows; the block table reaches it through that layer's
            // cache, not as an operand.
            OpKind::MlaAttention => {
                let mla = latent.ok_or(BridgeError::NoLatentFacts { tile })?;
                let q_latent = bx.input_at(tile, 0)?;
                let q = bx.input_at(tile, 1)?;
                let k_pe = bx.input_at(tile, 2)?;
                let layer = kv_cache_index(node).ok_or(BridgeError::MalformedOp {
                    tile,
                    op: node.op,
                    detail: "mla_attention missing kv_cache extern index",
                })? as u32;
                let idx = bx.push_op(SubOp::MlaAttend { mla, layer }, vec![q_latent, q, k_pe]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            // head_matmul(x, w): a matmul per head, each of the weight's `[heads, k, n_head]`
            // blocks times the first `k` lanes of its head's part of `x`.
            OpKind::HeadMatmul => {
                let x = bx.input_at(tile, 0)?;
                let w = bx.input_at(tile, 1)?;
                let (heads, k) = head_blocks(tile, node, &bx.bounds, bx.inferred)?;
                let n = bx.out_cols(tile, 0, "head_matmul cols")?;
                let weight = head_weight(tile, node, 1, k)?;
                let op = SubOp::HeadMatmul {
                    heads: scratchy_ir::model_facts::QueryHeads::new(heads),
                    k,
                    n: n.len(),
                    weight,
                };
                let idx = bx.push_own(op, vec![x, w], n.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GatedDeltaNet | OpKind::Mamba2 => {
                let (op, mut inputs, cols) = if node.op == OpKind::Mamba2 {
                    let inner = bx.out_cols(tile, 0, "mamba2 d_inner")?;
                    let op = SubOp::Mamba2 { inner: inner.len() };
                    (op, vec![bx.input_at(tile, 0)?], ColsDim::Of(inner.dim()))
                } else {
                    let ins = (0..4).map(|i| bx.input_at(tile, i));
                    let ins = ins.collect::<Result<Vec<_>, _>>()?;
                    (SubOp::GatedDeltaNet, ins, ColsDim::Derived)
                };
                let w = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Weight { id, index, .. } => Some((id.get(), *index)),
                        _ => None,
                    })
                    .map(|(id, index)| {
                        let one = Extent::lit(1);
                        InputRef::Ext(bx.push_source(one, one, SourceBinding::Weight { id, index }))
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: node.op,
                        detail: "recurrent mixer without a weight bundle",
                    })?;
                inputs.push(w);
                let idx = bx.push_desc(op, inputs, cols);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GemmaMoe => {
                let router_in = bx.input_at(tile, 0)?;
                let expert_in = bx.input_at(tile, 1)?;
                // TWO opaque struct bundles: router + switch_glu experts,
                // in DSL argument order.
                let mut bundles = node.inputs.iter().filter_map(|inp| match inp {
                    FufInput::Weight {
                        id, index, storage, ..
                    } => Some((id.get(), *index, storage.clone())),
                    _ => None,
                });
                let (rw, ew) = match (bundles.next(), bundles.next()) {
                    (Some(r), Some(e)) => (r, e),
                    _ => {
                        return Err(BridgeError::MalformedOp {
                            tile,
                            op: OpKind::GemmaMoe,
                            detail: "gemma_moe needs router + experts weight bundles",
                        });
                    }
                };
                // ⭐ ONE SOURCE PER BUNDLE TENSOR, NOT ONE PER BUNDLE. A MoE bundle is ONE
                // `Weights` field (one accessor, one load) holding SEVERAL tensors, and a
                // launch source must carry exactly one staged tensor — so the block binds as
                // many sources as it has tensors, each naming the bundle's `(id, index)` plus
                // WHICH tensor (`BundleTensor`). The single-tensor `Weight` binding this arm
                // used to push had shape `[1,1]` and bound NOTHING a worker could stage, which
                // is why a staging target's weight-bindings walk refused the kind.
                //
                // Shapes are the STACKED ON-DISK extents (the expert axis folded into rows,
                // the same fold `weight_source` gives a rank-3 `[E, r, c]`), stated from the
                // model bounds the block already read. The router's projection is FUF-layout
                // `[k=hidden, n=E]` like every other gemm weight; its two gains are rows of a
                // `[1, ·]` vector like every other norm gain.
                let bundle_src = |bx: &mut Builder,
                                  id: u32,
                                  index: Option<UnrollIndex>,
                                  tensor: BundleTensor,
                                  rows: Extent,
                                  cols: Extent| {
                    bx.push_source(
                        rows,
                        cols,
                        SourceBinding::BundleTensor { id, index, tensor },
                    )
                };
                let router_src =
                    |bx: &mut Builder, tensor: BundleTensor, rows: Extent, cols: Extent| {
                        bundle_src(bx, rw.0, rw.1, tensor, rows, cols)
                    };
                let expert_src =
                    |bx: &mut Builder, tensor: BundleTensor, rows: Extent, cols: Extent| {
                        bundle_src(bx, ew.0, ew.1, tensor, rows, cols)
                    };
                let b = &bx.bounds;
                let num_experts = b
                    .get("num_experts")
                    .or_else(|| b.get("num_local_experts"))
                    .copied()
                    .ok_or(BridgeError::MissingBound { key: "num_experts" })?
                    as u32;
                let top_k =
                    b.get("num_experts_per_tok")
                        .copied()
                        .ok_or(BridgeError::MissingBound {
                            key: "num_experts_per_tok",
                        })? as u32;
                let moe_inter = b
                    .get("moe_intermediate_size")
                    .or_else(|| b.get("intermediate_size"))
                    .copied()
                    .ok_or(BridgeError::MissingBound {
                        key: "moe_intermediate_size",
                    })? as u32;
                // The EXPERT bundle's storage — the SECOND weight edge in
                // DSL order (router first, switch_glu second); mixed-bit
                // presets quantize the router differently. Falls back to
                // the dense/verbatim config's (`DENSE_CONFIG_EXPERT_CODES`).
                let codes = match ew.2 {
                    crate::quantization::StorageFormat::Mlx(codes) if codes.is_affine() => codes,
                    _ => crate::quantization::DENSE_CONFIG_EXPERT_CODES,
                };
                // A bank with no affine storage is the checkpoint's own bf16 experts: dense under
                // `DenseExperts::Lower`, with no per-channel scale sources (each `ExpertMatmul`
                // then reads rows, pairs and its weight, as `moe_block`'s dense bank does). Under
                // `Refuse` it keeps the affine fallback above.
                // An fp8 bank under `Lower` binds its per-channel scales as an affine bank does.
                let fp8 = matches!(ew.2, crate::quantization::StorageFormat::Fp8 { .. })
                    && bx.dense_experts == DenseExperts::Lower;
                let dense = !matches!(ew.2, crate::quantization::StorageFormat::Mlx(_))
                    && !fp8
                    && bx.dense_experts == DenseExperts::Lower;
                // Routes off its own pre-norm of `router_in`: logits → top-k → scores at a
                // `hidden^-0.5` temperature → softmax → × per-expert scale. GeGLU experts over
                // `expert_in`.
                let (experts, k) = moe_counts(tile, num_experts, top_k)?;
                let count = bx.fact(&["num_experts", "num_local_experts"], num_experts);
                let top_k = bx.fact(&["num_experts_per_tok"], top_k);
                let inter = bx.fact(&["moe_intermediate_size", "intermediate_size"], moe_inter);
                let hidden = bx.out_cols(tile, 0, "gemma_moe output")?;
                let gemma = RouterBundle::Gemma;
                // The bundle's tensors as launch sources, in block order: the router's
                // projection (FUF `[k=hidden, n=E]`), its two gains, then each expert
                // projection's codes and per-channel scale (stacked on-disk extents
                // `[E·out, in]` / `[E·out, 1]`).
                let e_rows = count;
                let one = Extent::lit(1);
                let r_gate = router_src(&mut bx, BundleTensor::RouterGate, hidden, e_rows);
                let r_scale = router_src(&mut bx, BundleTensor::RouterScale, one, hidden);
                let r_per_expert =
                    router_src(&mut bx, BundleTensor::RouterPerExpertScale, one, e_rows);
                let w_src = |bx: &mut Builder, t: BundleTensor, out: Extent, inp: Extent| {
                    let rows = bx.product(e_rows, out);
                    expert_src(bx, t, rows, inp)
                };
                let s_src = |bx: &mut Builder, t: BundleTensor, out: Extent| {
                    let rows = bx.product(e_rows, out);
                    expert_src(bx, t, rows, one)
                };
                // A dense bank binds no scale: its "scale" is its weight, which a dense
                // `ExpertMatmul` never reads as an operand.
                let gate_w = w_src(&mut bx, BundleTensor::ExpertGateW, inter, hidden);
                let gate_s = match dense {
                    true => gate_w,
                    false => s_src(&mut bx, BundleTensor::ExpertGateS, inter),
                };
                let up_w = w_src(&mut bx, BundleTensor::ExpertUpW, inter, hidden);
                let up_s = match dense {
                    true => up_w,
                    false => s_src(&mut bx, BundleTensor::ExpertUpS, inter),
                };
                let down_w = w_src(&mut bx, BundleTensor::ExpertDownW, hidden, inter);
                let down_s = match dense {
                    true => down_w,
                    false => s_src(&mut bx, BundleTensor::ExpertDownS, hidden),
                };
                bx.expand();
                let norm = SubOp::RouterNorm { eps, router: gemma };
                let xr = bx.push_op(norm, vec![router_in, InputRef::Ext(r_scale)]);
                let logits = SubOp::RouterLogits {
                    experts,
                    router: gemma,
                };
                let lg = bx.push_own(
                    logits,
                    vec![InputRef::Op(xr), InputRef::Ext(r_gate)],
                    count.dim(),
                );
                let indices = bx.route_top_k(lg, k, top_k);
                let scores = bx.push(SubOp::RouteGatherScores, &[lg, indices]);
                let scale = (hidden.len() as f32).powf(-0.5);
                let scores = bx.push(SubOp::RouteScale { scale }, &[scores]);
                let scores = bx.push(SubOp::RouteSoftmax, &[scores]);
                let scale = SubOp::RouteExpertScale { router: gemma };
                let (s, i) = (InputRef::Op(scores), InputRef::Op(indices));
                let scores = bx.push_op(scale, vec![s, i, InputRef::Ext(r_per_expert)]);
                let experts = Experts {
                    experts,
                    k,
                    top_k,
                    inter,
                    hidden,
                    weight: match (dense, fp8) {
                        (true, _) => ExpertWeight::Dense,
                        (false, true) => ExpertWeight::Fp8Dynamic,
                        (false, false) => ExpertWeight::Affine(ExpertQuant::of(codes)),
                    },
                    bundle: ExpertBundle::SwitchGlu,
                    body: ExpertBody::Gated(GatedAct::Gelu),
                    shared: SharedExpertBound::new(None),
                };
                let bank = &|proj: ExpertProj| {
                    let (w, s) = match proj {
                        ExpertProj::Gate => (gate_w, gate_s),
                        ExpertProj::Up => (up_w, up_s),
                        ExpertProj::Down => (down_w, down_s),
                    };
                    (InputRef::Ext(w), InputRef::Ext(s))
                };
                let idx = bx.experts(expert_in, indices, scores, bank, experts);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GptOssMoe => {
                let x = bx.input_at(tile, 0)?;
                // One opaque STRUCT bundle (`mlp[layer]` — router gate +
                // router bias + experts + expert linear biases under one
                // base), like `moe_block`.
                let w = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Weight { id, index, .. } => Some((id.get(), *index)),
                        _ => None,
                    })
                    .map(|(id, index)| {
                        let one = Extent::lit(1);
                        InputRef::Ext(bx.push_source(one, one, SourceBinding::Weight { id, index }))
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::GptOssMoe,
                        detail: "gptoss_moe without a weight input",
                    })?;
                let b = &bx.bounds;
                let num_experts =
                    b.get("num_local_experts")
                        .copied()
                        .ok_or(BridgeError::MissingBound {
                            key: "num_local_experts",
                        })? as u32;
                let top_k =
                    b.get("num_experts_per_tok")
                        .copied()
                        .ok_or(BridgeError::MissingBound {
                            key: "num_experts_per_tok",
                        })? as u32;
                let moe_inter = b
                    .get("moe_intermediate_size")
                    .or_else(|| b.get("intermediate_size"))
                    .copied()
                    .ok_or(BridgeError::MissingBound {
                        key: "moe_intermediate_size",
                    })? as u32;
                // The bank's storage, as the bundle weight's FUF storage states it
                // (`storage_format_for_weight`: a gpt-oss bundle's is its expert bank's).
                let quant =
                    match (crate::weight_vocab::weight_storage_of(node)).and_then(|s| s.mlx()) {
                        Some(codes) => ExpertQuant::of(codes),
                        None => {
                            return Err(BridgeError::NoKernel {
                                tile,
                                detail: "gptoss_moe without MLX expert storage has no kernel \
                                     (no expert kernel takes dense expert storage)",
                            });
                        }
                    };
                // The SwiGLU-OAI limit is BAKED as 7.0 into the kernels
                // (`swiglu_oai_mul_f`, the GATED_ACT==2 epilogue); gpt-oss is
                // the only consumer, so a config carrying any other limit is
                // refused here at build time rather than silently computed
                // with the wrong clamp. The upgrade path if a second consumer
                // appears is a `CanonicalParams` scalar.
                let limit = bx.model.scalars.get("swiglu_limit").copied().ok_or(
                    BridgeError::MalformedOp {
                        tile,
                        op: OpKind::GptOssMoe,
                        detail: "gptoss_moe requires a `swiglu_limit` config scalar",
                    },
                )?;
                if limit != 7.0 {
                    return Err(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::GptOssMoe,
                        detail: "gptoss_moe kernels bake swiglu_limit = 7.0; this config \
                                 carries another value",
                    });
                }
                let (experts, k) = moe_counts(tile, num_experts, top_k)?;
                let count = bx.fact(&["num_experts", "num_local_experts"], num_experts);
                let top_k = bx.fact(&["num_experts_per_tok"], top_k);
                let inter = bx.fact(&["moe_intermediate_size", "intermediate_size"], moe_inter);
                let router = RouterBundle::GptOss;
                bx.expand();
                // gpt-oss order: linear router WITH bias → top-4 over the
                // biased logits → the biased values read back as the gathered
                // scores → softmax over the top-4 (no renorm) — the Mixtral
                // arm's exact post-gather sequence.
                let logits = SubOp::RouterLogits { experts, router };
                let lg = bx.push_own(logits, vec![x, w], count.dim());
                let lg = bx.push_op(SubOp::RouteBias { router }, vec![InputRef::Op(lg), w]);
                let indices = bx.route_top_k(lg, k, top_k);
                let scores = bx.push(SubOp::RouteGatherScores, &[lg, indices]);
                let scores = bx.push(SubOp::RouteSoftmax, &[scores]);
                let hidden = bx.out_cols(tile, 0, "gptoss_moe output")?;
                let experts = Experts {
                    experts,
                    k,
                    top_k,
                    inter,
                    hidden,
                    weight: ExpertWeight::Affine(quant),
                    bundle: ExpertBundle::GptOss,
                    body: ExpertBody::Gated(GatedAct::SwigluOai),
                    shared: SharedExpertBound::new(None),
                };
                // The fused MoE bundle is ONE source (its affine scales resolve by tensor
                // role at the target, not as separate operands), so both of a projection's
                // weight operands bind it — the `moe_block` arm's own law.
                let bank = &|_proj: ExpertProj| (w, w);
                let idx = bx.experts(x, indices, scores, bank, experts);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::TanhSoftCap => {
                let x = bx.input_at(tile, 0)?;
                // The cap is a MODEL CONSTANT (`final_logit_softcapping`, HF
                // naming) — the only models that emit a `tanh_softcap(...)` tile
                // are the capping ones, so it is present whenever this arm runs.
                // Read at the same site every other model-const scalar is (the
                // parsed `scalars` table, which hoists nested `text_config`),
                // and carried on the op so the tape holds it — a target may bake
                // it into kernels or bind it as a registry const.
                let cap = bx
                    .model
                    .scalars
                    .get("final_logit_softcapping")
                    .copied()
                    .ok_or(BridgeError::MissingScalar {
                        key: "final_logit_softcapping",
                    })? as f32;
                let idx = bx.push_op(SubOp::TanhSoftCap { cap }, vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Mul => {
                // Granite (and Gemma's embed scale) multiply an activation by
                // a compile-time constant: `x * scalar(c)`. The FUF carries
                // the constant as a bare `FufInput::Scalar`, which resolves to
                // no tile and no source — so a scalar operand collapses the
                // binary `Mul` into a unary `ScalarMul { scale }` over the
                // tensor operand (mirrors the interpreter IR's
                // `Instruction::ScalarMul(_, _, f32)`). A plain tensor×tensor
                // `Mul` (e.g. SwiGLU gate·up) keeps both operands.
                let (scale, tensor_idx) = {
                    let inputs = &bx.fuf.get(tile).inputs;
                    let scale = inputs.iter().find_map(|i| match i {
                        // FUF scalars are f64; the lowered op / sengraph const
                        // are f32 / f16, matching `ir::Instruction::ScalarMul`.
                        FufInput::Scalar(v) => Some(*v as f32),
                        _ => None,
                    });
                    let tensor_idx = inputs
                        .iter()
                        .position(|i| !matches!(i, FufInput::Scalar(_)));
                    (scale, tensor_idx)
                };
                match scale {
                    Some(scale) => {
                        let tensor_idx = tensor_idx.ok_or(BridgeError::MalformedOp {
                            tile,
                            op: OpKind::Mul,
                            detail: "scalar * scalar Mul should have been \
                                     constant-folded before lowering",
                        })?;
                        let x = bx.input_at(tile, tensor_idx)?;
                        let idx = bx.push_op(SubOp::ScalarMul { scale }, vec![x]);
                        bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                        result = Some(idx);
                    }
                    None => {
                        let a = bx.input_at(tile, 0)?;
                        let b2 = bx.input_at(tile, 1)?;
                        let idx = bx.push_op(SubOp::Elementwise(EwKind::Mul), vec![a, b2]);
                        bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                        result = Some(idx);
                    }
                }
            }
            OpKind::LoadRows(source) => {
                // A synthesized source tile whose width the FUF already carries.
                let width = bx.out_cols(tile, 0, "host-staged rows cols")?;
                let op = SubOp::LoadRows {
                    source,
                    width: width.len(),
                };
                let idx = bx.push_own(op, vec![], width.dim());
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::VisionRope => {
                let q = bx.input_at(tile, 0)?;
                let k = bx.input_at(tile, 1)?;
                let idx = bx.push_op(SubOp::VisionRope, vec![q, k]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                bx.produced.insert((tile.get(), 1), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::QuickGelu => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::QuickGelu), vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::GeluErf => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::GeluErf), vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Relu2 => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::Relu2), vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::EmbeddingGather => {
                // The index table is a runtime input (an extern), not a
                // tape operand: which table it is IS the op's identity,
                // exactly like VarlenAttention's cu_seqlens kind below.
                let x = bx.input_at(tile, 0)?;
                let indices_kind: u8 = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Extern { kind, .. } => match kind {
                            ExternKind::WindowIndex => Some(0),
                            ExternKind::ReverseIndices => Some(1),
                            _ => None,
                        },
                        _ => None,
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::EmbeddingGather,
                        detail: "embedding_gather without a window/reverse index extern",
                    })?;
                let idx = bx.push_op(SubOp::EmbeddingGather { indices_kind }, vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::VarlenAttention => {
                let q = bx.input_at(tile, 0)?;
                let k = bx.input_at(tile, 1)?;
                let v = bx.input_at(tile, 2)?;
                let cu_kind: u8 = node
                    .inputs
                    .iter()
                    .find_map(|inp| match inp {
                        FufInput::Extern { kind, .. } => match kind {
                            ExternKind::CuSeqlens => Some(0),
                            ExternKind::CuSeqlensFull => Some(1),
                            ExternKind::CuSeqlensWindow => Some(2),
                            _ => None,
                        },
                        _ => None,
                    })
                    .ok_or(BridgeError::MalformedOp {
                        tile,
                        op: OpKind::VarlenAttention,
                        detail: "varlen attention without a cu_seqlens extern",
                    })?;
                let idx = bx.push_op(SubOp::VarlenAttention { cu_kind }, vec![q, k, v]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Mean => {
                let x = bx.input_at(tile, 0)?;
                let idx = bx.push_op(SubOp::Mean, vec![x]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Sub => {
                let a = bx.input_at(tile, 0)?;
                let b2 = bx.input_at(tile, 1)?;
                let idx = bx.push_op(SubOp::Elementwise(EwKind::Sub), vec![a, b2]);
                bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                result = Some(idx);
            }
            OpKind::Add => {
                // Gemma's `(1 + w)` norm-gain convention rides the DSL
                // as `Add(weight, scalar)`: the Add tile ALIASES its
                // weight input on the tape — nothing is emitted — and the
                // consuming rmsnorm carries the offset in its gain
                // convention (the `RmsNorm` arm).
                let scalar = node.inputs.iter().find_map(|i| match i {
                    crate::fuf::FufInput::Scalar(v) => Some(*v),
                    _ => None,
                });
                if let Some(v) = scalar {
                    let declared = crate::codegen::norm_weight_runtime_offset(bx.model) as f64;
                    // The declared offset the `RmsNorm` arm adds to every
                    // norm → 0 here, so it counts once. Any other offset is
                    // DATA the consuming rmsnorm carries (Gemma's
                    // per-instruction offset vocabulary).
                    let tape_offset = if (v - declared).abs() <= f64::EPSILON {
                        0.0
                    } else {
                        v as f32
                    };
                    bx.gain_offsets.insert(tile.get(), tape_offset);
                    let w = node
                        .inputs
                        .iter()
                        .find(|i| !matches!(i, crate::fuf::FufInput::Scalar(_)))
                        .ok_or(BridgeError::MalformedOp {
                            tile,
                            op: OpKind::Add,
                            detail: "scalar Add with no tensor operand",
                        })?;
                    let aliased = bx.resolve(tile, w)?;
                    let producer = match aliased {
                        InputRef::Op(i) => Producer::Op(i),
                        InputRef::Ext(e) => Producer::Ext(e),
                    };
                    bx.produced.insert((tile.get(), 0), producer);
                } else {
                    let a = bx.input_at(tile, 0)?;
                    let b2 = bx.input_at(tile, 1)?;
                    let idx = bx.push_op(SubOp::Elementwise(EwKind::Add), vec![a, b2]);
                    bx.produced.insert((tile.get(), 0), Producer::Op(idx));
                    result = Some(idx);
                }
            }
            other => return Err(BridgeError::UnsupportedOp { tile, op: other }),
        }
    }

    let result = result.ok_or(BridgeError::NoResult)?;
    // Invert the producer map into per-op tile provenance. An op can
    // appear under several (tile, slot) keys — its own tile AND alias
    // slots on downstream tiles (the rope's un-roped V aliases the
    // V-proj output). The op's OWN tile is the smallest key; alias
    // keys must not claim provenance (HashMap iteration order made the
    // V gemm rank as the rope's tile and broke the wave-order sort).
    let mut op_tiles: Vec<Option<(u32, u8)>> = vec![None; bx.ops.len()];
    for (&(tile, slot), producer) in &bx.produced {
        if let Producer::Op(idx) = producer {
            match op_tiles[*idx] {
                None => op_tiles[*idx] = Some((tile, slot)),
                Some(cur) if (tile, slot) < cur => op_tiles[*idx] = Some((tile, slot)),
                _ => {}
            }
        }
    }
    let (sources, bindings): (Vec<SourceShape>, Vec<SourceBinding>) = (bx.sources.into_iter())
        .map(|BoundSource { shape, binding }| (shape, binding))
        .unzip();
    LoweredDecode::new(
        LoweringInput {
            sources,
            dims: bx.dims,
            ops: bx.ops,
            result,
            exported,
        },
        bindings,
        op_tiles,
        bx.norm_gain_add_tiles,
        bx.op_expansion,
        Vec::new(),
    )
    .map_err(BridgeError::TwoEmbedRows)
}

/// Recover `(group_size, bits)` for a weight from its FUF `storage`
/// annotation (the per-model `annotate_storage_formats` pass). `None` for
/// dense / unquantized weights.
fn affine_gs_bits(fuf: &Fuf, id: u32, index: Option<UnrollIndex>) -> Option<(u32, u32)> {
    for node in &fuf.nodes {
        for inp in &node.inputs {
            if let FufInput::Weight {
                id: wid,
                index: widx,
                storage,
            } = inp
                && wid.get() == id
                && *widx == index
            {
                return storage.affine();
            }
        }
    }
    None
}

/// Outcome of resolving the wavefront weight sources to real runtime
/// locators — the macro-time dump reports this to verify every weight keys
/// a real `WeightAccessors` match arm (the whole point of macro-emission
/// increment 2).
#[derive(Debug, Default, Clone)]
pub struct ResolutionReport {
    /// Total `SourceBinding::Weight` sources.
    pub weights_total: usize,
    /// How many resolved to a real `WeightLoc` (base found in the decode
    /// bucket's `weight_slots`).
    pub weights_resolved: usize,
    /// Accessor base names that did NOT resolve (sorted, deduped) — each
    /// fell back to a placeholder locator. Empty ⇒ every weight resolved.
    pub unresolved: Vec<String>,
}

/// Compute dump stats for a lowered forward (the drive logs these).
pub fn stats<E: scratchy_subtile::handoff::EmbedState>(
    fuf: &Fuf,
    lowered: &LoweredDecode<E>,
) -> BridgeStats {
    let input = &lowered.input;
    let mut hist: HashMap<&'static str, usize> = HashMap::new();
    for od in &input.ops {
        // Names come from THE op registry, not a second table that
        // can drift from it.
        let name = od.op.name();
        *hist.entry(name).or_default() += 1;
    }
    let mut op_histogram: Vec<(&'static str, usize)> = hist.into_iter().collect();
    op_histogram.sort_by_key(|(n, _)| *n);
    let weight_sources = lowered
        .bindings()
        .iter()
        .filter(|b| matches!(b, SourceBinding::Weight { .. }))
        .count();
    let prefix_sources = lowered
        .bindings()
        .iter()
        .filter(|b| {
            matches!(
                b,
                SourceBinding::PrefixK { .. } | SourceBinding::PrefixV { .. }
            )
        })
        .count();
    BridgeStats {
        fuf_tiles: fuf.len(),
        sources: input.sources.len(),
        ops: input.ops.len(),
        op_histogram,
        weight_sources,
        prefix_sources,
    }
}
