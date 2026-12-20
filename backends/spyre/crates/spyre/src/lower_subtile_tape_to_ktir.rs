// SPDX-License-Identifier: Apache-2.0
//! SubtileIR → **KTIR**: the PRODUCER half of `SubtileIR → KTIR → SuperDSC`.
//!
//! ⭐⭐⭐ THE PROGRAM IS CONSTRUCTED, NEVER PRINTED. `ktir-core`'s `Operation` / `IRFunction` ARE the
//! interchange: the emulator executes the value directly and `#[forward]` bakes it as const data.
//! Nothing here renders MLIR and nothing anywhere parses it.
//!
//! ⭐ ONE NODE, ONE PROGRAM. Each [`SubtileNode`] becomes one KTIR `func` — inputs loaded from HBM,
//! output stored back — carried on an [`EmittedOp`] as `ktir`. Both consumers read that SAME value:
//! `-Fspyre-emu` interprets it, `-Fspyre-hw` lowers it through
//! [`crate::ktir_superdsc_door`].
//!
//! ⛔ NOTHING HERE EMITS A SuperDSC DESCRIPTOR. That is the consumer's half, in its own file, and a
//! node lowered straight to SuperDSC from here would be a second path to the same format.
//!
//! [`EmittedOp`]: crate::lower_subtile_tape_to_superdsc::EmittedOp

use crate::lower_subtile_tape_to_superdsc::*;
use crate::superdsc_bake::{ModelName, dim_table};
use ktir_superdsc::emit::EmittedOp;
use ktir_superdsc::ktir_node::ActiveCap;
use ktir_superdsc::superdsc_opspec::{DataFormat, DeviceTileLayout};
use scratchy_subtile::extent::Extent;
use scratchy_subtile::subtile_ir::chain_slab_entries;
use scratchy_subtile::subtile_ir::{RopeForm, SubOp, SubtileIR, SubtileId, SubtileNode, TensorId};

/// The stable name of a HOST-ROUTED (data-movement) SubOp, for the host-routed
/// reconnaissance set. These ops never become SuperDSC tiles — the host threads
/// activations across them — so this is a label, not a lowering.
fn host_glue_kind<F: RopeForm>(op: &SubOp<F>) -> &'static str {
    match op {
        SubOp::RopeRotate { .. } => "RopeRotate",
        SubOp::RopeAppend { .. } => "RopeAppend",
        SubOp::AttnDecode { .. } => "AttnDecode",
        SubOp::RmsNormReduce { .. } => "RmsNormReduce",
        SubOp::RmsNormApply { .. } => "RmsNormApply",
        // The pure-compute ops are never passed here.
        _ => "?",
    }
}

/// Outcome of lowering ONE SubtileIR node. Shared by the UNROLLED
/// [`lower_graph_to_ktir`] walk and the RE-ROLLED tape-driven walk so the
/// per-op `match` lives exactly once (the reroll just changes WHICH nodes are
/// walked + how many times the body runs, not how each op lowers).
pub(crate) enum NodeLowering<T: ktir_superdsc::collective::Tp> {
    Ops(Vec<EmittedOp<T>>),
    /// An op kind not yet lowerable (collected into the hard-error worklist).
    Unhandled(String),
    /// A recognized data-movement op routed host-side (not a SuperDSC tile).
    HostRouted(&'static str),
}

/// ⛔⭐⭐⭐ THE F16 FLOOR GATE — a weight fold refuses at bake when its landing cannot be
/// PROVEN inside f16's normal range. Shared by both fold recognizers, so every consumer
/// (the runtime list, the layout field, the macro census, the aliasing sites, the numeric
/// gate's `fold_scale`) sees the same refused set and the two tiers take the same shape.
///
/// The fold's runtime half multiplies the STAGED weight bytes once, elementwise
/// (`apply_weight_scale_folds`), and the card stages every float payload at f16 semantics
/// (the `cfg(spyre-hw)` narrowing), so the device stick holds `f16(ws · s)` per element.
/// Below f16's normal floor — 2⁻¹⁴ = 6.104e-5 — the subnormal grid sheds mantissa bits
/// (a folded ws at ~2.6e-5 keeps ~9 of f16's 11), and the H2D codec's re-normalization of
/// the subnormal does not give them back. Measured on granite fp8 (the card-vs-card join,
/// folds-on dump vs folds-off control): the host-staged bytes sit 0.04% off exact while
/// the o-side outputs sit 0.29% off the un-folded run — a seed the trajectory amplifies
/// ~35× to 10.2% at the logits, flipping the answer. The probe's own `fold / C` staging
/// already kept ITSELF above this floor ("C = 512 keeps BOTH sides out of subnormal
/// range"); this gate extends the same law to the real fold decision.
///
/// The per-element values are CHECKPOINT DATA — staged at load, unbounded below at bake —
/// so ANY-element safety is provable in exactly one direction: `|s| >= 1` can only move a
/// value away from the floor (a source that staged normal lands normal), while `|s| < 1`
/// can push any sufficiently small element under it and NO element can be cleared at bake.
/// The gate is that rule's conservative closure: down-scales refuse, the multiplier stays
/// on the tape (the `ScalarMul` op, the attention's own `√s` multiplies), and the fold's
/// algebra is simply not taken. An up-fold cannot create a subnormal landing the source
/// did not already carry — a source already below the floor is a staging defect, not a
/// fold's, and refuses (or not) on its own laws.
///
/// A refused fold logs once per `(target, multiplier)` per bake — the recognizers run once
/// per consumer, and the rung contract wants the refusal legible under `cargo -vv`, not
/// repeated per consumer.
fn weight_fold_clears_f16_floor(target: u32, multiplier: f32) -> bool {
    if multiplier.abs() >= 1.0 {
        return true;
    }
    static SAID: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<(u32, u32)>>> =
        std::sync::OnceLock::new();
    let said = SAID.get_or_init(Default::default);
    if said
        .lock()
        .expect("fold-gate log lock")
        .insert((target, multiplier.to_bits()))
    {
        eprintln!(
            "[spyre-folds] F16 FLOOR REFUSAL t{target} x{multiplier}: the landing \
             f16(ws·s) cannot be proven above the normal floor 6.104e-5 at bake (staged ws \
             is checkpoint data, unbounded below), and a subnormal landing sheds mantissa \
             bits the device codec does not restore — the multiplier stays on the tape"
        );
    }
    false
}

/// ⭐⭐⭐ THE SCALARMUL WEIGHT FOLD — the compile-time multipliers that never need a device op.
///
/// A `ScalarMul` whose single input is a MATMUL's whole output multiplies a linear function's
/// result by a constant, and a constant commutes with linearity: `(x·W)·s == x·(W·s)`. So the
/// multiplier can leave the runtime tape entirely — the worker stages the fold target's bytes
/// pre-scaled and the pointwise `mul` + its `[1,1]` const bind disappear. This is the constants
/// fold the hardware has no descriptor door for (no DDL template takes a `mulConst` outside
/// `quant_scale_per_token.ddl`): the weight IS the door.
///
/// The fold target is the producer's LAST input — the same slot for both arities the emitter
/// knows: dense `MatmulTile` `[A, W]` folds into `W`; fp8 W8A8 `[A, qW, ws]` folds into the
/// `ws` dequant row (`(qA·qW)·a[m]·ws[n]·s == (qA·qW)·a[m]·(ws·s)[n]` — the payload and its
/// quantization are untouched, which is why the fp8 fold is exact algebra, not a requantize).
///
/// ⛔ EVERY REFUSAL BELOW IS A CORRECTNESS FACT, NOT TIMIDITY:
///   * a SLICED read (the input region not EXACTLY one producer's whole output) — the fold
///     scales every row the matmul wrote, not just the slice read, and two producers writing
///     disjoint regions of one tensor match no whole-output producer at all;
///   * the fold target read by any OTHER node — a shared weight cannot absorb a per-consumer
///     scale (granite ties `lm_head` to the embedding table; a scale folded into a tied table
///     would scale the logits too);
///   * the producer's output read by any node other than this `ScalarMul` — that reader needs
///     the UNSCALED product, and the fold would hand it `x·W·s`;
///   * a non-matmul producer (granite's `embedding_multiplier` scales a GATHER) — the
///     multiplier does not commute with a lookup;
///   * an output region that does not MIRROR the input — the fold re-points every reader of
///     this node's output at the producer's bytes (the layout aliases the two placements),
///     which is the same window only because a pointwise map's output region equals its input
///     region;
///   * the graph RESULT — the logits ScalarMul is the splice's own lm_head-tail fold
///     (`lower_all` folds both halves to m=1), and the result's Logits placement is the
///     worker's readback window, not a window this fold may redirect.
pub(crate) fn scalar_mul_weight_folds<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Vec<(SubtileId, u32, f32)> {
    let _pc = crate::pc::Pc::start("foldscan");
    crate::pc::count("foldscan", ir.nodes.len() as u64);
    let fp8_payloads = ir.quantized_payloads();
    let mut folds = Vec::new();
    for node in &ir.nodes {
        let SubOp::ScalarMul { scale } = &node.op else {
            continue;
        };
        let [input] = node.inputs.as_slice() else {
            continue;
        };
        if node.output.tensor == ir.result || node.output.region != input.region {
            continue;
        }
        let Some(producer) = ir
            .nodes
            .iter()
            .find(|p| p.id != node.id && p.output == *input)
        else {
            continue;
        };
        // The matmul's weight is its LAST operand, and a matmul has at least two.
        let (SubOp::MatmulTile { .. }, [_, .., target]) =
            (&producer.op, producer.inputs.as_slice())
        else {
            continue;
        };
        // ⛔ AN fp8 WEIGHT CANNOT ABSORB A SCALE — multiplying its mantissa bytes elementwise is
        // a REQUANTIZE (the product has to re-encode into fp8's own exponent range), not the
        // exact algebra this fold is. The `ws` dequant row is the fp8 fold's target precisely
        // because it sits OUTSIDE the quantized payload. The fp8-weight test is the graph's own
        // (`SubtileIR::quantized_payloads`, the set the placement sizes by), so a matmul whose
        // last input is a quantized payload is refused at RECOGNITION — a build-time fact, not a
        // load-time dtype check.
        if fp8_payloads.contains(&target.tensor) {
            continue;
        }
        let shared = |tid: TensorId, skip: SubtileId| {
            ir.nodes
                .iter()
                .any(|n| n.id != skip && n.inputs.iter().any(|r| r.tensor == tid))
        };
        // The weight must be this matmul's alone, and the product must be this ScalarMul's
        // alone — see the refusals above.
        if shared(target.tensor, producer.id) || shared(input.tensor, node.id) {
            continue;
        }
        // ⛔ THE F16 FLOOR GATE — a down-scale's landing is unprovable at bake and a subnormal
        // landing corrupts the staged bytes (see the gate's doc for the measured card
        // evidence); the multiplier stays on the tape as the pointwise op it already is.
        if !weight_fold_clears_f16_floor(target.tensor.index() as u32, *scale) {
            continue;
        }
        folds.push((node.id, target.tensor.index() as u32, *scale));
    }
    folds
}

/// ⭐⭐⭐ THE ATTENTION SCALE'S OWN WEIGHT FOLD — `(q·√s)·(k·√s)ᵀ == (q·kᵀ)·s`, with each `√s`
/// commuted into the projection weight that produced its side.
///
/// torch-spyre's attention scales the scores by applying `√scale` to BOTH the query and the key
/// (`query * scaling_factor`, `key * scaling_factor`), and those two multiplies commute into
/// `W_q` and `W_k` exactly the way a residual multiplier commutes into `o_proj`: the query's
/// `√s` rides its matmul, the key's rides its matmul **and the KV cache the rope writes** — the
/// cache then holds pre-scaled K, which is consistent because the score matmul is the only thing
/// that ever reads it. The rope in between is a rotation (linear), so the scalar passes through
/// it unchanged; `V` carries no scale and is untouched.
///
/// The fold's node-side half is the mirror of the ScalarMul fold's, with ONE structural
/// difference: **the AttnDecode node STAYS on the tape at `scale = 1.0`.** The two multiplies
/// this fold removes are not tape nodes at all — they are ops the attention lowering emits
/// (`qs = Q·√s`, `new_k_scaled = K·√s`) reading the `[1,1]` registry consts — so nothing is
/// host-routed, nothing is re-pointed, and no placement aliases: the recognition rewrites the
/// node's scale to 1.0 where the node is lowered, and the lowering emits no multiplies for a
/// scale of 1.0. The registry entries for both `scale` and `√scale` leave the census with the
/// node's arm skipped.
///
/// The producer walk, and ⛔ EVERY REFUSAL IS A CORRECTNESS FACT:
///   * `inputs[0]` (Q) must be a rope's WHOLE output — its producer is the `RopeRotate` — and
///     `inputs[3]` (new K) the `RopeAppend`'s; a pre-populated cache region or any other
///     producer shape refuses (the walk is granite's chain, stated as a shape and not guessed
///     at: `matmul → rope → attention`);
///   * the rope's first input must be a MATMUL's whole output, whose LAST input is the fold
///     target (`W_q` / `W_k`) — the same slot law the ScalarMul fold uses, so fp8 W8A8 folds
///     into the `ws` dequant row (exact algebra, never a requantize);
///   * the fold target read by any OTHER node refuses — a shared weight cannot absorb a
///     per-consumer scale (a fused-QKV table would refuse here, which is why the fold is
///     granite's separate-projections shape);
///   * the MATMUL's output read by any node other than the rope, and the ROPE's output read by
///     any node other than this attention, both refuse — the fold changes those tensors'
///     VALUES (that is its whole point), so a second consumer wanting the unscaled value would
///     read pre-scaled bytes;
///   * `scale == 1.0` has nothing to fold and is skipped, not refused — it is also the value a
///     folded node carries afterward, which is what makes the rewrite idempotent.
///
/// Returns `(attn node, W_q tid, W_k tid, √scale)` — one entry per foldable attention node.
pub(crate) fn attn_scale_weight_folds<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Vec<(SubtileId, u32, u32, f32)> {
    let _pc = crate::pc::Pc::start("foldscan");
    crate::pc::count("foldscan", ir.nodes.len() as u64);
    /// The projection weight behind one side of an attention: `attn_input` must be the WHOLE
    /// output of a rope (`RopeRotate` for the query, `RopeAppend` for the key — both linear
    /// rotations of their first input, which is the algebra the fold rides), and that rope's
    /// first input must be the WHOLE output of a matmul whose last input is the target.
    fn projection_weight<F: RopeForm>(
        ir: &SubtileIR<F>,
        attn_input: &scratchy_subtile::subtile_ir::TensorRegion,
        attn_id: SubtileId,
        fp8_payloads: &std::collections::BTreeSet<TensorId>,
        shared: &impl Fn(TensorId, SubtileId) -> bool,
    ) -> Option<TensorId> {
        let rope = ir
            .nodes
            .iter()
            .find(|p| p.id != attn_id && p.output == *attn_input)?;
        if !matches!(rope.op, SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. })
            || rope.inputs.is_empty()
        {
            return None;
        }
        let matmul = ir
            .nodes
            .iter()
            .find(|p| p.id != rope.id && p.output == rope.inputs[0])?;
        // The matmul's weight is its LAST operand, and a matmul has at least two.
        let (SubOp::MatmulTile { .. }, [_, .., target]) = (&matmul.op, matmul.inputs.as_slice())
        else {
            return None;
        };
        // The fp8-payload and shared-weight refusals, same laws as the ScalarMul fold's —
        // see that function's doc for why each is a correctness fact and not timidity.
        if fp8_payloads.contains(&target.tensor) {
            return None;
        }
        if shared(target.tensor, matmul.id) {
            return None;
        }
        // The matmul's product must be the rope's alone, and the rope's output this
        // attention's alone: the fold changes both tensors' values, and any other reader
        // needs the unscaled ones.
        if shared(matmul.output.tensor, rope.id) || shared(rope.output.tensor, attn_id) {
            return None;
        }
        Some(target.tensor)
    }
    let fp8_payloads = ir.quantized_payloads();
    let shared = |tid: TensorId, skip: SubtileId| {
        ir.nodes
            .iter()
            .any(|n| n.id != skip && n.inputs.iter().any(|r| r.tensor == tid))
    };
    let mut folds = Vec::new();
    for node in &ir.nodes {
        let SubOp::AttnDecode { attention, .. } = &node.op else {
            continue;
        };
        // inputs = [q, prefix_k, prefix_v, new_k, new_v] — the walk is the two live sides.
        let [q, _prefix_k, _prefix_v, new_k, _new_v] = node.inputs.as_slice() else {
            continue;
        };
        // The model's scale at this node's class, off the facts.
        let scale = attention.scale().get();
        if scale == 1.0 {
            continue;
        }
        let Some(w_q) = projection_weight(ir, q, node.id, &fp8_payloads, &shared) else {
            continue;
        };
        let Some(w_k) = projection_weight(ir, new_k, node.id, &fp8_payloads, &shared) else {
            continue;
        };
        // ⛔ THE F16 FLOOR GATE, pair-wise: the score algebra needs BOTH sides folded
        // (`(q·√s)·(k·√s)ᵀ == (q·kᵀ)·s`), so a side that cannot prove a normal landing
        // refuses the whole fold — the node keeps its own scale and lowers its multiplies.
        let sqrt_scale = scale.sqrt();
        if !weight_fold_clears_f16_floor(w_q.index() as u32, sqrt_scale)
            || !weight_fold_clears_f16_floor(w_k.index() as u32, sqrt_scale)
        {
            continue;
        }
        folds.push((node.id, w_q.index() as u32, w_k.index() as u32, sqrt_scale));
    }
    folds
}

/// ⭐ EVERY weight fold this graph admits, in the ONE list every fold consumer reads.
///
/// Every entry has passed the f16 floor gate ([`weight_fold_clears_f16_floor`]): a fold
/// whose landing cannot be proven inside f16's normal range at bake is not admitted, so
/// this list never names a fold the staged bytes cannot carry at full precision.
///
/// Both kinds are the same contract at load time — the worker multiplies the staged bytes of
/// each `(tid, multiplier)` pair once, at load — so the runtime list, the layout field, and the
/// macro's cross-program census take this union:
///   * the [`scalar_mul_weight_folds`]: `(folded ScalarMul node, weight tid, multiplier)` —
///     the node LEAVES the tape (host-routed, its output placement aliased to the producer's);
///   * the [`attn_scale_weight_folds`]: the SAME `(node, tid, multiplier)` shape, twice per
///     attention node (W_q and W_k at `√scale`) — the node STAYS, at `scale = 1.0`.
///
/// ⛔ THE TWO KINDS ARE NOT INTERCHANGEABLE DOWNSTREAM, AND THE DISTINCTION IS THE NODE'S OWN
/// OP. A consumer that treats a fold's node as gone (the placement alias, the liveness
/// extension, the golden's eval skip) must ask `scalar_mul_weight_folds` directly — only that
/// kind leaves the tape. A consumer that applies bytes (the layout field, the runtime, the
/// census, the golden's source pre-scaling) takes this union. A fold entry keyed on an
/// AttnDecode reaching the aliasing sites would point the attention's OUTPUT placement at the
/// query's bytes, so those sites keep their own recognizer rather than filtering this list.
pub(crate) fn weight_scale_folds<F: RopeForm>(ir: &SubtileIR<F>) -> Vec<(SubtileId, u32, f32)> {
    let mut folds = scalar_mul_weight_folds(ir);
    for (id, w_q, w_k, sqrt_scale) in attn_scale_weight_folds(ir) {
        folds.push((id, w_q, sqrt_scale));
        folds.push((id, w_k, sqrt_scale));
    }
    folds
}

// ════════════════════════════════════════════════════════════════════════════════════
//  THE CHAINED HEAD'S HAND-MINTED PROGRAMS (#603)
// ════════════════════════════════════════════════════════════════════════════════════
//
// ⭐⭐⭐ NO TRITON KERNEL, SO NO SPLICE — the chained head's pair is the `Transpose`
// precedent class the other way round: a computed-value op whose body the DOOR assembles
// (`lk::embed_row_gather`'s three legs; `lk::chain_stage`'s three one-entry table
// gathers), so the producer's whole job is to state the DOOR-SHAPED SKELETON the door's
// `regions()` walk reads — one `ktdp.construct_memory_view` per parameter (the TENSOR's
// own extent), one `ktdp.construct_access_tile` over it (the NODE's own region: a slice
// reaches the door as a stated window and the door's whole-view law refuses it BY NAME,
// never silently widened), one load and one store through the output's tile. The
// persistent s/l writes are GATHER DESTINATIONS the door names — no store states them,
// which is exactly the KV-pool law (a placement the device owns, written by the body's
// own ops, not by the program's output).

/// One door-shaped KTIR skeleton for a chained-head node: the node's operands (inputs in
/// order, the output LAST) as parameters, each with its view and its window, one load off
/// the first input's tile and one store through the output's tile. The program kind and
/// its payload are the caller's; the shapes are the graph's own.
fn chain_skeleton<F: RopeForm>(
    stem: &str,
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    program: ktir_superdsc::ktir_node::Program,
) -> Result<ktir_superdsc::ktir_node::KtirNode, String> {
    use ktir_core::arena::Arena;
    use ktir_core::attrkey::AttrKey;
    use ktir_core::ir::{Attr, Operation, Ssa};
    use ktir_core::irtype::IrType;
    use ktir_core::opkind::OpKind;

    let a: &'static Arena = Arena::global();
    // The operand list: the node's inputs, then the output — the splice's own
    // `default_bindings` law, so the door's `regions()` and the placement census read
    // the same order every other producer states.
    let mut operands: Vec<scratchy_subtile::subtile_ir::TensorRegion> = node.inputs.clone();
    operands.push(node.output);
    let n = operands.len();
    // ⭐ THE VIEW STATES THE TENSOR, THE TILE STATES THE REGION — the buffer extent is
    // the tensor's own `[rows, cols]`, the window is the node's region of it, so a
    // sliced operand arrives at the door as a stated window (refused there by name)
    // and a whole one as `(0, 0)` over the full extent.
    let extent = |tr: &scratchy_subtile::subtile_ir::TensorRegion| {
        let s = ir.tensors[tr.tensor.index()];
        (
            (s.rows.len() as i64, s.cols.len() as i64),
            (
                tr.region.rows.start as i64,
                tr.region.cols.start as i64,
                tr.region.rows.len() as i64,
                tr.region.cols.len() as i64,
            ),
        )
    };
    let mut ops: Vec<Operation<'static>> = Vec::with_capacity(3 * n + 3);
    let mut fresh = 0u32;
    let mut ssa = || {
        fresh += 1;
        Ssa(fresh + n as u32)
    };
    let shape_of = |op: Operation<'static>, rows: i64, cols: i64| {
        op.with_attr(a, AttrKey::Shape, Attr::IntList(a.ints(vec![rows, cols])))
    };
    // One tile per operand, in operand order — the load reads the FIRST input's
    // tile and the store writes the output's (the LAST) tile. No Option legs:
    // the operand list is nonempty by construction (both callers check the
    // mint's arity — three inputs plus the output — before minting).
    let mut tiles = Vec::with_capacity(n);
    for (i, tr) in operands.iter().enumerate() {
        let p = Ssa(i as u32);
        let ((rows, cols), (r0, c0, rlen, clen)) = extent(tr);
        let v = ssa();
        ops.push(shape_of(
            Operation::new(a, Some(v), OpKind::KtdpConstructMemoryView, &[p]),
            rows,
            cols,
        ));
        // The tile's corner operands are CONSTANTS the door's `index_constants` walk
        // reads — one pair per operand, minted even when both are zero, so the window
        // is always STATED and never fallen back to the whole-view default.
        let rc = ssa();
        ops.push(
            Operation::new(a, Some(rc), OpKind::ArithConstant, &[]).with_attr(
                a,
                AttrKey::Value,
                Attr::Int(r0),
            ),
        );
        let cc = ssa();
        ops.push(
            Operation::new(a, Some(cc), OpKind::ArithConstant, &[]).with_attr(
                a,
                AttrKey::Value,
                Attr::Int(c0),
            ),
        );
        let t = ssa();
        ops.push(shape_of(
            Operation::new(a, Some(t), OpKind::KtdpConstructAccessTile, &[v, rc, cc]),
            rlen,
            clen,
        ));
        tiles.push(t);
    }
    let first_tile = tiles[0];
    let last_tile = tiles[tiles.len() - 1];
    let val = ssa();
    ops.push(Operation::new(
        a,
        Some(val),
        OpKind::KtdpLoad,
        &[first_tile],
    ));
    ops.push(Operation::new(
        a,
        None,
        OpKind::KtdpStore,
        &[val, last_tile],
    ));
    let bindings = operands
        .iter()
        .map(|tr| ktir_superdsc::ktir_node::BufferId::new(tr.tensor.index() as u32))
        .collect();
    Ok(ktir_superdsc::ktir_node::KtirNode {
        func: ktir_core::ir::IRFunction {
            name: a.str(format!("{stem}_s{}", node.id.index())),
            arguments: a.args(
                (0..n)
                    .map(|i| (Ssa(i as u32), IrType::Index))
                    .collect::<Vec<_>>(),
            ),
            operations: a.ops(ops),
            grid: (1, 1, 1),
            return_type: None,
        },
        program,
        bindings,
        mask: None,
        node_out_tid: None,
        answer_rows: None,
        values: None,
        minted: Default::default(),
        lx_plan: Default::default(),
    })
}

/// The gathered row's program, `Program::EmbedRowGather { k, hidden }`: `[s_stick, l_stick,
/// weight]` in, the `[1, hidden]` row out. `k` comes from [`chain_slab_entries`] at this node's
/// `hidden`; `hidden` is the node's own payload, so the door reads the logical hidden, never the
/// row out's (allocation-wide) shape.
fn embed_row_gather_emitted<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    hidden: u32,
) -> Result<EmittedOp<T>, String> {
    if node.inputs.len() != 3 {
        return Err(format!(
            "embed_row_gather t{}: {} input(s) — the mint's shape is exactly three (the \
             s stick, the l stick, the tied weight)",
            node.output.tensor.index() as u32,
            node.inputs.len()
        ));
    }
    // `entries`, not `k` — the skeleton's own result binding is `k` (the
    // KtirNode, the door's node-as-`k` idiom); a same-named entry count here
    // would shadow it.
    let entries = chain_slab_entries(u64::from(hidden)) as u32;
    let k = chain_skeleton(
        "embed_row_gather",
        node,
        ir,
        ktir_superdsc::ktir_node::Program::EmbedRowGather { k: entries, hidden },
    )?;
    Ok(ktir_only(k))
}

/// The pick decompose's program — `Program::ChainStage { pad_vocab, table_rows, k, hidden }`,
/// `[pick, s_stick, l_stick, s_tab, l_tab]` in and the fresh s-value stick out, hand-minted
/// over the node's own regions. The two tables are ORDINARY TENSOR OPERANDS — the argmax
/// nine's own idiom — staged once at load through [`crate::wiring::LoadConst::ChainStageTable`],
/// never synths. `pad_vocab`, `table_rows`, and `k` arrive as PARAMETERS, paired at
/// construction in the caller's own `SubOp::ChainStage` arm — the match that
/// dispatches the node is the match that reads its payload, so no second dispatch exists
/// here, and the door's extent check reads the stated `table_rows` rather than re-deriving
/// it from `pad_vocab` in a second crate. `k` is the mint's own stated entry count, read
/// from the same payload — never a derivation here. `hidden` is read off the PAIRED
/// gather's own `hidden` payload — the same single statement `load_consts_of_ir` stages
/// the `ChainStageTable`s from — never a second derivation: the mint splices the pair
/// together, so the find cannot miss.
fn chain_stage_emitted<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    pad_vocab: u32,
    table_rows: u32,
    k: u32,
) -> Result<EmittedOp<T>, String> {
    if node.inputs.len() != 5 {
        return Err(format!(
            "chain_stage t{}: {} input(s) — the mint's shape is exactly five (the pick \
             stick, the persistent s stick, the persistent l stick, the two decompose \
             tables)",
            node.output.tensor.index() as u32,
            node.inputs.len()
        ));
    }
    let hidden = ir
        .nodes
        .iter()
        .find_map(|n| match n.op {
            SubOp::EmbedRowGather { hidden, .. } => Some(hidden),
            _ => None,
        })
        .expect(
            "chain_stage_emitted: a ChainStage with no EmbedRowGather — the mint splices \
             the pair together, so a stage with no gather is a graph the mint never made",
        );
    let k = chain_skeleton(
        "chain_stage",
        node,
        ir,
        ktir_superdsc::ktir_node::Program::ChainStage {
            pad_vocab,
            table_rows,
            k,
            hidden,
        },
    )?;
    Ok(ktir_only(k))
}

/// One [`EmittedOp`] carrying ONLY its KTIR program — the splice's own `bare` law: the
/// door is the body, so the producer states the program and nothing else.
fn ktir_only<T: ktir_superdsc::collective::Tp>(
    k: ktir_superdsc::ktir_node::KtirNode,
) -> EmittedOp<T> {
    let mut e = EmittedOp::bare(k.func.name.to_string());
    e.ktir = Some(k);
    e
}

/// ⭐ WHAT A COLLECTIVE'S SENDS MOVE — this rank's operand `x` as ONE fragment. A send is not a
/// program: it is an F-send control block (device p2p RDMA, flex-rs
/// `scheduler::build_rdma_send_cb`) the CB pipeline issues, once per peer, ahead of the consume's
/// waits, moving the fragment from `x`'s own placement into this rank's block of every peer's
/// receive window on this card's DMA engine. The consume names the operand and this fragment
/// ([`TpConsume`]), which is all the sends need.
///
/// ⛔ ONE FRAGMENT: a window block holds one fragment — the most rows of the operand's kind
/// ([`crate::tp_plan::collective_operand`]), as many as any bundle hands that collective — so every
/// operand is one, and each send is a run of messages when it passes the cap. An operand with more
/// rows than its block is refused by name.
///
/// [`TpConsume`]: ktir_superdsc::collective::TpConsume
fn send_fragment<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    kind: ktir_superdsc::collective::CollectiveKind,
) -> Result<ktir_superdsc::collective::Fragment, NodeLowering<T>> {
    let operand = crate::tp_plan::collective_operand(node, ir);
    let (rows, cols) = (node.inputs[0].region.rows.len(), operand.cols());
    match crate::tp_plan::consume_fragments::<T>(operand, rows).as_deref() {
        Ok([f]) => Ok(*f),
        Ok(more) => Err(NodeLowering::Unhandled(format!(
            "the {kind:?} operand [{rows}, {cols}] is {} p2p fragments — more rows than a \
             receive window block holds, and two fragments of one collective cannot share it",
            more.len()
        ))),
        Err(why) => Err(NodeLowering::Unhandled(format!(
            "the {kind:?} operand [{rows}, {cols}] cannot be cut into p2p fragments: {why:?}"
        ))),
    }
}

/// ⭐ THE WINDOW CUT `node`'S COLLECTIVE USES — its seat in the launch unit that plays it
/// ([`crate::window_cuts::WindowCuts`], read once for the walk), so no two collectives a card
/// plays back to back share a cut: a reduce-scatter and the all-gather after it are neighbours, so
/// the gather's sends land in another cut than the one the scatter's consume still reads its
/// blocks from, which is why the scatter's scratch writes into its cut's blocks are safe. The
/// same cut on every rank and in every bundle that carries the node. A graph whose collectives
/// the window law seats nowhere is refused here, by the law's own words.
fn window_cut<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    folds: &WeightFolds,
) -> Result<ktir_superdsc::collective::WindowCut, NodeLowering<T>> {
    folds
        .cuts
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|cuts| cuts.of_node(node))
        .map_err(NodeLowering::Unhandled)
}

/// The `[rows, cols]` region of `tensor` starting at its first byte — how a consume reads a
/// sender's fragment out of its window block (a run of whole stick columns is byte-identical to
/// such a tensor).
fn whole_block(
    tensor: TensorId,
    rows: u32,
    cols: u32,
) -> scratchy_subtile::subtile_ir::TensorRegion {
    use scratchy_subtile::subtile_ir::{Range, Region, TensorRegion};
    TensorRegion {
        tensor,
        region: Region {
            rows: Range::new(0, Extent::lit(rows)),
            cols: Range::new(0, Extent::lit(cols)),
        },
    }
}

/// ⭐ WHAT AN EXCHANGE SENDS — a collective's first exchange its node's own operand; every later
/// one (an all-reduce's round past 0) the running sum entering it, the node's output, which the
/// round before wrote. The emitter's consumes and the bake's emulator gate both read it here.
pub(crate) fn exchange_operand<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    exchange: ktir_superdsc::collective::Exchange<T>,
) -> scratchy_subtile::subtile_ir::TensorRegion {
    if exchange.index() == 0 {
        node.inputs[0]
    } else {
        node.output
    }
}

/// ⭐ THE ALL-REDUCE'S CONSUMES — spyre-comms' `AllReduce_PairwisePow2` (`src/coll/allreduce.cpp`),
/// compiled in. Per rank `me`, `log2(W)` rounds ([`pairwise_rounds`]): round `r` sends `me`'s running
/// sum to its partner `me ^ 2^r` ([`Rank::partner`]), waits for the partner's, and adds it, one
/// `Add` splice into the output's fragment columns. Round 0's running sum is `me`'s own operand;
/// every later round's is the output the round before it wrote, so the sum lives in the output and
/// no temporary exists. Each round is its own consume group ([`Exchange::Pairwise`]), its send
/// barriered behind the round before it.
///
/// ⭐ EVERY RANK HOLDS THE SAME BITS. In each round both ranks of a pair add the same two values
/// (`mine + partner's` on one, `partner's + mine` on the other) and addition commutes, so the pair
/// leaves the round holding the same sum; by induction, after the last round every rank holds the
/// pairwise tree sum (`tensor_parallel::eval_collective`, which states the same tree). At `W = 2`
/// the one round is the one exchange and the one add.
///
/// A rank's partners are distinct across rounds, so round `r`'s message lands in its sender's own
/// block of the collective's cut ([`WindowCut::block_tid`]), which no other round reads.
///
/// [`pairwise_rounds`]: ktir_superdsc::collective::pairwise_rounds
/// [`Rank::partner`]: ktir_superdsc::collective::Rank::partner
/// [`Exchange::Pairwise`]: ktir_superdsc::collective::Exchange::Pairwise
/// [`WindowCut::block_tid`]: ktir_superdsc::collective::WindowCut::block_tid
fn all_reduce_consumes<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    folds: &WeightFolds,
    rows_are_requests: bool,
) -> NodeLowering<T> {
    use ktir_superdsc::collective::{CollectiveKind, Exchange, TpConsume, pairwise_rounds, ranks};
    use scratchy_subtile::subtile_ir::{EwKind, Range, Region, TensorRegion};
    let x = node.inputs[0];
    let rows = x.region.rows.len();
    let f = match send_fragment::<T, F>(node, ir, CollectiveKind::AllReduce) {
        Ok(f) => f,
        Err(refusal) => return refusal,
    };
    let cut = match window_cut::<T, F>(node, folds) {
        Ok(cut) => cut,
        Err(refusal) => return refusal,
    };
    // A region's fragment columns: the fragment's run of stick columns, at the region's own start.
    let fragment_of = |r: TensorRegion| TensorRegion {
        tensor: r.tensor,
        region: Region {
            rows: r.region.rows,
            cols: Range::new(r.region.cols.start + f.first_col(), Extent::lit(f.cols())),
        },
    };
    let out = fragment_of(node.output);
    let mut ops = Vec::new();
    // ⭐ ONE CONSUME PER (RANK, ROUND) — the all-reduce's `consume_groups` law, which the bake's
    // budget counts by. A round adds its exchange's one peer — the round's partner — to the
    // running sum.
    for me in ranks::<T>() {
        for round in pairwise_rounds::<T>() {
            let exchange = Exchange::Pairwise(round);
            let acc = fragment_of(exchange_operand(node, exchange));
            let consume = TpConsume {
                operand: ktir_superdsc::place::PlaceId::Act(acc.tensor.index() as u32),
                fragment: f,
                plays_at: me,
                cut,
                exchange,
            };
            let add = SubtileNode {
                id: node.id,
                op: SubOp::Elementwise(EwKind::Add),
                inputs: std::iter::once(acc)
                    .chain(exchange.peers(me).map(|partner| {
                        whole_block(
                            TensorId::from_index(cut.block_tid(partner) as usize),
                            rows,
                            f.cols(),
                        )
                    }))
                    .collect(),
                output: out,
            };
            let mut e = match scratchy_triton_splice::lower(&add, ir, rows_are_requests) {
                Ok(e) => e,
                Err(reason) => return NodeLowering::Unhandled(reason),
            };
            // One name per (rank, round): they share the node's id, and a launch's name is its
            // program's identity.
            let name = format!(
                "tpreduce_s{}_r{}_p{}",
                node.id.index(),
                me.get(),
                exchange.index()
            );
            if let Some(kt) = e.ktir.as_mut() {
                kt.func.name = ktir_core::arena::Arena::global().str(name.clone());
            }
            e.op_name = name;
            e.tp_consume = Some(consume);
            ops.push(e);
        }
    }
    NodeLowering::Ops(ops)
}

/// The all-gather's consumes: per rank `me` of the world, one block copy
/// (`scratchy_triton_splice::lower_block_copy`) per rank `s` — `me`'s own `[rows, lc]` block from
/// its operand, every other rank's out of that sender's block of the window — to columns `s · lc`
/// of the gathered output. All of one rank's copies carry ONE [`TpConsume`] that plays at that
/// rank, so they fuse into its consume group and every other rank skips it whole.
///
/// ⛔ ONE FRAGMENT. A block copy moves a WHOLE source, and a window block holds one fragment —
/// the most rows of the gather operand's kind, which every block a bundle hands a gather fits.
///
/// [`TpConsume`]: ktir_superdsc::collective::TpConsume
fn all_gather_consumes<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    folds: &WeightFolds,
    cols: u32,
) -> NodeLowering<T> {
    use ktir_superdsc::collective::{
        CollectiveKind, Exchange, STICK_ELEMS, TpConsume, World, ranks,
    };
    use scratchy_subtile::subtile_ir::{Range, Region, TensorRegion};
    let x = node.inputs[0];
    let (rows, lc) = (x.region.rows.len(), x.region.cols.len());
    let w = <T as World>::RANKS;
    // ⭐ THE BLOCKS COVER THE WIDTH, THE LAST ONE MAYBE PADDED. Rank `r`'s block is `lc` columns
    // at column `r·lc`, and the gathered value is the first `cols` of them — every column, at an
    // even split; at a padded one (`tensor_parallel::split_block`), the last block's tail past the
    // width is padding. Each rank's block is copied up to the last stick holding a real column, so
    // nothing lands past the value's own sticks.
    let span = cols.next_multiple_of(STICK_ELEMS);
    if lc == 0 || (w - 1) * lc >= cols || cols > w * lc {
        return NodeLowering::Unhandled(format!(
            "the all-gather restores {cols} columns from a {lc}-column block — not {w} blocks \
             covering it"
        ));
    }
    let width_of = |rank: u32| lc.min(span - rank * lc);
    let fragment = match send_fragment::<T, F>(node, ir, CollectiveKind::AllGather) {
        Ok(f) => f,
        Err(refusal) => return refusal,
    };
    let cut = match window_cut::<T, F>(node, folds) {
        Ok(cut) => cut,
        Err(refusal) => return refusal,
    };
    let block_at = |rank: u32| TensorRegion {
        tensor: node.output.tensor,
        region: Region {
            rows: node.output.region.rows,
            cols: Range::new(
                node.output.region.cols.start + rank * lc,
                Extent::lit(width_of(rank)),
            ),
        },
    };
    let own = |rank: u32| TensorRegion {
        tensor: x.tensor,
        region: Region {
            rows: x.region.rows,
            cols: Range::new(x.region.cols.start, Extent::lit(width_of(rank))),
        },
    };
    let mut ops = Vec::with_capacity((w * w) as usize);
    // ⭐ ONE CONSUME PER RANK, its one every-peer exchange — the all-gather's `consume_groups`
    // law, which the bake's budget counts by.
    for me in ranks::<T>() {
        let consume = TpConsume {
            operand: ktir_superdsc::place::PlaceId::Act(x.tensor.index() as u32),
            fragment,
            plays_at: me,
            cut,
            exchange: Exchange::EveryPeer,
        };
        for s in ranks::<T>() {
            let src = if s == me {
                own(s.get())
            } else {
                whole_block(
                    TensorId::from_index(cut.block_tid(s) as usize),
                    rows,
                    width_of(s.get()),
                )
            };
            // The source's own storage width: the operand tensor's for `me`'s own block, the
            // window block's payload for a peer's (a synthetic tensor's storage IS its region).
            let src_cols = if s == me {
                ir.tensors[x.tensor.index()].cols.len()
            } else {
                width_of(s.get())
            };
            let name = format!("tpgather_s{}_r{}_b{}", node.id.index(), me.get(), s.get());
            match scratchy_triton_splice::lower_block_copy(
                node,
                src,
                src_cols,
                block_at(s.get()),
                span,
                &name,
            ) {
                Ok(mut e) => {
                    e.tp_consume = Some(consume);
                    ops.push(e);
                }
                Err(reason) => return NodeLowering::Unhandled(reason),
            }
        }
    }
    NodeLowering::Ops(ops)
}

/// ⭐ THE REDUCE-SCATTER'S CONSUMES — a reduce-scatter takes a partial value to its column blocks;
/// the analysis weaves one only on the way to `Whole`, paired with its all-gather. Per rank `me`,
/// ONE consume group ([`Exchange::Scatter`]): the sends move every peer its own column block of
/// `me`'s operand ([`TpConsume::send_fragment`]), and the group's programs — ONE block copy, then
/// `W − 1` binary
/// `Add` splices, the pairwise tree level by level — sum the `W` partials of `me`'s own column
/// block into `node.output`. The tree is the all-reduce's own (`tensor_parallel::eval_collective_ranks`
/// states the same law on the host): level 0 pairs `(q0, q1), (q2, q3), …`, each later level
/// pairs the previous level's sums in order, so the bits are the all-reduce's bits for `me`'s
/// columns — and the all-gather after the scatter restores the whole value, bit for bit.
///
/// ⭐ `q_me` ENTERS THE TREE THROUGH THE OUTPUT. The copy is the group's first program: `me`'s own
/// column block of the operand — a column window `[me·lc, (me+1)·lc)` of the WHOLE-WIDTH operand
/// storage — placed at the output's columns. A window of a wider storage into a narrower tensor is
/// the block-copy family's own shape (per-side windows); the pointwise family states ONE storage
/// window per node, so the operand's `[rows, whole]` beside the window blocks' `[rows, lc]` is two
/// and no `Add` can spell it. The pair holding `me` then reads the output the copy wrote.
///
/// ⭐ NO TEMPORARIES. Every other `q_s` is rank `s`'s landing in `me`'s cut of the receive window.
/// Each non-final sum is written INTO A WINDOW BLOCK OF ITS PAIR that is not `me`'s own leg: the
/// pair holding `me` (whose `me`-leg is the output) has exactly one such block, every other pair
/// has two and takes the lower rank's; at levels past the first the pair's blocks are the level
/// before's targets (never `me`'s own leg), and the first of the pair is taken. Every pair writes
/// one of its own two blocks, so nothing is written before its pair has read it; and the window
/// law — the scatter's cut is never its neighbours' ([`window_cut`]) — guarantees nothing lands in
/// this cut until every rank's consume of it has retired.
///
/// The group's programs run IN ORDER (the launch group's own law, the same one the production
/// MLP group's data-dependent chain runs by), so a level's reads see the level before's writes.
///
/// [`Exchange::Scatter`]: ktir_superdsc::collective::Exchange::Scatter
/// [`TpConsume::send_fragment`]: ktir_superdsc::collective::TpConsume::send_fragment
fn reduce_scatter_consumes<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    folds: &WeightFolds,
    lc: scratchy_subtile::tensor_parallel::ColBlock,
    rows_are_requests: bool,
) -> NodeLowering<T> {
    use ktir_superdsc::collective::{
        CollectiveKind, Exchange, Fragment, Rank, STICK_ELEMS, TpConsume, ranks,
    };
    use scratchy_subtile::subtile_ir::{EwKind, Range, Region, TensorRegion};
    let x = node.inputs[0];
    let rows = x.region.rows.len();
    let lc = lc.get();
    let whole = x.region.cols.len();
    let f = match send_fragment::<T, F>(node, ir, CollectiveKind::ReduceScatter) {
        Ok(f) => f,
        Err(refusal) => return refusal,
    };
    // ⭐ THE BLOCK THE EXCHANGE CARRIES — rank 0's of the operand's `W` even column blocks, the
    // even-split law's one spelling ([`ColBlock::split`], which minted `lc`): `lc` columns of
    // whole sticks, so `lc / STICK_ELEMS` sticks, the operand's rows.
    let block = Fragment::baked(0, lc / STICK_ELEMS, rows);
    let cut = match window_cut::<T, F>(node, folds) {
        Ok(cut) => cut,
        Err(refusal) => return refusal,
    };
    let out_cols = ir.tensors[node.output.tensor.index()].cols.len();
    let mut ops = Vec::new();
    // ⭐ ONE CONSUME PER RANK, its one scatter — the reduce-scatter's `consume_groups` law,
    // which the bake's budget counts by.
    for me in ranks::<T>() {
        let exchange = Exchange::Scatter { block };
        let consume = TpConsume {
            operand: ktir_superdsc::place::PlaceId::Act(x.tensor.index() as u32),
            fragment: f,
            plays_at: me,
            cut,
            exchange,
        };
        // `q_me` — the operand's own column block `me` — copied into the output, the group's
        // first program (the pair holding `me` reads it at level 0).
        let name = format!("tpscatter_s{}_r{}_q", node.id.index(), me.get());
        let mut e = match scratchy_triton_splice::lower_block_copy(
            node,
            TensorRegion {
                tensor: x.tensor,
                region: Region {
                    rows: x.region.rows,
                    cols: Range::new(x.region.cols.start + me.get() * lc, Extent::lit(lc)),
                },
            },
            whole,
            node.output,
            out_cols,
            &name,
        ) {
            Ok(e) => e,
            Err(reason) => return NodeLowering::Unhandled(reason),
        };
        if let Some(kt) = e.ktir.as_mut() {
            kt.func.name = ktir_core::arena::Arena::global().str(name.clone());
        }
        e.op_name = name;
        e.tp_consume = Some(consume);
        ops.push(e);
        // Each running value: the region it is read from, and the rank whose window block the
        // pair law writes its pair's sum into. Level 0's are the `q_s` — the output (holding
        // `q_me`) for `s == me`, rank `s`'s landing for every other.
        let mut items: Vec<(TensorRegion, Rank<T>)> = ranks::<T>()
            .map(|s| {
                let region = if s.get() == me.get() {
                    node.output
                } else {
                    whole_block(TensorId::from_index(cut.block_tid(s) as usize), rows, lc)
                };
                (region, s)
            })
            .collect();
        let mut level = 0u32;
        while items.len() > 1 {
            let final_level = items.len() == 2;
            let mut next = Vec::with_capacity(items.len() / 2);
            for i in 0..items.len() / 2 {
                let (a, b) = (items[2 * i], items[2 * i + 1]);
                // The pair's sum lands in the block of the pair that is not `me`'s own leg:
                // the other member's for `me`'s pair, the first's for every other — and for
                // every pair at levels past the first, whose items are never `me`'s leg.
                let target = if a.1.get() == me.get() { b.1 } else { a.1 };
                let out = if final_level {
                    node.output
                } else {
                    whole_block(
                        TensorId::from_index(cut.block_tid(target) as usize),
                        rows,
                        lc,
                    )
                };
                let add = SubtileNode {
                    id: node.id,
                    op: SubOp::Elementwise(EwKind::Add),
                    inputs: vec![a.0, b.0],
                    output: out,
                };
                let mut e = match scratchy_triton_splice::lower(&add, ir, rows_are_requests) {
                    Ok(e) => e,
                    Err(reason) => return NodeLowering::Unhandled(reason),
                };
                let name = format!(
                    "tpscatter_s{}_r{}_l{}_{}",
                    node.id.index(),
                    me.get(),
                    level,
                    i
                );
                if let Some(kt) = e.ktir.as_mut() {
                    kt.func.name = ktir_core::arena::Arena::global().str(name.clone());
                }
                e.op_name = name;
                e.tp_consume = Some(consume);
                ops.push(e);
                next.push((out, target));
            }
            items = next;
            level += 1;
        }
    }
    NodeLowering::Ops(ops)
}

/// The weight folds of one IR — [`scalar_mul_weight_folds`] and [`attn_scale_weight_folds`] —
/// recognised ONCE for a walk over its nodes. Each recognizer scans the whole graph per candidate,
/// so asking it again at every node made the walk cubic in the graph: 290,623 scans over
/// 201 million nodes on granite-3.1-2b's front.
///
/// And, read once the same way, the receive-window cut of every collective of the IR
/// ([`crate::window_cuts::WindowCuts`]): a cut is a seat in the unit that plays the collective,
/// which no one node can state. A launched graph's refusal, when the window law seats its
/// collectives nowhere, is held until a collective asks ([`window_cut`]).
pub(crate) struct WeightFolds {
    cuts: Result<crate::window_cuts::WindowCuts, String>,
    scalar_mul: Vec<(SubtileId, u32, f32)>,
    attn: Vec<(SubtileId, u32, u32, f32)>,
    /// The IR's [`read_through_nodes`], over the `scalar_mul` folds above.
    read_through: Vec<SubtileId>,
    /// Their [`read_through_sources`].
    read_through_source: std::collections::BTreeMap<TensorId, TensorId>,
}

impl WeightFolds {
    /// For a walk of `ir` un-rolled, or one that reads a fact no cut changes: its collectives sit
    /// in node order ([`crate::window_cuts::WindowCuts::unrolled`]).
    pub(crate) fn of<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        Self::seated(ir, Ok(crate::window_cuts::WindowCuts::unrolled(ir)))
    }

    /// For the walk of `ir`'s launch `tape`: its collectives sit in the tape's units
    /// ([`crate::window_cuts::WindowCuts::launched_by`]).
    fn launched_by<F: RopeForm>(
        ir: &SubtileIR<F>,
        tape: &scratchy_subtile::subtile_tape::SubtileTape,
    ) -> Self {
        Self::seated(ir, crate::window_cuts::WindowCuts::launched_by(tape, ir))
    }

    /// For a walk of the launched `ir` that holds no tape: the same seats, off `ir`'s own launch
    /// tape ([`crate::window_cuts::WindowCuts::of_launch_tape`]).
    fn of_launch_tape<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        Self::seated(ir, crate::window_cuts::WindowCuts::of_launch_tape(ir))
    }

    fn seated<F: RopeForm>(
        ir: &SubtileIR<F>,
        cuts: Result<crate::window_cuts::WindowCuts, String>,
    ) -> Self {
        let scalar_mul = scalar_mul_weight_folds(ir);
        let read_through = read_through_nodes(ir, &scalar_mul);
        WeightFolds {
            cuts,
            read_through_source: read_through_sources(ir, &read_through),
            read_through,
            scalar_mul,
            attn: attn_scale_weight_folds(ir),
        }
    }
}

/// ⭐ A RESHAPE THAT CHANGES NO EXTENT EMITS NO COPY. A reshape is a copy on this target only
/// because a tensor's stick layout is a function of its rows and cols: `dev_off_stk` places
/// element `(i, j)` by the ROW COUNT, so a view with other rows re-lays every element, and the
/// reshape's lowering is that RESTICKIFY (`reshape.py`'s stick walk). A reshape whose output has
/// its operand's rows and cols has its operand's layout, element for element: its output IS its
/// operand's bytes. A per-head view of one head (`[m, hd] → [m·1, hd]`, and its flatten back) is
/// one, whether the config states one head or a sharded world leaves each rank one. (A reshape
/// node reads its operand whole and writes its output whole: `lower_region` tiles only the
/// elementwise ops.) The graph's result is the one tensor whose placement is not the layout's to
/// alias: it is the worker's readback window.
fn reshape_changes_no_extent<F: RopeForm>(node: &SubtileNode<F>, ir: &SubtileIR<F>) -> bool {
    let SubOp::Reshape { .. } = node.op else {
        return false;
    };
    let (from, to) = (node.inputs[0].tensor, node.output.tensor);
    let extents = |t: TensorId| {
        let s = ir.shape(t);
        (s.rows.len(), s.cols.len())
    };
    extents(from) == extents(to) && to != ir.result
}

/// ⭐ THE NODES WHOSE OUTPUT IS THEIR OPERAND'S BYTES, in node order: each writes nothing, every
/// reader of its output binds its operand 0 instead, the layout places its output at its operand's
/// placement, and its operand's bytes live as long as its output's readers do.
///   * a folded `ScalarMul` (`scalar_mul`, the IR's [`scalar_mul_weight_folds`]): its multiplier
///     rides the staged weight bytes, and its operand holds the folded product;
///   * a reshape that changes no extent ([`reshape_changes_no_extent`]).
///
/// Every site that treats such a node as gone (the walk, the liveness, the layout's alias, the
/// golden's skip) reads this list, and only this list.
pub(crate) fn read_through_nodes<F: RopeForm>(
    ir: &SubtileIR<F>,
    scalar_mul: &[(SubtileId, u32, f32)],
) -> Vec<SubtileId> {
    let mut ids: Vec<SubtileId> = ir
        .nodes
        .iter()
        .filter(|n| reshape_changes_no_extent(n, ir))
        .map(|n| n.id)
        .chain(scalar_mul.iter().map(|&(id, _, _)| id))
        .collect();
    ids.sort_by_key(|id| id.index());
    ids
}

/// Each [`read_through_nodes`] output tid, mapped to the operand its readers bind: the operand of
/// the first node of a run of them, so a reader of a run's last output binds the bytes the run
/// began on.
pub(crate) fn read_through_sources<F: RopeForm>(
    ir: &SubtileIR<F>,
    read_through: &[SubtileId],
) -> std::collections::BTreeMap<TensorId, TensorId> {
    let mut source = std::collections::BTreeMap::new();
    for id in read_through {
        let node = &ir.nodes[id.index()];
        let operand = node.inputs[0].tensor;
        let root = source.get(&operand).copied().unwrap_or(operand);
        source.insert(node.output.tensor, root);
    }
    source
}

/// ⭐ ONE NODE OF THE WALK, UNDER THE ROUTED BLOCKS: a step a block absorbed lowers nothing of
/// its own, the combine that drives a block lowers the block's one program
/// ([`scratchy_triton_splice::lower_routed_block`]), and every other node is [`lower_one_node`]'s.
pub(crate) fn lower_walked_node<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    folds: &WeightFolds,
    blocks: &crate::routed_block::RoutedBlocks,
    active_cap: ActiveCap,
    rows_are_requests: bool,
    query_rows: scratchy_triton_splice::GraphExtent,
) -> NodeLowering<T> {
    if blocks.absorbs(node.id) {
        return NodeLowering::Ops(Vec::new());
    }
    let Some(block) = blocks.driven_by(node.id) else {
        return lower_one_node(node, ir, folds, active_cap, rows_are_requests, query_rows);
    };
    let lowered = (|| -> Result<Vec<EmittedOp<T>>, String> {
        let g = block.geometry;
        let minted = blocks
            .minted(node.id)
            .ok_or_else(|| "a routed block lowered before its buffers were minted".to_string())?;
        let tensors = crate::routed_block::RoutedBlocks::operands(ir, node.id, &block.nodes)?;
        let buffer = |t: scratchy_subtile::subtile_ir::TensorId| {
            ktir_superdsc::ktir_node::BufferId::new(t.index() as u32)
        };
        let compiler_buffers: Vec<ktir_superdsc::ktir_node::BufferId> = minted
            .compiler_buffers
            .iter()
            .copied()
            .map(buffer)
            .collect();
        scratchy_triton_splice::lower_routed_block(
            format!("moe_s{}", node.id.index()),
            g,
            scratchy_triton_splice::RoutedBlockOperands {
                tensors,
                compiler_buffers: &compiler_buffers,
            },
        )
    })();
    match lowered {
        Ok(v) => NodeLowering::Ops(v),
        Err(e) => NodeLowering::Unhandled(e),
    }
}

/// Lower ONE [`SubtileNode`] to its SuperDSC op(s) — the single source of the the
/// per-`SubOp` match. `ir` is needed only for `AttnDecode`'s cache-capacity lookup.
/// ⭐⭐⭐ ONE NODE, ONE PROGRAM.
///
/// The SuperDSC lowering decomposes a node into several descriptor ops, because dxp schedules at
/// that grain. KTIR does not: a node's whole computation is one `func`, with its inputs loaded from
/// HBM and its output stored back, and the work division stated INSIDE it as the grid and its
/// loops. So this walk yields one [`EmittedOp`] per node, carrying that program.
pub(crate) fn lower_one_node<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    // The IR's weight folds, recognised once for the whole walk ([`WeightFolds::of`]).
    folds: &WeightFolds,
    // Sweep KV extent for AttnDecode (paged-attn ladder rung); FULL ⇒ full cap. See main's
    // `lower_attn_node`.
    active_cap: ActiveCap,
    // See main's `lower_attn_node`: whether this bundle's rows are separate requests.
    rows_are_requests: bool,
    // ⭐ THE QUERY'S EXTENT PAIR — the rung's own `(per-request width, requests)`, minted once at
    // the bake (`QueryExtent::of_baked_rung`), proven against this graph
    // ([`scratchy_triton_splice::GraphExtent`]) and threaded down to the splice beside
    // `active_cap`. Only `AttnDecode` and the lm-head tail spend it; every other op reads the
    // graph's rows.
    query_rows: scratchy_triton_splice::GraphExtent,
) -> NodeLowering<T> {
    use NodeLowering::{HostRouted, Ops, Unhandled};
    // ⭐⭐⭐ A FOLDED SCALARMUL'S READERS BIND THE PRODUCER'S OUTPUT. The fold takes the node
    // out of the tape — its multiplier rides the staged weight bytes ([`scalar_mul_weight_folds`])
    // — so its output tid is written by NO program, and a consumer that binds it reads a stick
    // nothing ever stores. The card door papers over that in its LAYOUT (the placement alias
    // that points the folded tid at the producer's bytes), but the emulator door has no layout:
    // it binds programs by tid and allocates one stick per referenced tid, so the alias never
    // reaches it and the residual add reads a fresh zero stick while the projection writes a
    // tid nobody reads. Rewriting the consumer's INPUT here — at the boundary where the program
    // is minted, the same single-edit law the AttnDecode scale rewrite below follows — is the
    // one spelling that reaches every door: the minted program is self-consistent (it binds the
    // tid the producer's own op writes, holding exactly the folded product the reader wanted),
    // and on the card the producer's placement IS the bytes the layout alias pointed the folded
    // tid at, so the descriptor half does not move.
    // A reshape that changes no extent is the same case ([`read_through_nodes`]): its output is its
    // operand's bytes, in its operand's layout, so a reader keeps its region and binds the operand.
    let fold_sources = &folds.read_through_source;
    let rewritten;
    let node: &SubtileNode<F> = if node
        .inputs
        .iter()
        .any(|r| fold_sources.contains_key(&r.tensor))
    {
        let mut owned = node.clone();
        for r in &mut owned.inputs {
            if let Some(&src) = fold_sources.get(&r.tensor) {
                r.tensor = src;
            }
        }
        rewritten = owned;
        &rewritten
    } else {
        node
    };
    let lowered = match &node.op {
        // The rest of the arch vocabulary. It reaches this emitter because the SHARED
        // front end expresses every op instead of asserting the unsupported ones away
        // in `lower_region` — which is the point: the IR carries the fact and the
        // TARGET says whether it has a kernel. Enumerated, never `_`, so adding a
        // SubOp is E0004 here rather than a surprise at emission.
        SubOp::GateSplit { .. }
        | SubOp::GateApply
        | SubOp::Concat { .. }
        | SubOp::GateScale
        | SubOp::LoadRows { .. }
        | SubOp::EmbeddingGather { .. }
        | SubOp::VisionRope
        | SubOp::VarlenAttention { .. }
        | SubOp::EncoderAttn { .. }
        | SubOp::GatedDeltaNet
        | SubOp::Mamba2 { .. }
        | SubOp::ExpertAct { .. }
        | SubOp::Mean
        | SubOp::SliceCols { .. }
        | SubOp::MlaRopeQ { .. }
        | SubOp::MlaAppend { .. }
        | SubOp::HeadMatmul { .. }
        | SubOp::MlaAttend { .. } => Unhandled(format!("{:?} has no SuperDSC kernel", node.op)),
        // ⭐ THE ALL-REDUCE'S CONSUMES. The exchange itself is not a program — the bundle's CB
        // pipeline sends this rank's running sum into its round's partner's window and waits for
        // the partner's before the round's consume launches (`bundle::collective::cb_pipeline`).
        // What IS a program is each round's sum: one ordinary `Add` splice, so every rank holds
        // bit-identical sums at any world width (spyre-comms' `AllReduce_PairwisePow2`).
        SubOp::AllReduce => all_reduce_consumes(node, ir, folds, rows_are_requests),
        // ⭐ THE ALL-GATHER'S CONSUME: every rank's block lands at that rank's columns, read from
        // this rank's operand or the sender's window block; the bake carries one consume per rank
        // and each session plays its own (`bundle::collective::cb_pipeline`).
        SubOp::AllGather { cols } => all_gather_consumes(node, ir, folds, *cols),
        // ⭐ THE REDUCE-SCATTER'S CONSUMES: the sends move every peer its own column block of the
        // operand, and the consume group sums the `W` partials of this rank's block pairwise-tree
        // wise into the node's output — the all-gather after it restores the whole, so the pair
        // is the all-reduce bit for bit at a width that splits.
        SubOp::ReduceScatter { cols } => {
            reduce_scatter_consumes(node, ir, folds, *cols, rows_are_requests)
        }
        // ⛔ THE 2b EXPANSION KINDS, named here instead of `expansion_ops!()`: the 2a
        // routing below made the macro's patterns for THOSE kinds unreachable
        // (`unreachable_patterns` is `-D warnings`), and the remaining members are a
        // fixed list the registry's `@expansion` section states — a new expansion op
        // is E0004 here until it gets its own routing or refusal, exactly as before.
        //
        // The remaining router rows are the biased routers — the rest of the
        // Phase-2b worklist, refused BY NAME rather than silently substituted
        // with a nearest-primitive guess.
        SubOp::RouteSigmoidBias { .. } | SubOp::RouteBias { .. } => Unhandled(format!(
            "{:?} t{} needs the Phase-2b router rows — substituting a nearest primitive \
             would run a different function and report success",
            node.op,
            node.output.tensor.index() as u32,
        )),
        // ⛔ THE MoE SUB-OPS HAVE NO PER-OP CARD PATH — the MoE lowers only
        // from `kernels/moe.py` through KTIR. The splice's registry refuses
        // every MoE row and the door has no MoE arm, so a graph still
        // stating these sub-ops cannot bake on the card; the message names
        // the one path that exists.
        SubOp::RouterNorm { .. } | SubOp::RouterLogits { .. } => Unhandled(format!(
            "{:?} t{} reached the walk as a router op — the bake states it as the plain op it is \
             (`routed_block::plain_router_ops`) before any lowering reads the graph",
            node.op,
            node.output.tensor.index() as u32,
        )),
        SubOp::RouteScale { .. }
        | SubOp::RouteSoftmax
        | SubOp::RouteRenorm
        | SubOp::RouteArgsort
        | SubOp::RouteTopK { .. }
        | SubOp::RouteGatherScores
        | SubOp::RouteExpertScale { .. }
        | SubOp::ExpertGatedAct { .. }
        | SubOp::ExpertSort { .. }
        | SubOp::ExpertUnsort
        | SubOp::ExpertCombine { .. }
        | SubOp::ExpertMatmul { .. } => {
            Unhandled("the MoE lowers only from kernels/moe.py through KTIR".to_string())
        }
        SubOp::KvEncode { .. }
        | SubOp::KvStage { .. }
        | SubOp::AttnPackedKv
        | SubOp::SampleRowsGather
        | SubOp::SampleRowsScatter
        | SubOp::AllRowsMatmul
        | SubOp::CaptureHidden { .. }
        | SubOp::DraftConv { .. }
        | SubOp::DraftAttention { .. }
        | SubOp::DraftContextKv { .. }
        | SubOp::DraftWindowStore
        | SubOp::DraftWindowLoad
        | SubOp::DraftSelect => Unhandled(format!("{:?} has no SuperDSC kernel", node.op)),
        // ⭐ THE CHAINED HEAD'S PAIR — HAND-MINTED KTIR, never spliced: these are the
        // `Transpose` precedent class (a computed-value op whose body the DOOR
        // assembles), so the producer's whole statement is the door-shaped skeleton
        // (`chain_skeleton`) plus the program kind. The door bodies are
        // `lk::embed_row_gather` (the three legs) and `lk::chain_stage` (the three
        // one-entry table gathers); the splice's registry routes these kinds back here
        // BY NAME, so a node reaching it is a routing change, not a missing kernel.
        // `replaces` is metadata for the wiring's chain fact — the ktir
        // Program payload stays k-only (the stamp reads the SubOp fact).
        SubOp::EmbedRowGather { hidden, .. } => match embed_row_gather_emitted(node, ir, *hidden) {
            Ok(e) => Ops(vec![e]),
            Err(reason) => Unhandled(reason),
        },
        // The payload's three u32s copy out of the borrowed op (the match is on
        // `&node.op`, so the bindings are references) — the pair-at-construction
        // call states all three, dereferenced at the call.
        SubOp::ChainStage {
            pad_vocab,
            table_rows,
            k,
        } => match chain_stage_emitted(node, ir, *pad_vocab, *table_rows, *k) {
            Ok(e) => Ops(vec![e]),
            Err(reason) => Unhandled(reason),
        },
        // ── THE 2a KINDS — every one through `lower_all`: the TanhSoftCap logits fold
        // and the head-norm sandwich's three seats (Reshape split / norm middle /
        // Reshape flatten) are `lower_all`'s interceptions, and every other node of
        // these kinds is the ordinary one-program splice. The Reshape arm this
        // replaces used to refuse the RESTICKIFY by name — the stick-walk kernel
        // (`reshape.py`, one `[1, 64]` identity per flat stick through the door's own
        // `lmlast` mechanism) IS that re-laying copy now. ──
        //
        // A reshape that changes no extent re-lays nothing, so it is no copy: its output is its
        // operand's bytes ([`reshape_changes_no_extent`]), its readers bind the operand (above),
        // and the layout places its output at the operand's placement.
        SubOp::Reshape { .. } if folds.read_through.contains(&node.id) => {
            HostRouted("ReshapeChangesNoExtent")
        }
        SubOp::TanhSoftCap { .. }
        | SubOp::RmsNormUnit { .. }
        | SubOp::ScalarWeightMul
        | SubOp::Reshape { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        SubOp::MatmulTile { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⛔ NO BODY, AND THAT IS THE HONEST STATE. This arm used to lower a `SubtileNode` STRAIGHT
        // TO SuperDSC descriptors — the same violation as the five `*_sdsc` bypasses that were
        // deleted, and the last one left: it was the only producer arm handing the bake an
        // `EmittedOp` with a descriptor and no KTIR program.
        //
        // It is deleted rather than ported because NOTHING IN THIS REPOSITORY CONSTRUCTS A
        // `SubOp::SumReduce` NODE. Every occurrence of the variant is the enum declaration, an
        // arity/ABI table row, a re-roll hash-class arm, the host `eval_node` reference
        // implementation, or a consumer `match` arm — there is no site that builds one, so the
        // split-K combine its doc describes is not emitted by the shared front end. `ibm/main` is
        // the same: it dispatches `lower_sumreduce_node` from `lower_one_node` (main 10698) over a
        // node kind nothing produces, so that body is unreachable there too.
        //
        // A port would therefore be main's text written to satisfy a rule, with no model able to
        // exercise it. A future arch that DOES emit one gets this loud bake error, which names where
        // the body comes from — not a second path to SuperDSC.
        SubOp::SumReduce { .. } => Unhandled(format!(
            "SubOp::SumReduce t{} has no KTIR lowering. Nothing in this repository constructs the \
             node, so no body here has ever run; the port source is `ibm/main`'s \
             `lower_sumreduce_node` (main 8432-8466), a variadic pointwise `add` over \
             `[rows, cols]`. Port it through the splice — never straight to a descriptor.",
            node.output.tensor.index() as u32,
        )),
        SubOp::Elementwise(_) | SubOp::SiluMul => {
            match scratchy_triton_splice::lower(node, ir, rows_are_requests) {
                Ok(e) => Ops(vec![e]),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ THE TOKEN DRAW — one kernel, spliced like every other: the row, its
        // noise and temperature (per-step operands the RUNTIME binds, never load
        // constants), the vocab-derived tables, the [1, 64] idx stick out.
        // The tables are tape sources the expansion stages at load (functions of
        // the vocab alone); the splice binds them positionally, exactly as it
        // binds silumul's gate and up. `lower_all`, not `lower`: a prefill rung's
        // draw reads the FOLDED tail's answer rows (the `[S, vocab]` window the
        // mint states on the node), which is `lower_all`'s machinery.
        SubOp::Sample { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ BOTH GAIN CONVENTIONS ARE ROWS NOW. The (1 + w) convention had its own
        // refusal here (the Scale kernel over a zero-centred gain scales every
        // normalized activation by roughly nothing — a model that loads, runs, and
        // is quietly wrong); the oneplus row landed (`rmsnorm_oneplus_fwd`, the
        // door's `rmga_` add), so the refusal arm is deleted and every convention
        // routes through the splice — which is the trade the front end's EXPRESSING
        // the convention always wanted: the IR carries the fact, and the target's
        // row states it.
        //
        // ⭐ `lower_all`, NOT `lower`: a gained rmsnorm (either convention) may be a
        // HEAD-NORM SANDWICH'S MIDDLE — its computation is the fused windowed program
        // the split's own lowering emitted (`lower_all`'s interception), so the
        // one-op path is only for the norms that are NOT a sandwich seat.
        SubOp::RmsNorm { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        SubOp::RopeRotate { .. } => {
            match scratchy_triton_splice::lower(node, ir, rows_are_requests) {
                Ok(e) => Ops(vec![e]),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ AN UN-ROTATED KV WRITER LOWERS TO ITS PAGED WRITE (`lower_all`) — the float8 cache's
        // (`KvCodec::Fp8E4m3`) and any other.
        SubOp::KvAppend { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ THE FLOAT8 CACHE'S QUANTIZE — the one-op splice of `quantize_kv.py`.
        SubOp::KvQuantize { .. } => {
            match scratchy_triton_splice::lower(node, ir, rows_are_requests) {
                Ok(e) => Ops(vec![e]),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ A KV WRITER LOWERS TO ITS ROTATION AND ITS PAGED WRITE — `lower_all` emits both, the
        // scatter into the pools right after the rotation it stores.
        SubOp::RopeAppend { .. } => {
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        // ⭐ THE LOGITS SCALARMUL RIDES `lower_all` WITH THE MATMUL — the vocab-wide
        // tail folds BOTH halves to m=1 (main's `is_prefill_lm_head_tail` covers this
        // arm too), and the fold is the splice's `lower_all` now. Every other
        // ScalarMul is the ordinary one-op pointwise.
        //
        // ⭐⭐ EXCEPT THE ONES THAT NEVER NEED A DEVICE OP AT ALL: a multiplier whose product
        // scales a MATMUL OUTPUT commutes into the matmul's weight (`(x·W)·s == x·(W·s)`), so
        // [`scalar_mul_weight_folds`] takes it out of the tape and into the staged weight bytes
        // — the multiplier stops being a per-step `[1,1]` const + a pointwise `mul` and becomes
        // a load-time fact. See that function for why the recognition refuses shared weights.
        SubOp::ScalarMul { .. } => {
            if folds.scalar_mul.iter().any(|(id, _, _)| *id == node.id) {
                return HostRouted("ScalarMulWeightFold");
            }
            match scratchy_triton_splice::lower_all(node, ir, rows_are_requests, query_rows) {
                Ok(ops) => Ops(ops),
                Err(reason) => Unhandled(reason),
            }
        }
        SubOp::AttnDecode { .. } => {
            // ⭐ THE PAGED WALK READS ITS POOLS AND ITS GEOMETRY OFF THE FACTS, and the rung's
            // walk off `active_cap` — the splice states every one as the kernel's constexprs.
            // ⭐⭐⭐ THE SCALE'S SITE, DECIDED WHERE THE FOLD COLLECTOR DECIDES. When the fold
            // applies, the program is the ONE carrier of the fact (the kernel states it as its
            // `SCALE` constexpr and the door reads that value back): `FoldedIntoWeights` states
            // 1.0 there — the door emits no `qs`/`new_k_scaled` multiplies and the emulator
            // interprets `qk · 1.0` over the pre-scaled weights the fold staged — while the
            // real multiplier rides the fold list into the staged W_q/W_k bytes, where
            // `(q·√s)·(k·√s)ᵀ` reproduces `(q·kᵀ)·s` exactly.
            let folded = folds.attn.iter().any(|(id, ..)| *id == node.id);
            let scale_site = if folded {
                scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights
            } else {
                scratchy_subtile::subtile_ir::AttnScaleSite::InKernel
            };
            match scratchy_triton_splice::lower_attn(
                node,
                ir,
                scale_site,
                active_cap,
                query_rows,
                scratchy_triton_splice::PagedRows::of_requests(rows_are_requests),
            ) {
                // ⭐ THE PREFILL FAMILY — a packed rung's attention lowers to one op per window
                // (the splice's own law), so the family extends the op list whole; a solo rung's
                // family is the one op it has always extended.
                Ok(family) => Ops(family),
                Err(reason) => Unhandled(reason),
            }
        }
        SubOp::RmsNormReduce { .. } | SubOp::RmsNormApply { .. } => {
            HostRouted(host_glue_kind(&node.op))
        }
    };
    // ⭐ EVERY REFUSAL NAMES ITS OP. The splice's Err says WHAT broke; this adds WHICH node was
    // breaking, through the op registry's own name (no parallel string table) — the same law the
    // door's errors state (`AttnDecode t188: ...`), so a bake refusal localizes to one op
    // instead of a reason string over an unnamed graph.
    match lowered {
        Unhandled(why) => Unhandled(format!(
            "{} t{}: {why}",
            node.op.name(),
            node.output.tensor.index()
        )),
        other => other,
    }
}
/// ⭐ THE DECLARED DIMS OF `ops`, NUMBERED BY THE BUILD'S DIMS TABLE. The splice numbers each
/// extent of a program's value shapes by its row of the graph's `Dims` ([`ktir_superdsc::ktir_node::KtirNode::values`]); every
/// rung's graph numbers its own, so a walk that hands its programs on to the descriptors renumbers
/// each by `model`'s entry in the build's table ([`dim_table`]), which the tape spells as a type.
fn declare_dims<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ops: &mut [EmittedOp<T>],
    ir: &SubtileIR<F>,
    model: ModelName<'_>,
) {
    for k in ops.iter_mut().filter_map(|e| e.ktir.as_mut()) {
        k.values = k
            .values
            .as_ref()
            .map(|values| values.renamed(&mut |e| dim_table().declare(model, &ir.dims, e)));
    }
}

/// The PRODUCER half over a whole UNROLLED graph: one KTIR program per node, plus the bundle layout
/// every one of them resolves its addresses through.
///
/// ⛔⛔⛔ THIS USED TO BE CALLED `lower_graph_to_superdsc`, AND KEEPING THAT NAME THROUGH THE SPLIT IS
/// WHAT WENT WRONG. It is `ibm/main`'s function, text unchanged — but main's `lower_one_node` returned
/// SuperDSC descriptors and this one returns KTIR programs, so the body silently stopped producing what
/// its name, its doc and its own worklist error (`"{} SuperDSC op(s) emitted ok"`) all still claim. A
/// caller that asked it for descriptors got `EmittedOp::bare` — `op: None`, `time: 1` — and every
/// question it then asked of them ("how many descriptors?", "is this op tiled?") was answered about a
/// program instead. The WHOLE lowering is [`lower_graph_to_superdsc`] below; this is its first half.
pub fn lower_graph_to_ktir<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    // Swept KV extent for the decode attention (paged-attn ladder rung); FULL ⇒ full cap (byte-identical).
    active_cap: ActiveCap,
    // See main's `lower_attn_node`. Prefill callers pass false.
    rows_are_requests: bool,
    // The rung's query extent pair — threaded to the attention splice ([`lower_one_node`]).
    query_rows: scratchy_triton_splice::GraphExtent,
    // The model the graph is of: whose dims table its programs' declared dims are numbered by.
    model: ModelName<'_>,
) -> Result<(Vec<EmittedOp<T>>, BundleLayout), SuperDscError> {
    // GLOBAL ≤7-segment memory layout (task #55) computed ONCE for the whole bundle.
    // Every op resolves each tensor's HBM address from this (by `t{id}` name) so a
    // tensor shared across ops gets the SAME address — fixing the per-op `arg_index`
    // segment-aliasing bug. Threaded as `Some(&layout)` into every node-lowering; the
    // populated layout (incl. synthetic seg3 offsets) is RETURNED for the manifest.
    // ⛔ NO LAYER CLASSES: this is the UNROLLED lowering, which has no layer loop and therefore no
    // layer boundary to split the weight segment on. An empty map is what tells the layout that
    // banking is not expressible here, leaving the tail spill as the only lever (`&Default::default()`
    // rather than a bool, so there is one spelling of "the layer structure" and not two).
    let bundle_layout = compute_bundle_layout::<T, F>(
        ir,
        // The unrolled lowering walks node by node: it folds nothing.
        &crate::routed_block::RoutedBlocks::default(),
        weight_ids,
        scratchy_triton_splice::PagedRows::of_requests(rows_are_requests),
        &[],
        &Default::default(),
        query_rows,
    )?;
    let mut ops: Vec<EmittedOp<T>> = Vec::with_capacity(ir.nodes.len());
    // Collect EVERY distinct unhandled op kind (the full worklist) in one pass —
    // reconnaissance, not a silent skip: a non-empty set is a HARD error so a
    // partial (silently-wrong) bundle is never baked (guard-every-crash rule).
    let mut unhandled: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // Ops explicitly ROUTED host-side (RoPE rotate / rope_append / decode attention /
    // pre-chunked RmsNorm halves) — recognized data-movement glue, not a silent skip.
    let mut host_routed: std::collections::BTreeSet<&'static str> =
        std::collections::BTreeSet::new();
    // UNROLLED walk: lower every node via the shared per-op `lower_one_node`. (The
    // RE-ROLLED tape-driven path reuses the SAME helper, walking only the loop body
    // once — see `lower_subtile_tape_to_superdsc`.) MatmulTile's Err is still a hard
    // stop; everything else collects into the worklist/host-routed sets below.
    let folds = WeightFolds::of(ir);
    for node in &ir.nodes {
        match lower_one_node(node, ir, &folds, active_cap, rows_are_requests, query_rows) {
            NodeLowering::Ops(v) => ops.extend(v),
            NodeLowering::Unhandled(s) => {
                // A MALFORMED matmul is an immediate hard stop (it must never bake);
                // every other op kind accumulates into the worklist for one combined Err.
                if matches!(node.op, SubOp::MatmulTile { .. }) {
                    return Err(SuperDscError(s));
                }
                unhandled.insert(s);
            }
            NodeLowering::HostRouted(s) => {
                host_routed.insert(s);
            }
        }
    }
    if !unhandled.is_empty() {
        return Err(SuperDscError(format!(
            "{} SubtileIR op kind(s) have no KTIR construction ({} program(s) built ok, \
             {} host-routed). WORKLIST: [{}]",
            unhandled.len(),
            ops.len(),
            host_routed.len(),
            unhandled.into_iter().collect::<Vec<_>>().join(", "),
        )));
    }
    declare_dims(&mut ops, ir, model);
    Ok((ops, bundle_layout))
}

/// SubtileIR → KTIR → SuperDSC for a whole UNROLLED graph — [`lower_graph_to_ktir`] followed by the
/// ONE KTIR → SuperDSC lowering over each program it built. These are the descriptors main's
/// `lower_graph_to_superdsc` returned: the same builders, in node order, threading the same two
/// bundle-scoped accumulators main's single walk threaded.
///
/// ⛔ THE TWO ACCUMULATORS BELONG TO THE CONSUMER NOW, WHICH IS WHY THEY ARE MINTED HERE AND NOT
/// UPSTREAM. main incremented the negative-symbol-id counter and inserted into the fp8
/// activation-quantize dedup set as it built each DESCRIPTOR, so both are per-bundle facts of the
/// descriptor pass — the producer's copies are threaded but never written (main's
/// `lower_matmul_node`'s `_quantized`). `ktir_groups_via_superdsc` mints them at exactly this grain for exactly this reason.
pub fn lower_graph_to_superdsc<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    active_cap: ActiveCap,
    rows_are_requests: bool,
    query_rows: scratchy_triton_splice::GraphExtent,
    model: ModelName<'_>,
) -> Result<(Vec<EmittedOp<T>>, BundleLayout), SuperDscError> {
    let (programs, mut bundle_layout) = lower_graph_to_ktir(
        ir,
        weight_ids,
        active_cap,
        rows_are_requests,
        query_rows,
        model,
    )?;
    let mut sym_id_base: i64 = 0;
    let mut fp8_quantized = ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default();
    let mut ops: Vec<EmittedOp<T>> = Vec::with_capacity(programs.len());
    for e in &programs {
        if e.ktir.is_none() {
            return Err(SuperDscError(format!(
                "{}: no KTIR program — the node lowering declined this op, and a bundle short a \
                 program computes something else",
                e.op_name
            )));
        }
        // ⭐ `lower_op`, not `lower`: a collective's consume carries its `tp_consume` from the
        // emitted op onto every SuperDSC op its program lowers to.
        ops.extend(
            crate::ktir_superdsc_door::lower_op(
                e,
                &mut sym_id_base,
                Some(&bundle_layout),
                &mut fp8_quantized,
            )
            .map_err(|err| {
                SuperDscError(format!("{}: KTIR -> SuperDSC: {}", e.op_name, err.message))
            })?,
        );
    }
    // (The former negative-symbol-id disjointness guard is GONE: the concrete-unroll
    // Synthetic intermediates were assigned seg3 offsets ABOVE the colored
    // intermediates during the walk; grow the Intermediate segment's byte count to
    // cover them so the executor allocates a seg3 region large enough (task #55/#56).
    //
    // ⛔ AFTER THE CONSUMER PASS, NOT AFTER THE PRODUCER'S. `BundleLayout::synth` is called by
    // the door's descriptor builders — `assemble_rmsnorm` / `matmul_fp8` / `lmlast` — so at the
    // end of `lower_graph_to_ktir` nothing has been declared yet and this grew seg3 by zero. That is
    // the same ordering fact the re-rolled walk pays for with its explicit declare pass.
    let seg3 = SegRole::Intermediate.segment();
    let synth_high = bundle_layout.synth.borrow().high_water();
    if synth_high > bundle_layout.segment_bytes[seg3] {
        bundle_layout.segment_bytes[seg3] = synth_high;
    }
    Ok((ops, bundle_layout))
}
/// WHAT A LAUNCH BINDS: for every program, which SubtileIR tensor each of its parameters points
/// at, plus the graph-level facts the worker needs to place those tensors — how many are sources,
/// which one is the result, every tensor's shape, and the id of the runtime attention mask if the
/// graph has one.
///
/// ⛔ THE PAIRING IS CARRIED, NOT RE-DERIVED. A parameter is an ADDRESS; nothing in a finished
/// program says which buffer that address should be, so the only thing that can say is the
/// construction that minted the parameter. Re-deriving it downstream would be a second
/// implementation of the lowering, and the first divergence would show up as a program silently
/// reading someone else's tensor.
pub struct BundleWiring {
    pub nodes: Vec<NodeArgs>,
    pub num_sources: u32,
    pub result_tensor: u32,
    /// ⭐ THE RESULT'S OWN DTYPE — the fact that decides how the consumer reads
    /// the rung's answer back, stated by the RESULT PRODUCER'S OWN KERNEL
    /// SIGNATURE when the result is a spliced kernel's output
    /// ([`result_dtype_of_ir`]) and the f16 row every native tail emits
    /// otherwise. An INTEGER dtype states the result IS the picked token (the
    /// device argmax's idx stick): the consumer reads the raw bytes at this
    /// dtype instead of converting a `[1, vocab]` f16 row, and the row it was
    /// picked from stays readable by tid either way — the answer re-point's
    /// own contract, recorded on [`crate::wiring::Wiring::result_dtype`].
    pub result_dtype: scratchy_tensors::DType,
    /// `tensor_shapes[id] = (rows, cols)` for every tensor. When `attn_mask` is set, the LAST entry
    /// is the synthetic mask tensor `[1, capacity]`.
    pub tensor_shapes: Vec<(u32, u32)>,
    /// Tensor id of the shared attention mask-stack source, if the graph has attention. The host
    /// fills it per forward step (see [`crate::wiring::PagedStep`]); it is NOT one of
    /// `num_sources` and is written by no node.
    pub attn_mask: Option<u32>,
    /// The paged steps' sources and pools — ONE STEP PER ATTENTION CLASS, class-sorted (widest
    /// window first), `[]` when the graph has no attention — see [`crate::wiring::PagedStep`].
    pub paged: Vec<crate::wiring::PagedStep>,
    /// EVERY compile-time scalar the programs read, in registry order: entry `i` is the value the
    /// worker must bind at [`scalarmul_scale_tid`]`(i)` — the model's own multipliers and RMSNorm
    /// epsilons, exactly the set and exactly the order `subtile→superdsc` registers.
    ///
    /// ⛔ NOTHING IS SEEDED INTO IT AND NOTHING EXTRA IS PUSHED. The index IS the device tid, so an
    /// added entry moves every constant after it. Two algebraic identities were once seeded at the
    /// front for this construction's `linalg.*` `outs` seeds, and the mean-of-squares divisor was
    /// pushed beside each epsilon; both are gone — the seeds are immediates, and `1/cols` is bound at
    /// the reserved `RMS_INVCOLS_TID` the way the proven path binds it.
    ///
    /// ⛔ CARRIED HERE BECAUSE A CONSTANT A DESCRIPTOR READS IS A BOUND TENSOR. `dxp_standalone`
    /// has no immediate operand, so the programs read these off reserved tids that
    /// appear in `func.arguments` like any other buffer — which means BOTH consumers of this KTIR
    /// must fill them, the card path through `wiring::session_constants` and the emulator through its
    /// own source binding. This is the one list they read, so they cannot disagree about it.
    pub scalarmul_scales: Vec<f32>,
    /// The weight folds this graph admits: `(tensor id, multiplier)` for each matmul weight the
    /// worker must scale at load instead of the tape applying the multiplier at runtime —
    /// EITHER a `ScalarMul` fold ([`scalar_mul_weight_folds`], whose refusal set — sliced reads,
    /// shared fold target, shared producer output, non-matmul producer — is that fold's safety
    /// envelope) or an attention-scale fold ([`attn_scale_weight_folds`], the same envelope read
    /// through the rope, `√scale` into `W_q`/`W_k`). The runtime applies both kinds identically:
    /// one multiply over the staged bytes at load.
    ///
    /// ⛔ THE UNROLLED WALK THAT PRODUCES THIS WIRING HOST-ROUTES THE FOLDED SCALARMUL NODES
    /// TOO: the same recognition gates `lower_one_node`'s ScalarMul arm, so a wiring that ran
    /// the multiplier as a program while the card path folded it would be a wiring that
    /// double-applies the scale. (An attention-scale fold's node is NOT host-routed — it still
    /// runs, at the scale 1.0 the same arm rewrote it to.)
    pub weight_scale_folds: Vec<(u32, f32)>,
    /// ⭐ THE KERNEL-TABLE CLASS SETS — the DISTINCT head dims of this graph's ropes that read a P
    /// table (`rope_class_hds`, `rope_p_table_class_hds`: empty, or the one-stick head `[64]`) and
    /// its DISTINCT attention head dims (`attn_class_hds`), sorted descending, published off the
    /// `BundleLayout` registry this walk threads: the ONE-source law `scalarmul_scales` states
    /// above, applied to the class sets. The rope's lowering resolves its table off the
    /// LAYOUT's list (`BundleLayout::rope_class_hds`, the registry mechanism
    /// `scalarmul_scales` established), so the worker's load-time table binds must be THAT list
    /// and not a second derivation free to disagree — both are one `KernelTableClasses` value.
    /// Index `i` ↔ `rope_p_class_tid(i)` / `identity_class_tid(i)`; class 0 is the widest and
    /// keeps the pre-class sentinel tid, so a uniform model's binds are byte-identical.
    /// `attn_class_hds` is EMPTY on this ladder — `AttnDecode` is refused by name and the door
    /// mints per-program geometry — but the field is carried anyway: the worker's
    /// `synthetic_constants` builds each class's identity table off it, and a door that lands
    /// attention classes states its set here the day it lands (the registry row already exists).
    pub rope_class_hds: Vec<u32>,
    pub attn_class_hds: Vec<u32>,
    /// ⭐ THE LOAD-TIME CONSTANTS — `(tid, kind)` for every resident buffer this
    /// graph's own producer minted below the `SourceBinding` layer, derived by
    /// [`load_consts_of_ir`] (the one derivation; the bake's numeric gate reads
    /// the same list). The worker stages each entry ONCE at load through the
    /// kind's builder — the rope tables' own law. The tables carry no
    /// `SourceBinding`; this list is the worker's only naming of them.
    pub load_consts: Vec<(u32, crate::wiring::LoadConst)>,
    /// ⭐ THE SAMPLER'S PER-STEP SEAT — `Some` exactly when the graph carries
    /// the minted `Sample` node, derived by [`sample_seat_of_ir`] (the one
    /// derivation, the mint's own facts). Names the sources the draw reads
    /// FRESH EVERY DECODE STEP, as a NAMED CLASS — the source gate counts them
    /// as filled only when bound THIS step, never a held default (the class's
    /// own law, on [`crate::wiring::SampleSeat`]).
    pub sample_seat: Option<crate::wiring::SampleSeat>,
    /// ⭐ THE CHAINED HEAD'S STICK FACT — [`crate::wiring::ChainFact::Chained`]
    /// iff the mint spliced the EmbedRowGather/ChainStage pair into this
    /// graph, naming the two persistent stick sources (derived by
    /// [`chain_of_ir`], the one derivation). The worker's seed binds these
    /// ids — staged per step in the per-step path (idempotent with the
    /// device's own ChainStage writes) and once per block in the block
    /// path; `Unchained` is every graph the mint did not touch.
    pub chain: crate::wiring::ChainFact,
    /// ⭐ THE BANKS STAGED IN A FRAME OTHER THAN THEIR TENSOR'S — `(tid, rows)` for every routed
    /// block's bank whose staged frame ([`scratchy_triton_splice::BankRows::staged_frame`]) is not
    /// its tensor's `[rows, cols]` ([`crate::routed_block::RoutedBlocks::banks`], the placement's
    /// reading): a bank whose kernel binds rows its checkpoint does not state, or one whose kernel
    /// reads its tensor's elements in another frame (a per-channel scale column read an expert a
    /// row). The worker stages each expert's stated rows inside its staged ones, the rest zero,
    /// at the staged frame the placement frames it in.
    pub bank_pads: Vec<(u32, scratchy_triton_splice::BankRows)>,
}

/// One program's parameter order: `args[i]` is the tensor the i-th parameter addresses.
pub struct NodeArgs {
    pub args: Vec<usize>,
}

/// ⭐ THE WIRING'S REGISTRIES — the layout facts [`graph_wiring`] rebuilds as pure functions of
/// `ir`, in the wiring's own shapes. ⛔ NO `Default`, and the literal in `graph_wiring` is
/// EXHAUSTIVE: a registry added to this struct (or to [`BundleWiring`]) is a MISSING FIELD at
/// the one construction site — a build error, not a silent empty list on the card. This is
/// the class #299's registry rewrite of `graph_wiring` dropped: `weight_copies` stayed on
/// `BundleLayout::default()` while the placement pass kept minting it, so every head-major
/// copy was placed-but-never-staged and the m=1 fp8 o matmul read never-written windows
/// (`Fr4 (oon`, granite-3.1-8b fp8, card-only). Before that rewrite the wiring ran the whole
/// placement pass for these five fields — a throwaway budget pass that refused models the
/// re-rolled bake had accepted (the 26b MoE panic that motivated the rewrite) — so the
/// registries stand alone here, exhaustively built.
pub(crate) struct WiringRegistries {
    pub scalarmul_scales: Vec<f32>,
    pub weight_scale_folds: Vec<(u32, f32)>,
    pub rope_class_hds: Vec<u32>,
    pub attn_class_hds: Vec<u32>,
}
/// ⭐ THE HOST PAIR FOR A GEMM WEIGHT IS THE UNION OF ITS MATMUL CONSUMERS' VIEW REGIONS
/// — never the tensor's STATED shape. The pair is what the host STAGES: the wiring's
/// static `tensor_shapes` and the JSON tensors manifest are emitted from it (codegen's
/// `shapes` tokens and the per-tensor `{"rows","cols"}` entries), and the worker's
/// `stage_bound_weights` sizes everything off it — the disk guard (`rows·cols·elem`
/// against the checkpoint bytes), the re-tile, the `DeviceWidth` N-pad, and the fp8
/// K-pad rebuild. The STATED shape is what the placement RESERVES:
/// `widen_tied_embed_weight` widens the tied embed weight's stated cols to the pick's
/// pad so the chained head's gather is in extent BY TYPE, while every matmul's weight
/// view keeps the region the lower baked from the OP DESCRIPTOR'S OWN `n`
/// (`Range::new(0, n)` — never the tensor's stated cols), a partial view over the
/// widened tensor. Pre-widen no source ever had stated ≠ region, so a stated-driven
/// pair was indistinguishable from a region-driven one; the widen is the first, and
/// the three-width-laws check caught the divergence at bake (2026-10-24: "the manifest
/// declares 51200, the worker's N-pad law says 65536").
///
/// ONE WALK, ONE MAP, every stager reads: `graph_wiring`'s `tensor_shapes` and the
/// three-width-laws check's worker law both take their pairs from HERE, so the host
/// pair cannot drift between the wiring and the check — structurally, not by
/// convention. Consumer-less tids deliberately miss the map and keep their stated
/// pairs: per-layer copies have no node of their own in the rolled graph (the class's
/// representative carries the consumer, and no copy tid is ever at a node's inputs).
///
/// THE UNION LAW — a B operand is read WHOLE, from zero: every MatmulTile consuming
/// the weight at `inputs[1]` (arity 2 or 3 — the same gate the kernel0 collection
/// walks) contributes its view's rows and cols spans, and each axis merges to ONE
/// interval that must START AT ZERO (a lone consumer at [100, 200) is refused as
/// firmly as a gap — the host pair would under-state the checkpoint and the failure
/// would move to load), carry NO GAP between consecutive consumers (an NK-split's
/// column blocks and a K-slice's row blocks tile exactly — `split_oversized_loads_pass`'s
/// contract, stated where the lower bakes its regions), and NOT EXCEED the tensor's
/// stated shape on either axis (the typed view-overrun guard; the merged end is the
/// max consumer end, so one check covers every consumer). For every landed weight the
/// One axis's consumer spans — each consumer's `(start, end)` on that axis.
type WeightSpans = Vec<(u32, u32)>;

/// union equals the stated shape — whole gemms by their single consumer, splits by
/// their tiling — byte-identical to a stated-driven pair; for the widened tied embed
/// it is the REAL vocab while the stated cols carry the pad.
pub(crate) fn gemm_weight_host_pairs<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<std::collections::BTreeMap<u32, (u32, u32)>, SuperDscError> {
    // Per weight tid: the consumers' (start, end) spans, rows and cols separately.
    let mut views: std::collections::BTreeMap<u32, (WeightSpans, WeightSpans)> =
        std::collections::BTreeMap::new();
    for n in &ir.nodes {
        if !matches!(n.op, SubOp::MatmulTile { .. }) || (n.inputs.len() != 2 && n.inputs.len() != 3)
        {
            continue;
        }
        let w = n.inputs[1].tensor.index() as u32;
        let r = &n.inputs[1].region;
        let entry = views.entry(w).or_default();
        entry.0.push((r.rows.start, r.rows.end()));
        entry.1.push((r.cols.start, r.cols.end()));
    }
    let mut pairs = std::collections::BTreeMap::new();
    for (w, (row_spans, col_spans)) in views {
        let stated = ir.tensors[w as usize];
        let merge = |axis: &str,
                     mut spans: Vec<(u32, u32)>,
                     stated_len: u32|
         -> Result<u32, SuperDscError> {
            spans.sort_unstable();
            if spans[0].0 != 0 {
                return Err(SuperDscError(format!(
                    "gemm weight t{w}: its matmul consumers' {axis} views start at {}, not 0 — \
                     a B operand is read whole from zero, so the host pair would under-state \
                     the checkpoint and the failure would move to load",
                    spans[0].0
                )));
            }
            let mut end = 0;
            for &(start, span_end) in &spans {
                if start > end {
                    return Err(SuperDscError(format!(
                        "gemm weight t{w}: its matmul consumers' {axis} views leave a gap \
                         {end}..{start} — an NK or K split tiles exactly, so this is a \
                         lowering defect, not a staging fact"
                    )));
                }
                end = end.max(span_end);
            }
            if end > stated_len {
                return Err(SuperDscError(format!(
                    "gemm weight t{w}: its matmul consumers' {axis} views reach {end} past the \
                     tensor's stated extent {stated_len} — a view OVERRUNNING its own tensor, \
                     which no downstream law can catch"
                )));
            }
            Ok(end)
        };
        let rows = merge("rows", row_spans, stated.rows.len())?;
        let cols = merge("cols", col_spans, stated.cols.len())?;
        pairs.insert(w, (rows, cols));
    }
    Ok(pairs)
}

/// The wiring's `tensor_shapes` — every tensor's HOST pair: the stated shape, with every
/// gemm weight's entry replaced by the union of its matmul consumers' view regions
/// ([`gemm_weight_host_pairs`]' law).
pub(crate) fn tensor_shapes_of_ir<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<Vec<(u32, u32)>, SuperDscError> {
    let mut shapes: Vec<(u32, u32)> = (ir.tensors.iter())
        .map(|t| (t.rows.len(), t.cols.len()))
        .collect();
    for (&w, &(rows, cols)) in &gemm_weight_host_pairs(ir)? {
        shapes[w as usize] = (rows, cols);
    }
    Ok(shapes)
}

/// ⭐ THE PAGED STEP THIS GRAPH's ATTENTION READS — off its own `AttnDecode` nodes: the pool every
/// layer's cache tensor is (`rows / SchedulerBlockTokens::REFERENCE` pages), the forward's query rows, and the KV heads
/// one write row per (token, head) is minted for. One step serves every layer — one page table, one
/// mask stack, one write-row table — so the layers must agree; a graph whose attentions differ in
/// pool, rows or kv heads is refused rather than served one layer's tables.
///
/// `active_cap` is the rung the bundle is baked at: its walk ([`scratchy_triton_splice::walk_pages`],
/// the splice's own law) is the one fact of the step that depends on it. `paged_rows` says whether
/// the rows are a decode batch, whose chunking of that walk the batched kernel reads.
/// `query_rows` is the rung's minted extent pair — the ONE mint (the bake's codegen, off the rung
/// itself, never a division of the graph's rows), proven against the graph it describes by its
/// witness ([`scratchy_triton_splice::GraphExtent::of`]): the pair's held product IS the
/// attention's `mq` rows.
pub fn paged_step_of_ir<F: RopeForm>(
    ir: &SubtileIR<F>,
    active_cap: ActiveCap,
    paged_rows: scratchy_triton_splice::PagedRows,
    query_rows: scratchy_triton_splice::GraphExtent,
) -> Result<Vec<crate::wiring::PagedStep>, SuperDscError> {
    let slots = scratchy_triton_splice::SchedulerBlockTokens::REFERENCE.get();
    // One step per attention class, at its key's own class index (the one the splice's tid
    // binding reads). Within a class the step is one; across classes the pool facts are shared (one
    // block table per request) while kv heads, head width, window and walk are each class's own, as
    // spyre-inference builds one metadata builder per kv-cache group.
    let classes = scratchy_triton_splice::attn_step_classes(ir);
    let mut out: Vec<crate::wiring::PagedStep> = Vec::new();
    for key in &classes {
        let class = key.class();
        let mut step_of_class: Option<crate::wiring::PagedStep> = None;
        for n in &ir.nodes {
            let SubOp::AttnDecode {
                mask, attention, ..
            } = &n.op
            else {
                continue;
            };
            let g = attention.class(mask.class());
            if scratchy_triton_splice::AttnStepKey::of_attention(mask, attention) != *key {
                continue;
            }
            // The K cache is the resident prefix's K — input 1.
            let cache = n.inputs.get(1).ok_or_else(|| {
                SuperDscError(format!(
                    "AttnDecode t{} states no K cache input",
                    n.output.tensor.index()
                ))
            })?;
            let rows = ir.tensors[cache.tensor.index()].rows.len();
            let Some(cache_slots) =
                std::num::NonZeroU32::new(rows).filter(|r| r.get().is_multiple_of(slots))
            else {
                return Err(SuperDscError(format!(
                    "AttnDecode t{}: its K cache holds {rows} slots, not a whole number of \
                     {slots}-slot pages",
                    n.output.tensor.index()
                )));
            };
            // The kernel's view of the pools — the cache's whole pages — and, until the step is
            // placed over the bake's pool, the pool it holds (the pool law off the card).
            let view = ktir_superdsc::sdsc_abstract::ContextPages::of_slots(cache_slots);
            let pages = crate::pool_pages::PoolPages::of_nonzero(view.nonzero());
            // The attention's query rows ARE the pair's product — its witness proved it.
            let mq = query_rows.graph_rows().get();
            if let Some(prev) = &out.first()
                && (prev.pages, prev.page_slots) != (pages, slots)
            {
                return Err(SuperDscError(format!(
                    "the graph's attention classes disagree about the pool (class 0 holds {} \
                     page(s) of {} slot(s), this class {} of {}) — one block table serves every \
                     layer",
                    prev.pages.get(),
                    prev.page_slots,
                    pages.get(),
                    slots
                )));
            }
            let walk = std::num::NonZeroU32::new(scratchy_triton_splice::walk_pages(
                view.get(),
                mq,
                query_rows.per_request().get(),
                active_cap,
                mask.window(),
            ))
            .map(scratchy_triton_splice::WalkBlocks::new)
            .ok_or_else(|| {
                SuperDscError(format!(
                    "AttnDecode t{}: its rung walks no page of its {}-page view",
                    n.output.tensor.index(),
                    view.get()
                ))
            })?;
            // The step's tids are its class's (`PagedStep::tids`): the class is stated once.
            let step = crate::wiring::PagedStep {
                view,
                pages,
                page_slots: slots,
                heads: g,
                walk,
                paged_rows,
                extent: query_rows.extent(),
                window: mask.window(),
                class: crate::wiring::AttnClass::of_index(class),
            };
            match &step_of_class {
                Some(prev) if prev != &step => {
                    return Err(SuperDscError(format!(
                        "the class's attentions disagree about its paged step ({prev:?} vs \
                         {step:?}) — one page table, one mask stack and one write-row table serve \
                         every layer of a geometry"
                    )));
                }
                _ => step_of_class = Some(step),
            }
        }
        if let Some(step) = step_of_class {
            out.push(step);
        }
    }
    Ok(out)
}

/// Lower `ir` for its WIRING alone — the same per-node arms a bake runs, read for the parameter
/// pairings rather than for the programs.
///
/// The pairings do not depend on the rung, so the arms lower at `ActiveCap::FULL`; `active_cap` is the
/// rung the bundle is baked at, read for the one fact that does — the paged step's walk.
///
/// ⛔ THE LAYOUT IS NOT OPTIONAL, even though the pairing does not depend on placement. It is also
/// the REGISTRY the lowering writes constants into — the door registers its attention
/// scale in `BundleLayout.scalarmul_scales` and refuses without one ("registry desync") — so a
/// wiring pass that threads `None` does not get placement-independent answers, it gets no answers.
pub fn graph_wiring<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    // The routed blocks: their minted buffers are load constants the
    // wiring lists ([`load_consts_of_ir`]).
    blocks: &crate::routed_block::RoutedBlocks,
    weight_ids: &std::collections::HashSet<u32>,
    active_cap: ActiveCap,
    paged_rows: scratchy_triton_splice::PagedRows,
    // The graph's query extents, minted by the bake — threaded to the registry and node walks
    // below, never re-derived from graph rows: a walk that minted its own pair would agree
    // with the graph yet state the wrong per-request width the day a packed prefill arrives.
    query_rows: scratchy_triton_splice::GraphExtent,
) -> Result<BundleWiring, SuperDscError> {
    // ⛔ A REGISTRY, NOT A PLACEMENT — the wiring reads ONE kind of thing off the layout: the
    // registries ([`WiringRegistries`]). The placement pass [`compute_bundle_layout`] computed
    // here would be a THROWAWAY (the shipped layout is the re-rolled bake's), and it is the
    // CARD's budget pass: it refuses a weight segment past one 16 GiB region with no layer
    // classes to bank on — MEASURED on the old ladder, the 26b MoE under the fp8 preset wired
    // fine through the banked re-rolled bake and then panicked HERE on a layout nobody reads.
    // Every registry is a pure function of `ir.nodes` (the same helpers the placement pass
    // itself fills from), so that is what [`WiringRegistries`] builds — exhaustively, so a
    // registry added later is a missing field at the literal, not a silent `Default` on the
    // card.
    let _ = weight_ids;
    let classes = crate::lower_subtile_tape_to_superdsc::KernelTableClasses::of(ir);
    let registries = WiringRegistries {
        scalarmul_scales: crate::lower_subtile_tape_to_superdsc::bundle_registry::<T, F>(
            ir, blocks, paged_rows, query_rows,
        )?,
        // Same rule as the placement pass's own field: the fold list the worker applies to
        // staged bytes at load, keyed by weight tid (the `SubtileId` half is a placement-pass
        // fact and does not ship).
        weight_scale_folds: weight_scale_folds(ir)
            .into_iter()
            .map(|(_, tid, scale)| (tid, scale))
            .collect(),
        // ⭐ THE CLASS REGISTRIES, here too — the rope's lowering resolves its P table and the door
        // an attn program's identity class through these, and this pass lowers through the door.
        // The placement pass's own value (`KernelTableClasses`), so the wiring's answer and the
        // placements are one derivation.
        rope_class_hds: classes.rope,
        attn_class_hds: classes.attn,
    };
    // ⭐ EVERY NODE IS LOWERED ON ITS OWN, so they are lowered IN PARALLEL and folded IN ORDER. Each
    // node's arm is a pure function of the node and the graph (the kernel memos it reaches are
    // process-wide, so a kernel two layers share still compiles once), and this walk is over the
    // UNROLLED graph: on granite-2b it was two thirds of the models build script, serially, for one
    // fact per program — its bindings — and one per mask. The fold below sees the results in node
    // order, so the first error and the mask check read exactly as the serial walk did.
    // One program's binding order, the `(mask tid, capacity)` it reads when it reads one, and
    // the ARRANGEMENT FACTS its propagation marked — the staggered parameters this program's
    // consumers must stage already permuted (empty for every program with no staggered
    // convert; a decoder layer contributes nothing).
    type WiredProgram = (
        NodeArgs,
        Option<(u32, u32)>,
        Vec<(u32, ktir_superdsc::element_arrangement::ElementArrangement)>,
    );
    // The wiring's programs are the launched forward's, so its collectives sit where the rolled
    // walk seats them: in the units of the graph's own launch tape.
    let folds = WeightFolds::of_launch_tape(ir);
    let per_node: Vec<Result<Vec<WiredProgram>, SuperDscError>> = {
        use rayon::prelude::*;
        ir.nodes
            .par_iter()
            .map(|node| {
                // ⭐ THE SAME ARM THE PRODUCER PASS TAKES (`paged_rows`, handed in by the bake) — the
                // one-derivation law. This walk was hardcoded `rows_are_requests = false` from before
                // the extent pair existed, so it lowered a decode batch's attention through the
                // SEQUENCE arm while the emitted program took the batch's: the wiring's `NodeArgs`
                // named the prefill spelling of the step tables for a program that reads the batch's,
                // and the prefill arm's window family (a packed rung's one-op-per-window unroll)
                // refused a symbolic batch's 96-request pair outright. The wiring's programs and the
                // shipped ones must come from ONE lowering of each node.
                let ops = match lower_walked_node::<T, F>(
                    node,
                    ir,
                    &folds,
                    blocks,
                    ActiveCap::FULL,
                    paged_rows == scratchy_triton_splice::PagedRows::Batch,
                    query_rows,
                ) {
                    NodeLowering::Ops(v) => v,
                    // A host-routed op runs off the device, so it has no program and binds nothing. It
                    // still occupies a position in the node order, so it contributes an empty entry.
                    NodeLowering::HostRouted(_) => Vec::new(),
                    NodeLowering::Unhandled(why) => return Err(SuperDscError(why)),
                };
                let mut out = Vec::with_capacity(ops.len());
                for e in ops {
                    let Some(k) = e.ktir else { continue };
                    // ⭐ THE ARRANGEMENT PROPAGATION, run on the SAME lowered program the bake
                    // emits — the one derivation, so the wiring's marked parameters and the
                    // emitted descriptors cannot disagree about which buffers carry the
                    // stagger. Refused here (a build error naming the program) rather than
                    // staged wrong on the card.
                    let staggered = ktir_superdsc::emit::whole_function::staggered_sources::<
                        ktir_core::ddl_binds::Baked,
                    >(&k)
                    .map_err(|e| SuperDscError(e.message))?
                    .into_iter()
                    .collect::<Vec<_>>();
                    let mask = match k.mask {
                        // ⭐ THE CAPACITY IS THE K POOL's: the paged walk's parameters are `[q, out,
                        // k pool, v pool, page table, mask]`, and the K pool is the layer's K cache
                        // tensor, whose rows are the pool's token slots.
                        Some(mid) => {
                            if !k.bindings.contains(&mid) {
                                return Err(SuperDscError(format!(
                                    "the mask buffer t{mid} is not among this program's parameters \
                                     — the attention bound a mask its own program never declares"
                                )));
                            }
                            let pool = k
                                .bindings
                                .get(2)
                                .map(|b| b.get() as usize)
                                .filter(|&t| t < ir.tensors.len())
                                .ok_or_else(|| {
                                    SuperDscError(format!(
                                        "the attention binding mask t{mid} binds no K pool at \
                                         position 2 — the paged walk's order is q, out, k pool, \
                                         v pool, page table, mask"
                                    ))
                                })?;
                            Some((mid.get(), ir.tensors[pool].rows.len()))
                        }
                        None => None,
                    };
                    out.push((
                        NodeArgs {
                            args: k.bindings.iter().map(|b| b.get() as usize).collect(),
                        },
                        mask,
                        staggered,
                    ));
                }
                Ok(out)
            })
            .collect()
    };
    let mut nodes = Vec::with_capacity(ir.nodes.len());
    // ⭐ THE MASK FAMILY, not one mask: a packed rung's attention is spliced once per
    // window and window r's program binds its OWN mask stack (`paged_window_tid(r, ·)`),
    // so the walk collects every `(tid, capacity)` the programs bound — one per window at
    // most, all over the one K pool — and the check below names the family the rung's
    // own windows state. A solo rung's family is the single sentinel it always bound.
    let mut masks: Vec<(u32, u32)> = Vec::new();
    // ⭐ THE MERGED ARRANGEMENT FACTS — every parameter any program's propagation marked, in
    // node order, merged BEFORE the load-const list and the seat are derived so those two
    // derivations state the arrangement the bake actually emits (the one-derivation law).
    let mut staggered: std::collections::BTreeMap<
        u32,
        ktir_superdsc::element_arrangement::ElementArrangement,
    > = Default::default();
    for lowered in per_node {
        for (args, m, marks) in lowered? {
            if let Some(m) = m {
                if let Some(&(_, prev_cap)) = masks.iter().find(|&&(_, c)| c != m.1) {
                    return Err(SuperDscError(format!(
                        "the attention masks must share one prefix capacity (one K pool), but \
                         {prev_cap} and {} were both emitted",
                        m.1
                    )));
                }
                if !masks.contains(&m) {
                    masks.push(m);
                }
            }
            staggered.extend(marks);
            nodes.push(args);
        }
    }
    // ⭐ THE HOST PAIRS, NOT THE STATED SHAPES: every gemm weight's entry is the
    // union of its matmul consumers' view regions (the widen keeps the tied embed
    // weight's STATED cols at the pad while the host stages the real vocab region).
    let tensor_shapes: Vec<(u32, u32)> = tensor_shapes_of_ir(ir)?;
    let paged = paged_step_of_ir(ir, active_cap, paged_rows, query_rows)?;
    let attn_mask = match (masks.first().copied(), paged.as_slice()) {
        (Some((_, cap)), [p, ..]) => {
            // The step's three sources are RESERVED tids (their shapes are the paged step's own
            // statement, not entries of this tid-indexed list).
            // Every emitted mask is one class's: the batched kernel reads its chunk masks, the
            // sequence kernels window `r`'s mask stack of their class (`paged_window_of_class`).
            // The programs must bind exactly the union of the classes' families.
            let batch = paged_rows == scratchy_triton_splice::PagedRows::Batch;
            let windows = if batch {
                1
            } else {
                query_rows.requests().get()
            };
            let mut expected: std::collections::BTreeSet<u32> = Default::default();
            for step in &paged {
                if batch {
                    expected.insert(step.chunk_masks());
                } else {
                    expected.extend((0..windows).map(|r| {
                        scratchy_triton_splice::paged_window_of_class(
                            step.class.index(),
                            r,
                            scratchy_triton_splice::WindowTable::Mask,
                        )
                    }));
                }
            }
            let bound: std::collections::BTreeSet<u32> =
                masks.iter().map(|&(tid, _)| tid).collect();
            if bound != expected {
                let show = |s: &std::collections::BTreeSet<u32>| {
                    s.iter()
                        .map(|t| format!("t{t}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return Err(SuperDscError(format!(
                    "the attention binds its masks at [{}] but the paged step's {} class(es) at {} \
                     window(s) name [{}] — the step's sources have one family of ids",
                    show(&bound),
                    paged.len(),
                    windows,
                    show(&expected)
                )));
            }
            // The classes share one pool (refused at the mint), so one capacity comparison
            // serves every class's step.
            if cap as usize != p.capacity() {
                return Err(SuperDscError(format!(
                    "the attention's K pool holds {cap} slots but the paged step states {} — one \
                     pool, two capacities",
                    p.capacity()
                )));
            }
            // Class 0's window-0 mask, the family's first — proven bound above; the family past
            // window 0 is `paged_window_of_class`'s own law, stated once in the splice.
            Some(if batch { p.chunk_masks() } else { p.mask() })
        }
        (None, []) => None,
        (masks, paged) => {
            return Err(SuperDscError(format!(
                "the attention programs bind masks {masks:?} while the graph's paged step is \
                 {paged:?} — the two are one statement of one attention"
            )));
        }
    };
    // ⭐ THE LOAD-CONST LIST AND THE SEAT, derived with the merged arrangement facts in hand —
    // the one derivations, so the wiring's ids, arrangements and the layout's placements cannot
    // disagree (the `weight_copies` one-mint law).
    let load_consts = load_consts_of_ir(ir, &staggered, blocks)?;
    let sample_seat = sample_seat_of_ir(ir)?;
    // ⭐ THE CHAIN FACT, off the same minted nodes — after `load_consts` so
    // the one-node law's error propagates before the first-wins read.
    let chain = chain_of_ir(ir);
    // ⛔ EVERY MARKED PARAMETER HAS A STAGER. The arrangement rides exactly one staging
    // channel here — the load-const builders (pure in the arrangement) — and the seat's
    // per-step staging (the seed quadruple and the inverse temperature) binds fresh words
    // with NO arrangement of its own, so a propagation mark on any parameter other than a
    // load-const table (a weight, an activation, another kernel's source, or one of the
    // seat's own per-step tids) is a staggered buffer nothing can stage: a build error
    // naming the tid, never a silently standard-staged operand read permuted on the card.
    {
        let staged: std::collections::BTreeSet<u32> =
            load_consts.iter().map(|&(tid, _)| tid).collect();
        for &tid in staggered.keys() {
            if !staged.contains(&tid) {
                return Err(SuperDscError(format!(
                    "the arrangement propagation marked t{tid} — a parameter outside the \
                     sampler's own staged set (the load-const tables; the seat's per-step \
                     staging carries no arrangement). No stager carries an arrangement for \
                     it, so it would be staged standard and read permuted; keep the stagger \
                     inside the sampler's pointwise island"
                )));
            }
        }
    }
    Ok(BundleWiring {
        nodes,
        num_sources: ir.num_sources,
        result_tensor: ir.result.index() as u32,
        result_dtype: result_dtype_of_ir(ir)?,
        tensor_shapes,
        attn_mask,
        paged,
        scalarmul_scales: registries.scalarmul_scales,
        weight_scale_folds: registries.weight_scale_folds,
        // The class sets, off the SAME registries the two lists above come from — the
        // registry the door resolves class indices against, so the worker's table binds and
        // the emitter's class tids agree by construction (see the field's doc).
        rope_class_hds: registries.rope_class_hds,
        attn_class_hds: registries.attn_class_hds,
        load_consts,
        // ⭐ THE PER-STEP SEAT, off the same minted node the load-const list
        // reads — the one derivation, so the wiring's seat and the mint's
        // facts cannot disagree (the `weight_copies` one-mint law).
        sample_seat,
        // ⭐ THE CHAIN FACT, off the same minted nodes the load-const list
        // reads — the one derivation, so the wiring's seeds and the mint's
        // facts cannot disagree (the `weight_copies` one-mint law).
        chain,
        // ⭐ THE BANK PADS, off the same reading the placement reserves the banks by.
        bank_pads: blocks
            .banks(ir)
            .map_err(SuperDscError)?
            .into_iter()
            .filter(|(tid, rows)| {
                let t = &ir.tensors[*tid as usize];
                rows.staged_frame() != [t.rows.len(), t.cols.len()]
            })
            .collect(),
    })
}

// ─────────────────────────────────────────────────────────────────────────────
/// ⭐⭐⭐ THE LOAD-TIME CONSTANTS A GRAPH CARRIES — `(tid, kind)` for every
/// resident buffer the graph's own producer minted below the `SourceBinding`
/// layer. THE ONE DERIVATION: [`graph_wiring`](self)'s registry and the bake's
/// numeric gate both read this list, so the wiring's ids and the gate's staged
/// bytes cannot disagree (the `weight_copies` one-mint law).
///
/// This fn is the PRODUCER'S TRANSLATION POINT — the one place a minted op
/// states its host contract as generic [`LoadConst`] kinds. Everything
/// downstream of it is op-blind: the kinds name shared builders
/// ([`crate::wiring::LoadConst::build`]), the consumers iterate the list, and
/// a second spliced kernel with staged tables adds its arm HERE and rides the
/// same list with zero new wiring surface.
///
/// A second minted node of one kind is a build error, not a last-write-wins:
/// two scans would stage two sticks and the worker could read either.
pub fn load_consts_of_ir<F: RopeForm>(
    ir: &SubtileIR<F>,
    staggered: &std::collections::BTreeMap<
        u32,
        ktir_superdsc::element_arrangement::ElementArrangement,
    >,
    // The routed blocks, whose kernels' buffers were minted as sources
    // ([`crate::routed_block::RoutedBlocks::mint`]).
    blocks: &crate::routed_block::RoutedBlocks,
) -> Result<Vec<(u32, crate::wiring::LoadConst)>, SuperDscError> {
    // ⭐ THE SAMPLER'S MINT — its operand tables (built by the shared
    // `sample_staged_table` derivation the kind names; the UNIFORM tables
    // stage at the rung's own `[rows, 1]` — the seed words' own class — and the
    // per-lane tables are functions of the vocab alone; `padoff` is the pad
    // law's offset row, which the kernel adds
    // to the score LAST, after its two roundings — the row's own pad bytes are
    // never its contract). The node's FIRST FIVE seats after the row — the
    // seed quadruple's four `[rows, 1]` word tables and the temperature
    // reciprocal — are PER-STEP operands the runtime binds every decode step;
    // they are deliberately NOT in this list (a load-time constant staged
    // over them would freeze one draw's seed into every step).
    let mut mints = ir
        .nodes
        .iter()
        .filter(|n| matches!(n.op, SubOp::Sample { .. }));
    let sample: Vec<_> = match (mints.next(), mints.next()) {
        (None, _) => Vec::new(),
        (Some(_), Some(_)) => {
            return Err(SuperDscError(
                "two Sample nodes in one graph — the mint appends exactly one to a rung; a second \
                 means two mints ran over one graph"
                    .to_string(),
            ));
        }
        (Some(node), None) => {
            let SubOp::Sample { vocab, rows } = node.op else {
                unreachable!("the filter matched a Sample")
            };
            assert_eq!(
                node.inputs.len(),
                scratchy_subtile::subtile_ir::SAMPLE_ARITY,
                "the Sample node's arity is the registry's own row (logits + the seed word \
                 tables + inv_t + every SampleTable)"
            );
            node.inputs[scratchy_subtile::subtile_ir::SAMPLE_TABLES_AT..]
                .iter()
                .zip(scratchy_subtile::subtile_ir::SampleTable::ALL)
                .map(|(tr, table)| {
                    (
                        tr.tensor.index() as u32,
                        crate::wiring::LoadConst::SampleTable {
                            vocab,
                            // The rung's own row count — the mint's own fact, so
                            // the uniform tables bake as [rows, 1] (the seed
                            // words' own class) and the worker writes nothing for
                            // them. The per-lane tables ignore it.
                            rows,
                            table,
                            // The bake's own arrangement fact: a table the sampler's staggered
                            // pointwise island reads lane-for-lane is staged ALREADY permuted —
                            // `build()` is pure in it, so the worker decides nothing.
                            arrangement: staggered
                                .get(&(tr.tensor.index() as u32))
                                .copied()
                                .unwrap_or(
                                ktir_superdsc::element_arrangement::ElementArrangement::Standard,
                            ),
                        },
                    )
                })
                .collect()
        }
    };
    // ⭐ THE CHAINED HEAD'S PAIR — the two decompose tables the mint spliced
    // past the pick and the sticks (inputs 3 and 4 of the ChainStage node,
    // operands 1 and 2 of the kind), staged ONCE at load exactly like the
    // sampler's nine. A second ChainStage is a build error, not a
    // last-write-wins — the same one-node law the Sample arm states.
    let mut stages = ir
        .nodes
        .iter()
        .filter(|n| matches!(n.op, SubOp::ChainStage { .. }));
    let chain: Vec<(u32, crate::wiring::LoadConst)> = match (stages.next(), stages.next()) {
        (None, _) => Vec::new(),
        (Some(_), Some(_)) => {
            return Err(SuperDscError(
                "two ChainStage nodes in one graph — the mint splices exactly one pair into a \
                 rung; a second means two mints ran over one graph"
                    .to_string(),
            ));
        }
        (Some(node), None) => {
            let SubOp::ChainStage { table_rows, k, .. } = node.op else {
                unreachable!("the filter matched a ChainStage")
            };
            assert_eq!(
                node.inputs.len(),
                5,
                "the ChainStage node's arity is the registry's own row (pick + two sticks + \
                 two tables)"
            );
            // The graph's own hidden, read from the gather the mint spliced
            // beside this stage — the same one statement `chain_of_ir` reads
            // below, so the tables' `hidden` and the wiring's can never
            // disagree about the graph's width.
            let (hidden, block) = ir
                .nodes
                .iter()
                .find_map(|n| match n.op {
                    SubOp::EmbedRowGather { hidden, .. } => Some((hidden, chain_block_cols(n, ir))),
                    _ => None,
                })
                .expect(
                    "load_consts_of_ir: a ChainStage with no EmbedRowGather — the mint splices \
                     the pair together, so a stage with no gather is a graph the mint never made",
                );
            node.inputs[3..5]
                .iter()
                .enumerate()
                .map(|(i, tr)| {
                    (
                        tr.tensor.index() as u32,
                        crate::wiring::LoadConst::ChainStageTable {
                            table_rows,
                            k,
                            hidden,
                            block,
                            operand: (i + 1) as u8,
                        },
                    )
                })
                .collect()
        }
    };
    let mut consts = sample;
    consts.extend(chain);
    consts.extend(blocks.load_consts().iter().copied());
    Ok(consts)
}

/// ⭐ THE CHAINED HEAD'S STICK FACT — the two persistent `[1, CHAIN_IDX_BLOCK]`
/// SENUINT32 sources the ChainStage WRITES each step and the EmbedRowGather
/// READS the next, read off the minted node's own inputs (inputs 1 and 2,
/// past the pick), plus the node's own stated entry count `k` (the seeds'
/// lane-pattern modulus), the gather's own stated `hidden` (the l seed's LANE
/// RAMP modulus — `64·(i mod (hidden/64)) + l`), and the gather's own stated
/// `replaces` (the row the chain replaced — the stamp's resident excuse and
/// the binding check's truth read the SAME id the mint stated) — all read
/// from the SAME payload the mint stated, never re-derived here. THE ONE
/// DERIVATION: the wiring's seed and the mint's reference answer the same
/// ids, the same k, the same hidden, and the same replaced row, so the
/// host's one-time stick write, the device's per-step rewrite, and the
/// stamp's excuse cannot disagree about where the state lives, how it is
/// patterned, or which row lost its host filler. `Unchained` is every graph
/// the mint did not touch — the pre-mint behavior, byte-identical.
///
/// Call after [`load_consts_of_ir`]: that fn's one-node law errors on a second
/// ChainStage, so this first-wins read is never asked to break a tie.
pub fn chain_of_ir<F: RopeForm>(ir: &SubtileIR<F>) -> crate::wiring::ChainFact {
    // The two minted nodes each state their half of the fact — the stage's
    // inputs name the sticks and the entry count, the gather's payload names
    // the hidden, the row it replaced — and both halves are the mint's own
    // statements, read here once, never re-derived.
    let Some((stage, k)) = ir.nodes.iter().find_map(|n| match &n.op {
        SubOp::ChainStage { k, .. } => Some((n, *k)),
        _ => None,
    }) else {
        // No stage, no mint — the graph's own state, spelled by name.
        return crate::wiring::ChainFact::Unchained;
    };
    let (hidden, replaces, block) = ir
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            SubOp::EmbedRowGather { hidden, replaces } => {
                Some((*hidden, *replaces, chain_block_cols(n, ir)))
            }
            _ => None,
        })
        .expect(
            "chain_of_ir: a ChainStage with no EmbedRowGather — the mint splices the pair \
             together, so a stage with no gather is a graph the mint never made",
        );
    crate::wiring::ChainFact::Chained {
        chain: crate::wiring::ChainWiring {
            s_src: stage.inputs[1].tensor.index() as u32,
            l_src: stage.inputs[2].tensor.index() as u32,
            k,
            hidden,
            replaces: replaces.index() as u32,
            block,
        },
    }
}

/// The table columns a chained head's gather reads — its matrix operand's stated width: the
/// widened table's pad at a world of one, one rank's vocabulary block when the projection is
/// split (`mint_embed_chain`'s `block`). Read off the gather the mint spliced, never re-derived.
fn chain_block_cols<F: RopeForm>(gather: &SubtileNode<F>, ir: &SubtileIR<F>) -> u32 {
    ir.shape(gather.inputs[2].tensor).cols.len()
}

/// ⭐ THE ARRANGEMENT FACTS OFF THE MINTED `Sample` NODE ALONE — the gate-side
/// twin of the merged map [`graph_wiring`] collects from its own walk. The
/// two agree BY CONSTRUCTION on every graph that builds: `graph_wiring`
/// REFUSES a mark on any parameter outside the sampler's own staged set (the
/// load-const tables — the only stagers that carry an
/// arrangement), so a graph that wires has NO mark outside the Sample node,
/// and lowering that one node here states the same map the wiring baked. The
/// bake's numeric gate calls this so its staged bytes are the worker's bytes.
///
/// ⛔ ONLY THE SAMPLE NODE IS LOWERED, deliberately: the gate runs per bundle
/// during the bake, and re-lowering the whole graph per gate run would double
/// the build's expensive half. The kernel memo is process-wide, so the
/// sample kernel itself compiles once.
pub fn staggered_of_ir<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    // The graph's query extents, minted by the bake — threaded to the node walk, never
    // re-derived from graph rows (see [`graph_wiring`]'s own parameter note).
    query_rows: scratchy_triton_splice::GraphExtent,
) -> Result<
    std::collections::BTreeMap<u32, ktir_superdsc::element_arrangement::ElementArrangement>,
    SuperDscError,
> {
    let mut out = std::collections::BTreeMap::new();
    let folds = WeightFolds::of(ir);
    for node in ir
        .nodes
        .iter()
        .filter(|n| matches!(n.op, SubOp::Sample { .. }))
    {
        let ops = match lower_one_node::<T, F>(node, ir, &folds, ActiveCap::FULL, false, query_rows)
        {
            NodeLowering::Ops(v) => v,
            NodeLowering::HostRouted(_) => continue,
            NodeLowering::Unhandled(why) => return Err(SuperDscError(why)),
        };
        for e in ops {
            let Some(k) = e.ktir else { continue };
            out.extend(
                ktir_superdsc::emit::whole_function::staggered_sources::<ktir_core::ddl_binds::Baked>(&k)
                    .map_err(|e| SuperDscError(e.message))?,
            );
        }
    }
    Ok(out)
}

/// ⭐⭐⭐ THE SAMPLER'S PER-STEP SEAT — the mint's own facts for the two
/// sources the token draw reads FRESH EVERY DECODE STEP, read off the minted
/// `Sample` node the same way [`load_consts_of_ir`] reads its tables: THE ONE
/// DERIVATION, so the wiring's seat and the mint cannot disagree (the
/// `weight_copies` one-mint law). Everything downstream is op-blind: the class
/// ([`crate::wiring::SampleSeat`]) names the contract, and the consumers —
/// the expansion's source-completeness gate and the worker's per-step bind —
/// read the class, never the node.
///
/// ⛔ THE SEAT IS A CLASS APART FROM EVERY OTHER SOURCE. A weight stages once
/// at load; a load-const stages once at load; an activation is bound before
/// the launch that reads it. The seed words and inv_t go STALE the moment a
/// step completes — the seed's step word is the step's own freshness — so the
/// gate counts them as filled ONLY when bound THIS STEP, and a decode launch
/// without a fresh bind of EVERY SEAT OPERAND refuses loudly (the PrefixMask
/// precedent), never a held default: a held seed row is a held TOKEN.
///
/// ⭐ EACH SEED WORD TABLE'S ROW STRIDE is the placement's own law, not a
/// restatement: `seed_row_words` = `row_footprint_bytes(1, SenUint32) / 4` —
/// the same pub derivation the placement's reservation calls (a `[rows, 1]`
/// i32 table reserves like every u32 tensor, 32-element sticks, one stick per
/// row), so the worker's per-row write and the placement's per-row
/// reservation can never drift. The word of row `r` in table `k` lands at
/// that table's word `r · seed_row_words` — the STICK HEAD the Col operand
/// mode reads (the int-bcast leg's measured law). The emulator is
/// memref-faithful (each table packed `rows × 1` words); the card seat writes
/// each word at its own table's stick head, the reservation's own stride.
/// ⭐⭐ THE GATE ALONE (`seed_words[3]`, the quadruple's fourth word) reserves
/// the CONVERT's device sweep instead — `gate_row_words` = 64 words, the β
/// ruling's own stride ([`crate::wiring::SampleSeat::gate_row_words`]) —
/// because its chain crosses the i32→f32 convert and the sweep, not the
/// one-stick footprint, is what the placement must hold.
///
/// A second minted node is the same build error the load-const list states —
/// two mints ran over one graph — never last-write-wins.
pub fn sample_seat_of_ir<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<Option<crate::wiring::SampleSeat>, SuperDscError> {
    let mut mints = ir
        .nodes
        .iter()
        .filter(|n| matches!(n.op, SubOp::Sample { .. }));
    match (mints.next(), mints.next()) {
        (None, _) => Ok(None),
        (Some(_), Some(_)) => Err(SuperDscError(
            "two Sample nodes in one graph — the mint appends exactly one to a rung; a second \
             means two mints ran over one graph"
                .to_string(),
        )),
        (Some(node), None) => {
            let SubOp::Sample { vocab, rows } = node.op else {
                unreachable!("the filter matched a Sample")
            };
            assert_eq!(
                node.inputs.len(),
                scratchy_subtile::subtile_ir::SAMPLE_ARITY,
                "the Sample node's arity is the registry's own row (logits + the seed word \
                 tables + inv_t + every SampleTable)"
            );
            // ⭐ FOUR SEED WORD TABLES, each `[rows, 1]` i32 — the auditor's
            // wall-4 ruling (a), the row word dropped from the key by the P3
            // localization ruling (2026-10-27): the hash is request-owned
            // alone, so a request draws the same noise in any row. The Col
            // operand mode that broadcasts a
            // per-row word reads the STICK HEAD ALONE (the int-bcast card
            // leg's measured law: a word at stick word k would be mis-read as
            // word 0), so the cornered `[1, 1]`-window-of-`[rows, 5]`
            // spelling the fold first carried is unpronounceable — every word
            // rides its own one-stick-per-row table, `invt`'s own class,
            // loaded corner-free at `[pid, 0]`.
            let mut seed_words = [0u32; 4];
            for (k, tid) in seed_words.iter_mut().enumerate() {
                let word_tid = node.inputs[1 + k].tensor;
                let word_shape = ir.tensors[word_tid.index()];
                assert_eq!(
                    word_shape.cols.len(),
                    1,
                    "the seed word table t{} is {} wide, not the one word of its own \
                     `[rows, 1]` class — the mint and the seat disagree on the seed's shape",
                    word_tid.index(),
                    word_shape.cols.len()
                );
                *tid = word_tid.index() as u32;
            }
            // THE ONE LAW, shared with the placement's reservation: each word
            // table is a `[rows, 1]` SenUint32 tensor, and its row stride is
            // the footprint's own width. `u32` cast is lossless (the footprint
            // is 32 words at every admitted shape — a whole 32-element stick).
            let seed_row_words = (row_footprint_bytes(1, Df::SenUint32) / 4) as u32;
            // ⭐⭐⭐ THE GATE'S OWN STRIDE — the β ruling (front-b-noise, auditor
            // 2026-10-27): the quadruple's fourth table (inputs[4]) crosses the
            // i32→f32 convert, so its reservation is the convert's own device
            // sweep — `DeviceWidth::for_convert(1)` = 64 words, TWO u32 sticks
            // per row — against the other three's one. The SAME one decision the
            // layout's `nbytes` reserves and the door sweeps, stated here on the
            // seat so the worker's staging and the placement cannot drift.
            let gate_row_words = DeviceWidth::for_convert(1).get();
            // ⭐ THE IDX STICK'S OWN ROW SIZE — the readback's typed byte law.
            // The mint re-points the rung's result at the Sample node's own
            // output, the `[rows, SAMPLE_BLOCK]` SenUint32 idx stick, and the
            // readback reads that stick's own PLACED ROW: one u32 word per
            // element, so the seat states the placed width itself in words —
            // the worker's readback size and its per-row addressing both read
            // this one fact, never a recomputed `64 · 4`. (NOT
            // `row_footprint_bytes`: the footprint's occupancy pad is a
            // WEIGHT-STREAMING reservation — the readback reads the placed
            // row, never the pad, so the two deliberately differ.)
            let idx_row_words = ir.tensors[node.output.tensor.index()].cols.len();
            Ok(Some(crate::wiring::SampleSeat {
                seed_words,
                invt: node.inputs[5].tensor.index() as u32,
                rows,
                // inputs[0] is the LOGITS row — kept placed by the mint while
                // the RESULT is re-pointed at the idx stick (the struct's own
                // doc): the tid the worker reads the launch's logits through.
                row: node.inputs[0].tensor.index() as u32,
                vocab,
                pad_vocab: scratchy_subtile::subtile_ir::sample_pad_vocab(vocab),
                seed_row_words,
                gate_row_words,
                idx_row_words,
            }))
        }
    }
}

/// ⭐ THE RESULT'S OWN DTYPE, from the RESULT PRODUCER'S OWN KERNEL SIGNATURE —
/// the same `operand_dfs` authority the placement widths already read (the
/// registry's operand-order contract zips the kernel's buffer parameters with
/// the node's bindings, output LAST), asked here for the one binding that
/// names the result. A result no spliced kernel produces is the f16 row every
/// native lm-head tail emits; a spliced result carries whatever dtype its
/// kernel's own parameter states — the device argmax's `idx_ptr: *i32` makes
/// the minted rung's answer an INDEX, and the consumer's raw-read branch keys
/// on exactly that fact, never on the op's name.
pub fn result_dtype_of_ir<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<scratchy_tensors::DType, SuperDscError> {
    let node = ir
        .nodes
        .iter()
        .find(|n| n.output.tensor == ir.result)
        .expect("validate demands the result is an op output, so it has a writer");
    let dfs = scratchy_triton_splice::operand_dfs(node, ir)
        .map_err(|e| SuperDscError(format!("the result's dtype: {e}")))?;
    let Some(dfs) = dfs else {
        return Ok(scratchy_tensors::DType::F16);
    };
    dfs.iter()
        .find(|(tid, _)| *tid == ir.result.index() as u32)
        .ok_or_else(|| {
            SuperDscError(
                "the result's producer binds no parameter for the result tensor — the \
                 registry's operand-order contract (output LAST) is violated"
                    .to_string(),
            )
        })
        .and_then(|(_, df)| match df {
            ktir_superdsc::superdsc_opspec::Df::Fp16 => Ok(scratchy_tensors::DType::F16),
            ktir_superdsc::superdsc_opspec::Df::Bf16 => Ok(scratchy_tensors::DType::BF16),
            ktir_superdsc::superdsc_opspec::Df::Fp32 => Ok(scratchy_tensors::DType::F32),
            ktir_superdsc::superdsc_opspec::Df::Fp8 => Ok(scratchy_tensors::DType::Fp8E4m3),
            // The door's own mapping law states an i32 buffer as SenUint32; the
            // consumer reads raw LE int32 words either way.
            ktir_superdsc::superdsc_opspec::Df::SenUint32 => Ok(scratchy_tensors::DType::I32),
            ktir_superdsc::superdsc_opspec::Df::SenInt8 => Err(SuperDscError(
                "the result's kernel states an int8 output, which no consumer reads back \
                 today — state a dtype the readback knows (f16, bf16, f32, fp8, i32)"
                    .to_string(),
            )),
        })
}

/// ⭐ ONE NODE'S OUTPUT STICK, BY THE SAME SIGNATURE AUTHORITY — `true` for
/// every native op (the f16 stick the reference legs' hop-by-hop rounding
/// law states) and for a spliced kernel whose own parameter states an f16
/// output; `false` when the signature states another stick, because the f16
/// rounding hop is the F16 STICK's law, never the value's. Measured on the
/// argmax mint: the idx stick is the kernel's own `*i32` buffer, and the
/// blanket f16 rounding certified idx 12358 as 12360 (the f16 grid's spacing
/// at [8192, 16384) is 8) against a faithful emulator answer of 12358 — a
/// WRONG TOKEN as the reference law, surfaced the moment the gate began
/// comparing the stick exactly. An integer stick holds whole f32 numbers
/// EXACTLY; the rounding hop is a corruption there, not a grid statement.
pub fn node_output_on_f16_stick<F: RopeForm>(
    node: &scratchy_subtile::subtile_ir::SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> bool {
    let dfs = match scratchy_triton_splice::operand_dfs(node, ir) {
        Ok(Some(dfs)) => dfs,
        // A native op, or a spliced ROW without a kernel signature (attention,
        // whose widths are the door's statement): the f16 stick.
        Ok(None) => return true,
        Err(e) => panic!(
            "a spliced node's own output stick is unreadable — the reference legs refuse to \
             guess the grid it rounds through: {e}"
        ),
    };
    let Some((_, df)) = dfs
        .iter()
        .find(|(tid, _)| *tid == node.output.tensor.index() as u32)
    else {
        panic!(
            "the spliced kernel for {:?} binds no parameter for its own output — the \
             registry's operand-order contract (output LAST) is violated",
            node.op
        )
    };
    matches!(df, ktir_superdsc::superdsc_opspec::Df::Fp16)
}

/// ⭐ A MATMUL KERNEL WEIGHT'S RE-TILE — the `[in_k, out_n]` kernel, stick-blocked on `out`, read
/// from the `[out, in]` disk order its checkpoint stores, at the weight's device format `df`: the
/// shim's host re-tile, built SOLELY from the same tile witness the per-core address takes, so the
/// two cannot diverge. Every kernel weight the manifest stages takes it — a dense projection's, and
/// a bank of kernel blocks' (the dense `[k, rows·n]` kernel its bytes are).
fn kernel_retile(
    w_tid: u32,
    in_k: u32,
    out_n: u32,
    df: Df,
) -> Result<RetileDescriptor, SuperDscError> {
    match df {
        Df::Fp8 => {
            // fp8 W8A8 weight = the AIU matmulfp8 PACKED tile. Each 128-byte stick holds 64 N-cols each
            // carrying its 2 K-bytes BYTE-ADJACENT — the matmulfp8 in-fold (gen_fp8_kernel_in_fold) reads the
            // 2-pack as "2 fp8 per fp16-width slot, CONTIGUOUS". Device order (outer→inner):
            // [N/64 n-sticks, K/2 k-pairs, 64 n-inner, 2 k-inner]; device[n_stick][k_outer][n_in][k_inner] =
            // host[64·n_stick + 2N·k_outer + n_in + N·k_inner] = weight[2·k_outer+k_inner][64·n_stick+n_in].
            // The [.,.,2,64] order (2 K-rows as two separate 64-N blocks) and a FLAT 128-stick layout BOTH
            // scramble the weights → garbage; only this [.,.,64,2] order runs coherent (on-card 2026-07-16,
            // `scr chat` → "Paris"). (K even + N%64==0 hold for every granite fp8 proj.)
            // ⭐ THE fp8 K-PAD (`work::fp8_k_pad`) — the whole-stick law, ONE authority: the
            // activation quantize's tail, the worker's staged rebuild, the placement's reserved
            // rows, and this packed retile's K all take the SAME pad. A dense fp8 weight whose k
            // is not a whole 128-elem stick (gemma-4-26b's dense GeGLU DOWN: k=2112 = 16.5
            // sticks) widens to 2176 — the extra 64 K-rows are ZERO on the host, real staged
            // bytes, inert to the contraction. Without the pad the retile enumerates n·k elements
            // against the worker's n·k_pad staged rebuild, and the matmul's k_pad-wide tile read
            // overruns the staged buffer. A no-op at every 128-aligned k (granite, g8b, g12b —
            // byte-identical staging).
            let k = fp8_k_pad(in_k) as u64;
            let n = out_n as u64;
            if !k.is_multiple_of(2) || !n.is_multiple_of(64) {
                return Err(SuperDscError(format!(
                    "fp8 W8A8 weight t{w_tid}: packed tile needs K({k})%2==0 and N({n})%64==0"
                )));
            }
            Ok(RetileDescriptor {
                device_size: vec![n / 64, k / 2, 64, 2],
                // DISK ORDER, like the fp16 tile below. The worker no longer transposes, so this map
                // reads the `[out, in]` buffer safetensors stores. Converting it is mechanical: a term
                // that stepped an IN index by `x` was `x*n` against `[in, out]` and becomes `x*1`; a
                // term that stepped an OUT index by `y` was `y*1` and becomes `y*k`. So
                // `[64, 2n, 1, n]` → `[64k, 2, k, 1]`, which resolves `host[o*k + i]` for every
                // coordinate (checked exhaustively against the transposed map's `host[i*n + o]`).
                //
                // MISSING THIS BRANCH is what made granite-3.1-8b emit garbage: it is fp8, so its
                // GEMM weights come through here and not the fp16 path, and they were still being read
                // as though something had transposed them.
                stride_map: vec![64 * k, 2, k, 1],
                stick_size: Fp8::ELEMS_PER_STICK,
                word_length: Fp8::WORD_LENGTH,
            })
        }
        Df::Fp16 => {
            let tile =
                DeviceTileLayout::<Fp16>::new(&["in", "out"], "out", &[in_k as u64, out_n as u64])?;
            Ok(RetileDescriptor {
                device_size: tile.device_size(),
                // DISK ORDER: the worker binds a GEMM weight in the `[out, in]` orientation
                // safetensors stores it, so the re-tile reads it there rather than from a transposed
                // copy. Same elements, one fewer pass over the model at load.
                stride_map: tile.stride_map_disk_order(),
                stick_size: Fp16::ELEMS_PER_STICK,
                word_length: Fp16::WORD_LENGTH,
            })
        }
        other => Err(SuperDscError(format!(
            "kernel weight t{w_tid}: a matmul kernel is staged at fp16 or fp8, not {other:?}"
        ))),
    }
}

/// ⭐ A BANK OF KERNEL ROWS' RE-TILE — rows of `row` ([`ktir_superdsc::placement::KernelRow`]: each
/// a `[k, n]` kernel block stick-blocked on `n` at the bank's format) are the `[k, n]` kernel's
/// `["in", "out"]` tile at that format over all of them, its checkpoint's `[n, k]` weights in disk
/// order. A float8 row is read only through `fp8todl16`, so each of its sticks is staged in the
/// order that undoes the widen ([`ktir_superdsc::element_arrangement::FP8TODL16_STAGING`]): the
/// tile's lanes are staged over the staging's axes
/// ([`DeviceTileLayout::disk_order_widen_staged`]).
fn bank_retile(
    row: ktir_superdsc::placement::KernelRow,
    in_k: u32,
    out_n: u32,
) -> Result<RetileDescriptor, SuperDscError> {
    fn at<DF: DataFormat>(in_k: u32, out_n: u32) -> Result<RetileDescriptor, SuperDscError> {
        let tile =
            DeviceTileLayout::<DF>::new(&["in", "out"], "out", &[in_k as u64, out_n as u64])?;
        Ok(RetileDescriptor {
            device_size: tile.device_size(),
            stride_map: tile.stride_map_disk_order(),
            stick_size: DF::ELEMS_PER_STICK,
            word_length: DF::WORD_LENGTH,
        })
    }
    match row.held() {
        // ⭐ THE fp8 KERNEL ROW'S OWN FACT DECLARATION — the chip's octile law, and this arm IS it,
        // stated once: a float8 row is read only through `fp8todl16`, so each of its sticks is
        // staged in the order that undoes the widen
        // ([`ktir_superdsc::element_arrangement::FP8TODL16_STAGING`]). The row is minted only at
        // a format the element table maps an element to, so no other row widens.
        Df::Fp8 => {
            let tile =
                DeviceTileLayout::<Fp8>::new(&["in", "out"], "out", &[in_k as u64, out_n as u64])?;
            let (device_size, stride_map) = tile.disk_order_widen_staged();
            Ok(RetileDescriptor {
                device_size,
                stride_map,
                stick_size: Fp8::ELEMS_PER_STICK,
                word_length: Fp8::WORD_LENGTH,
            })
        }
        // A row held at the compute word is the block where it lies — the re-tile is its disk
        // order, nothing staged.
        Df::Fp16 => at::<Fp16>(in_k, out_n),
        other => Err(SuperDscError(format!(
            "a bank of `[{in_k}, {out_n}]` kernel blocks held at {other:?} — a kernel row is \
             held at the f16 compute word or at a format the element table maps, and re-tiles there"
        ))),
    }
}

/// The bytes a re-tile stages: `prod(device_size) · word_length`.
fn retile_bytes(desc: &RetileDescriptor) -> u64 {
    desc.device_size.iter().product::<u64>() * u64::from(desc.word_length)
}

/// ⛔ THE RESERVATION LAW — a kernel weight's slot holds at least the bytes its re-tile stages
/// ([`retile_bytes`]); over-reservation is the safe direction, under-reservation aliases the next
/// placement. `Err` names which way it broke.
fn slot_holds(slot: Option<&TensorPlacement>, desc: &RetileDescriptor) -> Result<(), &'static str> {
    match slot {
        None => Err("the bake reserved no placement for the weight"),
        Some(p) if p.size < retile_bytes(desc) => {
            Err("the placement under-reserves the manifest's tile (aliases the next placement)")
        }
        Some(_) => Ok(()),
    }
}

/// RE-ROLLED tape-driven SuperDSC lowering — the mirror of `lower_subtile_tape_to_tk_tape`
/// for SuperDSC (the fix for the 40-min unrolled-bundle compile). Walks the rerolled
/// `tape` (`subtile_tape::reroll_subtile_tape`): pre-loop Computes → `prefix`; the
/// `OpenLoop(Const(iters))`..`CloseLoop` body → `body` (lowered ONCE via the shared
/// `lower_one_node`); post-loop Computes → `suffix`. Collects the per-layer tid map
/// (`Compute::per_layer_out` for outputs + `ComputeInput::External::per_layer` for
/// weights) for the executor's per-iteration address advance.
pub fn lower_subtile_tape_to_ktir<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    tape: &scratchy_subtile::subtile_tape::SubtileTape,
    // The graph, and the routed-experts blocks found in it.
    graph: crate::routed_block::FoldedGraph<'_, F>,
    weight_ids: &std::collections::HashSet<u32>,
    // Swept KV extent for the decode attention (paged-attn ladder rung); FULL ⇒ full cap (byte-identical).
    // The driver calls this once per rung with a different `active_cap`; every rung shares the SAME
    // resident KV (storage stays `cap`) and differs only in the body's swept extents.
    active_cap: ActiveCap,
    // See main's `lower_attn_node`. Prefill callers pass false.
    rows_are_requests: bool,
    // The rung's query extent pair — threaded to the attention splice ([`lower_one_node`]).
    query_rows: scratchy_triton_splice::GraphExtent,
    // The model the graph is of: whose dims table its programs' declared dims are numbered by.
    model: ModelName<'_>,
) -> Result<RolledSuperDsc<T>, SuperDscError> {
    let crate::routed_block::FoldedGraph { ir, blocks } = graph;
    use scratchy_subtile::subtile_tape::{ComputeInput, Instr, LoopBound};
    let _pc = crate::pc::Pc::start("producer");
    let folds = WeightFolds::launched_by(ir, tape);
    // ⭐ THE GEMM WEIGHTS' HOST PAIRS — the union of each weight's matmul consumers'
    // view regions, computed ONCE here: the wiring's `tensor_shapes` and the
    // three-width-laws check's worker law both read this map, so the host pair
    // cannot drift between them (see [`gemm_weight_host_pairs`]' law).
    let host_pairs = gemm_weight_host_pairs(ir)?;
    // ⛔ THE `set_rows_are_requests` / `RestoreRar` DANCE IS DELETED. It pushed the row KIND into a
    // thread-local for the duration of one bundle's lowering, with a `Drop` guard to restore it, purely
    // so the matmul splitter would not need the fact in its signature. That made the kind ambient: no
    // site was obliged to receive it, ~97 sites branched on the row COUNT instead, and a batched decode
    // was emitted as a prefill chunk everywhere the count could not tell them apart. The kind is a
    // COMPILE-TIME CONSTANT of the bundle (this crate is driven by a proc macro that knows the model and
    // the rung as literals), so it belongs in a type — `sdsc_abstract::QueryRows<ROWS_ARE_REQUESTS>` —
    // and in the signatures that need it.
    //
    // The one perf gate that outlived it here (a decode batch must not split `mb`) is gone as well: it
    // was scoped to this lowering, the descriptors are built later in `emit_bundle`, so it never reached
    // one, and the form it asked for measured slower on the card (`matmul/dims.rs`). The extent half
    // landed as the pair: `QueryExtent` states the rung's `(per-request width, requests)`, minted once
    // at the bake. The KIND stays the separate `rows_are_requests` bool above because the pair cannot
    // carry it alone: a decode batch mints `(1 row, m)` and a packed prefill rung will mint
    // `(w, S)` — both per-request width > 1 pairs in general, differing only in whether one launch
    // serves the requests as a batch or the rung relaunches per request.
    // ⭐ THE LAYER STRUCTURE FIRST, because the layout needs it: a weight BANK boundary may only fall
    // on a LAYER boundary, and `compute_bundle_layout` is where the weight segment is packed. Same
    // tape, same `ComputeInput::External::per_layer` the walk below reads — collected once, here.
    // ONE MAP PER ATTENTION CLASS: a class-split roll's loops carry different-length per-layer
    // tables, and the layout needs to know which class a tensor belongs to before it can pack.
    let per_layer_ext = per_layer_external_tids(tape);
    // ⭐ AND THE BODY'S PER-LAYER TWINS, each placed at its representative's bytes.
    let twins = per_layer_output_twins(tape, ir);
    // The layout's budget passes (spill/bank) take the per-loop maps directly: the spill reasons
    // over WHICH tids are per-layer at all (flattened internally), and the BANK needs the class
    // boundaries to know which (class, iteration) launches must stay in one bank.
    let mut bundle_layout = compute_bundle_layout::<T, F>(
        ir,
        blocks,
        weight_ids,
        scratchy_triton_splice::PagedRows::of_requests(rows_are_requests),
        &per_layer_ext,
        &twins,
        query_rows,
    )?;
    // ── THE TAPE'S SEGMENTS: prefix, ONE RANGE PER LOOP (an attention class's body), suffix ──
    // The rolled tape is `prefix; [OpenLoop(body₀) CloseLoop]…[OpenLoop(bodyₙ) CloseLoop]; suffix`
    // — sibling loops, never nested (the TapeBuilder typestate forbids nesting). One `(range,
    // iters)` per loop, in tape order; the walk below lowers each separately.
    let instrs = tape.instrs();
    let mut loops: Vec<(std::ops::Range<usize>, u32)> = Vec::new();
    {
        let mut open: Option<(usize, u32)> = None;
        for (i, instr) in instrs.iter().enumerate() {
            match instr {
                Instr::OpenLoop { bound, .. } => {
                    if open.is_some() {
                        return Err(SuperDscError(
                            "reroll-superdsc: a nested layer loop — the TapeBuilder typestate \
                             forbids nesting, so the tape is not one this walk built"
                                .into(),
                        ));
                    }
                    let it = match bound {
                        LoopBound::Const(it) => *it,
                        LoopBound::Runtime(_) => {
                            return Err(SuperDscError(
                                "reroll-superdsc: a runtime-bounded layer loop is unsupported \
                                 (the decode layer count is a compile-time Const)"
                                    .into(),
                            ));
                        }
                    };
                    if it == 0 {
                        return Err(SuperDscError(
                            "reroll-superdsc: a zero-iteration layer loop — reroll found a \
                             repeating body of no layers"
                                .into(),
                        ));
                    }
                    open = Some((i, it));
                }
                Instr::CloseLoop { .. } => {
                    let Some((o, it)) = open.take() else {
                        return Err(SuperDscError(
                            "reroll-superdsc: a CloseLoop with no OpenLoop — unbalanced brackets"
                                .into(),
                        ));
                    };
                    loops.push((o + 1..i, it));
                }
                _ => {}
            }
        }
        if open.is_some() {
            return Err(SuperDscError(
                "reroll-superdsc: an OpenLoop with no CloseLoop — unbalanced brackets".into(),
            ));
        }
    }
    if loops.is_empty() {
        return Err(SuperDscError(
            "reroll-superdsc: no layer loop in the rerolled tape (no OpenLoop/CloseLoop) — \
             reroll_subtile_tape found no repeating body"
                .into(),
        ));
    }
    // The prefix needs no end marker: the walk below is a single pass whose `seg` state
    // machine routes ops to the prefix until the first OpenLoop flips it, so only the
    // suffix's start (the pre-pass below reads it) is named here.
    let suffix_start = loops[loops.len() - 1].0.end + 1;
    // ⛔ `iters` per body, from the loop bounds — NOT the count of instrs in the range.
    debug_assert_eq!(loops.len(), per_layer_ext.len()); // one map per sibling loop, by construction
    // ── The walk: prefix, each body, suffix, with per-segment lowering context ──
    // The residual-stream aliasing pre-pass first: thread the loop-carried hidden IN-PLACE, no copy.
    // Pre-scan EVERY body for hidden_in (its first node's input[0]) + hidden_out (its last node's
    // output) and alias them ALL onto the FIRST body's hidden_in placement → every launch of every
    // class reads+writes ONE resident buffer, so the residual threads with NO host round-trip and NO
    // device copy. WAR-safe: within a layer hidden_in's last read (computing h1 = h_in+attn)
    // precedes hidden_out's write (the final h_out = h1+mlp add); across launches the shared buffer
    // carries the residual. The suffix's input aliases the same buffer (the body→suffix seam).
    {
        let mut hidden_placement: Option<TensorPlacement> = None;
        let mut first_suffix_node: Option<u32> = None;
        for instr in &instrs[suffix_start..] {
            if let Instr::Compute { node, .. } = instr {
                first_suffix_node = Some(node.index() as u32);
                break;
            }
        }
        for (range, _) in &loops {
            let first = instrs[range.clone()]
                .iter()
                .find_map(|i| match i {
                    Instr::Compute { node, .. } => Some(*node),
                    _ => None,
                })
                .expect("a loop body holds at least one Compute");
            let last = instrs[range.clone()]
                .iter()
                .rev()
                .find_map(|i| match i {
                    Instr::Compute { node, .. } => Some(*node),
                    _ => None,
                })
                .expect("a loop body holds at least one Compute");
            let hin = ir.nodes[first.index()].inputs[0].tensor.index() as u32;
            let hout = ir.nodes[last.index()].output.tensor.index() as u32;
            let p = hidden_placement
                .take()
                .or_else(|| bundle_layout.placements.get(&hin).cloned())
                .expect("the first body's hidden-in has a layout placement");
            // hidden_out (last body op) → the shared hidden buffer: per-launch residual threads in
            // place; the NEXT body's hidden_in aliases the same buffer, so the cross-class seam
            // threads in place too.
            bundle_layout.placements.insert(hout, p);
            bundle_layout.placements.insert(hin, p);
            hidden_placement = Some(p);
        }
        // suffix_in (first suffix op's input[0]) → the same buffer.
        if let Some(s) = first_suffix_node {
            let sin = ir.nodes[s as usize].inputs[0].tensor.index() as u32;
            if let Some(p) = hidden_placement {
                bundle_layout.placements.insert(sin, p);
            }
        }
    }
    let mut prefix: Vec<EmittedOp<T>> = Vec::new();
    let mut suffix: Vec<EmittedOp<T>> = Vec::new();
    let mut unhandled: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // ⭐ SEEDED FROM THE PRE-PASS RATHER THAN REBUILT. `per_layer_external_tids` already read every
    // per-layer WEIGHT/KV class off this same tape — it had to, because `compute_bundle_layout` needs
    // the layer boundaries to decide weight BANKS, and that runs before any op is emitted. The walk
    // below then adds only what the pre-pass cannot see (node outputs, the resident Kᵀ), and its own
    // `or_insert_with` is a no-op for anything already here.
    // ⭐ SEEDED FROM THE PRE-PASS RATHER THAN REBUILT (flattened — the walk's `or_insert`s below
    // are no-ops for anything already here). A table's KEY is its class's layer-0 tid; a table's
    // LENGTH is its class's `iters`.
    let mut per_layer: std::collections::BTreeMap<u32, Vec<u32>> = per_layer_ext
        .iter()
        .flat_map(|m| m.iter())
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    // Which weight BANKS each launch group addresses — one set per GROUP, where a group is now the
    // prefix (index 0), each body (1 + body index), or the suffix (last). A launch has ONE base per
    // segment, so a group may address exactly one; checked after the walk.
    let n_groups = loops.len() + 2;
    let mut group_weight_banks: Vec<std::collections::BTreeSet<u32>> =
        vec![Default::default(); n_groups];
    // ⭐ ONE `seg` PER GROUP: 0 = prefix, 1..=n = body i, n+1 = suffix — the same index
    // `group_weight_banks` is keyed by, so the walk's per-op bank insert needs no translation.
    let mut seg: usize = 0;
    // The BODIES, one per loop, filled as the walk crosses each OpenLoop. `bodies[bi].iters` is
    // that class's layer count; its `layer_ids` are collected from its own RopeAppend table below.
    let mut bodies: Vec<crate::lower_subtile_tape_to_superdsc::RolledBody<T>> =
        Vec::with_capacity(loops.len());
    // Each body's PER-LAYER REPRESENTATIVE tids — every External table + per-layer node output
    // this body's own instrs name, plus its kct. `body_of_tid` (the launch-table guard) uses this
    // to know which class a `per_layer` table belongs to; a table's KEY is the class's layer-0 tid,
    // and only the body that READS (or writes) that tid can own it.
    let mut body_representatives: Vec<Vec<u32>> = Vec::with_capacity(loops.len());
    // First SUFFIX Compute node — its input[0] is the residual the suffix reads (the
    // last layer's post-attn residual, e.g. t780). The rerolled body writes its output
    // to the REPRESENTATIVE-iteration tid (hidden_out_tid, e.g. t360), NOT t780, so the
    // body→suffix seam must thread hidden_out → suffix_in at runtime (else the suffix
    // reads an unwritten slot = 0 → rmsnorm(0)=inf → garbage logits).
    let mut first_suffix_node: Option<u32> = None;
    // Matmul KERNEL weights (layer-0 tid, in=k, out=n) for the device re-tile manifest.
    let mut kernel0: Vec<(u32, u32, u32)> = Vec::new();
    // The CURRENT body's first/last Compute node, reset at each OpenLoop and folded into that
    // body's hidden tids at its CloseLoop.
    let mut cur_first: Option<u32> = None;
    let mut cur_last: Option<u32> = None;
    for instr in instrs {
        match instr {
            Instr::OpenLoop { bound, .. } => {
                // The scan above already refused runtime bounds and zero iterations; here the
                // bound only names THIS class's layer count.
                let it = match bound {
                    LoopBound::Const(it) => *it,
                    // Unreachable in practice — the loop scan above refused runtime bounds
                    // before the walk started — but the match must be exhaustive.
                    LoopBound::Runtime(_) => {
                        return Err(SuperDscError(
                            "reroll-superdsc: a runtime-bounded layer loop is unsupported (the \
                             decode layer count is a compile-time Const)"
                                .into(),
                        ));
                    }
                };
                bodies.push(crate::lower_subtile_tape_to_superdsc::RolledBody {
                    ops: Vec::new(),
                    iters: it,
                    layer_ids: Vec::new(),
                    hidden_in_tid: u32::MAX,
                    hidden_out_tid: u32::MAX,
                });
                // In lockstep with `bodies`: `body_representatives[bi]` is body bi's own list,
                // indexed by the same `bi = seg - 1` the Compute arm below uses. `with_capacity`
                // alone leaves nothing to index — the first registration would panic.
                body_representatives.push(Vec::new());
                cur_first = None;
                cur_last = None;
                seg = bodies.len(); // 1..=n: the group index of THIS body
            }
            Instr::CloseLoop { .. } => {
                // Fold the body's first/last node into its residual-stream hidden tids (the
                // aliasing pre-pass already proved a body holds at least one Compute).
                let bi = seg - 1;
                bodies[bi].hidden_in_tid = cur_first
                    .and_then(|nid| ir.nodes[nid as usize].inputs.first())
                    .map(|r| r.tensor.index() as u32)
                    .unwrap_or(u32::MAX);
                bodies[bi].hidden_out_tid = cur_last
                    .map(|nid| ir.nodes[nid as usize].output.tensor.index() as u32)
                    .unwrap_or(u32::MAX);
                seg = n_groups - 1;
            }
            Instr::Compute {
                node,
                inputs,
                per_layer_out,
                ..
            } => {
                let n = &ir.nodes[node.index()];
                // ⛔⛔⛔ THE GEMM-WEIGHT MANIFEST GATE — EXHAUSTIVE BY CONSTRUCTION (W29).
                //
                // The classification comes from the REGISTRY (`SubOp::gemm_weight_input` — one
                // row per op, a new gemm kind is a compile error until it answers), and this
                // collection is EXHAUSTIVE OVER IT: every op that carries a gemm weight must
                // land in one of the named arms below, and one that does not REFUSES THE BAKE.
                //
                // WHY REFUSE, AND WHY HERE: the three arms below were held together only by the
                // "every weight crosses the m=1 util floor" assumption, and the router broke
                // that silently. `RouterLogits`' `[E,hidden]` projection was EXCLUDED from the
                // kernel-weight manifest, so the shim's `None` arm staged the checkpoint's
                // row-major bytes VERBATIM into the stick-tiled slot the gemm addresses: the
                // 26b card computed `A @ perm(W)` — right ranking form, wrong experts
                // ([113,122,28,0,…] vs host [102,79,114,92,…]) → junk (root-caused + on-card
                // 2026-10-13). The same exclusion class had already fired once before as the
                // fp8 arity gap (arity-2-only collection → flat-staged fp8 weights → scrambled
                // `scr chat`, 2026-07-16). A THIRD kind would fire the same way and nothing
                // downstream would say so — the emulator reads a weight through the program's
                // row-major transpose-B `indexing_maps`, not through the card's per-core stick
                // addressing, so a staging-layout defect is numerically INVISIBLE to every emu
                // suite. THE BLIND SPOT THIS GATE COVERS: the bake-time numeric-equivalence
                // gate runs the EMULATOR build, and the emulator never executes hardware
                // staging — so the numeric gate cannot see staging defects at all. This gate
                // (exhaustiveness + the width-law agreement below) is the coverage for exactly
                // that hole: it refuses at BAKE, from the bake's own data, before any card or
                // emulator runs.
                //
                // Collect matmul kernel weights for the device re-tile manifest: the weight is `[k,
                // n]` row-major, the PT array needs `[out/64, in, 64]` (`in` = activation cols,
                // `out` = output cols). fp8 W8A8 weights are collected too (the fp8 payload, its
                // scale the layout's `scale()` input) and take the 1-byte packed descriptor below;
                // the KSPLIT branch (out > 16384) never fires for them.
                match n.op.gemm_weight_input() {
                    Some(1)
                        if matches!(n.op, SubOp::MatmulTile { .. })
                            && (n.inputs.len() == 2 || n.inputs.len() == 3) =>
                    {
                        kernel0.push((
                            n.inputs[1].tensor.index() as u32,
                            n.inputs[0].region.cols.len(),
                            // DEVICE out extent via the TYPE-SAFE `DeviceWidth` — the SAME rule as the
                            // worker's weight zero-pad and the slot reservation, so the RetileDescriptor
                            // device_size, the per-core address, and the staged buffer agree by
                            // construction (granite lm_head 49159→49664).
                            //
                            // ⭐ `for_pointwise` — the UNCONDITIONAL bump — NOT `for_output(m,·)`: the
                            // staged buffer is ONE per model (the worker binds it once; each bucket's
                            // session stages or borrows it), so its width must be m-INDEPENDENT, and the
                            // slot reservation already sizes every gemm weight at this same unconditional
                            // bump (`bump_sticks_to_splittable` on the cols, lower_subtile_tape_to_superdsc).
                            // For any weight crossing the util floor at m=1 — every dense weight — the two
                            // laws are IDENTICAL at every bucket (both bump), so those manifests are
                            // byte-identical to before.
                            DeviceWidth::for_pointwise(n.output.region.cols.len()).get(),
                        ));
                        // KSPLIT fp32-merge (lm_head first-test, n>16384): the split weight ALSO needs B
                        // block-weight descriptors `[KB,N]` under reserved tids `ksplit_block_tid(b)`, matching
                        // the emit branch's block matmuls. Same gate + condition. The kernel0 descriptor loop
                        // below builds each as `[dev_out/64, KB, 64]` (in=KB) — exactly the block matmul's read
                        // (`ksplit_block_weight_kslice_offset_matches_read`). Worker gathers the K-slice bytes.
                    }
                    // Bank-staged no longer: the gathered expert gemm has no per-op
                    // card path (the MoE lowers only from `kernels/moe.py` through
                    // KTIR); the worklist below refuses the op itself, nothing to
                    // collect.
                    Some(2) if matches!(n.op, SubOp::ExpertMatmul { .. }) => {}
                    // Carries a gemm weight but has no SuperDSC kernel — the worklist below
                    // refuses the op itself; nothing to collect.
                    Some(2) if matches!(n.op, SubOp::AllRowsMatmul) => {}
                    // ⛔ A GEMM WEIGHT OUTSIDE THE COLLECTED SET — the router-defect class,
                    // refused at bake. A gemm whose weight never lands in the kernel0 manifest
                    // is staged by the shim's `None` arm (verbatim bytes into a stick-tiled
                    // slot): right ranking form, wrong elements, junk on the card, green on
                    // every emulator.
                    Some(pos) => {
                        let msg = format!(
                            "reroll-superdsc: op {} (t{}) carries a GEMM WEIGHT at input \
                             {pos} but the kernel-weight manifest does not collect its kind — \
                             its weight would be staged VERBATIM into a stick-tiled slot (the \
                             26b router-defect class: `A @ perm(W)`, junk on the card, invisible \
                             to the emulator). Add the kind to the kernel0 collection or give it \
                             its own staging arm in `SubOp::gemm_weight_input`",
                            n.op.name(),
                            n.output.tensor.index()
                        );
                        eprintln!("[spyre-gemm-weights] REFUSING TO BAKE: {msg}");
                        return Err(SuperDscError(msg));
                    }
                    None => {}
                }
                if seg >= 1 && seg <= loops.len() {
                    let bi = seg - 1;
                    let iters = bodies[bi].iters;
                    if cur_first.is_none() {
                        cur_first = Some(node.index() as u32);
                    }
                    cur_last = Some(node.index() as u32);
                    // Per-layer OUTPUT tids (the node's output tensor in each layer copy of THIS
                    // class). A table's KEY is the class's layer-0 tid, so only the body that
                    // reads (or writes) it can own it — `body_representatives` records that.
                    if iters > 1 && per_layer_out.len() as u32 == iters {
                        let outs: Vec<u32> = per_layer_out
                            .iter()
                            .map(|nid| ir.nodes[nid.index()].output.tensor.index() as u32)
                            .collect();
                        body_representatives[bi].push(n.output.tensor.index() as u32);
                        per_layer
                            .entry(n.output.tensor.index() as u32)
                            .or_insert(outs);
                    }
                    // Per-layer WEIGHT/external tids of THIS class.
                    for ci in inputs.iter() {
                        if let ComputeInput::External {
                            tensor,
                            per_layer: pl,
                            ..
                        } = ci
                            && iters > 1
                            && pl.len() as u32 == iters
                        {
                            body_representatives[bi].push(tensor.index() as u32);
                            per_layer
                                .entry(tensor.index() as u32)
                                .or_insert_with(|| pl.iter().map(|t| t.index() as u32).collect());
                        }
                    }
                    // RESIDENT kct per-layer registration (kill-the-restickify residency): the score reads a
                    // per-layer RESIDENT Kᵀ kernel `kct_resident_tid(k_id)`. It's neither an External nor a node
                    // output, so the loops above never add it — insert it manually: map each layer's
                    // K-cache source tid k_Lv → kct_resident_tid(k_Lv), keyed under the layer-0 kct tid.
                    // REQUIRED so the launch-table guard validates kct's per-layer offset matches k/v — the
                    // executor shifts seg2 by the launch's kv_off for every op, so a kct packed out of step
                    // with k/v would SILENTLY read the wrong layer (runtime-errors-need-compile-
                    // time-checks). per_layer[k_id] was just inserted by the External loop above.
                    if let SubOp::AttnDecode { layout: kv, .. } = &n.op
                        && iters > 1
                        && let Some(k_layers) =
                            per_layer.get(&(kv.cache_tensor().index() as u32)).cloned()
                        && k_layers.len() as u32 == iters
                    {
                        let kct_tids: Vec<u32> = k_layers
                            .iter()
                            .map(|&k_lv| kct_resident_tid(k_lv))
                            .collect();
                        body_representatives[bi]
                            .push(kct_resident_tid(kv.cache_tensor().index() as u32));
                        per_layer
                            .entry(kct_resident_tid(kv.cache_tensor().index() as u32))
                            .or_insert(kct_tids);
                    }
                    // ⭐ THE CLASS'S LAYER IDS, from its OWN writer table: the body's KV writer (a
                    // RopeAppend or a KvAppend — "a layer is named by its KV writer") carries `per_layer_out`
                    // naming this class's rope nodes; `layer_index()` on each gives the ABSOLUTE
                    // layer id per class-relative iteration. This is the only source of the true
                    // order, and it is the tape's own. FIRST matching table wins.
                    if bodies[bi].layer_ids.is_empty()
                        && matches!(n.op, SubOp::RopeAppend { .. } | SubOp::KvAppend { .. })
                        && per_layer_out.len() as u32 == iters
                    {
                        bodies[bi].layer_ids = per_layer_out
                            .iter()
                            .map(|nid| {
                                ir.nodes[nid.index()]
                                    .op
                                    .layer_index()
                                    .expect("a KV writer names a layer")
                            })
                            .collect();
                    }
                } else if seg == n_groups - 1 && first_suffix_node.is_none() {
                    first_suffix_node = Some(node.index() as u32);
                }
                // ⭐ THE WEIGHT BANK THIS OP'S GROUP NEEDS. Recorded per group as the ops are emitted
                // because it is a property of the OPERANDS, which only the node knows; a launch binds
                // ONE base per segment, so the set for each group must end up with at most one
                // member. Empty for every op of every unbanked bundle.
                for r in &n.inputs {
                    let tid = r.tensor.index() as u32;
                    if let Some(p) = bundle_layout.placements.get(&tid)
                        && matches!(p.role, SegRole::Weight)
                    {
                        group_weight_banks[seg].insert(p.bank);
                    }
                }
                match lower_walked_node(
                    n,
                    ir,
                    &folds,
                    blocks,
                    active_cap,
                    rows_are_requests,
                    query_rows,
                ) {
                    NodeLowering::Ops(v) => {
                        if seg == 0 {
                            prefix.extend(v);
                        } else if seg <= loops.len() {
                            bodies[seg - 1].ops.extend(v);
                        } else {
                            suffix.extend(v);
                        }
                    }
                    NodeLowering::Unhandled(s) => {
                        if matches!(n.op, SubOp::MatmulTile { .. }) {
                            return Err(SuperDscError(s));
                        }
                        unhandled.insert(s);
                    }
                    NodeLowering::HostRouted(_) => {}
                }
            }
            Instr::AllocSlot { .. } | Instr::FreeSlot { .. } => {}
        }
    }
    if !unhandled.is_empty() {
        return Err(SuperDscError(format!(
            "reroll-superdsc: {} unhandled op kind(s): [{}]",
            unhandled.len(),
            unhandled.into_iter().collect::<Vec<_>>().join(", "),
        )));
    }
    declare_dims(&mut prefix, ir, model);
    for b in &mut bodies {
        declare_dims(&mut b.ops, ir, model);
    }
    declare_dims(&mut suffix, ir, model);
    for (bi, b) in bodies.iter().enumerate() {
        if b.layer_ids.len() != b.iters as usize {
            return Err(SuperDscError(format!(
                "reroll-superdsc: body {bi} has {} KV-writer layer ids but its loop runs {} \
                 iterations — the layer cannot be named for every launch, so the true layer order \
                 is unknown and the launch table cannot be built",
                b.layer_ids.len(),
                b.iters
            )));
        }
    }
    // ⭐ THE LAUNCH SEQUENCE, in TRUE LAYER ORDER. Each body names its layers (absolute ids); the
    // model's layers run in ascending id order, so one sort of `(body, iter, layer_id)` triples is
    // the whole sequence. A single-class body has `layer_ids == [0..iters)`, which yields exactly
    // the `for v in 0..iters` sequence the executor ran before classes existed.
    let mut order: Vec<(u8, u32, u32)> = bodies
        .iter()
        .enumerate()
        .flat_map(|(bi, b)| {
            b.layer_ids
                .iter()
                .enumerate()
                .map(move |(it, &id)| (bi as u8, it as u32, id))
        })
        .collect();
    let total_layers = order.len();
    order.sort_by_key(|&(_, _, id)| id);
    if let Some(w) = order.windows(2).find(|w| w[0].2 == w[1].2) {
        return Err(SuperDscError(format!(
            "reroll-superdsc: two launches name layer {} (bodies {} and {}) — a layer id appears \
             in two classes' rope tables, so neither owns it",
            w[0].2, w[0].0, w[1].0
        )));
    }
    let launches: Vec<(u8, u32)> = order.iter().map(|&(b, i, _)| (b, i)).collect();
    let launch_layer: Vec<u32> = order.iter().map(|&(_, _, l)| l).collect();
    // ⛔⛔⛔ THE SHARED PLAN IS COMPLETED HERE, BEFORE ANY BUNDLE CAN SNAPSHOT IT.
    //
    // MEASURED, granite-3.1-2b on the card: main's decode bundle places rmsnorm scratch for tids
    // {448, 458, 1128}; ours placed {448, 458}. t1128 is the FINAL `model.norm` — the lm-head tail,
    // which lives in the SUFFIX bundle. Every other placement and every segment but seg0 was
    // byte-identical to main; seg0 was short by exactly one rmsnorm's five scratch buffers
    // (Sq16 4096 + Xn 4096 + Mean/Meps/Rinv 128 each = 8576 B at m=1, and 67 sticks × (3n − 2) across
    // the whole ladder).
    //
    // WHY, and it is an ORDERING fact, not a lowering one. `subtile→superdsc` declares a synthetic
    // intermediate during the TAPE WALK — main's `lower_rmsnorm_node` calls `assemble_rmsnorm`, which
    // calls `BundleLayout::synth`, for prefix, body AND suffix nodes alike — so its layout is complete
    // before the first `emit_bundle`. On this path the producer emits only a KTIR program, and
    // `assemble_rmsnorm` runs LATER, in the consumer (`ktir_groups_via_superdsc`), once per bundle.
    // `emit_bundle` then does `layout.map(bake_layout)` right after lowering ITS OWN ops, and codegen
    // emits prefix → body → suffix. So the BODY's snapshot — which is the layout the RUNTIME loads,
    // sizes its segments from and resolves every address through — held the prefix's and the body's
    // synths and none of the suffix's.
    //
    // The suffix's descriptors were built against the suffix's own later, complete snapshot, so they
    // address seg0 past the extent the runtime allocated from the body's. That is a DMA to an address
    // with no IOMMU translation behind it on the very first forward (the suffix runs in every one),
    // which the card answers with a response block carrying `status=Error`, reported as
    // `scheduler rejected submission` and then a bare `predict: sync rc=-1` naming no operand. It is
    // also why a descriptor-footprint audit beside the emitter was silent: at the moment the suffix's
    // ops were checked, the suffix's own snapshot did contain them.
    //
    // ⭐ THIS DECLARES, IT DOES NOT EMIT. `BundleLayout::synth_bytes` is first-one-wins, so running
    // the consumer over prefix → body → suffix here fixes every synthetic's offset in the SAME order
    // the tape walk would have, and the real pass in `ktir_groups_via_superdsc` finds each one already
    // declared and resolves the identical address. The symbol counter and the fp8-quantize set are
    // throwaways because only the layout is wanted; the descriptors are dropped.
    // The declare pass walks prefix → EVERY body → suffix, the same order the tape walk
    // declared them in, so every synthetic's first-one-wins offset is fixed identically.
    let pools = crate::lower_subtile_tape_to_superdsc::kv_pool_tids(ir);
    let body_op_lists: Vec<&Vec<EmittedOp<T>>> = bodies.iter().map(|b| &b.ops).collect();
    // ⭐ THE PROGRAMS THE DECLARE PASS LOWERS, bundle by bundle in its order — the one walk the
    // declare pass and the bundles' scratchpad probe below both take. An emulator bake leaves the
    // KV cache to the emulator — the KTIR's own buffers
    // ([`crate::lower_subtile_tape_to_superdsc::kv_pool_tids`], placed on a card bake only) — so a
    // program binding it has no card plan to declare into there. A card bake declares every program.
    let declared: Vec<Vec<(&EmittedOp<T>, &ktir_superdsc::ktir_node::KtirNode)>> =
        std::iter::once(&prefix)
            .chain(body_op_lists.iter().copied())
            .chain(std::iter::once(&suffix))
            .map(|ops| {
                ops.iter()
                    .filter_map(|e| {
                        let k = e.ktir.as_ref()?;
                        (cfg!(feature = "spyre-lower")
                            || !k.bindings.iter().any(|b| pools.contains(&b.get())))
                        .then_some((e, k))
                    })
                    .collect()
            })
            .collect();
    for programs in &declared {
        let mut declare_syms: i64 = 0;
        // The declaring pass mints what the real one will, so it threads the same per-bundle set.
        let mut declare_fp8 = ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default();
        for &(e, k) in programs {
            crate::ktir_superdsc_door::lower::<T>(
                k,
                &mut declare_syms,
                Some(&bundle_layout),
                &mut declare_fp8,
            )
            .map_err(|err| {
                SuperDscError(format!(
                    "{}: declaring the shared plan's synthetics: {}",
                    e.op_name, err.message
                ))
            })?;
        }
    }
    // ⭐ THE BUNDLES' SCRATCHPAD PLAN — the values one program writes and a later program of the
    // same bundle reads, and the synthetics a lowering invents inside one program, which no
    // program's own plan can keep in LX ([`ktir_superdsc::emit::lx_plan::plan_bundle`]). Every program has now lowered into the layout,
    // so its own plans, pins and slots are fixed: the probe lowers each program again, over a copy
    // of the declared layout with the scratchpad probe on (every program replays the plan it
    // declared, so this is one more walk per division a kept value can bind, not a plan per
    // program), and logs how every op slices every tensor under each. The values kept go in the
    // bytes no program held ([`BundleLayout::lx_unused_room`]), so nothing any program lowers
    // lands on one while it lives; the real pass then reads and writes them in LX.
    {
        use ktir_superdsc::emit::lx_plan::{Access, ProbeShares, ProgramProbe};
        use ktir_superdsc::place::{PlaceId, SynthId};
        use ktir_superdsc::placement::{LxProbe, PinDivision};
        // A send reads its collective's operand from HBM, so no operand is a candidate.
        let apart: std::collections::BTreeSet<PlaceId> = declared
            .iter()
            .flatten()
            .filter_map(|&(e, _)| e.tp_consume.map(|c| c.operand))
            .collect();
        // One probe per division a kept value can bind: every program lowered again, each op's
        // tensors with how it touches them, and how it hands each one out to its cores.
        type Probed = (
            Vec<Vec<(PlaceId, Access)>>,
            Vec<(PlaceId, ktir_superdsc::placement::LxShare)>,
        );
        let probe_under = |binds: PinDivision| -> Result<Vec<Vec<Probed>>, SuperDscError> {
            let probe = bundle_layout.clone();
            *probe.lx_probe.borrow_mut() = Some(LxProbe::binding(binds));
            let mut bundles_probed = Vec::new();
            for programs in &declared {
                let mut probe_syms: i64 = 0;
                let mut probe_fp8 =
                    ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default();
                let mut probed = Vec::new();
                for &(e, k) in programs {
                    let logged = probe.lx_probe.borrow().as_ref().map_or(0, |p| p.log.len());
                    let lowered = crate::ktir_superdsc_door::lower::<T>(
                        k,
                        &mut probe_syms,
                        Some(&probe),
                        &mut probe_fp8,
                    )
                    .map_err(|err| {
                        SuperDscError(format!(
                            "{}: probing the bundle's scratchpad plan: {}",
                            e.op_name, err.message
                        ))
                    })?;
                    // Each operand by the identity its spelling was minted for.
                    let shares = probe
                        .lx_probe
                        .borrow()
                        .as_ref()
                        .map(|p| {
                            p.log[logged..]
                                .iter()
                                .filter_map(|t| Some((probe.id_of(&t.tensor)?, t.share.clone())))
                                .collect()
                        })
                        .unwrap_or_default();
                    let ops = lowered
                        .iter()
                        .map(|o| {
                            o.arg_bindings
                                .iter()
                                .filter_map(|a| {
                                    let access = if a.is_input {
                                        Access::Reads
                                    } else {
                                        Access::Writes
                                    };
                                    Some((probe.id_of(&a.buffer)?, access))
                                })
                                .collect()
                        })
                        .collect();
                    probed.push((ops, shares));
                }
                bundles_probed.push(probed);
            }
            Ok(bundles_probed)
        };
        let own = probe_under(PinDivision::Own)?;
        let rows_first = probe_under(PinDivision::RowsFirst)?;
        let bundles_probed: Vec<Vec<ProgramProbe>> = rows_first
            .into_iter()
            .zip(own)
            .map(|(rows_first, own)| {
                rows_first
                    .into_iter()
                    .zip(own)
                    .map(|((ops, rows_first), (_, own))| ProgramProbe {
                        ops,
                        shares: ProbeShares { own, rows_first },
                    })
                    .collect()
            })
            .collect();
        // The bundle's own intermediates and the synthetics the lowering declared — every other
        // tensor (inputs, outputs, weights, KV pages, the window) is no candidate.
        let intermediates: std::collections::BTreeSet<u32> = bundle_layout
            .placements
            .iter()
            .filter(|(_, p)| p.role == ktir_superdsc::placement::SegRole::Intermediate)
            .map(|(&tid, _)| tid)
            .collect();
        ktir_superdsc::emit::lx_plan::plan_bundle(
            &bundles_probed,
            |id| match id {
                PlaceId::Act(tid) if intermediates.contains(&tid) && !apart.contains(&id) => {
                    Some(SynthId::Act(tid))
                }
                PlaceId::Synth { of, role } if !apart.contains(&id) => {
                    Some(SynthId::Synth { of, role })
                }
                _ => None,
            },
            &bundle_layout,
        )
        .declare(&bundle_layout);
    }
    // Device re-tile manifest: each matmul kernel weight (layer 0) + its per-layer
    // copies → a RetileDescriptor built SOLELY from the DeviceTileLayout witness (the
    // SAME source per_core_addr uses for the stride), so the shim's host re-tile and the
    // on-card per-core address cannot diverge. KERNEL layout = [in,out] sticked on out.
    // fp8 W8A8 weights (the graph's fp8 payloads, `SubtileIR::quantized_payloads`) stage 1-byte /
    // 128-elem stick (SEN143_FP8); dense weights stay fp16 2-byte / 64-stick. The shim reads
    // `word_length` from this descriptor to size the H2D re-tile, so an fp8 weight MUST carry the
    // fp8 descriptor or it is staged as 2-byte.
    let fp8_weight_tids: std::collections::HashSet<u32> = ir
        .quantized_payloads()
        .into_iter()
        .map(|t| t.index() as u32)
        .collect();
    for (w_tid, in_k, out_n) in &kernel0 {
        let df = if fp8_weight_tids.contains(w_tid) {
            Df::Fp8
        } else {
            Df::Fp16
        };
        let desc = kernel_retile(*w_tid, *in_k, *out_n, df)?;
        // ⛔⛔⛔ THE THREE WIDTH LAWS, HELD EQUAL AT BAKE (the staging-consistency guard, W29).
        //
        // For every gemm weight the manifest declares — the entry AND each of its per-layer
        // copies — three independent laws must name the SAME device width, and each is computed
        // here from the bake's own data:
        //   1. THE MANIFEST'S: `out_n`, the width this loop declares in the RetileDescriptor
        //      (`DeviceWidth::for_pointwise` over the gemm's output cols, at the collection).
        //   2. THE WORKER'S: `DeviceWidth::for_pointwise` over the weight TENSOR's own cols —
        //      the law `spyre_load.rs`'s N-pad applies to the same source (the wiring's
        //      `[rows, cols]` pair is generated from these shapes). A gemm whose output region
        //      names a different width than the weight tensor it reads (a sliced output, a
        //      manifest/wiring shape desync) stages a buffer the manifest's tile does not
        //      cover — the shim's `prod(device_size)` byte check would fire at LOAD, on the
        //      card, after the build said yes.
        //   3. THE SLOT RESERVATION'S: the bytes this bake placed for the tensor
        //      (`compute_bundle_layout`'s `rows · bump(cols) · word_length`) must COVER
        //      the manifest's `prod(device_size) · word_length` — at least, not exactly:
        //      the reservation pads the weight's innermost stick dim to the DEVICE's
        //      whole-stick footprint (fp8 is a 128-elem stick — the 26b's dense gate/up
        //      at n=2112 = 16.5 sticks reserves 2176 cols), and over-reservation is the
        //      documented safe direction (the retile's staging guard reads the WORKER's
        //      bytes; `lower_subtile_tape_to_superdsc`'s own fp8 K-pad comment). UNDER-
        //      reservation is what aliases — the t35 class the fp8 K-pad rows law fixed
        //      (access 6,127,616 B vs placement 5,947,392 B). The K the manifest contracts
        //      (fp8 weights take `fp8_k_pad`, the same whole-stick law the reservation's rows
        //      take) times the same width. They were held together only by the "every weight
        //      crosses the m=1 util floor" assumption, which the router broke silently: its
        //      slot was reserved at the pointwise floor (512) while the excluded manifest
        //      staged the checkpoint's 128-wide bytes verbatim — over-addressed the slot by
        //      the retile, wrong experts, junk. The check is pure compile-time arithmetic on
        //      the bake's own placements and descriptors; it needs no emulator run (and the
        //      emulator could not witness it — see the gate at the collection above).
        {
            // ⛔ THE DESYNC GUARD — the collection pushes only MatmulTile-consumed
            // primaries, and the map's key set is exactly that same set (the two walks
            // share one gate), so a primary missing from the map is a two-walk
            // disagreement, refused by name. Per-layer copies never reach this refusal:
            // they enter through the `tids` chain below and are never at any node's
            // inputs, so no copy tid can be in the map.
            if !host_pairs.contains_key(w_tid) {
                return Err(SuperDscError(format!(
                    "reroll-superdsc: gemm weight t{w_tid} was collected from a MatmulTile \
                     but the host-pair walk finds no consumer for it — the collection and \
                     the walk disagree, and the host pair law has no region to read"
                )));
            }
            let manifest_bytes = retile_bytes(&desc);
            let mut tids = std::iter::once(*w_tid)
                .chain(per_layer.get(w_tid).into_iter().flatten().copied())
                .collect::<Vec<u32>>();
            tids.sort_unstable();
            tids.dedup();
            for t in tids {
                // The op that reads this weight, by name — the refusal's own provenance.
                let op_name = match ir
                    .nodes
                    .iter()
                    .find(|n| n.inputs.len() > 1 && n.inputs[1].tensor.index() as u32 == t)
                {
                    Some(n) => n.op.name(),
                    None => "gemm",
                };
                // ⭐ THE WORKER'S LAW READS THE HOST PAIR — the union of the matmul
                // consumers' view regions (the same one map the wiring's `tensor_shapes`
                // states) — never the tensor's stated cols: the widen states the pad
                // extent for the placement and the gather while the host stages the
                // region. A per-layer copy has no MatmulTile of its own in the rolled
                // graph, so it deliberately misses the map and keeps its stated pair.
                let worker_w = DeviceWidth::for_pointwise(
                    host_pairs
                        .get(&t)
                        .map(|&(_, cols)| cols)
                        .unwrap_or(ir.tensors[t as usize].cols.len()),
                )
                .get();
                let slot = bundle_layout.placements.get(&t);
                let slot_desc = match slot {
                    Some(p) => format!("{} bytes (expected at least {manifest_bytes})", p.size),
                    None => "NO PLACEMENT".to_string(),
                };
                let refuse = |what: &str| -> SuperDscError {
                    let msg = format!(
                        "reroll-superdsc: gemm weight t{t} of {op_name}: the staging width \
                         laws disagree — {what}. The manifest declares {out_n}, the worker's \
                         N-pad law says {worker_w}, the slot reservation holds {slot_desc}. A \
                         divergence stages a buffer the device tile does not cover (or \
                         under-covers): the router-defect class, wrong elements on the card, \
                         invisible to the emulator. All three laws must be \
                         `DeviceWidth::for_pointwise` over the same logical width, and the \
                         reservation must hold at least prod(device_size)·word_length bytes"
                    );
                    eprintln!("[spyre-gemm-weights] REFUSING TO BAKE: {msg}");
                    SuperDscError(msg)
                };
                if worker_w != *out_n {
                    return Err(refuse(
                        "the gemm's output width and the weight tensor's own cols disagree",
                    ));
                }
                slot_holds(slot, &desc).map_err(refuse)?;
            }
        }
        bundle_layout.kernel_weights.insert(*w_tid, desc.clone());
        if let Some(layers) = per_layer.get(w_tid) {
            for &t in layers {
                bundle_layout.kernel_weights.insert(t, desc.clone());
            }
        }
    }
    // ⭐ A BANK OF KERNEL BLOCKS IS STAGED AS THE DENSE WEIGHT ITS BYTES ARE — rows of `[k, n]`
    // kernel blocks ([`ktir_superdsc::placement::RowOrder::KernelBlock`], the allocation every
    // reader of the bank takes) are the `[k, rows·n]` kernel's tile, and its checkpoint's
    // `[rows·n, k]` weights that kernel's `[out, in]` disk order: the dense weight's re-tile
    // ([`kernel_retile`]) over those extents, read off the allocation, never restated.
    for (tid, row, rows) in bundle_layout.kernel_row_banks()? {
        let block = row.block();
        let (k, n) = (block.rows as u32, rows * block.cols as u32);
        let desc = bank_retile(row, k, n)?;
        slot_holds(bundle_layout.placements.get(&tid), &desc).map_err(|what| {
            SuperDscError(format!(
                "reroll-superdsc: bank t{tid} of `[{k}, {}]` kernel blocks re-tiles as a `[{k}, \
                 {n}]` kernel of {} bytes — {what}",
                block.cols,
                retile_bytes(&desc)
            ))
        })?;
        bundle_layout.kernel_weights.insert(tid, desc);
    }
    let seg3 = SegRole::Intermediate.segment();
    let synth_high = bundle_layout.synth.borrow().high_water();
    if synth_high > bundle_layout.segment_bytes[seg3] {
        bundle_layout.segment_bytes[seg3] = synth_high;
    }
    // ─────────────────────────────────────────────────────────────────────────────────────────
    //  ⭐ THE LAUNCH TABLE — one `(w_bank, w_off, kv_off)` per layer, GENERATED from the
    //  placements and PROVEN against them, so the executor never re-derives an address from a
    //  stride.
    //
    //  The old contract was arithmetic: layer `v` at `(v / layers_per_bank, (v % lpb)·weight_stride)`
    //  and `v·kv_stride`. That formula is only correct while every layer has the SAME geometry —
    //  gemma-4's two attention classes do not (sliding 8×256 KV vs global 1×512, and weight blocks
    //  that differ by class), so the formula would become three formulae (one per class, plus a
    //  class base) that could disagree with the packing that actually happened. The table replaces
    //  all of them: for the launch of (body c, iteration j), the shift is read straight off class
    //  c's own placements, and the guard below holds EVERY per-layer tensor of EVERY class to the
    //  table — strictly stronger than the pairwise stride check it replaces, because it also
    //  validates the bank and the class base, per layer, not per consecutive pair.
    // ─────────────────────────────────────────────────────────────────────────────────────────
    let w_seg = SegRole::Weight.segment();
    let kv_seg = SegRole::Kv.segment();
    // Which body owns a `per_layer` table: its key (the class's layer-0 tid) was collected from
    // that body's own instrs — see `body_representatives`. Only that body's launches shift for it.
    let body_of_tid = |tid: u32| -> Option<usize> {
        body_representatives
            .iter()
            .position(|reps| reps.contains(&tid))
    };
    // ⛔⛔⛔ A PER-LAYER **WEIGHT** OUTSIDE THE STRIDED SEGMENT IS SILENT GARBAGE: a launch shifts
    // only seg{w_seg}'s base, so layer v would read layer 0's copy of this tensor for every layer —
    // fluent output, wrong model. [`spill_weight_tail`] may only move the NON-per-layer tail, and
    // this is what holds it to that.
    //
    // ⛔ KEYED ON THE **ROLE**, NOT THE SEGMENT. A per-layer INTERMEDIATE colored into a spill slot
    // is legitimate and must keep falling through — the `WeightOverflow = 5` attempt refused
    // exactly that case (per-layer intermediate t448 in seg5) and read it as proof no segment was
    // available, when the real defect was taking a COLOR.
    //
    // A per-layer tensor must also not change SEGMENT across its class's layers: the launch shift
    // is one segment-wide byte offset, so a tensor that moved would be read at a wrong address on
    // one side of the move.
    for (t0, tids) in &per_layer {
        if tids.len() < 2 {
            continue;
        }
        let Some(p0) = bundle_layout.placements.get(t0) else {
            continue;
        };
        if p0.segment != w_seg && p0.segment != kv_seg && matches!(p0.role, SegRole::Weight) {
            return Err(SuperDscError(format!(
                "reroll-superdsc: per-layer WEIGHT t{t0} is placed in seg{}, which no launch \
                 shifts — every one of the {} layers would read layer 0's copy. Only NON-per-layer \
                 weights (the final norm, the lm_head / tied embedding) may spill; see \
                 `spill_weight_tail`.",
                p0.segment,
                tids.len(),
            )));
        }
        // Segment stability is required ONLY of the tensors a launch SHIFTS — the weight and KV
        // classes. A per-layer INTERMEDIATE may be colored differently per layer (a seg5 spill
        // slot for one, seg3 for another): intermediates are re-bound per launch from the launch's
        // own placement, so no shift ever crosses the move. Refusing those is what broke the first
        // attempt at this guard — the old pairwise check `continue`d them, and so does this one.
        let shifted =
            (p0.segment == w_seg && matches!(p0.role, SegRole::Weight)) || p0.segment == kv_seg;
        if shifted {
            for t in tids {
                if let Some(p) = bundle_layout.placements.get(t)
                    && p.segment != p0.segment
                {
                    return Err(SuperDscError(format!(
                        "reroll-superdsc: per-layer tensor t{t0} changes segment ({} → {}) across \
                         its class's layers — the launch shift is one segment-wide offset, so one \
                         side of the move would be read at a wrong address",
                        p0.segment, p.segment
                    )));
                }
            }
        }
    }
    // ── GENERATE: for each launch (body c, iter j), the weight shift from ANY of c's per-layer
    //    weight tables. A body with no per-layer weight gets (0, 0) — nothing to shift. The proof
    //    below then holds EVERY weight of the class to the entry, so which table generated it
    //    cannot matter; a class whose tables DISAGREE is refused here with both readings named.
    //
    //    The KV column is the layout's own: each launch block's pools are their own region
    //    (`place_kv_pools`), so the launch names that block's bank and shifts nothing. A body's
    //    banks are read through the tables it OWNS (`body_of_tid`, the weight column's own key),
    //    never by its position.
    use crate::lower_subtile_tape_to_superdsc::KvBank;
    /// What one body's launches hand the KV slot.
    enum BodyKv<'a> {
        /// The banks of the per-layer pool tables this body owns, one per iteration.
        Owns(&'a [KvBank]),
        /// The body owns no per-layer pool: the only pools it can read sit in bank 0.
        OwnsNone,
    }
    let body_kv: Vec<BodyKv<'_>> = (0..bodies.len())
        .map(|b| {
            let mut owned = bundle_layout
                .kv_block_banks
                .iter()
                .filter(|(t0, _)| body_of_tid(**t0) == Some(b));
            let Some((t0, first)) = owned.next() else {
                return Ok(BodyKv::OwnsNone);
            };
            match owned.find(|(_, banks)| *banks != first) {
                Some((t1, _)) => Err(SuperDscError(format!(
                    "reroll-superdsc: body {b} owns pool tables t{t0} and t{t1}, which the layout \
                     placed in different layers' regions — one launch hands the KV slot one \
                     region, so no launch addresses both"
                ))),
                None => Ok(BodyKv::Owns(first)),
            }
        })
        .collect::<Result<_, SuperDscError>>()?;
    let launch_kv: Vec<KvBank> = launches
        .iter()
        .map(|&(body, iter)| match body_kv[body as usize] {
            BodyKv::Owns(banks) => banks.get(iter as usize).copied().ok_or_else(|| {
                SuperDscError(format!(
                    "reroll-superdsc: body {body} launches layer {iter}, but its pool tables \
                     hold {} layer(s)",
                    banks.len()
                ))
            }),
            BodyKv::OwnsNone => Ok(KvBank::BASE),
        })
        .collect::<Result<_, SuperDscError>>()?;
    let mut launch_w: Vec<(u8, u64)> = Vec::with_capacity(total_layers);
    for &(body, iter) in &launches {
        let mut w_entry: Option<(u8, u64)> = None;
        for (t0, tids) in &per_layer {
            if body_of_tid(*t0) != Some(body as usize) {
                continue;
            }
            let (Some(p0), Some(pj)) = (
                bundle_layout.placements.get(t0),
                bundle_layout.placements.get(&tids[iter as usize]),
            ) else {
                continue;
            };
            if p0.segment == w_seg && matches!(p0.role, SegRole::Weight) {
                // ⛔ A SHIFT IS NON-NEGATIVE: the launch hands the slot its bank's base advanced by
                // it, a window that must begin inside the bank's region — a layer seated below its
                // class's layer 0 has no shift (`bank_weight_segment`'s seating law).
                let shift = pj.offset.get().checked_sub(p0.offset.get()).ok_or_else(|| {
                    SuperDscError(format!(
                        "reroll-superdsc: body {body}'s layer {iter} weight t{} sits at bank {} \
                         offset {}, below its class's layer-0 t{t0} at offset {} — a launch \
                         window begins inside its bank, so no non-negative shift addresses it",
                        tids[iter as usize],
                        pj.bank,
                        pj.offset.get(),
                        p0.offset.get()
                    ))
                })?;
                let entry = (pj.bank as u8, shift);
                if let Some(prev) = w_entry
                    && prev != entry
                {
                    return Err(SuperDscError(format!(
                        "reroll-superdsc: body {body}'s per-layer weights DISAGREE about layer \
                         {iter}'s launch shift ({prev:?} vs {entry:?}, generated from t{t0}) — the \
                         packing did not advance the class's weights together, so no one shift \
                         addresses them all"
                    )));
                }
                w_entry = Some(entry);
            }
        }
        launch_w.push(w_entry.unwrap_or((0, 0)));
    }
    // ── PROVE, EVERY TENSOR, EVERY LAYER. The launch addresses
    //    `(bank: L.w_bank, offset: L.w_off + placement(t₀).offset)` — hold each per-layer weight
    //    to the placement its layer actually got. This is the check the generator cannot make:
    //    generation read ONE weight table per launch; this holds ALL of them.
    for (li, &(body, iter)) in launches.iter().enumerate() {
        let (wb, wo) = launch_w[li];
        for (t0, tids) in &per_layer {
            if body_of_tid(*t0) != Some(body as usize) {
                continue;
            }
            let (Some(p0), Some(pj)) = (
                bundle_layout.placements.get(t0),
                bundle_layout.placements.get(&tids[iter as usize]),
            ) else {
                continue;
            };
            if p0.segment == w_seg
                && matches!(p0.role, SegRole::Weight)
                && (pj.bank as u8 != wb || pj.offset.get() != wo.wrapping_add(p0.offset.get()))
            {
                return Err(SuperDscError(format!(
                    "reroll-superdsc: per-layer weight t{tid} (layer {layer} of body {body}, \
                         class-relative {iter}) is placed at bank {bank} offset {off}, but the \
                         launch table addresses it at bank {wb} offset {want} (shift {wo} + \
                         layer-0 offset {base}). Every layer must sit where the launch looks, or \
                         that layer reads another layer's weights.",
                    tid = tids[iter as usize],
                    layer = launch_layer[li],
                    bank = pj.bank,
                    off = pj.offset.get(),
                    want = wo.wrapping_add(p0.offset.get()),
                    wo = wo,
                    base = p0.offset.get(),
                    body = body,
                    iter = iter,
                    wb = wb,
                )));
            }
        }
    }
    // ⛔ AND A BODY READS ONLY PER-LAYER TENSORS IN THE KV SEGMENT. Every layer's launch hands the
    // KV slot that layer's own region, so a tensor in the segment that is not one of a layer's own
    // copies — it sits in bank 0 — is read in another layer's region by every launch but bank 0's.
    // (The prefix and suffix launch on bank 0, so a tensor only they read is read where it sits.)
    if launches.len() > 1 {
        let per_layer_tids: std::collections::HashSet<u32> =
            per_layer.values().flatten().copied().collect();
        let body_reads: std::collections::HashSet<&str> = bodies
            .iter()
            .flat_map(|b| b.ops.iter())
            .flat_map(|e| e.arg_bindings.iter().map(|a| a.buffer.as_str()))
            .collect();
        if let Some(p) = bundle_layout.placements.values().find(|p| {
            p.segment == kv_seg
                && !per_layer_tids.contains(&p.tid)
                && body_reads.contains(ktir_superdsc::place::act_name(p.tid).as_str())
        }) {
            return Err(SuperDscError(format!(
                "reroll-superdsc: a layer's body reads t{}, which is placed in the KV segment \
                 (seg{kv_seg}) but is no layer's own tensor — each of the {} layer launches hands \
                 that segment its own layer's region, so every layer in another bank would read it \
                 elsewhere",
                p.tid,
                launches.len(),
            )));
        }
    }
    // ⛔ AND ONE BANK PER LAUNCH GROUP. A launch is handed ONE base per segment, so a program whose
    // weight operands span two banks cannot be expressed AT ALL — there is no offset that reaches
    // both. `group_weight_banks` was accumulated over the ops as they were emitted, so this is the
    // set of banks each program actually addresses.
    let group_bank = |s: usize, what: &str| -> Result<u32, SuperDscError> {
        let banks = &group_weight_banks[s];
        match banks.len() {
            0 => Ok(0), // reads no weights at all: any bank will do, so bind bank 0
            1 => Ok(*banks.iter().next().expect("len 1")),
            _ => Err(SuperDscError(format!(
                "reroll-superdsc: the {what} program's weights span weight banks {banks:?}, and a \
                 launch has ONE base per segment — no offset reaches both. The non-per-layer weights \
                 (final norm, lm_head / tied embedding) are placed in ONE bank together for exactly \
                 this reason; a weight the {what} reads from another bank would have to be \
                 REPLICATED into every bank that reads it, which `bank_weight_segment` does not do."
            ))),
        }
    };
    let prefix_weight_bank = group_bank(0, "prefix")?;
    let suffix_weight_bank = group_bank(n_groups - 1, "suffix")?;
    // Each BODY'S weight reads must all sit in the bank its OWN launches bind — the launch-table
    // proof above already held its per-layer weights there, so a disagreement here means the body
    // also reads a NON-per-layer weight from another bank: the replication case, refused with its
    // own name rather than as a launch-table mismatch.
    for bi in 0..bodies.len() {
        let launch_bank = launches
            .iter()
            .zip(&launch_w)
            .find(|(l, _)| l.0 as usize == bi)
            .map(|(_, w)| w.0 as u32)
            .unwrap_or(0);
        if group_bank(1 + bi, "body")? != launch_bank {
            return Err(SuperDscError(format!(
                "reroll-superdsc: body {bi}'s program addresses weight bank(s) {:?}, but its \
                 launches bind bank {launch_bank} — a NON-per-layer weight read inside the layer \
                 loop would need replicating into every bank.",
                group_weight_banks[1 + bi],
            )));
        }
    }
    // The suffix's residual input (first suffix node's input[0]) — the executor threads the last
    // launch's hidden_out → suffix_in once after the launch sequence (the body→suffix seam). Same
    // input-ordering convention as a body's hidden_in (rmsnorm input[0] = x = the residual).
    let suffix_in_tid = first_suffix_node
        .and_then(|nid| ir.nodes[nid as usize].inputs.first())
        .map(|r| r.tensor.index() as u32)
        .unwrap_or(u32::MAX);
    // ── DISCOVERY dump (SCRATCHY_SUPERDSC_SEGDUMP) ── which segment/tensor drives the
    //    footprint. Emit runs at cargo-build (AoT bake), so this lands in the build log.
    if std::env::var_os("SCRATCHY_SUPERDSC_SEGDUMP").is_some() {
        let sb = &bundle_layout.segment_bytes;
        let tot: u64 = sb.iter().sum();
        eprintln!(
            "[SEGDUMP] layers={total_layers} total={:.3}GB segs(GB)=[{}]",
            tot as f64 / 1e9,
            sb.iter()
                .map(|b| format!("{:.3}", *b as f64 / 1e9))
                .collect::<Vec<_>>()
                .join(", "),
        );
        let mut pls: Vec<(&u32, &TensorPlacement)> = bundle_layout.placements.iter().collect();
        pls.sort_by_key(|(_, p)| std::cmp::Reverse(p.size));
        for (tid, p) in pls.into_iter().take(15) {
            eprintln!(
                "[SEGDUMP]   t{tid} seg{} role={:?} size={:.4}GB ({} B)",
                p.segment,
                p.role,
                p.size as f64 / 1e9,
                p.size,
            );
        }
        let syn = bundle_layout.synth.borrow();
        let mut szs: Vec<(&str, u64)> = syn.iter().map(|(name, _, size)| (name, size)).collect();
        szs.sort_by_key(|(_, s)| std::cmp::Reverse(*s));
        for (name, s) in szs.into_iter().take(10) {
            eprintln!(
                "[SEGDUMP]   synth {name} size={:.4}GB ({} B)",
                s as f64 / 1e9,
                s
            );
        }
    }
    let kv_request_stride = bundle_layout.kv_request_stride_bytes;
    let kv_pools = crate::lower_subtile_tape_to_superdsc::kv_pools(ir)?;
    Ok(RolledSuperDsc {
        prefix,
        bodies,
        suffix,
        layout: bundle_layout,
        per_layer,
        per_layer_ext,
        kv_pools,
        launches,
        launch_w,
        launch_kv,
        prefix_weight_bank,
        suffix_weight_bank,
        kv_request_stride,
        suffix_in_tid,
    })
}

#[cfg(test)]
mod scalar_mul_weight_fold_tests {
    use super::*;
    use scratchy_subtile::extent::Dims;
    use scratchy_subtile::lower::GemmWeight;
    use scratchy_subtile::subtile_ir::{Region, TensorId, TensorRegion, TensorShape};

    /// An `n` by `k` weight at the scheme Spyre's fp8 gemm row computes.
    pub(super) fn fp8_weight(n: u32, k: u32) -> GemmWeight {
        let scheme = scratchy_triton_splice::E4M3_PER_CHANNEL_ROW
            .only()
            .expect("one scheme");
        GemmWeight::mint(scheme, n, k).expect("a per-row scale tiles any weight")
    }

    /// granite's residual shape and its refusals, as one fixture with switches: t0 = x
    /// (activation source), t1 = W (weight source), t2 = the matmul's whole output, t3 = the
    /// ScalarMul's output, t4 = W2 (the consumer's OWN weight), t5 = the consumer's output,
    /// t6 = spare. `tied_weight` adds a second reader of W (the tied-table refusal),
    /// `shared_product` adds a second reader of t2 (the unscaled-product refusal), `sliced`
    /// makes the ScalarMul read a column slice of t2, and `as_result` makes t3 the graph result.
    ///
    /// Every caller pins an UP-multiplier: the f16 floor gate refuses a down-scale outright, so
    /// an emptiness observed at `|s| >= 1` is the switch's own refusal, never the gate's.
    fn graph(
        scale: f32,
        tied_weight: bool,
        shared_product: bool,
        sliced: bool,
        as_result: bool,
    ) -> SubtileIR {
        let tensors = vec![
            TensorShape::lit(1, 8),  // t0 = x
            TensorShape::lit(8, 16), // t1 = W
            TensorShape::lit(1, 16), // t2 = x·W
            TensorShape::lit(1, 16), // t3 = (x·W)·s
            TensorShape::lit(16, 4), // t4 = W2 (the consumer's own weight)
            TensorShape::lit(1, 4),  // t5 = the consumer's output
            TensorShape::lit(1, 16), // t6 = spare
        ];
        let whole = |t: usize| TensorRegion {
            tensor: TensorId::from_index(t),
            region: tensors[t].whole(),
        };
        let mut nodes = vec![
            SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile {
                    n: 16,
                    weight: GemmWeight::DENSE,
                },
                inputs: vec![whole(0), whole(1)],
                output: whole(2),
            },
            SubtileNode {
                id: SubtileId::from_index(1),
                op: SubOp::ScalarMul { scale },
                inputs: vec![if sliced {
                    TensorRegion {
                        tensor: TensorId::from_index(2),
                        region: Region {
                            rows: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(1)),
                            cols: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(8)),
                        },
                    }
                } else {
                    whole(2)
                }],
                output: whole(3),
            },
        ];
        // The consumer every fold needs: a reader of the SCALED product over its OWN weight, so
        // the base fixture reads W exactly once (the producer).
        nodes.push(SubtileNode {
            id: SubtileId::from_index(2),
            op: SubOp::MatmulTile {
                n: 4,
                weight: GemmWeight::DENSE,
            },
            inputs: vec![whole(3), whole(4)],
            output: whole(5),
        });
        if tied_weight {
            // A second reader of W — the tied lm_head/embedding shape: one weight, two matmuls.
            nodes.push(SubtileNode {
                id: SubtileId::from_index(3),
                op: SubOp::MatmulTile {
                    n: 16,
                    weight: GemmWeight::DENSE,
                },
                inputs: vec![whole(0), whole(1)],
                output: whole(6),
            });
        }
        if shared_product {
            // A second reader of the UNSCALED product t2 beside the ScalarMul — reading a
            // SLICE, so this reader is not itself a fold candidate and the refusal under test
            // is the ORIGINAL node's alone.
            nodes.insert(
                1,
                SubtileNode {
                    id: SubtileId::from_index(4),
                    op: SubOp::ScalarMul { scale: 2.0 },
                    inputs: vec![TensorRegion {
                        tensor: TensorId::from_index(2),
                        region: Region {
                            rows: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(1)),
                            cols: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(8)),
                        },
                    }],
                    output: whole(6),
                },
            );
        }
        SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 3,
            nodes,
            result: TensorId::from_index(if as_result { 3 } else { 5 }),
            // Hand-authored fixture: there is no source op list to be the provenance of.
            op_output: Vec::new(),
        }
    }

    /// The fold fires on granite's residual shape, naming the matmul's LAST input — at an
    /// UP-multiplier, the one class the f16 floor gate permits (`|s| >= 1` can only move a
    /// staged value away from the subnormal floor; the down-scale side is pinned in
    /// `lower_subtile_tape_to_superdsc`'s refusal test).
    #[test]
    fn the_residual_multiplier_folds_into_the_matmul_weight() {
        let ir = graph(2.0, false, false, false, false);
        let folds = scalar_mul_weight_folds(&ir);
        assert_eq!(
            folds,
            vec![(SubtileId::from_index(1), 1, 2.0f32)],
            "the ScalarMul folds into W (t1), the producer's last input"
        );
    }

    /// The tied lm_head/embedding table is granite's own refusal: a weight another node reads
    /// cannot absorb a per-consumer scale.
    #[test]
    fn a_weight_another_node_reads_refuses_the_fold() {
        let ir = graph(2.0, true, false, false, false);
        assert!(
            scalar_mul_weight_folds(&ir).is_empty(),
            "a shared weight must keep its ScalarMul as an op"
        );
    }

    /// A second reader of the matmul's output needs the UNSCALED product.
    #[test]
    fn a_product_another_node_reads_refuses_the_fold() {
        let ir = graph(2.0, false, true, false, false);
        assert!(
            scalar_mul_weight_folds(&ir).is_empty(),
            "a shared product must keep its ScalarMul as an op"
        );
    }

    /// A sliced read scales rows the fold would not.
    #[test]
    fn a_sliced_read_refuses_the_fold() {
        let ir = graph(2.0, false, false, true, false);
        assert!(
            scalar_mul_weight_folds(&ir).is_empty(),
            "a sliced read must keep its ScalarMul as an op"
        );
    }

    /// The logits ScalarMul is the splice's own lm-head-tail fold, and the result's Logits
    /// placement is the worker's readback window — not this fold's to redirect.
    #[test]
    fn the_graph_result_refuses_the_fold() {
        let ir = graph(2.0, false, false, false, true);
        assert!(
            scalar_mul_weight_folds(&ir).is_empty(),
            "the result ScalarMul belongs to the splice's lm-head-tail fold"
        );
    }

    /// The fp8 W8A8 shape folds into the `ws` dequant row — the scale rides the row that is
    /// already per-column, so the quantized payload is untouched (exact algebra, no requantize)
    /// — at an UP-multiplier, the f16 floor gate's permitted class.
    #[test]
    fn the_fp8_w8a8_multiplier_folds_into_the_dequant_row() {
        let tensors = vec![
            TensorShape::lit(1, 8),  // t0 = qA
            TensorShape::lit(8, 16), // t1 = qW (fp8 payload)
            TensorShape::lit(1, 16), // t2 = ws (the dequant row)
            TensorShape::lit(1, 16), // t3 = (qA·qW)·a·ws
            TensorShape::lit(1, 16), // t4 = scaled
            TensorShape::lit(16, 4), // t5 = the consumer's own dense weight
            TensorShape::lit(1, 4),  // t6 = consumer output
        ];
        let whole = |t: usize| TensorRegion {
            tensor: TensorId::from_index(t),
            region: tensors[t].whole(),
        };
        let nodes = vec![
            SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile {
                    n: 16,
                    weight: fp8_weight(16, 8),
                },
                inputs: vec![whole(0), whole(1), whole(2)],
                output: whole(3),
            },
            SubtileNode {
                id: SubtileId::from_index(1),
                op: SubOp::ScalarMul { scale: 2.0 },
                inputs: vec![whole(3)],
                output: whole(4),
            },
            SubtileNode {
                id: SubtileId::from_index(2),
                op: SubOp::MatmulTile {
                    n: 4,
                    weight: GemmWeight::DENSE,
                },
                inputs: vec![whole(4), whole(5)],
                output: whole(6),
            },
        ];
        let ir: SubtileIR = SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 3,
            nodes,
            result: TensorId::from_index(6),
            op_output: Vec::new(),
        };
        assert_eq!(
            scalar_mul_weight_folds(&ir),
            vec![(SubtileId::from_index(1), 2, 2.0f32)],
            "the fp8 fold targets the ws dequant row (t2), never the quantized payload (t1)"
        );
    }
}

#[cfg(test)]
mod attn_scale_weight_fold_tests {
    use super::*;
    use scratchy_subtile::extent::Dims;
    use scratchy_subtile::lower::{GemmWeight, InputRef, LoweringInput, OpDesc};

    /// granite's decode attention chain and its refusals, as one fixture with switches, built
    /// through `lower_region` — the ONLY construction that can mint the Tiled stage's
    /// `KvCacheLayout`/`KvCacheProducer`/`SoftmaxStateId` witnesses, and the SAME one the macro's
    /// KTIR path builds the real graph with (`fuse_silu_mul` + `lower_region`; the head-tiling
    /// rewrites are other targets' passes and never run here, so the ropes and the attention are
    /// WHOLE ops — the shape the recognizer's whole-region matches are pinned to).
    ///
    /// The chain under test is `matmul → rope → attention` on both live sides, exactly as
    /// `to_wavefront` lowers `rope_append(q, k, v, …)`: `x·W_q → rope_rotate`, `x·W_k →
    /// rope_append` (writing the paged cache), `AttnDecode(q_rot, prefix_k, prefix_v, k_rot, v)`
    /// with v aliased through un-roped. Geometry (2 query heads, 1 kv head, head_dim 8) fixes
    /// q_width 16 and kv_width 8, so W_q is `[8,16]` and W_k `[8,8]`.
    ///
    /// `q_unroped` / `k_unroped` point the attention at the RAW projection product on that side
    /// (a non-rope producer); `shared_w_q` adds a second matmul over W_q (the fused-QKV table
    /// shape); `shared_q_product` adds a second consumer of the q projection's product; and
    /// `shared_roped_q` adds a second consumer of the roped q. The extra consumers read over
    /// their OWN weight (a third source, `W3`), so they are never fold candidates themselves and
    /// each refusal under test is the fold's alone.
    ///
    /// Every caller pins a scale whose `√scale` clears the f16 floor gate (`|s| >= 1` — an
    /// UP-multiplier on the projection weights), so an emptiness observed here is the switch's
    /// own refusal, never the gate's; granite's real 1/64 is pinned on the refusal side in
    /// `lower_subtile_tape_to_superdsc` and the models crate.
    fn attn_graph(
        scale: f32,
        q_unroped: bool,
        k_unroped: bool,
        shared_w_q: bool,
        shared_q_product: bool,
        shared_roped_q: bool,
    ) -> SubtileIR {
        // granite's own geometry as the facts' `Attention` (uniform classes, 2 query heads
        // over 1 kv head at head_dim 8), scaled down: the fold reads only the facts' scale,
        // so the geometry is inert — it just has to exist.
        let attention = scratchy_subtile::fixtures::attention_at(2, 1, 8, scale);
        let hd = scratchy_ir::model_facts::HeadDim::new(8);
        let shape =
            |rows: u32, cols: u32| scratchy_subtile::subtile_ir::SourceShape::lit(rows, cols);
        let sources = vec![
            shape(1, 8),  // 0: x (hidden 8)
            shape(8, 16), // 1: W_q [K=q_width rows? no — row-major [K, N] = [8, 16]]
            shape(8, 8),  // 2: W_k [8, kv_width]
            shape(1, 8),  // 3: v (the V projection's output, un-roped)
            shape(32, 8), // 4: prefix_k cache
            shape(32, 8), // 5: prefix_v cache
            shape(1, 16), // 6: cos
            shape(1, 16), // 7: sin
            shape(16, 4), // 8: W3 (the refusal readers' own weight)
        ];
        let q_ref = if q_unroped {
            InputRef::Op(0)
        } else {
            InputRef::Op(1)
        };
        let k_ref = if k_unroped {
            InputRef::Op(2)
        } else {
            InputRef::Op(3)
        };
        let mut ops = vec![
            // 0: q = x · W_q
            OpDesc::literal(
                SubOp::MatmulTile {
                    n: 16,
                    weight: GemmWeight::DENSE,
                },
                1,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            ),
            // 1: q_rot = rope_rotate(q, cos, sin)
            OpDesc::literal(
                SubOp::rope_rotate(hd),
                1,
                vec![InputRef::Op(0), InputRef::Ext(6), InputRef::Ext(7)],
            ),
            // 2: k = x · W_k
            OpDesc::literal(
                SubOp::MatmulTile {
                    n: 8,
                    weight: GemmWeight::DENSE,
                },
                1,
                vec![InputRef::Ext(0), InputRef::Ext(2)],
            ),
            // 3: k_rot = rope_append(k, cos, sin, v, prefix_k, prefix_v) — writing the paged cache
            OpDesc::literal(
                SubOp::rope_append(
                    attention,
                    scratchy_subtile::subtile_ir::RopeClass::Base,
                    0,
                    scratchy_subtile::subtile_ir::AttnMask::Causal,
                    scratchy_subtile::subtile_ir::RopeFormTag::NeoX,
                ),
                1,
                vec![
                    InputRef::Op(2),
                    InputRef::Ext(6),
                    InputRef::Ext(7),
                    InputRef::Ext(3),
                    InputRef::Ext(4),
                    InputRef::Ext(5),
                ],
            ),
            // 4: attn = AttnDecode(q_rot, prefix_k, prefix_v, k_rot, v)
            OpDesc::literal(
                SubOp::attn_decode(
                    attention,
                    33,
                    scratchy_subtile::subtile_ir::AttnMask::Causal,
                ),
                1,
                vec![
                    q_ref,
                    InputRef::Ext(4),
                    InputRef::Ext(5),
                    k_ref,
                    InputRef::Ext(3),
                ],
            ),
        ];
        if shared_w_q {
            // A second matmul over W_q — the fused-QKV table: one projection weight, two matmuls.
            ops.push(OpDesc::literal(
                SubOp::MatmulTile {
                    n: 16,
                    weight: GemmWeight::DENSE,
                },
                1,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            ));
        }
        if shared_q_product {
            // A second consumer of the UNSCALED q product — over its own weight, so it is not
            // itself a fold candidate.
            ops.push(OpDesc::literal(
                SubOp::MatmulTile {
                    n: 4,
                    weight: GemmWeight::DENSE,
                },
                1,
                vec![InputRef::Op(0), InputRef::Ext(8)],
            ));
        }
        if shared_roped_q {
            // A second consumer of the ROPED q — what the fold would hand pre-scaled bytes.
            ops.push(OpDesc::literal(
                SubOp::MatmulTile {
                    n: 4,
                    weight: GemmWeight::DENSE,
                },
                1,
                vec![InputRef::Op(1), InputRef::Ext(8)],
            ));
        }
        let input = LoweringInput {
            dims: Dims::default(),
            sources,
            ops,
            result: 4,
            exported: None,
        };
        let nb = std::num::NonZeroU32::new(8192).expect("8192 != 0");
        scratchy_subtile::subtile_ir::lower_region(&input, nb)
    }

    /// The fold fires on granite's chain, naming BOTH projection weights at `√scale` — the query's
    /// and the key's, one entry each, so the runtime list holds two multiplies at load and the
    /// node's own scale is rewritten to 1.0 where it is lowered. The scale is an UP-multiplier
    /// (√4.0 = 2.0): the one class the f16 floor gate permits.
    #[test]
    fn the_attention_scale_folds_into_both_projection_weights() {
        let ir = attn_graph(4.0, false, false, false, false, false);
        assert_eq!(
            attn_scale_weight_folds(&ir),
            vec![(SubtileId::from_index(4), 1, 2, 2.0f32)],
            "the fold names W_q (source 1) and W_k (source 2), each at √scale"
        );
        assert_eq!(
            weight_scale_folds(&ir),
            vec![
                (SubtileId::from_index(4), 1, 2.0f32),
                (SubtileId::from_index(4), 2, 2.0f32),
            ],
            "the union list the runtime applies carries one (tid, multiplier) pair per side"
        );
    }

    /// The fp8 W8A8 shape folds into the `ws` dequant rows — the SAME slot law the ScalarMul fold
    /// uses, which is the whole point: the scale rides the row that is already per-column, so the
    /// quantized payloads are untouched (exact algebra, no requantize). granite's fp8 preset
    /// quantizes every projection, so both sides take it — at an UP-multiplier (√4.0 = 2.0), the
    /// f16 floor gate's permitted class.
    #[test]
    fn the_fp8_attention_folds_into_the_dequant_rows() {
        let shape =
            |rows: u32, cols: u32| scratchy_subtile::subtile_ir::SourceShape::lit(rows, cols);
        let attention = scratchy_subtile::fixtures::attention_at(2, 1, 8, 4.0);
        let hd = scratchy_ir::model_facts::HeadDim::new(8);
        let input = LoweringInput {
            dims: Dims::default(),
            sources: vec![
                shape(1, 8),  // 0: x
                shape(8, 16), // 1: qW_q — the fp8 PAYLOAD
                shape(16, 1), // 2: ws_q — the dequant row
                shape(8, 8),  // 3: qW_k — the fp8 PAYLOAD
                shape(8, 1),  // 4: ws_k — the dequant row
                shape(1, 8),  // 5: v
                shape(32, 8), // 6: prefix_k cache
                shape(32, 8), // 7: prefix_v cache
                shape(1, 16), // 8: cos
                shape(1, 16), // 9: sin
            ],
            ops: vec![
                OpDesc::literal(
                    SubOp::MatmulTile {
                        n: 16,
                        weight: super::scalar_mul_weight_fold_tests::fp8_weight(16, 8),
                    },
                    1,
                    vec![InputRef::Ext(0), InputRef::Ext(1), InputRef::Ext(2)],
                ),
                OpDesc::literal(
                    SubOp::rope_rotate(hd),
                    1,
                    vec![InputRef::Op(0), InputRef::Ext(8), InputRef::Ext(9)],
                ),
                OpDesc::literal(
                    SubOp::MatmulTile {
                        n: 8,
                        weight: super::scalar_mul_weight_fold_tests::fp8_weight(8, 8),
                    },
                    1,
                    vec![InputRef::Ext(0), InputRef::Ext(3), InputRef::Ext(4)],
                ),
                OpDesc::literal(
                    SubOp::rope_append(
                        attention,
                        scratchy_subtile::subtile_ir::RopeClass::Base,
                        0,
                        scratchy_subtile::subtile_ir::AttnMask::Causal,
                        scratchy_subtile::subtile_ir::RopeFormTag::NeoX,
                    ),
                    1,
                    vec![
                        InputRef::Op(2),
                        InputRef::Ext(8),
                        InputRef::Ext(9),
                        InputRef::Ext(5),
                        InputRef::Ext(6),
                        InputRef::Ext(7),
                    ],
                ),
                OpDesc::literal(
                    SubOp::attn_decode(
                        attention,
                        33,
                        scratchy_subtile::subtile_ir::AttnMask::Causal,
                    ),
                    1,
                    vec![
                        InputRef::Op(1),
                        InputRef::Ext(6),
                        InputRef::Ext(7),
                        InputRef::Op(3),
                        InputRef::Ext(5),
                    ],
                ),
            ],
            result: 4,
            exported: None,
        };
        let nb = std::num::NonZeroU32::new(8192).expect("8192 != 0");
        let ir = scratchy_subtile::subtile_ir::lower_region(&input, nb);
        assert_eq!(
            attn_scale_weight_folds(&ir),
            vec![(SubtileId::from_index(4), 2, 4, 2.0f32)],
            "the fp8 fold targets the ws dequant rows (sources 2 and 4), never the quantized \
             payloads (1 and 3)"
        );
    }

    /// A query that skipped its rope has a MATMUL for a producer — the walk is granite's
    /// `matmul → rope → attention` chain, stated as a shape, and a non-rope producer is not it.
    #[test]
    fn an_unroped_query_refuses_the_fold() {
        let ir = attn_graph(4.0, true, false, false, false, false);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a non-rope producer of q must keep its multiplies as ops"
        );
    }

    /// The mirror refusal on the key side: the fold needs BOTH chains clean, never a half-fold —
    /// scaling only W_q would leave the scores at `q·kᵀ·(s/√s)`.
    #[test]
    fn an_unroped_key_refuses_the_whole_fold() {
        let ir = attn_graph(4.0, false, true, false, false, false);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a non-rope producer of new_k must refuse the whole fold, not fold W_q alone"
        );
    }

    /// A shared projection table is the fused-QKV shape: one weight, two matmuls, and a
    /// per-consumer scale cannot ride it.
    #[test]
    fn a_shared_projection_table_refuses_the_fold() {
        let ir = attn_graph(4.0, false, false, true, false, false);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a weight another matmul reads must keep its multiplies as ops"
        );
    }

    /// A second reader of the projection's product needs the UNSCALED product.
    #[test]
    fn a_second_reader_of_the_projection_product_refuses_the_fold() {
        let ir = attn_graph(4.0, false, false, false, true, false);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a shared projection product must keep its multiplies as ops"
        );
    }

    /// A second reader of the roped query needs the UNSCALED rotation — the fold changes that
    /// tensor's value, which is its whole point.
    #[test]
    fn a_second_reader_of_the_roped_query_refuses_the_fold() {
        let ir = attn_graph(4.0, false, false, false, false, true);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a shared roped query must keep its multiplies as ops"
        );
    }

    /// `scale == 1.0` has nothing to fold — and it is also the value a folded node carries
    /// afterward, which is what makes the recognition idempotent.
    #[test]
    fn a_scale_of_one_folds_nothing() {
        let ir = attn_graph(1.0, false, false, false, false, false);
        assert!(
            attn_scale_weight_folds(&ir).is_empty(),
            "a scale of 1.0 multiplies nothing and must fold nothing"
        );
    }
}
