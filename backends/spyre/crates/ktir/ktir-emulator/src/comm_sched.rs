// Copyright 2025 The Torch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License").
//
//! Cross-core communication scheduler — port of
//! `GridExecutor.execute_with_communication` + `CoreExecutionStack` from
//! `ktir_emulator/grid.py`, and the ring all-reduce from `ktir_emulator/ops/comm_ops.py`.
//!
//! This is the one genuine redesign in the port. Python models a blocked core
//! as a generator that `yield`s `RecvRequest`; the scheduler parks it and
//! resumes via `gen.send(tile)`. Rust has no generators, so each core is an
//! explicit resumable [`CoreRunner`] state machine: it runs straight-line ops
//! via [`crate::interpreter::execute_op`] until it hits a **comm op**, which is
//! driven through the locked [`CommOp`]/[`CommStep`] protocol (comm.rs). Sends
//! go through `CoreContext::send_to` (drained into a message buffer after each
//! step); a recv parks the core until the matching tile is delivered. Per the
//! spec, comm only happens at the top level, so nested regions stay synchronous.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::rc::Rc;

use crate::affine::AffineSet;
use crate::attrkey::AttrKey;
use crate::comm::{CommOp, CommStep, RecvRequest};
use crate::context::CoreContext;
use crate::dialects::Dispatch;
use crate::env::{ConvertModel, ExecutionEnv, GridExecutor};
use crate::interpreter::execute_op;
use crate::ir::{Attr, Operation, Ssa, TileFuture, Value};
use crate::irtype::IrType;
use crate::memory::SpyreMemoryHierarchy;
use crate::opkind::OpKind;
use crate::tile::Tile;

// ---------------------------------------------------------------------------
// Per-function derived-plan cache.
//
// The LX-liveness map (`compute_dies_at`) and — under Metal — the matmul-loop
// schedule (`matmul_loop_schedule`) and map-window fusion plan
// (`map_fusion_plan`) are PURE functions of a function's `ops` (the fusion plan
// also of the run's widen model, which its key carries): nothing about them
// changes between forward passes. But the resident decode loop re-derives
// all three on EVERY pass (and every segment), and the flamegraph shows that
// re-derivation — window analysis + MSL codegen + liveness walks — dominating
// CPU time while the GPU sits idle. We memoize each by a structural fingerprint
// of `ops`, so a repeated pass over the same program pays a single cheap hash
// instead of the full analysis. (The compiled Metal pipeline was already cached
// separately, keyed by MSL source, in `metal::cached_dispatch`.)
// ---------------------------------------------------------------------------

/// Hash EVERY field the plans depend on — op_type, result, operands,
/// result_type, attributes, and nested regions — recursively. A collision would
/// require two functions with structurally identical IR (down to attribute
/// payloads), in which case reusing the plan is correct anyway; an accidental
/// 64-bit clash across the handful of distinct functions in a session is
/// negligible. Attributes are an unordered map, so they're folded with XOR.
fn hash_ops(ops: &[Operation], h: &mut std::collections::hash_map::DefaultHasher) {
    use std::hash::{Hash, Hasher};
    ops.len().hash(h);
    for op in ops {
        op.op_type.hash(h);
        op.result.hash(h);
        op.operands.hash(h);
        hash_rtype(&op.result_type, h);
        let mut attr_acc: u64 = 0;
        for (k, v) in op.attributes {
            let mut e = std::collections::hash_map::DefaultHasher::new();
            k.hash(&mut e);
            hash_attr(v, &mut e);
            attr_acc ^= e.finish();
        }
        attr_acc.hash(h);
        for r in op.regions {
            hash_ops(r, h);
        }
    }
}

/// A result type is a shape plus an element type; both are hashed structurally.
fn hash_rtype(t: &Option<IrType<'_>>, h: &mut std::collections::hash_map::DefaultHasher) {
    use std::hash::Hash;
    match t {
        None => 0u8.hash(h),
        Some(t) => {
            std::mem::discriminant(t).hash(h);
            t.dims().hash(h);
            t.elem().map(|e| e as u8).hash(h);
        }
    }
}

fn hash_attr(a: &Attr, h: &mut std::collections::hash_map::DefaultHasher) {
    use std::hash::Hash;
    std::mem::discriminant(a).hash(h);
    match a {
        Attr::Int(x) => x.hash(h),
        Attr::IntList(x) => x.hash(h),
        Attr::Float(x) => x.to_bits().hash(h),
        Attr::FloatList(x) => x.iter().for_each(|f| f.to_bits().hash(h)),
        Attr::Str(x) => x.hash(h),
        Attr::StrList(x) => x.hash(h),
        Attr::Bool(x) => x.hash(h),
        Attr::Op(x) => x.hash(h),
        Attr::Ssas(x) => x.hash(h),
        // Rare, non-hot attrs (ktdp views / affine maps): Debug is exact and cheap
        // at this frequency.
        Attr::Dtype(x) => format!("{x:?}").hash(h),
        Attr::AffineMap(x) => format!("{x:?}").hash(h),
        Attr::AffineMapList(x) => format!("{x:?}").hash(h),
        Attr::AffineSet(x) => format!("{x:?}").hash(h),
    }
}

/// Structural fingerprint of a function's ops — the key into the per-segment
/// plan caches. Exposed so the resident executor can precompute it once per
/// segment (its segments are stable for its lifetime) instead of paying the
/// deep ops-tree hash on every forward pass.
pub(crate) fn plan_key(ops: &[Operation]) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_ops(ops, &mut h);
    h.finish()
}

thread_local! {
    static DIES_AT_CACHE: std::cell::RefCell<HashMap<u64, Rc<Vec<Vec<Ssa>>>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Count every operand use across all ops and nested regions — the Rust port of
/// Python's `KTIRParser._build_use_counts`. Drives consume-on-last-use (#134): a
/// value with count 1 is freed at its single use. Counts `op.operands`, recursing
/// into regions; values named by attributes are intentionally NOT counted,
/// matching Python.
fn build_use_counts(ops: &[Operation]) -> std::collections::HashMap<Ssa, usize> {
    fn walk(ops: &[Operation], counts: &mut std::collections::HashMap<Ssa, usize>) {
        for op in ops {
            for &v in op.operands {
                *counts.entry(v).or_insert(0) += 1;
            }
            for region in op.regions {
                walk(region, counts);
            }
        }
    }
    let mut counts = std::collections::HashMap::new();
    walk(ops, &mut counts);
    counts
}

/// Memoized [`compute_dies_at`] keyed by `key` ([`plan_key`]). The dead values are
/// already identities — the analysis used to hand back NAMES that then had to be
/// interned before the reclaim could index a slot — so the liveness reclaim runs
/// `forget` per dead value with no lookup at all.
fn cached_dies_at(ops: &[Operation], key: u64) -> Rc<Vec<Vec<Ssa>>> {
    DIES_AT_CACHE.with(|c| {
        if let Some(v) = c.borrow().get(&key) {
            return Rc::clone(v);
        }
        let v = Rc::new(compute_dies_at(ops));
        c.borrow_mut().insert(key, Rc::clone(&v));
        v
    })
}

#[cfg(metal)]
type MapPlan = (
    HashMap<usize, crate::metal::MapRegionKernel>,
    std::collections::HashSet<usize>,
);

thread_local! {
    static MATMUL_SCHED_CACHE: std::cell::RefCell<
        HashMap<u64, Rc<HashMap<Ssa, crate::metal::MatmulLoopInfo>>>,
    > = std::cell::RefCell::new(HashMap::new());
}

#[cfg(metal)]
thread_local! {
    static MAP_PLAN_CACHE: std::cell::RefCell<HashMap<(u64, ConvertModel), Rc<MapPlan>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Memoized [`crate::metal::matmul_loop_schedule`] keyed by `key` ([`plan_key`]).
/// Built on EVERY target: the recognizer is target-neutral, and the non-Metal
/// build reconstructs each recognized loop on the CPU (`blas`) — see
/// [`crate::metal::run_matmul_loop`].
fn cached_matmul_schedule(
    ops: &[Operation<'static>],
    key: u64,
) -> Rc<HashMap<Ssa, crate::metal::MatmulLoopInfo>> {
    MATMUL_SCHED_CACHE.with(|c| {
        if let Some(v) = c.borrow().get(&key) {
            return Rc::clone(v);
        }
        let v = Rc::new(crate::metal::matmul_loop_schedule(ops));
        c.borrow_mut().insert(key, Rc::clone(&v));
        v
    })
}

/// Memoized [`crate::metal::map_fusion_plan`] keyed by `key` ([`plan_key`]) AND
/// the run's widen model: a plan's kernels widen as the interpreter does under
/// that model (the card's lane-permuted `dl16tofp32` or the IEEE relabel), so the
/// same ops run IEEE and run as a card segment are two plans, never one.
#[cfg(metal)]
fn cached_map_fusion_plan(
    ops: &[Operation<'static>],
    key: u64,
    model: ConvertModel,
) -> Rc<MapPlan> {
    MAP_PLAN_CACHE.with(|c| {
        if let Some(v) = c.borrow().get(&(key, model)) {
            return Rc::clone(v);
        }
        let v = Rc::new(crate::metal::map_fusion_plan(ops, model));
        c.borrow_mut().insert((key, model), Rc::clone(&v));
        v
    })
}

/// True if `op_type` is a cross-core comm op (driven by the scheduler rather
/// than the normal handler table). Keyed registry analogue.
pub fn is_comm_op(op_type: OpKind) -> bool {
    matches!(op_type, OpKind::KtdpReduce | OpKind::KtdpInterTileReduce)
}

/// Construct the [`CommOp`] state machine for a comm op, reading its operands
/// from `ctx`. Mirrors `ktdp__reduce` (operands `[tile, core_group]`).
fn make_comm_op(
    op: &Operation<'static>,
    ctx: &CoreContext,
    env: &ExecutionEnv,
) -> Result<Box<dyn CommOp>, String> {
    match op.op_type {
        OpKind::KtdpReduce => {
            let tile = match ctx.get_value(op.operands[0])? {
                Value::Tile(t) => t.clone(),
                other => {
                    return Err(format!(
                        "ktdp.reduce: operand 0 must be a Tile, got {other:?}"
                    ));
                }
            };
            let core_group = read_core_group(ctx.get_value(op.operands[1])?)?;
            Ok(Box::new(RingReduce::new(tile, core_group)))
        }
        OpKind::KtdpInterTileReduce => {
            Ok(Box::new(InterTileReduce::new(op, ctx, env.grid.num_cores)?))
        }
        other => Err(format!("not a comm op: {other:?}")),
    }
}

/// A core group is a tuple/list of core ids. Accepts `Value::Tuple` of
/// `Index`/int scalars.
fn read_core_group(v: &Value) -> Result<Vec<usize>, String> {
    let items = match v {
        Value::Tuple(items) => items,
        other => {
            return Err(format!(
                "ktdp.reduce: core_group must be a tuple, got {other:?}"
            ));
        }
    };
    items
        .iter()
        .map(|it| match it {
            Value::Index(i) => Ok(*i as usize),
            Value::Scalar(s) => s
                .as_i64()
                .map(|i| i as usize)
                .ok_or_else(|| "ktdp.reduce: core_group element not an int".to_string()),
            other => Err(format!("ktdp.reduce: bad core_group element {other:?}")),
        })
        .collect()
}

/// Ring all-reduce (sum) — one core's view. Port of `RingReduceBackend`.
///
/// Each core sends to `(idx+1) % N` and receives from `(idx-1) % N`, running
/// `N-1` rounds. The accumulator folds in each received tile; the *received*
/// tile (not the accumulator) is forwarded next round, so each starting tile
/// visits every core exactly once. After `N-1` rounds every core holds the full
/// sum. Cores outside the group return their tile unchanged without comm.
struct RingReduce {
    tile: Tile,
    core_group: Vec<usize>,
    // resolved on first step (when we know our core_id):
    state: RingState,
}

enum RingState {
    Init,
    /// Mid-ring: accumulator, tile to forward next round, rounds remaining,
    /// next/prev core ids.
    Running {
        result: Tile,
        to_forward: Tile,
        rounds_left: usize,
        next_core: usize,
        prev_core: usize,
    },
}

impl RingReduce {
    fn new(tile: Tile, core_group: Vec<usize>) -> Self {
        RingReduce {
            tile,
            core_group,
            state: RingState::Init,
        }
    }
}

/// Element-wise sum of two tiles (the default `reduce_fn`, `ArithOps.addf`).
fn tile_add(a: &Tile, b: &Tile) -> Result<Tile, String> {
    if a.shape != b.shape {
        return Err(format!(
            "ktdp.reduce: tile shape mismatch {:?} vs {:?}",
            a.shape, b.shape
        ));
    }
    let data = a
        .as_f32()
        .iter()
        .zip(b.as_f32().iter())
        .map(|(x, y)| x + y)
        .collect();
    Ok(Tile::compute(data, a.dtype, a.shape.clone()))
}

impl CommOp for RingReduce {
    fn step(
        &mut self,
        ctx: &mut CoreContext,
        _env: &ExecutionEnv,
        incoming: Option<Tile>,
    ) -> Result<CommStep, String> {
        match &mut self.state {
            RingState::Init => {
                // Not in the group: identity passthrough, no comm.
                let Some(my_idx) = self.core_group.iter().position(|&c| c == ctx.core_id) else {
                    return Ok(CommStep::Done(Box::new(Some(Value::Tile(
                        self.tile.clone(),
                    )))));
                };
                let n = self.core_group.len();
                if n <= 1 {
                    return Ok(CommStep::Done(Box::new(Some(Value::Tile(
                        self.tile.clone(),
                    )))));
                }
                let next_core = self.core_group[(my_idx + 1) % n];
                let prev_core = self.core_group[(my_idx + n - 1) % n];
                // Round 1: send local tile onward, then wait for prev.
                ctx.send_to(next_core, self.tile.clone());
                self.state = RingState::Running {
                    result: self.tile.clone(),
                    to_forward: self.tile.clone(),
                    rounds_left: n - 1,
                    next_core,
                    prev_core,
                };
                Ok(CommStep::Recv(RecvRequest::new(prev_core)))
            }
            RingState::Running {
                result,
                to_forward,
                rounds_left,
                next_core,
                prev_core,
            } => {
                let received = incoming.ok_or("ktdp.reduce: resumed without an incoming tile")?;
                *result = tile_add(result, &received)?;
                *to_forward = received;
                *rounds_left -= 1;
                if *rounds_left == 0 {
                    return Ok(CommStep::Done(Box::new(Some(Value::Tile(result.clone())))));
                }
                ctx.send_to(*next_core, to_forward.clone());
                Ok(CommStep::Recv(RecvRequest::new(*prev_core)))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ktdp.inter_tile_reduce — the two-op inter-tile collective's consume side.
//
// Port of `ktdp__inter_tile_reduce` + `CommPlan.for_reduce` + the
// plan-masked `RingReduceBackend.run` from `ktir_cpu`. The producer
// (`ktdp.inter_tile_produce`) already ran synchronously and bound a `TileFuture`;
// here every core in the workgroup runs the ring (the ring spans ALL cores, in
// id order), folding only tiles that originate from in-plan producers and
// returning a result only for in-plan consumers. The combiner is the op's
// `^bb0(%lhs, %rhs): yield_reduced` region, driven via `execute_region` (the same
// synchronous region path the handlers use). consumer_set == producer_set ⇒
// in-group all-reduce.
// ---------------------------------------------------------------------------

/// Logical structure of the reduce: which cores produce partials and which should
/// hold the result, plus optional per-consumer producer dependencies. Mirrors the
/// Python `CommPlan` (built fresh per op). Enumerated over the whole workgroup at
/// the bound `group_idx`.
struct CommPlan {
    producers: Vec<usize>,
    consumers: Vec<usize>,
}

impl CommPlan {
    /// Build the plan by enumerating `producer_set` / `consumer_set` over the
    /// `num_cores` workgroup at `group_idx`. Mirrors `CommPlan.for_reduce` (the
    /// full-barrier case; per-consumer `deps` are unused by the ring fold below,
    /// which masks purely on producer membership, exactly as Python does for the
    /// all-reduce examples).
    fn for_reduce(
        producer_set: &AffineSet,
        consumer_set: &AffineSet,
        group_idx: i64,
        num_cores: usize,
    ) -> Self {
        let producers = (0..num_cores)
            .filter(|&i| producer_set.contains(&[i as i64], &[group_idx]))
            .collect();
        let consumers = (0..num_cores)
            .filter(|&i| consumer_set.contains(&[i as i64], &[group_idx]))
            .collect();
        CommPlan {
            producers,
            consumers,
        }
    }

    fn is_producer(&self, core_id: usize) -> bool {
        self.producers.contains(&core_id)
    }

    fn is_consumer(&self, core_id: usize) -> bool {
        self.consumers.contains(&core_id)
    }
}

/// The consume side of the inter-tile collective: a plan-masked ring all-reduce
/// whose combiner is an IR region. One per core per op (built fresh in
/// `make_comm_op`).
struct InterTileReduce {
    plan: CommPlan,
    /// This core's seed: its partial if a producer, else `identity` — chosen at
    /// `Init` so the first fold is well-defined.
    local_partial: Option<Tile>,
    identity: Tile,
    /// `^bb0(%lhs, %rhs)` block arguments + the combiner region. Run op by op to
    /// fold two tiles, capturing the `ktdp.yield_reduced` terminator's value.
    lhs: Ssa,
    rhs: Ssa,
    combiner: &'static [Operation<'static>],
    /// `T_r` shape: the post-ring reshape that collapses the within-group tile
    /// axes (`tensor<1x128xf16>` partial -> `tensor<128xf16>` result). `None` =
    /// leave the tile shape unchanged.
    result_shape: Option<Vec<usize>>,
    /// The workgroup size — the ring spans all of these cores (in id order).
    num_cores: usize,
    state: RingState,
}

impl InterTileReduce {
    fn new(op: &Operation<'static>, ctx: &CoreContext, num_cores: usize) -> Result<Self, String> {
        // operand 0 = %fut (the TileFuture), operand 1 = identity tile.
        let fut = match ctx.get_value(op.operands[0])? {
            Value::TileFuture(f) => (**f).clone(),
            other => {
                return Err(format!(
                    "ktdp.inter_tile_reduce: operand 0 must be a TileFuture, got {other:?}"
                ));
            }
        };
        let TileFuture {
            local_partial,
            producer_set,
            groups_set: _,
            group_idx,
        } = fut;
        let identity = match op.operands.get(1).map(|&n| ctx.get_value(n)) {
            Some(Ok(Value::Tile(t))) => t.clone(),
            _ => {
                return Err(
                    "ktdp.inter_tile_reduce: missing identity tile operand (operand 1)".into(),
                );
            }
        };

        let consumer_set = match op.attr(AttrKey::ConsumerTilesPerGroup) {
            Some(Attr::AffineSet(s)) => s.clone(),
            _ => return Err("ktdp.inter_tile_reduce: missing consumer_tiles_per_group".into()),
        };
        let plan = CommPlan::for_reduce(&producer_set, &consumer_set, group_idx, num_cores);

        // Combiner region: ^bb0(%lhs, %rhs) { ... yield_reduced %sum }.
        let combiner: &'static [Operation<'static>] = op.regions.first().copied().unwrap_or(&[]);
        let bb0 = combiner
            .iter()
            .find(|o| o.op_type == OpKind::RegionBb0Args)
            .and_then(|o| match o.attr(AttrKey::Names) {
                Some(Attr::Ssas(names)) => Some(*names),
                _ => None,
            })
            .ok_or("ktdp.inter_tile_reduce: combiner region missing ^bb0 args")?;
        if bb0.len() < 2 {
            return Err(format!(
                "ktdp.inter_tile_reduce: combiner region needs >=2 block args (lhs, rhs), got {bb0:?}"
            ));
        }

        let result_shape = match op.attr(AttrKey::ResultShape) {
            Some(Attr::IntList(v)) => Some(v.iter().map(|&n| n as usize).collect()),
            _ => None,
        };

        Ok(InterTileReduce {
            plan,
            local_partial,
            identity,
            lhs: bb0[0],
            rhs: bb0[1],
            combiner,
            result_shape,
            num_cores,
            state: RingState::Init,
        })
    }

    /// Fold two tiles via the combiner region. Runs in a fresh scope so the
    /// `%lhs`/`%rhs`/region-local bindings don't leak. Mirrors the Python
    /// `reduce_fn` closure (push_scope / set lhs,rhs / execute_region / pop_scope).
    fn combine(
        &self,
        ctx: &mut CoreContext,
        env: &ExecutionEnv,
        lhs: &Tile,
        rhs: &Tile,
    ) -> Result<Tile, String> {
        ctx.push_scope();
        let out = (|| {
            ctx.set_value(self.lhs, Value::Tile(lhs.clone()));
            ctx.set_value(self.rhs, Value::Tile(rhs.clone()));
            // The `ktdp.yield_reduced` terminator RETURNS the folded tile (as
            // `scf.yield` does); it used to park it under a reserved scope key.
            let mut yielded: Option<Value> = None;
            for o in self.combiner {
                if o.op_type == OpKind::RegionBb0Args {
                    continue;
                }
                let produced = execute_op(o, ctx, env)?;
                if o.op_type == OpKind::KtdpYieldReduced {
                    yielded = produced;
                }
            }
            match yielded {
                Some(Value::Tile(t)) => Ok(t),
                other => Err(format!(
                    "ktdp.inter_tile_reduce: combiner did not yield a Tile, got {other:?}"
                )),
            }
        })();
        ctx.pop_scope();
        out
    }

    /// Reshape the post-ring tile to `T_r`, collapsing within-group tile axes.
    /// Mirrors `reshape_tile_to_target`: same element count, structural rewrite.
    fn reshape_result(&self, t: Tile) -> Result<Tile, String> {
        let Some(shape) = &self.result_shape else {
            return Ok(t);
        };
        if &t.shape == shape {
            return Ok(t);
        }
        let want: usize = shape.iter().product();
        let have: usize = t.shape.iter().product();
        if want != have {
            return Err(format!(
                "ktdp.inter_tile_reduce: result shape {:?} and declared shape {shape:?} \
                 have different element counts",
                t.shape
            ));
        }
        Ok(Tile::compute(
            t.as_f32().into_owned(),
            t.dtype,
            shape.clone(),
        ))
    }
}

impl CommOp for InterTileReduce {
    fn step(
        &mut self,
        ctx: &mut CoreContext,
        env: &ExecutionEnv,
        incoming: Option<Tile>,
    ) -> Result<CommStep, String> {
        // The ring spans the WHOLE workgroup in id order (origin tracking masks
        // the fold to in-plan producers). Single-core workgroup: no comm.
        let n = self.num_cores;
        // `Init` is handled without holding a `&mut self.state` borrow across the
        // `&self` plan/reshape calls; `Running` extracts its scalars up front and
        // re-stores after `combine` (which needs `&self`), so no borrow spans it.
        if matches!(self.state, RingState::Init) {
            let is_prod = self.plan.is_producer(ctx.core_id);
            // Seed: real partial for producers, identity for non-producers.
            let seed = if is_prod {
                self.local_partial
                    .clone()
                    .ok_or("ktdp.inter_tile_reduce: producer core has no partial")?
            } else {
                self.identity.clone()
            };
            if n <= 1 {
                // Lone core: result is the seed (folded with nothing).
                let out = if self.plan.is_consumer(ctx.core_id) {
                    Some(Value::Tile(self.reshape_result(seed)?))
                } else {
                    None
                };
                return Ok(CommStep::Done(Box::new(out)));
            }
            let next_core = (ctx.core_id + 1) % n;
            let prev_core = (ctx.core_id + n - 1) % n;
            // Round 1: inject the local seed onto the wire, wait for prev.
            ctx.send_to(next_core, seed.clone());
            self.state = RingState::Running {
                result: seed.clone(),
                to_forward: seed,
                rounds_left: n - 1,
                next_core,
                prev_core,
            };
            return Ok(CommStep::Recv(RecvRequest::new(prev_core)));
        }

        // Running: pull out the scalars (ends the `&mut self.state` borrow before
        // the `&self` combine/plan/reshape calls below).
        let (cur_result, rounds_left, next_core, prev_core) = match &self.state {
            RingState::Running {
                result,
                rounds_left,
                next_core,
                prev_core,
                ..
            } => (result.clone(), *rounds_left, *next_core, *prev_core),
            RingState::Init => unreachable!("handled above"),
        };
        let received =
            incoming.ok_or("ktdp.inter_tile_reduce: resumed without an incoming tile")?;
        // The tile received this round (k = n - rounds_left) was originally
        // produced by core (my_id - k) mod n. Fold only if that origin is an
        // in-plan producer; non-producer tiles still flow through to keep the ring
        // in lock-step but are discarded at fold time.
        let k = n - rounds_left;
        let origin = (ctx.core_id + n - (k % n)) % n;
        let folded = if self.plan.is_producer(origin) {
            self.combine(ctx, env, &cur_result, &received)?
        } else {
            cur_result
        };
        let rounds_left = rounds_left - 1;
        if rounds_left == 0 {
            // Non-consumers run the ring but discard the result (the interpreter's
            // bind skips a None).
            let out = if self.plan.is_consumer(ctx.core_id) {
                Some(Value::Tile(self.reshape_result(folded)?))
            } else {
                None
            };
            return Ok(CommStep::Done(Box::new(out)));
        }
        self.state = RingState::Running {
            result: folded,
            to_forward: received.clone(),
            rounds_left,
            next_core,
            prev_core,
        };
        ctx.send_to(next_core, received);
        Ok(CommStep::Recv(RecvRequest::new(prev_core)))
    }
}

// ---------------------------------------------------------------------------
// Comm ops inside scf.for / scf.if bodies (#133)
// ---------------------------------------------------------------------------
//
// Per RFC issue #131, comm collectives may appear INSIDE control-flow region
// bodies (e.g. a `ktdp.inter_tile_reduce` ring all-reduce inside an `scf.for`
// loop, accumulated into an iter_arg). Python handles this with a two-speed
// executor: `execute_region_with_comms` is a generator that `yield from`s the
// comm op's recv requests up to the scheduler, while plain compute ops run
// synchronously.
//
// Rust has no generators, so we drive such a region as a resumable [`CommOp`]
// state machine ([`RegionCommDriver`]): a stack of frames (one per active
// scf.for/scf.if), each tracking WHERE in its body we are. Executing the body
// runs plain ops synchronously via `execute_op`; on reaching a comm op (or a
// nested scf.for/if that itself contains comm) it suspends, returning the recv
// request up to the scheduler exactly as the top-level comm path does. The
// frames hold no borrowed ops — only index paths — so the boxed driver outlives
// the `step` call; each `step` re-navigates from the `ops` slice it is given.

/// True if `ops` (recursively, through nested regions) contains a comm op that
/// must be scheduler-driven. Used to pick the comm-aware region driver over the
/// synchronous `execute_op` handler for an scf.for / scf.if.
fn region_has_comm(ops: &[Operation]) -> bool {
    ops.iter()
        .any(|op| is_comm_op(op.op_type) || op.regions.iter().any(|r| region_has_comm(r)))
}

/// One active control-flow region on the driver's frame stack.
enum RegionFrame {
    /// An `scf.for` loop. Mirrors `for_op`: iter_args live in the parent scope;
    /// each iteration body runs in its own pushed scope.
    For {
        /// Index path to this scf.for op within the function's op tree.
        path: Vec<usize>,
        lb: i64,
        ub: i64,
        step: i64,
        iter_var: Ssa,
        iter_arg_names: Vec<Ssa>,
        /// Current iter_arg values (carried across iterations).
        current_values: Vec<Value>,
        /// Current induction value (`i`); `None` before the first iteration body
        /// has begun (so the next `run` starts iteration `lb`).
        cur_i: Option<i64>,
        /// Next body op to execute within the current iteration.
        body_cursor: usize,
        /// Whether a body scope is currently pushed (true once an iteration began
        /// and before its pop).
        scope_open: bool,
        /// The current iteration's `scf.yield` value (a `Value::Tuple`), captured
        /// from the terminator's result so consume-on-last-use can't free it
        /// before the iter_arg rebind reads it.
        pending_yield: Option<Value>,
    },
    /// An `scf.if` branch. Mirrors `if_op`: the selected branch runs in a pushed
    /// scope; the yielded value becomes the op's result.
    If {
        path: Vec<usize>,
        /// 0 = then region, 1 = else region; `None` if no branch runs.
        which: Option<usize>,
        body_cursor: usize,
        scope_open: bool,
        /// The branch's `scf.yield` value (a `Value::Tuple`), captured from the
        /// terminator's result.
        pending_yield: Option<Value>,
    },
}

/// Resumable executor for an scf.for / scf.if whose body contains comm ops (#133).
/// Implements [`CommOp`] so the runner drives it through the same recv/resume
/// protocol as a top-level collective.
struct RegionCommDriver {
    /// Frame stack; `frames[0]` is the outermost scf op being driven.
    frames: Vec<RegionFrame>,
    /// A suspended inner comm op (the actual ring) + its result SSA name, set when
    /// the body hit a comm op and is waiting on a recv.
    inner: Option<(Box<dyn CommOp>, Option<Ssa>)>,
    /// The result value of the outermost scf op, to bind its final value.
    root_result: Option<Ssa>,
    /// Captured final value of the outermost scf op once the driver completes.
    root_value: Option<Value>,
}

impl RegionCommDriver {
    /// Build a driver for the top-level scf op at `ops[idx]`. Reads the loop /
    /// branch parameters from `ctx` (operands already bound), pushing the initial
    /// frame. Mirrors the setup half of `scf_for` / `scf_if`.
    fn new(idx: usize, ops: &[Operation<'static>], ctx: &mut CoreContext) -> Result<Self, String> {
        let op = &ops[idx];
        let root_result = op.result;
        let frame = build_frame(vec![idx], op, ctx)?;
        Ok(RegionCommDriver {
            frames: vec![frame],
            inner: None,
            root_result,
            root_value: None,
        })
    }

    /// Resolve the op at an index path from the function root.
    fn op_at<'a>(ops: &'a [Operation<'static>], path: &[usize]) -> &'a Operation<'static> {
        let mut cur = &ops[path[0]];
        for &i in &path[1..] {
            // Region 0 is the body (scf.for) / selected branch is resolved via the
            // frame; for the path we always descend region 0 of for, and the chosen
            // region for if. The frame stores the full path including the region
            // choice implicitly through the body ops it walks, so here we descend
            // the op's regions by the recorded child index, which already accounts
            // for the selected region (see `body_ops`).
            cur = &cur.regions[i / REGION_STRIDE][i % REGION_STRIDE];
        }
        cur
    }
}

// A frame's body ops are addressed as `region_index * REGION_STRIDE + op_index`
// in the child path component, so one usize encodes (which region, which op).
const REGION_STRIDE: usize = 1 << 20;

/// Build the [`RegionFrame`] for the scf op `op` (at `path`), reading its bounds /
/// condition from `ctx` and binding initial iter_args (scf.for) in the parent
/// scope. Mirrors the setup of `scf_for` / `scf_if`.
fn build_frame(
    path: Vec<usize>,
    op: &Operation,
    ctx: &mut CoreContext,
) -> Result<RegionFrame, String> {
    match op.op_type {
        OpKind::ScfFor => {
            let lb = scf_index(ctx.get_value(op.operands[0])?, "scf.for lb")?;
            let ub = scf_index(ctx.get_value(op.operands[1])?, "scf.for ub")?;
            let step = scf_index(ctx.get_value(op.operands[2])?, "scf.for step")?.max(1);
            let iter_var = match op.attr(AttrKey::IterVar) {
                Some(Attr::Ssas(v)) if !v.is_empty() => v[0],
                _ => return Err("scf.for: missing 'iter_var' attribute".into()),
            };
            let iter_arg_names: Vec<Ssa> = match op.attr(AttrKey::IterArgs) {
                Some(Attr::Ssas(v)) => v.to_vec(),
                _ => Vec::new(),
            };
            let current_values: Vec<Value> = op.operands[3..]
                .iter()
                .map(|&n| ctx.get_value(n).cloned())
                .collect::<Result<_, _>>()?;
            // Bind initial iter_args in the parent scope (alias-aware LX, #118).
            for (&name, val) in iter_arg_names.iter().zip(current_values.iter()) {
                ctx.set_value(name, val.clone());
                if let Value::Tile(t) = val {
                    ctx.track_lx_tile(name, t)?;
                }
            }
            Ok(RegionFrame::For {
                path,
                lb,
                ub,
                step,
                iter_var,
                iter_arg_names,
                current_values,
                cur_i: None,
                body_cursor: 0,
                scope_open: false,
                pending_yield: None,
            })
        }
        OpKind::ScfIf => {
            let cond = scf_bool(ctx.get_value(op.operands[0])?, "scf.if")?;
            let which = if cond {
                (!op.regions.is_empty() && !op.regions[0].is_empty()).then_some(0)
            } else {
                (op.regions.len() > 1 && !op.regions[1].is_empty()).then_some(1)
            };
            Ok(RegionFrame::If {
                path,
                which,
                body_cursor: 0,
                scope_open: false,
                pending_yield: None,
            })
        }
        other => Err(format!(
            "RegionCommDriver: not a control-flow op: {other:?}"
        )),
    }
}

/// The body ops for a frame (scf.for region 0, or scf.if's chosen branch), plus
/// the region index used to encode child paths.
fn frame_body<'a>(
    frame: &RegionFrame,
    ops: &'a [Operation<'static>],
) -> (&'a [Operation<'static>], usize) {
    match frame {
        RegionFrame::For { path, .. } => {
            let op = RegionCommDriver::op_at(ops, path);
            (op.regions.first().copied().unwrap_or(&[]), 0)
        }
        RegionFrame::If { path, which, .. } => {
            let op = RegionCommDriver::op_at(ops, path);
            match which {
                Some(r) => (op.regions[*r], *r),
                None => (&[], 0),
            }
        }
    }
}

fn scf_index(v: &Value, name: &str) -> Result<i64, String> {
    match v {
        Value::Index(i) => Ok(*i),
        Value::Scalar(s) => s.as_i64().ok_or_else(|| format!("{name}: non-int scalar")),
        other => Err(format!("{name}: expected index/int, got {other:?}")),
    }
}

fn scf_bool(v: &Value, name: &str) -> Result<bool, String> {
    match v {
        Value::Scalar(crate::ir::Scalar::Bool(b)) => Ok(*b),
        Value::Scalar(crate::ir::Scalar::I32(i)) => Ok(*i != 0),
        Value::Scalar(crate::ir::Scalar::I64(i)) => Ok(*i != 0),
        Value::Index(i) => Ok(*i != 0),
        other => Err(format!("{name}: expected boolean condition, got {other:?}")),
    }
}

impl RegionCommDriver {
    /// Advance the driven region. Runs body ops synchronously until it suspends on
    /// a comm op (returning `Recv`) or the outermost frame completes (returning
    /// `Done` with the scf op's result value bound to its SSA name). `incoming`
    /// feeds a suspended inner comm op being resumed.
    fn drive(
        &mut self,
        ops: &[Operation<'static>],
        ctx: &mut CoreContext,
        env: &ExecutionEnv,
        mut incoming: Option<Tile>,
    ) -> Result<CommStep, String> {
        // Resume a suspended inner comm op first.
        if let Some((comm, result_name)) = &mut self.inner {
            match comm.step(ctx, env, incoming.take())? {
                CommStep::Recv(req) => return Ok(CommStep::Recv(req)),
                CommStep::Done(val) => {
                    let name = *result_name;
                    self.inner = None;
                    bind_result(ctx, name, *val)?;
                }
            }
        }

        // Drive frames until the stack empties (whole region done) or we suspend.
        loop {
            let Some(frame_idx) = self.frames.len().checked_sub(1) else {
                // All frames done: bind the root result and finish.
                if let Some(name) = self.root_result {
                    let v = self.root_value.clone().unwrap_or(Value::Tuple(Vec::new()));
                    // Bind + charge like a normal op result.
                    if let Value::Tile(t) = &v {
                        ctx.track_lx_tile(name, t)?;
                    }
                    ctx.set_value(name, v);
                }
                return Ok(CommStep::Done(Box::new(None)));
            };

            match self.run_frame(frame_idx, ops, ctx, env)? {
                FrameStep::Suspend(req) => return Ok(CommStep::Recv(req)),
                FrameStep::Continue => {}
            }
        }
    }

    /// Execute body ops of the topmost frame from its cursor until it suspends,
    /// descends into a nested comm-bearing scf op (pushing a frame), or the frame
    /// completes (popping it and propagating its result to the parent). Returns
    /// `Suspend` when a comm op parks the core.
    fn run_frame(
        &mut self,
        frame_idx: usize,
        ops: &[Operation<'static>],
        ctx: &mut CoreContext,
        env: &ExecutionEnv,
    ) -> Result<FrameStep, String> {
        // For scf.for: start the next iteration if needed.
        if let RegionFrame::For {
            lb,
            ub,
            step,
            iter_var,
            cur_i,
            body_cursor,
            scope_open,
            current_values,
            iter_arg_names,
            ..
        } = &mut self.frames[frame_idx]
        {
            if !*scope_open {
                // Determine the iteration index to (re)start.
                let next_i = match *cur_i {
                    None => *lb,
                    Some(prev) => prev + *step,
                };
                if next_i >= *ub {
                    // Loop finished: its result is the final iter_args. Pop & deliver.
                    let result = finalize_for(iter_arg_names, current_values);
                    self.pop_frame_with_result(frame_idx, ops, ctx, result)?;
                    return Ok(FrameStep::Continue);
                }
                *cur_i = Some(next_i);
                *body_cursor = 0;
                *scope_open = true;
                let iv = *iter_var;
                ctx.push_scope();
                ctx.set_value(iv, Value::Index(next_i));
            }
        } else if let RegionFrame::If {
            which,
            body_cursor,
            scope_open,
            ..
        } = &mut self.frames[frame_idx]
        {
            if which.is_none() {
                // No branch runs: result is None.
                self.pop_frame_with_result(frame_idx, ops, ctx, None)?;
                return Ok(FrameStep::Continue);
            }
            if !*scope_open {
                *body_cursor = 0;
                *scope_open = true;
                ctx.push_scope();
            }
        }

        // Execute body ops from the cursor.
        let (body_len, region_idx) = {
            let (body, ri) = frame_body(&self.frames[frame_idx], ops);
            (body.len(), ri)
        };
        loop {
            let cursor = frame_cursor(&self.frames[frame_idx]);
            if cursor >= body_len {
                // Body finished. For scf.for: pop scope, rebind yields, loop again.
                // For scf.if: pop scope, deliver the yielded value as the result.
                return self.finish_body(frame_idx, ops, ctx);
            }
            // Resolve the body op fresh (no long-lived borrow).
            let path = frame_path(&self.frames[frame_idx]);
            let body_op = {
                let parent = RegionCommDriver::op_at(ops, &path);
                &parent.regions[region_idx][cursor]
            };
            // Advance cursor past this op now (so resume continues after it).
            set_frame_cursor(&mut self.frames[frame_idx], cursor + 1);

            if is_comm_op(body_op.op_type) {
                // Park on the inner comm op.
                let mut comm = make_comm_op(body_op, ctx, env)?;
                match comm.step(ctx, env, None)? {
                    CommStep::Recv(req) => {
                        self.inner = Some((comm, body_op.result));
                        return Ok(FrameStep::Suspend(req));
                    }
                    CommStep::Done(val) => {
                        bind_result(ctx, body_op.result, *val)?;
                    }
                }
            } else if (body_op.op_type == OpKind::ScfFor || body_op.op_type == OpKind::ScfIf)
                && body_op.regions.iter().any(|r| region_has_comm(r))
            {
                // Nested comm-bearing control flow: push a child frame and recurse.
                let mut child_path = path.clone();
                child_path.push(region_idx * REGION_STRIDE + cursor);
                let child = build_frame(child_path, body_op, ctx)?;
                self.frames.push(child);
                return Ok(FrameStep::Continue);
            } else {
                // Plain op (incl. comm-free nested scf): run synchronously.
                let is_yield = body_op.op_type == OpKind::ScfYield;
                let produced = execute_op(body_op, ctx, env)?;
                // Capture the terminator's value HERE: consume-on-last-use (inside
                // execute_op) has already freed the yield's single-use operands, so
                // re-reading them later would fail — keep the produced Tuple.
                if is_yield {
                    set_frame_yield(&mut self.frames[frame_idx], produced);
                }
            }
        }
    }

    /// Body ran to completion for the topmost frame: handle scope pop + result
    /// delivery. scf.for loops back for the next iteration; scf.if completes.
    fn finish_body(
        &mut self,
        frame_idx: usize,
        ops: &[Operation<'static>],
        ctx: &mut CoreContext,
    ) -> Result<FrameStep, String> {
        let is_for = matches!(self.frames[frame_idx], RegionFrame::For { .. });
        if is_for {
            // Take the captured scf.yield value (a Tuple), pop the body scope, then
            // rebind the yields as iter_args in the parent scope for the next
            // iteration. The yielded tile's LX is freed on pop and re-charged on
            // rebind — the #118 carry-tile lifetime, alias-aware.
            let (names, yielded) = match &mut self.frames[frame_idx] {
                RegionFrame::For {
                    iter_arg_names,
                    pending_yield,
                    scope_open,
                    ..
                } => {
                    *scope_open = false;
                    (iter_arg_names.clone(), pending_yield.take())
                }
                _ => unreachable!(),
            };
            ctx.pop_scope();
            if let Some(yielded) = yielded {
                let vals = match yielded {
                    Value::Tuple(v) => v,
                    single => vec![single],
                };
                for (&name, val) in names.iter().zip(vals.iter()) {
                    ctx.set_value(name, val.clone());
                    if let Value::Tile(t) = val {
                        ctx.track_lx_tile(name, t)?;
                    }
                }
                if let RegionFrame::For { current_values, .. } = &mut self.frames[frame_idx] {
                    *current_values = vals;
                }
            }
            // Next iteration starts on the next run_frame (scope_open == false).
            Ok(FrameStep::Continue)
        } else {
            let yielded = match &mut self.frames[frame_idx] {
                RegionFrame::If {
                    pending_yield,
                    scope_open,
                    ..
                } => {
                    *scope_open = false;
                    pending_yield.take()
                }
                _ => unreachable!(),
            };
            ctx.pop_scope();
            self.pop_frame_with_result(frame_idx, ops, ctx, yielded)?;
            Ok(FrameStep::Continue)
        }
    }

    /// Pop the topmost frame and deliver its result `value` to the parent: either
    /// bind it to the scf op's SSA result (if this was the root or a nested op with
    /// a result), advancing the parent past the nested op. Mirrors how `execute_op`
    /// binds an scf op's result.
    fn pop_frame_with_result(
        &mut self,
        frame_idx: usize,
        ops: &[Operation<'static>],
        ctx: &mut CoreContext,
        value: Option<Value>,
    ) -> Result<(), String> {
        let path = frame_path(&self.frames[frame_idx]);
        let op = RegionCommDriver::op_at(ops, &path);
        let result_name = op.result;
        let unwrapped = unwrap_yield_value(value);
        self.frames.pop();
        if self.frames.is_empty() {
            // Root scf op finished.
            self.root_value = unwrapped;
        } else if let Some(name) = result_name
            && let Some(v) = &unwrapped
        {
            if let Value::Tile(t) = v {
                ctx.track_lx_tile(name, t)?;
            }
            ctx.set_value(name, v.clone());
        }
        Ok(())
    }
}

enum FrameStep {
    Suspend(RecvRequest),
    Continue,
}

/// The final iter_arg values become the scf.for result (single bare value or a
/// tuple), or `None` when there are no iter_args.
fn finalize_for(iter_arg_names: &[Ssa], current_values: &[Value]) -> Option<Value> {
    if iter_arg_names.is_empty() || current_values.is_empty() {
        None
    } else if current_values.len() == 1 {
        Some(current_values[0].clone())
    } else {
        Some(Value::Tuple(current_values.to_vec()))
    }
}

/// Mirror `unwrap_yield`: a single-element tuple passes through bare; multi stays a
/// tuple; an empty/absent value is None.
fn unwrap_yield_value(value: Option<Value>) -> Option<Value> {
    match value {
        Some(Value::Tuple(mut vals)) => match vals.len() {
            0 => None,
            1 => Some(vals.pop().unwrap()),
            _ => Some(Value::Tuple(vals)),
        },
        other => other,
    }
}

fn frame_cursor(frame: &RegionFrame) -> usize {
    match frame {
        RegionFrame::For { body_cursor, .. } | RegionFrame::If { body_cursor, .. } => *body_cursor,
    }
}

fn set_frame_cursor(frame: &mut RegionFrame, c: usize) {
    match frame {
        RegionFrame::For { body_cursor, .. } | RegionFrame::If { body_cursor, .. } => {
            *body_cursor = c
        }
    }
}

fn frame_path(frame: &RegionFrame) -> Vec<usize> {
    match frame {
        RegionFrame::For { path, .. } | RegionFrame::If { path, .. } => path.clone(),
    }
}

fn set_frame_yield(frame: &mut RegionFrame, value: Option<Value>) {
    match frame {
        RegionFrame::For { pending_yield, .. } | RegionFrame::If { pending_yield, .. } => {
            *pending_yield = value
        }
    }
}

/// One core's resumable execution: runs top-level ops until it blocks on a recv
/// or finishes. The Rust analogue of `CoreExecutionStack`.
struct CoreRunner {
    ctx: CoreContext,
    op_idx: usize,
    /// `Some` while suspended inside a comm op: `(machine, result_name)`.
    active: Option<(Box<dyn CommOp>, Option<Ssa>)>,
    /// `Some` while suspended inside a comm-bearing scf.for / scf.if body (#133).
    /// Driven via [`RegionCommDriver::drive`]; on completion the driver has bound
    /// the scf op's result and the top-level loop resumes after it (`region_done`).
    active_region: Option<RegionCommDriver>,
    /// The top-level op index whose comm-bearing scf op is being driven by
    /// `active_region`; its dies_at reclaim runs when the region completes.
    active_region_idx: usize,
    /// `dies_at[i]` = function-scope SSA tiles whose LAST use is top-level op `i`
    /// (counting uses nested in regions). After running op `i` they are dead, so
    /// their LX is reclaimed. Without this, a whole-program-fused function would
    /// hold every node's tiles resident at once and blow the 2 MB LX budget; the
    /// per-node runner gets the same effect for free via a fresh memory hierarchy
    /// per call. Shared (identical for every core).
    dies_at: Rc<Vec<Vec<Ssa>>>,
    /// Structural fingerprint of `ops` (hashed once in
    /// [`execute_with_communication`]); the key into the per-segment plan caches
    /// (the matmul-loop schedule on every target, the Metal map plan besides), so
    /// [`step`](Self::step) never re-hashes the ops tree.
    plan_key: u64,
}

enum Poll {
    Block(usize), // waiting on a recv from this core
    Done,
}

impl CoreRunner {
    /// Advance: feed `incoming` to a suspended comm op (if any), then run
    /// straight-line ops until the next block or completion.
    fn step(
        &mut self,
        ops: &[Operation<'static>],
        env: &ExecutionEnv,
        mut incoming: Option<Tile>,
    ) -> Result<Poll, String> {
        // Resume a suspended comm op first.
        if let Some((comm, result_name)) = &mut self.active {
            match comm.step(&mut self.ctx, env, incoming.take())? {
                CommStep::Recv(req) => return Ok(Poll::Block(req.get())),
                CommStep::Done(val) => {
                    let name = *result_name;
                    self.active = None;
                    bind_result(&mut self.ctx, name, *val)?;
                }
            }
        }
        // Resume a suspended comm-bearing scf region (#133): drive it until it
        // suspends again or completes; on completion reclaim its dies_at and fall
        // through to the top-level loop (which continues at op_idx, already past
        // the scf op).
        if let Some(mut driver) = self.active_region.take() {
            match driver.drive(ops, &mut self.ctx, env, incoming.take())? {
                CommStep::Recv(req) => {
                    self.active_region = Some(driver);
                    return Ok(Poll::Block(req.get()));
                }
                CommStep::Done(_) => {
                    if let Some(dead) = self.dies_at.get(self.active_region_idx) {
                        for &id in dead {
                            self.ctx.forget(id);
                        }
                    }
                }
            }
        }
        // Matmul-loop offload: recognized matmul K-loops run as one full-M GEMM
        // (GPU on Metal, CPU `blas` elsewhere) instead of the interpreter's
        // K-tiled loop. Gated to SINGLE-CORE functions: there the K-loop's
        // M-offset is 0 / the forwarded source gives the full M, so
        // reconstructing the whole GEMM is correct. A multi-core grid M-tiles
        // across cores (each core a block offset by its tile id), so the
        // full-shape reconstruction would be wrong — those keep the interpreter
        // loop. Skipped under a latency tracker (the model must see each op).
        // The fused whole-program function is grid [1,1].
        //
        // The same single-core/tracker-free conditions also gate the (opt-in)
        // attention-island offloads (plain matmul / reduce / transpose) below,
        // each behind its own KTIR_GPU_* toggle for A/B measurement.
        #[cfg(metal)]
        let gpu_base = env.tracker.is_none() && env.grid.num_cores == 1;
        #[cfg(metal)]
        let gpu_offload = gpu_base && std::env::var_os("KTIR_NO_GPU_GEMM").is_none();
        // Attention-island offloads (plain matmul / reduce / transpose). These are
        // OPT-IN (default OFF): measured on the SmolLM2-135M decode + 8-token
        // prefill bundles, per-op GPU dispatch of attention's TINY tensors (M=1
        // GEMMs, <=576-wide reduces, <=64x64 transposes) is a net LOSS — each pays
        // ~250us of GPU dispatch+sync that swamps the few-us CPU compute (decode
        // 0.53-0.90x, prefill 0.89-1.01x vs all-CPU). They are correct and golden-
        // faithful, and would win for much larger attention tensors, so they ship
        // gated behind KTIR_GPU_* env toggles (presence ENABLES) rather than
        // regressing the default path. Plain matmul additionally honors
        // KTIR_NO_GPU_GEMM (a clean GEMM-free baseline disables it too).
        #[cfg(metal)]
        let gpu_plain_matmul = gpu_offload && std::env::var_os("KTIR_GPU_PLAIN_MATMUL").is_some();
        #[cfg(metal)]
        let gpu_reduce = gpu_base && std::env::var_os("KTIR_GPU_REDUCE").is_some();
        #[cfg(metal)]
        let gpu_transpose = gpu_base && std::env::var_os("KTIR_GPU_TRANSPOSE").is_some();
        // Structural fingerprint shared by the plan caches below — hashed ONCE
        // per segment in `execute_with_communication`, threaded in here.
        let plan_key = self.plan_key;
        // The matmul-loop schedule is built on EVERY target: a recognized K-loop
        // reconstructs as ONE full-M GEMM — on the GPU (NAX/AMX) under Metal,
        // on the CPU (`blas`) everywhere else (`crate::metal::run_matmul_loop`).
        // The Metal build honors the GPU offload gates (tracker / single-core /
        // KTIR_NO_GPU_GEMM); every other build the same tracker/single-core
        // conditions — a latency tracker must see each op, and a multi-core grid
        // M-tiles across cores, where the full-shape reconstruction would be
        // wrong (the interpreter loop is correct there).
        #[cfg(metal)]
        let matmul_sched: Rc<HashMap<Ssa, crate::metal::MatmulLoopInfo>> = if gpu_offload {
            cached_matmul_schedule(ops, plan_key)
        } else {
            Rc::new(HashMap::new())
        };
        #[cfg(not(metal))]
        let matmul_sched: Rc<HashMap<Ssa, crate::metal::MatmulLoopInfo>> =
            if env.tracker.is_none() && env.grid.num_cores == 1 {
                cached_matmul_schedule(ops, plan_key)
            } else {
                Rc::new(HashMap::new())
            };
        // MLX-style map-window fusion: each maximal run of fusable elementwise/
        // cast/broadcast ops runs as ONE fused GPU kernel (instead of op-by-op on
        // the interpreter). Same gating as the matmul-loop offload above. The plan
        // maps each window's TRIGGER op (its last op) -> the compiled kernel, and a
        // SKIP set of all window op indices; non-trigger window ops are subsumed by
        // the fused kernel (their values come from it) and are not executed.
        // FORCE override (`KTIR_FORCE_GPU_MAP`): a per-element MAP window is
        // core-local — its arithmetic is identical whatever the grid (unlike a
        // matmul-loop reconstruction, which is only correct single-core), so it is
        // always safe to offload PER CORE. The conformance harness sets this to
        // prove the multi-core elementwise example programs (softmax/layernorm/
        // vector_add, native grid [32,1]) actually run their maps on the Metal map
        // kernel. It lifts ONLY the `num_cores == 1` gate for the map plan (it does
        // NOT enable the multi-core matmul-loop offload, which stays on `gpu_offload`).
        #[cfg(metal)]
        let gpu_map_offload = (gpu_offload
            || (env.tracker.is_none() && crate::metal::force_gpu_map()))
            && std::env::var_os("KTIR_NO_GPU_MAP").is_none();
        #[cfg(metal)]
        let map_plan: Rc<MapPlan> = if gpu_map_offload {
            cached_map_fusion_plan(ops, plan_key, env.convert_model)
        } else {
            Rc::new((HashMap::new(), std::collections::HashSet::new()))
        };
        #[cfg(metal)]
        let (map_triggers, map_skip) = (&map_plan.0, &map_plan.1);

        // Window op indices whose liveness reclaim is deferred to the window's
        // trigger (so a fused kernel's live-ins survive until it has read them).
        #[cfg(metal)]
        let mut pending_skip: Vec<usize> = Vec::new();

        // Run remaining top-level ops.
        while self.op_idx < ops.len() {
            let op = &ops[self.op_idx];
            let this_idx = self.op_idx;
            self.op_idx += 1;
            // DIAGNOSTIC (KTIR_GEMM_DIAG): the decisive check the per-GEMM
            // KTIR_GEMM_CHECK can't do. KTIR_GEMM_CHECK compares the GPU GEMM to a
            // CPU sgemm on the *same recognized operands*, so it can never catch a
            // recognizer that reconstructs the WRONG (m,k,n,a_root,b_root). Here we
            // instead run the loop's ACTUAL scf.for body on the interpreter into
            // out_ssa, capture that result, then run the GPU offload (overwriting
            // out_ssa), and compare the two — a divergence pinpoints a recognizer
            // mis-derivation (the GPU computed a correct-but-WRONG A@B vs the loop's
            // real result).
            #[cfg(metal)]
            if op.op_type == OpKind::ScfFor
                && std::env::var_os("KTIR_GEMM_DIAG").is_some()
                && let Some(info) = op.result.and_then(|r| matmul_sched.get(&r))
            {
                // Run the real K-loop on the interpreter, capturing its result.
                execute_op(op, &mut self.ctx, env)?;
                let interp = match self.ctx.get_value(info.out_ssa) {
                    Ok(Value::Tile(t)) => Some(t.as_f32().into_owned()),
                    _ => None,
                };
                // Run the GPU offload (overwrites out_ssa with the GPU result).
                if crate::metal::run_matmul_loop_gpu(info, &mut self.ctx).is_ok()
                    && let (Some(interp), Ok(Value::Tile(gpu))) =
                        (interp, self.ctx.get_value(info.out_ssa))
                {
                    let d = interp
                        .iter()
                        .zip(gpu.as_f32().iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if d > 0.05 {
                        eprintln!(
                            "  [gemm-diag] DIVERGENT loop {} -> GPU vs interp max diff {d:.4}  \
                             recognized m={} k={} n={} a_root={:?} b_root={:?}  \
                             interp_len={} gpu_len={}",
                            info.out_ssa.get(),
                            info.m,
                            info.k,
                            info.n,
                            info.a_root,
                            info.b_root,
                            interp.len(),
                            gpu.len(),
                        );
                    }
                }
                if let Some(dead) = self.dies_at.get(this_idx) {
                    for &id in dead {
                        self.ctx.forget(id);
                    }
                }
                continue;
            }
            // Offload a recognized K-loop as ONE full-M GEMM (NAX/AMX on Metal,
            // `blas` on every other build — `run_matmul_loop`). On Ok the
            // interpreter skips the loop body. On Err the fallback is the loop's
            // own `scf.for` below — correct at grid [1,1] ONLY for m==1 (decode: it
            // computes the single row). For m>1 (prefill) that body would compute
            // ONLY row 0 and silently drop the rest, so a failed offload is FATAL —
            // fail loud rather than emit a row-0-only result.
            if op.op_type == OpKind::ScfFor
                && let Some(info) = op.result.and_then(|r| matmul_sched.get(&r))
            {
                // ⭐ FREE THE LOOP'S INIT SEED BEFORE THE OFFLOAD CHARGES ITS OUTPUT. The
                // offload never READS the seed — it reconstructs the GEMM from `a_root`/
                // `b_root` and accumulates in its own f32 buffers — but it does CHARGE the
                // full-M `[m, n]` result beside it, and a recognized loop's seed is an
                // `[m, n]` splat too. For an f32 fp8 pre-scale code-dot (matmul_fp8's
                // f32 seed) that pair is 2× the output alone: MEASURED at the gemma-4-12b
                // fp8 prefill, `1904640 + 1904640 > 2097152 charging %16 (GEMM out
                // [31, 15360])` — the f16 pair fit exactly, the f32 one needs the seed
                // freed first. The dies_at reclaim below frees it right AFTER the offload;
                // hoisting it to before is LX-equivalent for every consumer (the seed's
                // only readers are the skipped loop bodies of this and sibling offloaded
                // loops). m>1 only: at m==1 the offload may fall through to the
                // interpreter's `scf.for`, whose body DOES read the seed (the matmul's
                // `outs`) — and an m==1 charge is `n` elements, never the problem.
                if info.m > 1
                    && let Some(&seed) = op.operands.get(3)
                {
                    self.ctx.forget(seed);
                }
                match crate::metal::run_matmul_loop(info, &mut self.ctx) {
                    Ok(()) => {
                        if let Some(dead) = self.dies_at.get(this_idx) {
                            for &id in dead {
                                self.ctx.forget(id);
                            }
                        }
                        continue;
                    }
                    Err(e) if info.m > 1 => {
                        return Err(format!(
                            "full-M GEMM offload failed for m={} (%{}): {e}; \
                             refusing the row-0-only interpreter fallback",
                            info.m,
                            info.out_ssa.get()
                        ));
                    }
                    // m == 1: the interpreter scf.for below computes the single row
                    // correctly, so fall through to it.
                    Err(_) => {}
                }
            }
            // Map-window GPU fusion: at a window's TRIGGER op, run the whole window
            // as one fused kernel (its loads/plumbing already ran, populating the
            // live-ins). A trigger failure is FATAL — the rest of the window's ops
            // were skipped, so there's no interpreter result to fall back to.
            //
            // Liveness for window ops is DEFERRED to the trigger: a live-in tile
            // whose last use is an earlier (skipped) window op must not be freed
            // before the fused kernel reads it. So skipped ops accumulate their
            // indices in `pending_skip` and we reclaim the whole window's dead
            // values only AFTER the kernel has run.
            #[cfg(metal)]
            if let Some(mrk) = map_triggers.get(&this_idx) {
                crate::metal::run_map_region_gpu(mrk, &mut self.ctx, env)?;
                pending_skip.push(this_idx);
                for idx in pending_skip.drain(..) {
                    if let Some(dead) = self.dies_at.get(idx) {
                        for &id in dead {
                            self.ctx.forget(id);
                        }
                    }
                }
                continue;
            }
            // A non-trigger op inside a fused window: its value is subsumed by the
            // fused kernel run at the trigger, so don't execute it. Defer its
            // liveness reclaim to the trigger (see above).
            #[cfg(metal)]
            if map_skip.contains(&this_idx) {
                pending_skip.push(this_idx);
                continue;
            }
            // Attention-island offloads: a PLAIN (not scf.for-nested) matmul,
            // a softmax row reduce, or a transpose runs on the GPU instead of the
            // interpreter. Each falls through to `execute_op` on any failure
            // (no device, unsupported shape) so correctness is preserved. These
            // ops are window boundaries (never inside a fused map window), so
            // they never collide with the map_skip/trigger handling above.
            #[cfg(metal)]
            if (gpu_plain_matmul
                && op.op_type == OpKind::LinalgMatmul
                && crate::metal::run_plain_matmul_gpu(op, &mut self.ctx).is_ok())
                || (gpu_reduce
                    && op.op_type == OpKind::LinalgReduce
                    && crate::metal::run_reduce_gpu(op, &mut self.ctx).is_ok())
                || (gpu_transpose
                    && op.op_type == OpKind::LinalgTranspose
                    && crate::metal::run_transpose_gpu(op, &mut self.ctx).is_ok())
            {
                if let Some(dead) = self.dies_at.get(this_idx) {
                    for &id in dead {
                        self.ctx.forget(id);
                    }
                }
                continue;
            }
            if is_comm_op(op.op_type) {
                // Charge the comm op's latency once (it doesn't go through
                // execute_op). Cost is derived from the operand tile + grid size.
                if let Some(tracker) = env.tracker {
                    let operands: Vec<Option<Value>> = op
                        .operands
                        .iter()
                        .map(|&n| self.ctx.get_value(n).ok().cloned())
                        .collect();
                    // Comm ops aren't in the dispatch table; their class is Comm.
                    tracker.borrow_mut().record_op(
                        self.ctx.core_id,
                        op.op_type,
                        crate::latency::LatencyCategory::Comm,
                        &None,
                        &operands,
                    );
                }
                let mut comm = make_comm_op(op, &self.ctx, env)?;
                match comm.step(&mut self.ctx, env, None)? {
                    CommStep::Recv(req) => {
                        self.active = Some((comm, op.result));
                        return Ok(Poll::Block(req.get()));
                    }
                    CommStep::Done(val) => bind_result(&mut self.ctx, op.result, *val)?,
                }
            } else if (op.op_type == OpKind::ScfFor || op.op_type == OpKind::ScfIf)
                && op.regions.iter().any(|r| region_has_comm(r))
            {
                // Comm-bearing control flow (#133): drive it as a resumable region
                // so the inner collective's recvs bubble up to the scheduler. On
                // suspend, park the runner; on completion, reclaim dies_at below.
                let mut driver = RegionCommDriver::new(this_idx, ops, &mut self.ctx)?;
                match driver.drive(ops, &mut self.ctx, env, None)? {
                    CommStep::Recv(req) => {
                        self.active_region = Some(driver);
                        self.active_region_idx = this_idx;
                        return Ok(Poll::Block(req.get()));
                    }
                    CommStep::Done(_) => { /* fall through to dies_at reclaim */ }
                }
            } else {
                // Name the OP in any failure: the op-level errors below carry an SSA and a shape,
                // neither of which says which operation built it.
                execute_op(op, &mut self.ctx, env).map_err(|e| format!("{:?}: {e}", op.op_type))?;
            }
            // Reclaim LX for every value that just went dead at this op.
            if let Some(dead) = self.dies_at.get(this_idx) {
                for &id in dead {
                    self.ctx.forget(id);
                }
            }
        }
        Ok(Poll::Done)
    }
}

/// Compute, for a top-level op list, which SSA values become dead after each op
/// — i.e. `dies_at[i]` lists every value whose LAST use (as an operand, counting
/// uses nested in regions) is op `i`. A value never read after definition dies at
/// its own op. Used to reclaim LX as a fused function streams through, instead of
/// holding every intermediate resident. Values defined inside regions are managed
/// by region scope pop and are not tracked here.
fn compute_dies_at(ops: &[Operation]) -> Vec<Vec<Ssa>> {
    // Recursively record the highest TOP-LEVEL index at which each value is used.
    // Uses come from operands AND from the attributes that NAME values (`iter_var`
    // / `iter_args` / `result_names` / a dynamic `sizes_dyn`) — missing those frees
    // a value too early. Recognizing those by a leading `%` on a string attribute
    // would both over-match and under-match; an [`Attr::Ssas`] IS
    // the list of values the attribute names, so the walk is exact.
    fn note_uses(op: &Operation, top_idx: usize, last_use: &mut HashMap<Ssa, usize>) {
        for &operand in op.operands {
            last_use.insert(operand, top_idx);
        }
        for (_, attr) in op.attributes {
            if let crate::ir::Attr::Ssas(xs) = attr {
                for &x in *xs {
                    last_use.insert(x, top_idx);
                }
            }
        }
        for region in op.regions {
            for inner in *region {
                note_uses(inner, top_idx, last_use);
            }
        }
    }
    let mut last_use: HashMap<Ssa, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        note_uses(op, i, &mut last_use);
    }
    // A defined-but-never-used value dies at its own op (still tracked LX to free).
    for (i, op) in ops.iter().enumerate() {
        if let Some(r) = op.result {
            last_use.entry(r).or_insert(i);
        }
    }
    let mut dies_at = vec![Vec::new(); ops.len()];
    for (name, idx) in last_use {
        dies_at[idx].push(name);
    }
    dies_at
}

/// Bind a comm op's result value to its SSA name, tracking LX for Tiles
/// (mirrors the binding `execute_op` / `_store` perform).
fn bind_result(ctx: &mut CoreContext, name: Option<Ssa>, val: Option<Value>) -> Result<(), String> {
    if let (Some(name), Some(val)) = (name, val) {
        if let Value::Tile(t) = &val {
            // Name the tile SHAPE in an LX refusal — the charge is a product, so only the shape
            // says which emitted tile is too big.
            ctx.track_lx(name, t.size_bytes() as i64)
                .map_err(|e| format!("{e} (tile {:?})", t.shape))?;
        }
        ctx.set_value(name, val);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Persistent worker pool for the cores of a comm-free multi-core grid (the
// attention nodes, grid=[H,1]). The H cores are independent — each reads the
// shared (read-only) weights/inputs and writes DISJOINT outputs — so they run
// concurrently instead of one-at-a-time. The pool is spawned once per thread and
// reused across every segment/pass (no per-segment thread spawning); workers
// drain a shared job queue, and `run_all` submits the cores and BLOCKS until all
// finish, so the raw pointers each job carries outlive the workers' use of them.
// ---------------------------------------------------------------------------

/// One core's work: type-erased raw pointers to its in-place runner, the ops
/// slice, and the env (all `!Send` via interior `Rc`, shared read-only/disjointly).
#[derive(Clone, Copy)]
struct CoreWork {
    runner: *mut CoreRunner,
    ops: *const [Operation<'static>],
    env: *const std::ffi::c_void,
}
// SAFETY: each item targets a distinct in-place runner; the shared state it
// touches is disjoint-or-read-only, and `run_all` blocks until every job is done.
unsafe impl Send for CoreWork {}

fn run_core(w: CoreWork) -> Result<(), String> {
    // SAFETY: distinct runner per job; ops/env read-only; submitter blocks on join.
    let runner = unsafe { &mut *w.runner };
    let ops = unsafe { &*w.ops };
    let env = unsafe { &*(w.env as *const ExecutionEnv) };
    match runner.step(ops, env, None)? {
        Poll::Done => Ok(()),
        Poll::Block(_) => Err("parallel core unexpectedly blocked in a comm-free segment".into()),
    }
}

type Job = Box<dyn FnOnce() + Send + 'static>;

struct WorkerPool {
    queue: std::sync::Arc<(
        std::sync::Mutex<std::collections::VecDeque<Job>>,
        std::sync::Condvar,
    )>,
}

impl WorkerPool {
    fn new(n: usize) -> Self {
        let queue = std::sync::Arc::new((
            std::sync::Mutex::new(std::collections::VecDeque::new()),
            std::sync::Condvar::new(),
        ));
        for _ in 0..n.max(1) {
            let q = queue.clone();
            // Daemon worker: loops forever, killed at process exit (handle dropped).
            std::thread::spawn(move || {
                loop {
                    let job: Job = {
                        let (lock, cv) = &*q;
                        let mut g = lock.lock().unwrap();
                        while g.is_empty() {
                            g = cv.wait(g).unwrap();
                        }
                        g.pop_front().unwrap()
                    };
                    job();
                }
            });
        }
        WorkerPool { queue }
    }

    /// Submit every core and block until all complete; results in submission order.
    fn run_all(&self, items: Vec<CoreWork>) -> Vec<Result<(), String>> {
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<(), String>)>();
        {
            let (lock, cv) = &*self.queue;
            let mut g = lock.lock().unwrap();
            for (i, w) in items.into_iter().enumerate() {
                let tx = tx.clone();
                g.push_back(Box::new(move || {
                    let _ = tx.send((i, run_core(w)));
                }));
            }
            cv.notify_all();
        }
        let mut results: Vec<Result<(), String>> = (0..n).map(|_| Ok(())).collect();
        for _ in 0..n {
            let (i, r) = rx.recv().unwrap();
            results[i] = r;
        }
        results
    }
}

thread_local! {
    static WORKER_POOL: std::cell::OnceCell<WorkerPool> = const { std::cell::OnceCell::new() };
    /// Set while a caller GUARANTEES the cores will not mutate shared state that the
    /// worker pool races on — specifically that every HBM stick is PRE-ALLOCATED, so
    /// no core calls `hbm.allocate()` during the parallel section. The resident
    /// executor sets this (it allocates every tensor's stick once at construction);
    /// `execute_function` (fresh HBM, lazy per-op allocation) leaves it false, so the
    /// grid runs serial there — the only path where concurrent allocation corrupted
    /// the heap (the layernorm SIGABRT). Default OFF (safe).
    static PARALLEL_SAFE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark the current thread's grid execution as parallel-safe (pre-allocated HBM),
/// returning the prior value so callers can restore it (RAII guard). See
/// [`PARALLEL_SAFE`].
pub fn set_parallel_safe(on: bool) -> bool {
    PARALLEL_SAFE.with(|c| c.replace(on))
}

/// Collect the SSA results whose pointwise f16 landing is the card's **DLF16
/// grid** — the rmsnorm scalar chain's sticks: the square `x·x`, the `·INV_D`
/// mean, and the `+ eps` sum.
///
/// # THE CARD FACT
///
/// On card those three values never touch an IEEE-f16 unit. The square and the
/// `1/cols` scale ride the exx2 reduce's own DLF16 accumulator
/// (`summeanmaxexx2.ddl`, `exx2_fwd.smc`); the `+ eps` add is a 16-bit-mode
/// SEN169 pointwise op (`PE_FMUL … tgtlx=result`); every value the chain
/// exchanges therefore carries `SEN169_FP16`'s 9-bit mantissa and 2⁻³⁰ normal
/// floor. The emulator's mirror materializes them as separate f16-typed
/// pointwise ops, and `Tile::compute`'s IEEE grid is the WRONG grid for them at
/// small magnitudes: a gemma-4 epsilon (1e-6) plus its mean-of-squares sits in
/// IEEE f16's SUBNORMAL band (6% relative steps at 1e-6) where DLF16 is still
/// normal (0.2% steps) — the IEEE model puts a +1% scale error on the
/// reciprocal, which the numeric gate convicted on gemma-4's tiny probes (mean
/// ~ eps: the one regime real weights never visit, where the eps term carries
/// the sum). `rinv`, `xn` and the gain multiply are NOT collected — they are
/// DLF16 on the card too (every fp16 tensor's device format is SEN169), and
/// leaving them on the storage grid here is the DEFERRED global store-grid
/// decision's residue, not a card fact. The deferral is inert in the gate: the
/// golden's own F16-stick law rounds node outputs on the same IEEE grid, so at
/// O(1) magnitudes the grids cancel on both sides of the comparison.
///
/// # THE SHAPE
///
/// The same four discriminators the door's own chain proof uses
/// (`ktir-superdsc`'s `program_rmsnorm_chains`, re-derived here because the
/// emulator cannot depend on the door's crate — a re-derivation that is
/// PINNED, not merely claimed: the spyre crate's recognizer-parity test runs
/// this walk and the door's recognizer over the same shipped programs and
/// asserts the two agree, which is also why this walk is `pub`): the chain rooted at
/// `math.rsqrt`, whose operand is an `arith.addf` adding one splatted constant
/// (the eps) to a value produced by an `arith.mulf` scaling a SUM-reduce by
/// exactly `1/cols`, over a square whose two operands are the SAME value. A
/// chain that almost matches contributes nothing — the walk is a filter, not a
/// refusal, because the executor runs whatever it is handed. The raw reduce
/// result is NOT collected: the reduce's own landing arm already holds it on
/// the DLF16 accumulator grid (`linalg::reduce`'s fma-class law).
pub fn rmsnorm_scalar_sticks(ops: &[Operation<'static>]) -> std::collections::HashSet<Ssa> {
    let mut sticks = std::collections::HashSet::new();
    let def_of = |s: Ssa| ops.iter().find(|o| o.result == Some(s));
    let splat_value = |s: Ssa| -> Option<f64> {
        let sp = def_of(s)?;
        if sp.op_type != OpKind::TensorSplat {
            return None;
        }
        let c = def_of(*sp.operands.first()?)?;
        if c.op_type != OpKind::ArithConstant {
            return None;
        }
        c.attributes.iter().find_map(|(k, v)| match (k, v) {
            (AttrKey::Value, Attr::Float(x)) => Some(*x),
            _ => None,
        })
    };
    for root in ops.iter().filter(|o| o.op_type == OpKind::MathRsqrt) {
        // `rsqrt(add)`. A root over anything else is a plain elementwise rsqrt.
        let Some(add) = root.operands.first().copied().and_then(def_of) else {
            continue;
        };
        if add.op_type != OpKind::ArithAddf {
            continue;
        }
        // `mean + eps`: exactly one splatted constant, the other the mean.
        let (eps, ms) = {
            let mut e = None;
            let mut m = None;
            for &s in add.operands.iter() {
                match splat_value(s) {
                    Some(v) => e = Some(v),
                    None => m = Some(s),
                }
            }
            (e, m)
        };
        let (Some(_eps), Some(ms)) = (eps, ms) else {
            continue;
        };
        // `ms = <reduce> · INV_D`.
        let Some(scale) = def_of(ms) else {
            continue;
        };
        if scale.op_type != OpKind::ArithMulf {
            continue;
        }
        let (inv_d, red_v) = {
            let mut d = None;
            let mut r = None;
            for &s in scale.operands.iter() {
                match splat_value(s) {
                    Some(v) => d = Some(v),
                    None => r = Some(s),
                }
            }
            (d, r)
        };
        let (Some(inv_d), Some(red_v)) = (inv_d, red_v) else {
            continue;
        };
        let Some(red) = def_of(red_v) else {
            continue;
        };
        if red.op_type != OpKind::LinalgReduce {
            continue;
        }
        // The reduction is a SUM — a max/min in that slot is not a mean of squares.
        let sum = red
            .attributes
            .iter()
            .any(|(k, v)| matches!((k, v), (AttrKey::ReduceFn, Attr::Op(OpKind::ArithAddf))));
        if !sum {
            continue;
        }
        // The square: the reduce reads an `x·x`, same value on both sides.
        let Some(sq) = red.operands.first().copied().and_then(def_of) else {
            continue;
        };
        if sq.op_type != OpKind::ArithMulf {
            continue;
        }
        let [sa, sb] = sq.operands[..] else {
            continue;
        };
        if sa != sb {
            continue;
        }
        // The divisor is `1/cols` for the squared tile — checked numerically
        // against the square's own trailing dim, the door's law: a different
        // multiplier makes the program something other than a mean of squares,
        // and this walk must not claim its sticks. The multiplier is stated as
        // the constant's f16 image — the f16 grid is the only one an f16-typed
        // program constant lands on, the same law the parity test's eps check
        // states — which equals exact `1/cols` exactly when cols is a power of
        // two. A non-power-of-two width (gemma-4's 3840) can therefore state
        // only f16(1/cols), so both spellings are admitted; every other
        // multiplier differs from both by far more than an f16 ulp and stays
        // refused.
        let cols = match sq.result_type {
            Some(IrType::Tensor { dims, .. }) if !dims.is_empty() => dims[dims.len() - 1] as f64,
            _ => continue,
        };
        let inv_cols = (1.0f64 / cols) as f32;
        let inv_cols_f16 =
            crate::codec::f16_units_to_f32(&crate::codec::f32_to_f16_units(&[inv_cols]))[0];
        let inv_d = inv_d as f32;
        if inv_d != inv_cols && inv_d != inv_cols_f16 {
            continue;
        }
        for v in [sq.result, scale.result, add.result].into_iter().flatten() {
            sticks.insert(v);
        }
    }
    sticks
}

/// The execution inputs the two entries below share — one struct so the shared
/// body stays under clippy's argument budget without duplicating a line of it.
struct CommRun<'a> {
    grid: &'a GridExecutor,
    mem: &'a SpyreMemoryHierarchy,
    ops: &'a [Operation<'static>],
    input_ptrs: &'a [(Ssa, Value)],
    dispatch: &'a Dispatch,
}

/// Drive all cores to completion, resolving cross-core recvs. Port of
/// `GridExecutor.execute_with_communication`. Cores with no comm op simply run
/// to completion on the first advance.
///
/// LX model: whole tiles — every intermediate tile the interpreter binds
/// charges its full shape into the executing core's scratchpad. This is the
/// legacy interpreter model and remains the law for every path that was not
/// lowered through the superdsc emission (the per-node interpreter, the
/// resident's native decomposed arm, tests, the Metal offload). Emission-lowered
/// fused segments must call [`execute_with_communication_pinned`] instead.
pub fn execute_with_communication(
    grid: &GridExecutor,
    mem: &SpyreMemoryHierarchy,
    ops: &[Operation<'static>],
    input_ptrs: &[(Ssa, Value)],
    dispatch: &Dispatch,
    tracker: Option<&std::cell::RefCell<crate::latency::LatencyTracker>>,
    precomputed_key: Option<u64>,
) -> Result<(), String> {
    execute_with_communication_impl(
        &CommRun {
            grid,
            mem,
            ops,
            input_ptrs,
            dispatch,
        },
        tracker,
        precomputed_key,
        None,
    )
}

/// [`execute_with_communication`] for the resident's FUSED segments — the
/// card's LX placement, and this function's ONLY mode (auditor ruling
/// 2026-10-27): every intermediate the segment binds is an HBM synth region
/// on the device (the emission minted no LX pin for it), so tiles charge
/// nothing; each core instead pays `pin_window_bytes` — the emission's own pin
/// window (op-local slot classes + core-local pins), the same budget the
/// bake's `lx_window_fits` guard proved at `#[forward]` expansion. The bytes
/// are READ FROM THE BUNDLE's baked layout by the caller, never inferred from
/// shape. The charge is a redundant proof by design: the bake already refused
/// a window that did not fit, so if this ever refuses, the two budgets
/// disagree — a defect either way, and the error names it. No `tracker`: the
/// pinned path is the resident decode/prefill hot loop, which never meters.
///
/// ⭐ AND THE CARD's WIDEN MODEL: this entry — fused segments of BAKED bundles
/// only — arms [`ConvertModel::Card`], the lane-permuted `dl16tofp32` (see the
/// enum's doc for why every such extf staggers unconditionally). Every other
/// run stays IEEE.
pub fn execute_with_communication_pinned(
    grid: &GridExecutor,
    mem: &SpyreMemoryHierarchy,
    ops: &[Operation<'static>],
    input_ptrs: &[(Ssa, Value)],
    dispatch: &Dispatch,
    precomputed_key: Option<u64>,
    pin_window_bytes: u64,
) -> Result<(), String> {
    execute_with_communication_impl(
        &CommRun {
            grid,
            mem,
            ops,
            input_ptrs,
            dispatch,
        },
        None,
        precomputed_key,
        Some(pin_window_bytes),
    )
}

/// Shared body of the two public entries above. `pin_window` is NOT a mode
/// flag: `None` is reachable only through [`execute_with_communication`]
/// (whole-tile accounting) and `Some(bytes)` only through
/// [`execute_with_communication_pinned`] (pin-window accounting) — the public
/// functions ARE the mode, and nothing else in the crate passes this through.
/// The widen model rides the same mode: the pinned entry is the card-modeling
/// fused-segment path, so it alone arms [`ConvertModel::Card`].
fn execute_with_communication_impl(
    run: &CommRun,
    tracker: Option<&std::cell::RefCell<crate::latency::LatencyTracker>>,
    precomputed_key: Option<u64>,
    pin_window: Option<u64>,
) -> Result<(), String> {
    let &CommRun {
        grid,
        mem,
        ops,
        input_ptrs,
        dispatch,
    } = run;
    // The rmsnorm scalar chain's DLF16 landings (see the walk's doc) — computed
    // for the very ops this run executes, so fused-segment SSA renames cannot
    // detach the set from the values it names.
    let dlf16_sticks = rmsnorm_scalar_sticks(ops);
    // The card's widen model rides the entry's mode (see the impl doc): the
    // pinned entry — fused segments of baked bundles — is the card path.
    let convert_model = if pin_window.is_some() {
        ConvertModel::Card
    } else {
        ConvertModel::Ieee
    };
    let env = match tracker {
        Some(t) => ExecutionEnv::with_tracker(dispatch, grid, t)
            .with_dlf16_sticks(&dlf16_sticks)
            .with_convert_model(convert_model),
        None => ExecutionEnv::new(dispatch, grid)
            .with_dlf16_sticks(&dlf16_sticks)
            .with_convert_model(convert_model),
    };
    let num_cores = grid.num_cores.max(1);

    // Structural fingerprint of this segment's ops — shared by every per-segment
    // plan cache (liveness + Metal schedule/fusion). The resident executor owns
    // its segments for its whole lifetime and precomputes this once per segment
    // (instance-scoped, so no cross-program pointer aliasing), passing it in;
    // other callers pass None and we hash the ops tree here.
    let plan_key = precomputed_key.unwrap_or_else(|| plan_key(ops));

    // Liveness for LX reclaim (identical for every core) — see `CoreRunner::dies_at`.
    // Memoized across passes.
    let dies_at = cached_dies_at(ops, plan_key);

    // Per-function operand use-counts for consume-on-last-use (#134). Identical for
    // every core; built once and installed into each core's context below.
    let use_counts = build_use_counts(ops);

    let mut runners: BTreeMap<usize, CoreRunner> = BTreeMap::new();
    for core_id in 0..num_cores {
        let mut ctx = CoreContext::new(
            core_id,
            grid.linear_to_grid(core_id),
            Rc::clone(&mem.hbm),
            mem.get_lx(core_id),
            mem.lx_scratchpads.clone(),
        );
        // The `unique_sticks` latency sideband is only read when metering; skip
        // its per-element stick `HashSet` on untracked runs (resident decode/
        // prefill), where it's pure overhead on the load/store gather hot path.
        ctx.set_track_sticks(env.tracker.is_some());
        ctx.set_use_counts(&use_counts);
        // Pinned entries (the resident fused path): suppress per-tile LX and
        // charge the bundle's pin window instead — the card's placement. Whole-
        // tile callers constructed the context above with the default (tiles)
        // and skip this arm entirely.
        if let Some(bytes) = pin_window {
            ctx.charge_pin_window_only();
            ctx.charge_lx_pin_window(bytes)?;
        }
        for (name, val) in input_ptrs {
            ctx.set_value(*name, val.clone());
        }
        runners.insert(
            core_id,
            CoreRunner {
                ctx,
                op_idx: 0,
                active: None,
                active_region: None,
                active_region_idx: 0,
                dies_at: Rc::clone(&dies_at),
                plan_key,
            },
        );
    }

    let mut messages: HashMap<(usize, usize), VecDeque<Tile>> = HashMap::new();
    let mut waiting: HashMap<usize, usize> = HashMap::new(); // core -> src it waits on

    // Helper: advance one core and route its sends / record its block state.
    fn advance(
        core_id: usize,
        incoming: Option<Tile>,
        runners: &mut BTreeMap<usize, CoreRunner>,
        messages: &mut HashMap<(usize, usize), VecDeque<Tile>>,
        waiting: &mut HashMap<usize, usize>,
        ops: &[Operation<'static>],
        env: &ExecutionEnv,
    ) -> Result<(), String> {
        let runner = runners.get_mut(&core_id).expect("live core");
        let poll = runner.step(ops, env, incoming)?;
        for (dst, tile) in runner.ctx.drain_outbox() {
            messages.entry((core_id, dst)).or_default().push_back(tile);
        }
        match poll {
            Poll::Block(src) => {
                waiting.insert(core_id, src);
            }
            Poll::Done => {
                runners.remove(&core_id);
            }
        }
        Ok(())
    }

    // Comm-free multi-core grid (the attention nodes, grid=[H,1] with no
    // send/recv): the H cores are INDEPENDENT — each reads the shared (read-only)
    // weights/inputs and writes DISJOINT outputs — so run them across CPU threads
    // instead of the serial loop below. Core 0 runs serially FIRST to warm the
    // shared intern table (so the parallel cores only hit it, never insert) and to
    // materialize the shared output allocation; cores 1..N run on the persistent
    // pool, each driving its in-place `CoreRunner` via a raw pointer (the shared
    // cells are borrowed, never cloned, during a step, and `UnsafeShared` drops the
    // borrow flag so disjoint concurrent access is sound). Skipped for the
    // latency-metered path (`tracker` is Some), which must stay serial.
    // The multi-core worker-pool path shares HBM/intern/LX across threads via
    // `UnsafeShared`. That is sound ONLY when no core allocates in the shared HBM
    // during the parallel section (concurrent `hbm.allocate()` races the allocator →
    // heap corruption, the layernorm SIGABRT). The resident executor PRE-ALLOCATES
    // every stick and sets `PARALLEL_SAFE`, so its attention cores only write disjoint
    // pre-existing sticks — safe and ~3.5x faster. `execute_function` (fresh HBM, lazy
    // allocation) leaves it off → serial. `KTIR_PARALLEL_CORES` force-enables it.
    let parallel_ok = PARALLEL_SAFE.with(std::cell::Cell::get)
        || std::env::var_os("KTIR_PARALLEL_CORES").is_some();
    if num_cores > 1
        && env.tracker.is_none()
        && parallel_ok
        && !ops.iter().any(|o| is_comm_op(o.op_type))
    {
        advance(
            0,
            None,
            &mut runners,
            &mut messages,
            &mut waiting,
            ops,
            &env,
        )?;
        let env_ptr = &env as *const ExecutionEnv as *const std::ffi::c_void;
        let ops_ptr = ops as *const [Operation<'static>];
        let works: Vec<CoreWork> = (1..num_cores)
            .filter_map(|c| {
                runners.get_mut(&c).map(|r| CoreWork {
                    runner: r as *mut CoreRunner,
                    ops: ops_ptr,
                    env: env_ptr,
                })
            })
            .collect();
        let results = WORKER_POOL.with(|cell| {
            let pool = cell.get_or_init(|| {
                let n = std::thread::available_parallelism()
                    .map(|x| x.get())
                    .unwrap_or(8);
                WorkerPool::new(n)
            });
            pool.run_all(works)
        });
        for r in results {
            r?;
        }
        return Ok(());
    }

    // Initial pass: run every core to its first block (or completion).
    for core_id in 0..num_cores {
        advance(
            core_id,
            None,
            &mut runners,
            &mut messages,
            &mut waiting,
            ops,
            &env,
        )?;
    }

    // Deliver messages and resume until all cores finish.
    while !runners.is_empty() {
        let live: Vec<usize> = runners.keys().copied().collect();
        let mut progressed = false;
        for core_id in live {
            if let Some(&src) = waiting.get(&core_id)
                && let Some(q) = messages.get_mut(&(src, core_id))
                && let Some(tile) = q.pop_front()
            {
                if q.is_empty() {
                    messages.remove(&(src, core_id));
                }
                waiting.remove(&core_id);
                advance(
                    core_id,
                    Some(tile),
                    &mut runners,
                    &mut messages,
                    &mut waiting,
                    ops,
                    &env,
                )?;
                progressed = true;
            }
        }
        if !progressed {
            let desc = waiting
                .iter()
                .map(|(c, s)| format!("core {c} waiting on recv from core {s}"))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!("Deadlock detected: {desc}"));
        }
    }
    Ok(())
}

/// Run a function's ops for a SINGLE compute-tile (`tile` = one grid core) to
/// completion. The compute-tile dataflow executor uses this to stream ONE
/// token-row through a node — `get_compute_tile_id` returns `tile`, so the node's
/// `scf.for` computes that row's slice, and the GEMM runs on the CPU (cblas/AMX),
/// NOT as a batched GPU dispatch (grid >1 so the matmul-loop offload is off, just
/// as for the head-parallel path). Comm-free only.
pub fn execute_function_single_tile(
    grid: &GridExecutor,
    mem: &SpyreMemoryHierarchy,
    ops: &[Operation<'static>],
    input_ptrs: &[(Ssa, Value)],
    dispatch: &Dispatch,
    tile: usize,
    precomputed_key: Option<u64>,
) -> Result<(), String> {
    // The rmsnorm scalar chain's DLF16 landings, same law as the segment loop's
    // entry (`execute_with_communication`) — this path runs the SAME functions'
    // ops per compute-tile.
    let dlf16_sticks = rmsnorm_scalar_sticks(ops);
    let env = ExecutionEnv::new(dispatch, grid).with_dlf16_sticks(&dlf16_sticks);
    let pk = precomputed_key.unwrap_or_else(|| plan_key(ops));
    let dies_at = cached_dies_at(ops, pk);
    let mut ctx = CoreContext::new(
        tile,
        grid.linear_to_grid(tile),
        Rc::clone(&mem.hbm),
        mem.get_lx(tile),
        mem.lx_scratchpads.clone(),
    );
    ctx.set_track_sticks(false);
    for (name, val) in input_ptrs {
        ctx.set_value(*name, val.clone());
    }
    let mut runner = CoreRunner {
        ctx,
        op_idx: 0,
        active: None,
        active_region: None,
        active_region_idx: 0,
        dies_at: Rc::clone(&dies_at),
        plan_key: pk,
    };
    match runner.step(ops, &env, None)? {
        Poll::Done => Ok(()),
        Poll::Block(_) => Err("single-tile: unexpected block in a comm-free node".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtypes::DType;
    use crate::test_support::Ops as TestOps;

    /// Run a scheduler over per-core seed bindings, returning each core's final
    /// scope value for `result_name`. A test harness that keeps the contexts so
    /// results stay inspectable (unlike `execute_with_communication`, whose
    /// cores write to shared HBM rather than returning values).
    fn run_capturing(
        grid: &GridExecutor,
        mem: &SpyreMemoryHierarchy,
        ops: &[Operation<'static>],
        seeds: &[Vec<(Ssa, Value)>],
        result_name: Ssa,
    ) -> Vec<Option<Value>> {
        let dispatch = Dispatch::new();
        let env = ExecutionEnv::new(&dispatch, grid);
        let n = grid.num_cores;
        // This harness reads results back as SSA values from the captured
        // contexts (not from HBM), so it must NOT reclaim dead values — keep
        // every value alive (empty schedule = no reclaim).
        let dies_at = Rc::new(Vec::new());
        let mut runners: Vec<CoreRunner> = (0..n)
            .map(|core_id| {
                let mut ctx = CoreContext::new(
                    core_id,
                    grid.linear_to_grid(core_id),
                    Rc::clone(&mem.hbm),
                    mem.get_lx(core_id),
                    mem.lx_scratchpads.clone(),
                );
                for (name, val) in &seeds[core_id] {
                    ctx.set_value(*name, val.clone());
                }
                CoreRunner {
                    ctx,
                    op_idx: 0,
                    active: None,
                    active_region: None,
                    active_region_idx: 0,
                    dies_at: Rc::clone(&dies_at),
                    plan_key: plan_key(ops),
                }
            })
            .collect();

        let mut messages: HashMap<(usize, usize), VecDeque<Tile>> = HashMap::new();
        let mut waiting: HashMap<usize, usize> = HashMap::new();
        let mut done = vec![false; n];

        let advance_one = |runners: &mut Vec<CoreRunner>,
                           messages: &mut HashMap<(usize, usize), VecDeque<Tile>>,
                           waiting: &mut HashMap<usize, usize>,
                           done: &mut [bool],
                           core_id: usize,
                           incoming: Option<Tile>|
         -> Result<(), String> {
            let poll = runners[core_id].step(ops, &env, incoming)?;
            for (dst, tile) in runners[core_id].ctx.drain_outbox() {
                messages.entry((core_id, dst)).or_default().push_back(tile);
            }
            match poll {
                Poll::Block(src) => {
                    waiting.insert(core_id, src);
                }
                Poll::Done => {
                    done[core_id] = true;
                }
            }
            Ok(())
        };

        for core_id in 0..n {
            advance_one(
                &mut runners,
                &mut messages,
                &mut waiting,
                &mut done,
                core_id,
                None,
            )
            .unwrap();
        }
        let mut guard = 0;
        while done.iter().any(|d| !d) {
            let mut progressed = false;
            for core_id in 0..n {
                if done[core_id] {
                    continue;
                }
                if let Some(&src) = waiting.get(&core_id)
                    && let Some(q) = messages.get_mut(&(src, core_id))
                    && let Some(tile) = q.pop_front()
                {
                    if q.is_empty() {
                        messages.remove(&(src, core_id));
                    }
                    waiting.remove(&core_id);
                    advance_one(
                        &mut runners,
                        &mut messages,
                        &mut waiting,
                        &mut done,
                        core_id,
                        Some(tile),
                    )
                    .unwrap();
                    progressed = true;
                }
            }
            assert!(progressed, "deadlock: {waiting:?}");
            guard += 1;
            assert!(guard < 1000, "runaway scheduler");
        }

        runners
            .iter()
            .map(|r| r.ctx.get_value(result_name).ok().cloned())
            .collect()
    }

    #[test]
    fn ring_reduce_4_cores_sums_to_all() {
        // Worked example from RingReduceBackend: starting 1,2,3,4 -> every core 10.
        let mut ops = TestOps::new();
        let grid = GridExecutor::new((4, 1, 1));
        let mem = SpyreMemoryHierarchy::new(4);
        let group = Value::Tuple((0..4i64).map(Value::Index).collect());
        let (t, g) = (ops.ssa("%t"), ops.ssa("%g"));
        let seeds: Vec<Vec<(Ssa, Value)>> = (0..4)
            .map(|c| {
                vec![
                    (
                        t,
                        Value::Tile(Tile::compute(vec![(c + 1) as f32], DType::F32, vec![1])),
                    ),
                    (g, group.clone()),
                ]
            })
            .collect();
        let r = ops.ssa("%r");
        let stmts = vec![ops.op(Some("%r"), OpKind::KtdpReduce, &["%t", "%g"])];
        let results = run_capturing(&grid, &mem, &stmts, &seeds, r);
        for (c, res) in results.iter().enumerate() {
            match res {
                Some(Value::Tile(t)) => assert_eq!(t.as_f32().to_vec(), vec![10.0], "core {c}"),
                other => panic!("core {c}: expected Tile([10]), got {other:?}"),
            }
        }
    }

    #[test]
    fn ring_reduce_3_cores_vectors() {
        // 3 cores, 2-element tiles: [1,10],[2,20],[3,30] -> all [6,60].
        let mut ops = TestOps::new();
        let grid = GridExecutor::new((3, 1, 1));
        let mem = SpyreMemoryHierarchy::new(3);
        let group = Value::Tuple((0..3i64).map(Value::Index).collect());
        let starts = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
        let (t, g) = (ops.ssa("%t"), ops.ssa("%g"));
        let seeds: Vec<Vec<(Ssa, Value)>> = (0..3)
            .map(|c| {
                vec![
                    (
                        t,
                        Value::Tile(Tile::compute(starts[c].to_vec(), DType::F32, vec![2])),
                    ),
                    (g, group.clone()),
                ]
            })
            .collect();
        let r = ops.ssa("%r");
        let stmts = vec![ops.op(Some("%r"), OpKind::KtdpReduce, &["%t", "%g"])];
        let results = run_capturing(&grid, &mem, &stmts, &seeds, r);
        for (c, res) in results.iter().enumerate() {
            match res {
                Some(Value::Tile(t)) => {
                    assert_eq!(t.as_f32().to_vec(), vec![6.0, 60.0], "core {c}")
                }
                other => panic!("core {c}: {other:?}"),
            }
        }
    }

    #[test]
    fn no_comm_ops_runs_each_core_to_completion() {
        let mut ops = TestOps::new();
        let grid = GridExecutor::new((3, 1, 1));
        let mem = SpyreMemoryHierarchy::new(3);
        let dispatch = Dispatch::new();
        let a = ops.op(Some("%a"), OpKind::ArithConstant, &[]);
        let a = ops.attr(a, AttrKey::Value, crate::ir::Attr::Int(7));
        let b = ops.op(Some("%b"), OpKind::ArithAddi, &["%a", "%a"]);
        let stmts = vec![a, b];
        execute_with_communication(&grid, &mem, &stmts, &[], &dispatch, None, None).unwrap();
    }

    #[test]
    fn core_outside_group_is_identity() {
        // 2-core grid, group = {0} only; core 1 isn't in the group -> identity,
        // core 0 is a singleton group -> identity. Neither blocks.
        let mut ops = TestOps::new();
        let grid = GridExecutor::new((2, 1, 1));
        let mem = SpyreMemoryHierarchy::new(2);
        let group = Value::Tuple(vec![Value::Index(0)]);
        let (t, g) = (ops.ssa("%t"), ops.ssa("%g"));
        let seeds: Vec<Vec<(Ssa, Value)>> = (0..2)
            .map(|c| {
                vec![
                    (
                        t,
                        Value::Tile(Tile::compute(vec![(c + 1) as f32], DType::F32, vec![1])),
                    ),
                    (g, group.clone()),
                ]
            })
            .collect();
        let r = ops.ssa("%r");
        let stmts = vec![ops.op(Some("%r"), OpKind::KtdpReduce, &["%t", "%g"])];
        let results = run_capturing(&grid, &mem, &stmts, &seeds, r);
        // each core keeps its own value (no reduction)
        match &results[0] {
            Some(Value::Tile(t)) => assert_eq!(t.as_f32().to_vec(), vec![1.0]),
            o => panic!("{o:?}"),
        }
        match &results[1] {
            Some(Value::Tile(t)) => assert_eq!(t.as_f32().to_vec(), vec![2.0]),
            o => panic!("{o:?}"),
        }
    }

    // ── The rmsnorm scalar-chain law (`rmsnorm_scalar_sticks` + the DLF16
    // landing) ── two pins: the walk collects EXACTLY the chain's interior
    // sticks, and the pointwise landing for a collected stick rounds to the
    // DLF16 grid where the IEEE grid is card-untrue.
    //
    // The chain, spelled as the spliced mirror mints it:
    //   %c_eps = arith.constant 1e-6        %s_eps = tensor.splat %c_eps
    //   %c_inv = arith.constant 1/64        %s_inv = tensor.splat %c_inv
    //   %sq  = arith.mulf %x, %x            (result_type tensor<1x64xf16>)
    //   %red = linalg.reduce addf [%sq]
    //   %ms  = arith.mulf %red, %s_inv
    //   %meps = arith.addf %ms, %s_eps
    //   %r   = math.rsqrt %meps
    //   %xn  = arith.mulf %x, %r
    fn chain_ops(ops: &mut TestOps) -> Vec<Operation<'static>> {
        let c_eps = ops.op(Some("%c_eps"), OpKind::ArithConstant, &[]);
        let c_eps = ops.attr(c_eps, AttrKey::Value, Attr::Float(1e-6));
        let s_eps = ops.op(Some("%s_eps"), OpKind::TensorSplat, &["%c_eps"]);
        let c_inv = ops.op(Some("%c_inv"), OpKind::ArithConstant, &[]);
        let c_inv = ops.attr(c_inv, AttrKey::Value, Attr::Float(1.0 / 64.0));
        let s_inv = ops.op(Some("%s_inv"), OpKind::TensorSplat, &["%c_inv"]);
        let sq = ops.op(Some("%sq"), OpKind::ArithMulf, &["%x", "%x"]);
        let sq = Operation {
            result_type: Some(IrType::Tensor {
                dims: ops.arena().ints(vec![1, 64]),
                elem: DType::F16,
            }),
            ..sq
        };
        let red = ops.op(Some("%red"), OpKind::LinalgReduce, &["%sq"]);
        let red = ops.attr(red, AttrKey::ReduceFn, Attr::Op(OpKind::ArithAddf));
        let ms = ops.op(Some("%ms"), OpKind::ArithMulf, &["%red", "%s_inv"]);
        let meps = ops.op(Some("%meps"), OpKind::ArithAddf, &["%ms", "%s_eps"]);
        let r = ops.op(Some("%r"), OpKind::MathRsqrt, &["%meps"]);
        let xn = ops.op(Some("%xn"), OpKind::ArithMulf, &["%x", "%r"]);
        vec![c_eps, s_eps, c_inv, s_inv, sq, red, ms, meps, r, xn]
    }

    /// The walk collects EXACTLY the three interior sticks — the square, the
    /// scaled mean, the +eps sum — never the raw reduce result (the reduce's own
    /// landing arm already holds it DLF16), never `rinv`/`xn` (the deferred
    /// class). A mis-shaped chain — a non-splat eps, a non-square, a divisor
    /// that is not 1/cols, a max-reduce — contributes nothing.
    #[test]
    fn rmsnorm_scalar_sticks_collect_exactly_the_chain_interior() {
        let mut ops = TestOps::new();
        let _ = ops.ssa("%x"); // the chain's input tile (no defining op needed)
        let got = rmsnorm_scalar_sticks(&chain_ops(&mut ops));
        let want: std::collections::HashSet<Ssa> =
            [ops.ssa("%sq"), ops.ssa("%ms"), ops.ssa("%meps")]
                .into_iter()
                .collect();
        assert_eq!(got, want, "the walk must name exactly sq16/mean/meps");
    }

    /// The filter half: each discriminator that fails drops the WHOLE chain
    /// rather than collecting a partial set — a collected meps whose producer
    /// links do not close would round an unrelated add to the DLF16 grid.
    #[test]
    fn rmsnorm_scalar_sticks_refuse_misshaped_chains() {
        // A non-square under the reduce (`x·y`): not a mean of squares.
        let mut ops = TestOps::new();
        let _ = ops.ssa("%x");
        let _ = ops.ssa("%y");
        let mut chain = chain_ops(&mut ops);
        let sq_pos = chain
            .iter()
            .position(|o| o.op_type == OpKind::ArithMulf && o.result == Some(ops.ssa("%sq")))
            .unwrap();
        chain[sq_pos] = ops.op(Some("%sq"), OpKind::ArithMulf, &["%x", "%y"]);
        assert!(
            rmsnorm_scalar_sticks(&chain).is_empty(),
            "x·y under the reduce is not a mean of squares"
        );

        // A divisor that is not 1/cols: a different function, not a mean.
        let mut ops = TestOps::new();
        let _ = ops.ssa("%x");
        let mut chain = chain_ops(&mut ops);
        let inv_pos = chain
            .iter()
            .position(|o| o.result == Some(ops.ssa("%c_inv")))
            .unwrap();
        chain[inv_pos] = ops.attr(
            chain[inv_pos],
            AttrKey::Value,
            Attr::Float(1.0 / 32.0), // 1/cols for a 32-wide tile, not this 64-wide one
        );
        assert!(
            rmsnorm_scalar_sticks(&chain).is_empty(),
            "a divisor that is not 1/cols is not this chain"
        );

        // A max-reduce in the mean slot: not a sum.
        let mut ops = TestOps::new();
        let _ = ops.ssa("%x");
        let mut chain = chain_ops(&mut ops);
        let red_pos = chain
            .iter()
            .position(|o| o.result == Some(ops.ssa("%red")))
            .unwrap();
        chain[red_pos] = ops.attr(
            chain[red_pos],
            AttrKey::ReduceFn,
            Attr::Op(OpKind::ArithMaxf),
        );
        assert!(
            rmsnorm_scalar_sticks(&chain).is_empty(),
            "a max-reduce is not a mean of squares"
        );
    }

    /// The landing half, at the magnitudes that convicted the IEEE model: a
    /// gemma-4 eps (f16(1e-6), staged through the splat the mirror states) plus
    /// a mean-of-squares at the same scale sits in IEEE f16's SUBNORMAL band,
    /// where the card's SEN169 value is still normal. The collected stick must
    /// round DIRECTLY to the DLF16 grid — never through IEEE f16 first (a
    /// double-rounded subnormal keeps the first grid's +1% error).
    #[test]
    fn scalar_chain_sticks_land_on_the_dlf16_grid() {
        use crate::codec::round_dlf16;
        use crate::interpreter::{execute_op, single_core_context};

        let mut ops = TestOps::new();
        let chain = chain_ops(&mut ops);
        let addf = chain
            .iter()
            .find(|o| o.result == Some(ops.ssa("%meps")))
            .unwrap();
        // The mean lands DLF16-partialed and unrounded (the reduce's landing
        // arm holds it as decoded f32); the eps splat is the f16 constant the
        // mirror states — f16(1e-6) = 17·2⁻²⁴ exactly.
        // f32 has 24 mantissa bits; both literals below sit on exact f32 values, so the
        // shorter spelling IS the same bits (clippy's excessive_precision demands exactly
        // that equivalence).
        let mean = 1.11e-6_f32;
        let eps_f16 = 1.013279e-6_f32; // f16(1e-6) = 17·2⁻²⁴, exact in f32

        let mut ctx = single_core_context();
        ctx.set_value(
            ops.ssa("%ms"),
            Value::Tile(Tile::from_decoded(
                vec![mean],
                DType::F16,
                vec![1],
                None,
                None,
            )),
        );
        ctx.set_value(
            ops.ssa("%s_eps"),
            Value::Tile(Tile::compute(vec![eps_f16], DType::F16, vec![1])),
        );

        // With the stick armed: the sum lands on the DLF16 grid, which at this
        // magnitude is a DIFFERENT VALUE than the IEEE subnormal landing.
        let dispatch = Dispatch::new();
        let grid = GridExecutor::new((1, 1, 1));
        let sticks: std::collections::HashSet<Ssa> = [ops.ssa("%meps")].into_iter().collect();
        let env = ExecutionEnv::new(&dispatch, &grid).with_dlf16_sticks(&sticks);
        let got = execute_op(addf, &mut ctx, &env)
            .unwrap()
            .expect("addf produces a value");
        let sum = mean + eps_f16;
        match got {
            Value::Tile(t) => {
                assert_eq!(
                    t.as_f32().to_vec(),
                    vec![round_dlf16(sum)],
                    "the +eps stick lands DIRECTLY on the DLF16 grid"
                );
                assert_ne!(
                    t.as_f32().to_vec(),
                    vec![
                        crate::codec::f16_units_to_f32(&crate::codec::f32_to_f16_units(&[sum]))[0]
                    ],
                    "the landing must not be the IEEE subnormal grid (f16(2.1233e-6) = \
                     36·2⁻²⁴, the +1% the numeric gate convicted)"
                );
            }
            o => panic!("expected a tile, got {o:?}"),
        }

        // Without the stick armed (the direct-dispatch paths): the IEEE grid,
        // the vendor oracle's own semantics — the env channel, not the handler,
        // decides.
        let mut ctx = single_core_context();
        ctx.set_value(
            ops.ssa("%ms"),
            Value::Tile(Tile::from_decoded(
                vec![mean],
                DType::F16,
                vec![1],
                None,
                None,
            )),
        );
        ctx.set_value(
            ops.ssa("%s_eps"),
            Value::Tile(Tile::compute(vec![eps_f16], DType::F16, vec![1])),
        );
        let env = ExecutionEnv::new(&dispatch, &grid);
        let got = execute_op(addf, &mut ctx, &env)
            .unwrap()
            .expect("addf produces a value");
        match got {
            Value::Tile(t) => assert_eq!(
                t.as_f32().to_vec(),
                vec![crate::codec::f16_units_to_f32(&crate::codec::f32_to_f16_units(&[sum]))[0]],
                "an unarmed env keeps the IEEE landing"
            ),
            o => panic!("expected a tile, got {o:?}"),
        }
    }
}
