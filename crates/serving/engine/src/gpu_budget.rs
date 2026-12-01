// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral GPU memory-budget + prefill-bucket helpers.
//!
//! Pure index/arithmetic logic shared by the `Worker` implementations. Lives
//! in `scratchy-serving-engine` (which the worker crate does not cycle
//! through) so every backend can reach it without a dependency cycle.

use scratchy_core_config::SchedulerConfig;

/// The default `max_num_seqs` when no caller, backend, or device tier named one.
///
/// Mirrors Python vLLM `DEFAULT_MAX_NUM_SEQS`. A bare constant is only the
/// LAST resort: a backend that knows its own batched-decode width answers
/// first ([`Worker::max_num_seqs_override`]), and the device-tier table
/// ([`SchedulerConfig::batch_defaults`]) answers before this on backends
/// whose ladders track `max_num_seqs`.
///
/// [`Worker::max_num_seqs_override`]: crate::worker::Worker::max_num_seqs_override
pub const BASE_MAX_NUM_SEQS: usize = SchedulerConfig::DEFAULT_MAX_NUM_SEQS;

/// The KV floor the OOM guard's flag hint reserves: at least this much of the
/// device budget must stay spendable on KV, not per-sequence state. ONE home
/// — both the load-time default resolver and the guard's refusal hint
/// subtract it, so the default and the refusal can never disagree about
/// what "affordable" means.
pub const KV_FLOOR_BYTES: usize = 1 << 30;

/// The redundancy buffer every budget leaves unclaimed beside weights, activations and KV
/// ([`compute_available_kv_bytes`]): ONE home, read by the KV formula, the width resolver and the
/// held-budget law ([`held_ceiling`]).
pub const REDUNDANCY_BYTES: usize = 150 * 1024 * 1024;

/// Everything the shared unset-`--max-num-seqs` resolver needs. A backend
/// builds this at the END of `load_model` (weights resident, the model's
/// GDN config answerable) and nothing else — the resolver is backend-neutral
/// arithmetic, so backends can never drift into near-copies of each other.
#[derive(Debug, Clone)]
pub struct MaxNumSeqsFacts {
    /// Device total memory + name, when the backend can query them — feeds
    /// the device-tier table (`SchedulerConfig::batch_defaults`). `None`
    /// means "no tier answer" and resolves to the base constant: a backend
    /// whose factory has no `device_total_bytes_and_name` reports nothing,
    /// so its default is the SAME 128 as before the memory-aware resolver
    /// existed. Any tier bump is a separate, measured decision.
    pub device_total_bytes: Option<u64>,
    /// See [`Self::device_total_bytes`].
    pub device_name: Option<String>,
    /// The utilization-governed budget (`total × gpu_memory_utilization`).
    /// `None` = "no budget to clamp against" (a caller that only wants the
    /// TIER half of the resolution) — the tier answer then survives as-is.
    pub device_budget_bytes: Option<usize>,
    /// What this process already holds at the end of `load_model` (e.g. the
    /// device's current allocated size).
    pub allocated_bytes: usize,
    /// Peak activation estimate the OOM guard's flag-hint path uses — the
    /// prefill-bucket arena (or full-ladder peak), rung scratch, and the
    /// 64 MiB runtime/staging pad. Does NOT include the 150 MiB redundancy
    /// buffer or the per-row terms below; the resolver adds those.
    pub peak_activation_bytes: usize,
    /// The GDN state pool's cost of ONE slot (`reserve_bytes(_, 1, ..)` —
    /// the reservation is linear in `num_slots`). `None` = non-hybrid arch.
    /// The LIVE slot only: the snapshot pool beside it is priced by
    /// [`Self::snapshot_pool`], never folded into this field.
    pub recurrent_per_slot_bytes: Option<usize>,
    /// The recurrent-state snapshot pool a run holds beside the KV of a
    /// longest prompt — priced by the ONE law ([`snapshot_pool_slots`]) at
    /// whatever width is being tested. `None` = no snapshot pool (a
    /// non-hybrid arch, or a backend that snapshots elsewhere).
    pub snapshot_pool: Option<SnapshotPoolFacts>,
    /// The sampler arena's cost per row — the resolver sizes the arena it
    /// itself triggers (`n·(vocab + 2·max_hist)·4` plus the sliced buffers'
    /// terms). 0 when the backend keeps no per-row sampler arena.
    pub sampler_bytes_per_row: usize,
}

impl MaxNumSeqsFacts {
    /// The largest width whose per-sequence + fixed costs still leave the KV
    /// floor AFTER the snapshot pool the ONE law carves from those leftovers:
    /// `budget − fixed − n·per_row − pool(n) ≥ KV_FLOOR_BYTES`. Floored at
    /// 1 — a slot count of 0 cannot be built (`GdnStatePool::new` requires
    /// `num_slots >= 1`) and a model always serves at least one sequence.
    fn affordable_width(&self) -> usize {
        // No budget = nothing to clamp against — clamping a tier on absent
        // facts would be a silent width cut, not a memory decision.
        let Some(budget) = self.device_budget_bytes else {
            return usize::MAX;
        };
        let per_row = self
            .recurrent_per_slot_bytes
            .unwrap_or(0)
            .saturating_add(self.sampler_bytes_per_row);
        let fixed = self
            .allocated_bytes
            .saturating_add(self.peak_activation_bytes)
            // The redundancy buffer `compute_available_kv_bytes` subtracts: the resolver budgets
            // the same term so an unset default leaves the same KV the formula would.
            .saturating_add(REDUNDANCY_BYTES);
        // What a width leaves after its own per-row and the fixed terms…
        let left = |n: usize| {
            budget
                .saturating_sub(fixed)
                .saturating_sub(n.saturating_mul(per_row))
        };
        // …minus the snapshot pool the ONE law buys from those leftovers.
        let pool_bytes = |n: usize| match self.snapshot_pool.as_ref() {
            None => 0,
            Some(p) => snapshot_pool_slots(p, left(n)).saturating_mul(p.slot_bytes),
        };
        let start =
            (budget.saturating_sub(fixed).saturating_sub(KV_FLOOR_BYTES) / per_row.max(1)).max(1);
        if per_row == 0 {
            // No per-row cost: every width leaves the same bytes, so the
            // pool cannot prefer one width over another — the unclamped
            // bound stands and the OOM guard owns refusing a run the pool
            // prices out entirely.
            return start;
        }
        // The predicate is NOT monotone in the width (a wider run leaves
        // less, which also buys fewer snapshot slots), so scan down from the
        // width that would fit without the pool for the largest that fits
        // with it.
        let mut n = start;
        while n > 1 && left(n).saturating_sub(pool_bytes(n)) < KV_FLOOR_BYTES {
            n -= 1;
        }
        n
    }
}

/// The snapshot pool law's inputs — see [`snapshot_pool_slots`]. Derived once
/// by the backend that holds the pool, consumed by both the width resolver
/// and that backend's memory split, so the two can never disagree on what a
/// snapshot costs or how many the run holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotPoolFacts {
    /// One snapshot slot's bytes: a live state slot's, WITHOUT draft lanes,
    /// plus a DFlash2 drafter's context window (a snapshot is a slot like
    /// any other; its drafter's window sits beside the state).
    pub slot_bytes: usize,
    /// The KV bytes one longest prompt holds (`max_model_len` rounded up to
    /// blocks) — a snapshot serves nothing whose KV a request could not
    /// hold too, so the pool is sized beside exactly that.
    pub kv_len_bytes: usize,
    /// Whether the run saves prefix snapshots at all: without prefix
    /// caching there is no pool, however many slots would fit.
    pub prefix_caching: bool,
}

/// ⭐ THE SNAPSHOT POOL LAW — ONE statement of how many recurrent-state
/// snapshot slots a run holds beside the KV of a longest prompt:
/// `available / (slot + one longest prompt's KV)` of them, at least one when
/// even that fits, none when prefix caching is off or not even one slot
/// fits — past the pool, the backend's disk tier holds every snapshot.
///
/// `available` is the calling site's own number (the width resolver passes
/// what a candidate width leaves; the memory split passes what the live
/// pool, weights and activations leave) — one law, each site's own number,
/// the two drifting on the number but never on its meaning. Never
/// re-derived: both callers consume this function.
pub fn snapshot_pool_slots(facts: &SnapshotPoolFacts, available: usize) -> usize {
    if !facts.prefix_caching {
        return 0;
    }
    (available / (facts.slot_bytes + facts.kv_len_bytes))
        .max(usize::from(available >= facts.slot_bytes))
}

/// Resolve an UNSET `--max-num-seqs` from device memory + per-sequence state
/// needs. The tier answer (`SchedulerConfig::batch_defaults` when the
/// backend reports device facts, else the base constant) clamped to
/// [`MaxNumSeqsFacts::affordable_width`] — the same terms the OOM guard's
/// flag hint uses, so the default a bare `scr serve` runs at never trips the
/// guard it is sized against.
///
/// `is_offline` selects the LLM/throughput vs online-server tier context.
/// An explicit ask NEVER comes through here: the worker honours it verbatim
/// and the guard refuses an unaffordable one (capping-is-not-validating).
pub fn resolve_default_max_num_seqs(facts: &MaxNumSeqsFacts, is_offline: bool) -> usize {
    let tier = match facts.device_total_bytes {
        // The name only downgrades a ≥70 GiB A100 back to the small tier
        // (large batched-token budgets regress it — Python vLLM PR #17885);
        // a backend that reports no name can never be an A100, so
        // `unwrap_or("")` keeps the tier decision intact.
        Some(total) => {
            SchedulerConfig::batch_defaults(
                total,
                facts.device_name.as_deref().unwrap_or(""),
                is_offline,
            )
            .1
        }
        None => BASE_MAX_NUM_SEQS,
    };
    let affordable = facts.affordable_width();
    if affordable < tier { affordable } else { tier }
}

/// The context one run will serve, as the ONE `--max-model-len` law decided it —
/// see [`resolve_served_context`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServedContext {
    /// Serve exactly this many tokens.
    Tokens(usize),
    /// The declaration cannot be funded. `declared` is what was asked (the flag, or the
    /// model's own limit when no flag was given); `affordable` is the number to lower
    /// to. Each call site states its own knobs around it — a fixed pool's veto also
    /// names `--max-num-seqs`, the engine's cap names its blocks.
    Refused { declared: usize, affordable: usize },
}

/// ⭐ THE CONTEXT LAW — ONE predicate for every `--max-model-len` resolution in the stack.
///
/// An EXPLICIT flag is a contract: over `affordable` it is REFUSED, never capped
/// (capping-is-not-validating — a capped server advertises a window no request can
/// use, and a client sized to the ask fails mid-session when it finds out). An UNSET
/// flag resolves to `min(max_pos, affordable)` — the width law's
/// [`resolve_default_max_num_seqs`] twin: a default is sized by what the run funds,
/// and the resolution is logged at INFO by the caller, because a default settling on
/// the card's number is a decision, not a surprise (a WARN is for serving shorter
/// than a client ASKED for — which the explicit branch now refuses instead).
///
/// `affordable` is what the calling site's own arithmetic funds: a fixed-pool worker
/// passes what its KV byte budget buys per request across the launch rows (the exact
/// inverse of its pool demand, so a resolved default is veto-proof by construction),
/// and the engine passes what the cache it just built serves (the scheduler's blocks
/// capped by the backend's addressable reach). One law, each site's own number —
/// the two can drift on the number, never on its meaning.
///
/// An `affordable` of `0` refuses every declaration, unset included: it funds not
/// even the reserve plus one page per row, so there is no context to resolve down
/// to and the refusal's advice is the only honest answer.
pub fn resolve_served_context(
    declared: Option<usize>,
    max_pos: usize,
    affordable: usize,
) -> ServedContext {
    if affordable == 0 {
        return ServedContext::Refused {
            declared: declared.unwrap_or(max_pos),
            affordable,
        };
    }
    match declared {
        Some(d) if d > affordable => ServedContext::Refused {
            declared: d,
            affordable,
        },
        Some(d) => ServedContext::Tokens(d),
        None => ServedContext::Tokens(max_pos.min(affordable)),
    }
}

/// Compute KV cache budget matching Python vLLM's formula exactly:
///   requested = total_memory * gpu_memory_utilization
///   non_kv_cache = weights_and_overhead + peak_activations + 150 MiB
///   available_kv_bytes = requested - non_kv_cache
pub fn compute_available_kv_bytes(
    total_memory: usize,
    weights_and_overhead: usize,
    peak_activation_bytes: usize,
    gpu_memory_utilization: f64,
) -> usize {
    let non_kv_cache = weights_and_overhead + peak_activation_bytes + REDUNDANCY_BYTES;
    let requested = (total_memory as f64 * gpu_memory_utilization) as usize;
    requested.saturating_sub(non_kv_cache)
}

/// ⭐ THE HELD-BUDGET LAW — the largest budget ceiling the device keeps resident, for a backend
/// that maps what its budget sizes before it serves, and so can ask the device first.
///
/// A device's own working-set figure is a recommendation, not the limit its driver enforces on
/// what is resident at once, and no API states that limit. So the budget is sized under the
/// device's figure (`asked`), and `holds(ceiling)` sizes the budget under `ceiling` and asks the
/// device whether it keeps what that budget maps resident. A device that holds `asked` gets it
/// unchanged, for one probe. Otherwise the ceilings between `held` (one known to fit: what is
/// resident already) and `asked` are bisected until the gap is within [`REDUNDANCY_BYTES`], the
/// margin every budget already leaves unclaimed. The largest ceiling the device held is returned,
/// and `held` when it held none of them: the caller's budget guard then names what does not fit.
pub fn held_ceiling<E>(
    asked: usize,
    held: usize,
    mut holds: impl FnMut(usize) -> Result<bool, E>,
) -> Result<usize, E> {
    if holds(asked)? {
        return Ok(asked);
    }
    let (mut lo, mut hi) = (held.min(asked), asked);
    while hi - lo > REDUNDANCY_BYTES {
        let mid = lo + (hi - lo) / 2;
        match holds(mid)? {
            true => lo = mid,
            false => hi = mid,
        }
    }
    Ok(lo)
}

/// Outcome of target-reactive prefill-bucket selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillBucketSelection {
    /// Largest prefill `bucket_m` to keep resident. The backend prunes its
    /// per-bucket tapes/shapes above this, and the scheduler clamps
    /// `max_num_batched_tokens` to it so a single forward never exceeds it.
    pub max_bucket_m: u32,
    /// Activation footprint of the selected bucket (the cost actually paid):
    /// e.g. the colored arena bytes.
    pub arena_bytes: u64,
    /// Bytes left for the KV cache after the fixed allocations and the
    /// selected activation footprint.
    pub kv_bytes: u64,
}

/// Pick the largest prefill bucket the device can afford — the backend-neutral
/// half of "target-reactive buckets". The forward macro emits the SAME
/// candidate ladder for every backend; each backend supplies its own
/// per-bucket activation cost (`bucket_costs`, `(bucket_m, bytes)`) and applies
/// the result to its own mechanism (e.g. a pre-reserved colored arena that
/// trades off against KV). The policy:
/// the activation footprint may use up to `arena_fraction` of the headroom left
/// after the fixed (weights + recurrent-state reserve + redundancy)
/// allocations; the KV cache gets the rest. The smallest bucket is always kept
/// so a memory-starved device still runs (it just chunks prefill harder).
///
/// This is why nothing here is vendor-specific: a 24 GB 4090 vs an 80 GB H100
/// reacts exactly like a 32 GB vs a 192 GB unified-memory part.
pub fn select_prefill_bucket(
    budget_bytes: u64,
    fixed_bytes: u64,
    bucket_costs: &[(u32, u64)],
    arena_fraction: f64,
) -> PrefillBucketSelection {
    let headroom = budget_bytes.saturating_sub(fixed_bytes);
    let arena_budget = (headroom as f64 * arena_fraction.clamp(0.0, 1.0)) as u64;
    // Always-available fallback: the smallest-`m` bucket. Used when even it
    // exceeds `arena_budget` on a severely memory-starved device.
    let fallback = bucket_costs
        .iter()
        .copied()
        .min_by_key(|&(m, _)| m)
        .unwrap_or((1, 0));
    // Largest `m` whose activation cost fits the arena budget. Costs are
    // monotonic in `m`, but `max_by_key` over the fitting set is robust to
    // any ordering of `bucket_costs`.
    let chosen = bucket_costs
        .iter()
        .copied()
        .filter(|&(_, cost)| cost <= arena_budget)
        .max_by_key(|&(m, _)| m)
        .unwrap_or(fallback);
    PrefillBucketSelection {
        max_bucket_m: chosen.0,
        arena_bytes: chosen.1,
        kv_bytes: headroom.saturating_sub(chosen.1),
    }
}

/// Stable per-process u64 key for a request's GDN state slot.
///
/// `GdnSlotAllocator` keys on `u64`, but the engine identifies requests
/// by `String`. A `DefaultHasher` (fixed SipHash keys `(0, 0)`) is
/// deterministic across calls within a run, so the same `req_id` always
/// maps to the same slot for its whole lifetime; collisions among the
/// few hundred concurrently-live ids are astronomically unlikely.
pub fn recurrent_slot_key(req_id: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    req_id.hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod max_num_seqs_default_tests {
    use super::{
        BASE_MAX_NUM_SEQS, KV_FLOOR_BYTES, MaxNumSeqsFacts, SnapshotPoolFacts,
        resolve_default_max_num_seqs, snapshot_pool_slots,
    };

    const GIB_U64: u64 = 1024 * 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;

    /// The roomy baseline: every per-sequence and fixed term comfortably
    /// covered, so the tier answer survives untouched. A backend with (no
    /// device facts → the base constant, SAME 128 as before the resolver).
    fn roomy(over: impl FnOnce(&mut MaxNumSeqsFacts)) -> MaxNumSeqsFacts {
        let mut f = MaxNumSeqsFacts {
            device_total_bytes: None,
            device_name: None,
            device_budget_bytes: Some(24 * GIB),
            allocated_bytes: 4 * GIB,
            peak_activation_bytes: 512 * MIB,
            recurrent_per_slot_bytes: Some(19 * MIB),
            snapshot_pool: None,
            sampler_bytes_per_row: 8 * MIB,
        };
        over(&mut f);
        f
    }

    /// The criterion the resolver must satisfy at a clamped width, checked
    /// against the RESOLVED number rather than a recomputation of the
    /// division: every fixed + per-row cost the facts name, PLUS the
    /// snapshot pool the law buys at that width, PLUS the KV floor, fits
    /// inside the budget — i.e. a default never trips the OOM guard it is
    /// sized against.
    fn kv_left(f: &MaxNumSeqsFacts, width: usize) -> i64 {
        let per_row = f.recurrent_per_slot_bytes.unwrap_or(0) + f.sampler_bytes_per_row;
        let fixed = f.allocated_bytes + f.peak_activation_bytes + super::REDUNDANCY_BYTES;
        let left = f.device_budget_bytes.unwrap_or(0) - fixed - per_row * width;
        let pool = match f.snapshot_pool.as_ref() {
            None => 0,
            Some(p) => snapshot_pool_slots(p, left) * p.slot_bytes,
        };
        left as i64 - pool as i64
    }

    /// A starved box (budget below every fixed term) still serves one
    /// sequence — the resolver floors at 1, never 0.
    #[test]
    fn a_starved_box_still_serves_one_sequence() {
        let starved = roomy(|f| {
            f.device_budget_bytes = Some(512 * MIB);
            f.allocated_bytes = 0;
        });
        assert_eq!(resolve_default_max_num_seqs(&starved, false), 1);
    }

    #[test]
    fn unqueryable_device_falls_back_to_the_base_constant() {
        assert_eq!(
            resolve_default_max_num_seqs(&roomy(|_| {}), false),
            BASE_MAX_NUM_SEQS
        );
        assert_eq!(
            resolve_default_max_num_seqs(&roomy(|_| {}), true),
            BASE_MAX_NUM_SEQS
        );
    }

    #[test]
    fn small_gpu_tier_defaults_to_256_and_a_large_one_to_1024() {
        assert_eq!(
            resolve_default_max_num_seqs(
                &roomy(|f| {
                    f.device_total_bytes = Some(24 * GIB_U64);
                    f.device_name = Some("NVIDIA L4".into());
                }),
                true
            ),
            256
        );
        assert_eq!(
            resolve_default_max_num_seqs(
                &roomy(|f| {
                    f.device_total_bytes = Some(80 * GIB_U64);
                    f.device_name = Some("NVIDIA H100 80GB HBM3".into());
                    // An 80 GiB card's facts: a 72 GiB budget with the same
                    // per-row and overhead terms comfortably covers 1024
                    // rows, so the tier answer survives.
                    f.device_budget_bytes = Some(72 * GIB);
                }),
                true
            ),
            1024
        );
    }

    /// The Qwen3.5-MoE-35B "!!!!" incident as an arithmetic test: ~61 MiB per
    /// slot on a box whose headroom after weights + activations + pads is
    /// ~2 GiB must NOT answer the base 128 (7.9 GiB of f32 state) — it
    /// answers what fits above the 1 GiB KV floor.
    #[test]
    fn the_incident_box_answers_the_affordable_count_not_the_default() {
        let f = roomy(|f| {
            f.device_budget_bytes = Some(5 * GIB);
            f.allocated_bytes = 2 * GIB;
            f.peak_activation_bytes = 300 * MIB;
            f.recurrent_per_slot_bytes = Some(61 * MIB);
            f.sampler_bytes_per_row = 0;
        });
        let w = resolve_default_max_num_seqs(&f, false);
        assert!(w < BASE_MAX_NUM_SEQS, "128 was the incident, got {w}");
        assert!(w >= 16, "2 GiB minus floors buys ~17 slots, got {w}");
        // The criterion, not the recomputation: the KV left at the resolved
        // width is ≥ the floor; one more row would breach it.
        assert!(kv_left(&f, w) >= KV_FLOOR_BYTES as i64);
        assert!(kv_left(&f, w + 1) < KV_FLOOR_BYTES as i64);
    }

    /// The clamp must count the SAMPLER ARENA row too — the width sizes the
    /// very arena allocated right after resolution (audit point 2: the old
    /// clamp "leaves out the sampler arena it sizes itself").
    #[test]
    fn the_sampler_row_counts_against_the_width() {
        let base = |sampler_row: usize| {
            roomy(|f| {
                f.device_budget_bytes = Some(6 * GIB);
                f.allocated_bytes = 2 * GIB;
                f.peak_activation_bytes = 300 * MIB;
                f.recurrent_per_slot_bytes = None;
                f.sampler_bytes_per_row = sampler_row;
            })
        };
        let bare = resolve_default_max_num_seqs(&base(0), false);
        let with_arena = resolve_default_max_num_seqs(&base(32 * MIB), false);
        assert!(
            with_arena < bare,
            "a per-row arena cost must shrink the width: {with_arena} vs {bare}"
        );
        let f = base(32 * MIB);
        assert!(kv_left(&f, with_arena) >= KV_FLOOR_BYTES as i64);
    }

    #[test]
    fn a_roomy_box_is_not_clamped() {
        // 60 GiB of headroom at 61 MiB/slot affords ~970 slots — more than
        // any tier default, so the caller keeps the default number.
        let w = resolve_default_max_num_seqs(
            &roomy(|f| {
                f.device_budget_bytes = Some(64 * GIB);
                f.allocated_bytes = 4 * GIB;
                f.recurrent_per_slot_bytes = Some(61 * MIB);
            }),
            false,
        );
        assert_eq!(w, BASE_MAX_NUM_SEQS);
    }

    /// The law's every branch, on one shape: the count beside a longest
    /// prompt's KV, the floor at one slot, none when not even one fits,
    /// and none when caching is off however many would fit.
    #[test]
    fn the_snapshot_pool_law_counts_floors_and_refuses() {
        let p = |slot: usize, kv_len: usize, caching: bool| SnapshotPoolFacts {
            slot_bytes: slot,
            kv_len_bytes: kv_len,
            prefix_caching: caching,
        };
        // 10 GiB beside 48 MiB slots and 1 GiB of longest-prompt KV:
        // 10·2^30 / (48·2^20 + 2^30) = 9 slots.
        assert_eq!(snapshot_pool_slots(&p(48 * MIB, GIB, true), 10 * GIB), 9);
        // Not even one slot fits: none — the disk tier holds everything.
        assert_eq!(snapshot_pool_slots(&p(48 * MIB, GIB, true), 47 * MIB), 0);
        // Exactly one slot fits with nothing beside it for KV: one — the
        // pool is floored at a single slot whenever the slot itself fits.
        assert_eq!(snapshot_pool_slots(&p(48 * MIB, GIB, true), 48 * MIB), 1);
        // Caching off: no pool, however much would fit.
        assert_eq!(snapshot_pool_slots(&p(48 * MIB, GIB, false), 10 * GIB), 0);
    }

    /// A recurrent model served WITHOUT prefix caching holds no snapshot
    /// pool, so its default width is priced by the live slot alone — never
    /// halved for snapshots that are never allocated.
    #[test]
    fn caching_off_prices_no_snapshot_pool_against_the_width() {
        let no_pool = roomy(|f| {
            f.device_budget_bytes = Some(5 * GIB);
            f.allocated_bytes = 2 * GIB;
            f.peak_activation_bytes = 300 * MIB;
            f.recurrent_per_slot_bytes = Some(61 * MIB);
            f.sampler_bytes_per_row = 0;
        });
        let caching_off = roomy(|f| {
            f.device_budget_bytes = Some(5 * GIB);
            f.allocated_bytes = 2 * GIB;
            f.peak_activation_bytes = 300 * MIB;
            f.recurrent_per_slot_bytes = Some(61 * MIB);
            f.sampler_bytes_per_row = 0;
            f.snapshot_pool = Some(SnapshotPoolFacts {
                slot_bytes: 61 * MIB,
                kv_len_bytes: GIB,
                prefix_caching: false,
            });
        });
        assert_eq!(
            resolve_default_max_num_seqs(&caching_off, false),
            resolve_default_max_num_seqs(&no_pool, false),
            "caching off buys no pool, so it must not shrink the width"
        );
    }

    /// The pool the law buys at a width is counted against it: a tight box
    /// whose leftovers would fund nine live slots with no pool resolves
    /// narrower when the law fills those leftovers with snapshots — and the
    /// resolved width still satisfies the criterion (KV floor above the
    /// pool). The predicate is not monotone in the width (seven rows fails
    /// while six passes: more rows leave less, which buys fewer snapshot
    /// slots), which is why the resolver scans down rather than dividing.
    #[test]
    fn the_snapshot_pool_counts_against_the_width() {
        let box_ = |pool: Option<SnapshotPoolFacts>| {
            roomy(|f| {
                f.device_budget_bytes = Some(3 * GIB);
                f.allocated_bytes = GIB;
                f.peak_activation_bytes = 300 * MIB;
                f.recurrent_per_slot_bytes = Some(61 * MIB);
                f.sampler_bytes_per_row = 0;
                f.snapshot_pool = pool;
            })
        };
        let without = box_(None);
        let with_pool = box_(Some(SnapshotPoolFacts {
            slot_bytes: 61 * MIB,
            kv_len_bytes: 256 * MIB,
            prefix_caching: true,
        }));
        let w = resolve_default_max_num_seqs(&with_pool, false);
        assert!(
            w < resolve_default_max_num_seqs(&without, false),
            "the pool must shrink the width: {w}"
        );
        assert!(kv_left(&with_pool, w) >= KV_FLOOR_BYTES as i64);
        assert!(
            kv_left(&with_pool, w + 1) < KV_FLOOR_BYTES as i64,
            "one more row than resolved would breach the floor"
        );
    }
}

#[cfg(test)]
mod served_context_tests {
    use super::{ServedContext, resolve_served_context};

    /// granite-3.1-2b's own `max_position_embeddings` — the model whose unset default
    /// this law was decided on (a 131072-token ask against a KV pool capped at one
    /// 16 GiB region).
    const GRANITE_2B_MAX_POS: usize = 131_072;

    /// The law's every branch, on the granite-2b shape: the explicit ask over budget
    /// refuses WITH the number (the advice is computed, never guessed), the ask at
    /// exactly the number is served verbatim (the boundary is `>`, not `>=`), and the
    /// unset default resolves down to what the site funds.
    #[test]
    fn an_unresolvable_ask_refuses_and_an_unset_default_resolves() {
        // What a 16 GiB single-allocation KV budget funds for granite-3.1-2b at chat's
        // two launch rows: 31,457,280 B/page, one reserve page, 256 slots per page —
        // (16 GiB / stride − 1) / 2 × 256.
        let affordable = 69_632;
        assert_eq!(
            resolve_served_context(None, GRANITE_2B_MAX_POS, affordable),
            ServedContext::Tokens(affordable),
            "the unset default resolves to what the site funds, not the model's limit"
        );
        assert_eq!(
            resolve_served_context(Some(GRANITE_2B_MAX_POS), GRANITE_2B_MAX_POS, affordable),
            ServedContext::Refused {
                declared: GRANITE_2B_MAX_POS,
                affordable
            },
            "an explicit over-budget ask is refused with the affordable number, never capped"
        );
        assert_eq!(
            resolve_served_context(Some(affordable), GRANITE_2B_MAX_POS, affordable),
            ServedContext::Tokens(affordable),
            "asking for exactly what the site funds is served — the boundary is `>`, not `>=`"
        );
        assert_eq!(
            resolve_served_context(Some(4096), GRANITE_2B_MAX_POS, affordable),
            ServedContext::Tokens(4096),
            "an explicit ask inside the budget is honoured verbatim"
        );
    }

    /// A roomy site never resolves: the unset default is the model's own limit, whole.
    #[test]
    fn an_unset_default_survives_on_a_roomy_site() {
        assert_eq!(
            resolve_served_context(None, GRANITE_2B_MAX_POS, usize::MAX),
            ServedContext::Tokens(GRANITE_2B_MAX_POS)
        );
        assert_eq!(
            resolve_served_context(None, GRANITE_2B_MAX_POS, GRANITE_2B_MAX_POS),
            ServedContext::Tokens(GRANITE_2B_MAX_POS),
            "affordable == max_pos serves max_pos — min, not a forced cut"
        );
    }

    /// A site that cannot fund even the reserve plus one page per row has no context
    /// to resolve down to — unset included, the refusal is the only honest answer.
    #[test]
    fn a_zero_affordability_refuses_even_the_unset_default() {
        assert_eq!(
            resolve_served_context(None, GRANITE_2B_MAX_POS, 0),
            ServedContext::Refused {
                declared: GRANITE_2B_MAX_POS,
                affordable: 0
            },
            "the refused `declared` names the model's limit when no flag was given"
        );
        assert_eq!(
            resolve_served_context(Some(1), GRANITE_2B_MAX_POS, 0),
            ServedContext::Refused {
                declared: 1,
                affordable: 0
            }
        );
    }

    /// The TWO SITES AGREE on the fixed-pool card shape, because the engine's own affordable input
    /// re-derives the worker's number rather than estimating beside it. The engine site runs the
    /// law over `min(reach, pool_tokens)`; for a fixed pool, `reach` IS the worker's answer
    /// (`served_context`), and `pool_tokens` is the scheduler's block allocator
    /// (`num_gpu_blocks × block_size`) after the override clamp — which, with the worker's real
    /// page stride as the block cost, lands exactly on the pool's host range. This pins that
    /// composition on the granite-2b card numbers: 16 GiB / 31,457,280 B = 546 pages fundable,
    /// the pool cut for the served 69,632 (272 pages × 2 rows + 1 reserve = 545), host range
    /// 544 pages = 139,264 scheduler tokens — never below what the worker served, so the min()
    /// hands the engine the worker's number and the unset default resolves to the SAME 69,632
    /// at both sites.
    #[test]
    fn the_engine_site_rederives_the_workers_number_on_a_pool_capped_worker() {
        let worker_affordable = 69_632;
        // The pool the worker cut for that answer: demand(69,632) = ceil(69,632/256) = 272
        // pages/row × 2 rows + 1 reserve page.
        let pool_pages = 272 * 2 + 1;
        // The engine's block count: budget/stride = 16 GiB / 30 MiB = 546 computed, clamped to
        // the host range (pool minus reserve) — 546 ≥ 544 by construction (the pool is cut from
        // that same division), which is WHY the clamp can be trusted to land on the pool.
        let computed_blocks = 546;
        let host_blocks = pool_pages - 1;
        let num_gpu_blocks = computed_blocks.min(host_blocks);
        assert_eq!(
            num_gpu_blocks, host_blocks,
            "the clamp fires on the real stride"
        );
        let pool_tokens = num_gpu_blocks * 256;
        let reach = worker_affordable; // min(served_context, the baked mask reach) — the mask covers more
        let engine_affordable = reach.min(pool_tokens);
        assert_eq!(
            engine_affordable, worker_affordable,
            "pool_tokens ≥ served by construction, so the engine's min() is the worker's answer"
        );
        assert_eq!(
            resolve_served_context(None, GRANITE_2B_MAX_POS, engine_affordable),
            ServedContext::Tokens(worker_affordable),
            "the unset default resolves to the SAME number the worker's site resolved to"
        );
    }
}

#[cfg(test)]
mod bucket_selection_tests {
    use super::{KV_FLOOR_BYTES, PrefillBucketSelection, select_prefill_bucket};

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    // The Qwen3.5-35B-A3B ladder costs measured on a unified-memory GPU (arena bytes per
    // bucket): tiny for the decode buckets, then the prefill ramp.
    fn ladder() -> Vec<(u32, u64)> {
        vec![
            (1, 4 * MIB),
            (8, 8 * MIB),
            (64, 36 * MIB),
            (512, 288 * MIB),
            (2048, 1150 * MIB),
            (4096, 2300 * MIB),
        ]
    }

    #[test]
    fn starved_box_picks_small_bucket_keeps_kv() {
        // 32 GB M-series running a 35B: budget 22.5 GiB, fixed (weights+gdn)
        // ~21.3 GiB -> ~1.2 GiB headroom. Only the 512 bucket fits 0.6x of it.
        let sel = select_prefill_bucket(22_500 * MIB, 21_300 * MIB, &ladder(), 0.6);
        assert_eq!(
            sel.max_bucket_m, 512,
            "32GB box should pick 512, got {sel:?}"
        );
        assert!(
            sel.kv_bytes > 700 * MIB,
            "must leave healthy KV, got {sel:?}"
        );
    }

    #[test]
    fn roomy_box_picks_top_bucket() {
        // 64 GB part: budget ~43 GiB, same fixed -> ~21.7 GiB headroom ->
        // the 4096 bucket (2.3 GiB) easily fits 0.6x of it.
        let sel = select_prefill_bucket(43 * GIB, 21_300 * MIB, &ladder(), 0.6);
        assert_eq!(
            sel.max_bucket_m, 4096,
            "64GB box should pick 4096, got {sel:?}"
        );
        assert!(
            sel.kv_bytes > 18 * GIB,
            "should leave lots of KV, got {sel:?}"
        );
    }

    #[test]
    fn severely_starved_falls_back_to_smallest() {
        // ⛔ THE NUMBERS DID NOT MATCH THE PREMISE, AND THE TEST WAS FAILING BECAUSE OF IT.
        // It said "no headroom at all" while passing `21 * GIB` (21504 MiB) against `21_300 * MIB` of
        // fixed allocations — 204 MiB of headroom, 122 MiB of arena budget at 0.6, which the 64 bucket
        // (36 MiB) fits. Returning 64 there is the documented policy working correctly ("the largest
        // prefill bucket the device can afford"), so the function was right and the assertion was wrong.
        // Budget BELOW the fixed cost is what "severely starved" means.
        let sel = select_prefill_bucket(21_000 * MIB, 21_300 * MIB, &ladder(), 0.6);
        assert_eq!(
            sel.max_bucket_m, 1,
            "starved box falls back to smallest, got {sel:?}"
        );
        assert_eq!(sel.kv_bytes, 0, "nothing left for KV either, got {sel:?}");
    }

    /// The boundary the broken assertion was really reaching for: headroom that is nonzero but smaller
    /// than the cheapest bucket still falls back, and one MiB more of arena budget than that bucket
    /// costs does not.
    #[test]
    fn the_fallback_boundary_is_the_cheapest_bucket_not_zero_headroom() {
        // 4 MiB cheapest bucket, 0.5 fraction => needs 8 MiB of headroom to afford it.
        let just_short = select_prefill_bucket(21_307 * MIB, 21_300 * MIB, &ladder(), 0.5);
        assert_eq!(just_short.max_bucket_m, 1, "3.5 MiB arena affords nothing");
        let just_enough = select_prefill_bucket(21_308 * MIB, 21_300 * MIB, &ladder(), 0.5);
        assert_eq!(
            just_enough.max_bucket_m, 1,
            "4 MiB arena affords the m=1 bucket and only it"
        );
        assert_eq!(just_enough.arena_bytes, 4 * MIB);
    }

    #[test]
    fn monotonic_kv_decreases_as_bucket_grows() {
        // Sanity: a bigger arena_fraction selects a bigger bucket and leaves
        // less KV — the explicit prefill-vs-KV tradeoff.
        let lean = select_prefill_bucket(43 * GIB, 21_300 * MIB, &ladder(), 0.1);
        let rich = select_prefill_bucket(43 * GIB, 21_300 * MIB, &ladder(), 0.9);
        assert!(lean.max_bucket_m <= rich.max_bucket_m);
        assert!(lean.kv_bytes >= rich.kv_bytes);
    }

    #[test]
    fn empty_ladder_is_safe() {
        let sel = select_prefill_bucket(43 * GIB, GIB, &[], 0.6);
        assert_eq!(
            sel,
            PrefillBucketSelection {
                max_bucket_m: 1,
                arena_bytes: 0,
                kv_bytes: 42 * GIB
            }
        );
    }

    /// The KV-floor interaction `determine_available_memory` runs: a model
    /// whose resident set fits the device's recommended working set but not
    /// `util × working_set` (the 48 GiB gpt-oss-120b-3bit on a 64 GiB M5
    /// Max: raw budget 46.8 GiB < weights 48.2 GiB) must not collapse the
    /// prefill ladder to the fallback — the floor lifts the budget past the
    /// resident set BEFORE the selector runs, and the selector, handed the
    /// floored budget, recovers a real bucket.
    #[test]
    fn the_kv_floor_reaches_the_ladder_instead_of_collapsing_it() {
        let working_set = 52 * GIB;
        let utilization_budget = 46_800 * MIB; // 0.9 × working_set
        let weights = 48_200 * MIB;
        let pad = 214 * MIB; // (64 + 150) MiB — the worker's non-arena terms
        let fixed = weights + pad;

        // The RAW budget: the resident set overflows it entirely — the same
        // fallback `severely_starved_falls_back_to_smallest` pins, except
        // here the device holds 3.6 GiB of working set the budget never
        // saw. THE DEFECT: m=1 prefill steps at ~15× decode cost (TTFT
        // linear in prompt length) while the box sits on free headroom.
        let raw = select_prefill_bucket(utilization_budget, fixed, &ladder(), 0.6);
        assert_eq!(raw.max_bucket_m, 1);

        // One pass of the worker's fixed point: floor the budget at
        // resident + the raw-budget estimate (the collapsed arena plus its
        // pads/rung), capped at the working set.
        let est_raw = raw.arena_bytes + 64 * MIB + 90 * MIB;
        let floored = utilization_budget
            .max(weights + est_raw + KV_FLOOR_BYTES as u64)
            .min(working_set);

        let sel = select_prefill_bucket(floored, fixed, &ladder(), 0.6);
        assert!(
            sel.max_bucket_m >= 512,
            "the floor must recover a real bucket, got {sel:?}"
        );

        // Monotone — the loop's convergence law: re-estimating under the
        // floored budget (the bigger arena the recovered ladder actually
        // runs) and re-flooring only LIFTS the budget, never un-floors it,
        // so iterating the two reaches a fixed point instead of oscillating.
        let est_floored = sel.arena_bytes + 64 * MIB + 90 * MIB;
        let refloored = utilization_budget
            .max(weights + est_floored + KV_FLOOR_BYTES as u64)
            .min(working_set);
        assert!(refloored >= floored);
    }
}

#[cfg(test)]
mod held_ceiling_tests {
    use super::{REDUNDANCY_BYTES, held_ceiling};

    const GIB: usize = 1024 * 1024 * 1024;

    /// The ceilings a device whose driver keeps `limit` resident is asked about, and what the law
    /// settles on.
    fn probe(asked: usize, held: usize, limit: usize) -> (usize, Vec<usize>) {
        let mut asks = Vec::new();
        let settled = held_ceiling(asked, held, |c| {
            asks.push(c);
            Ok::<_, ()>(c <= limit)
        });
        (settled.expect("an infallible probe"), asks)
    }

    /// A device that holds the budget it was sized for keeps it, for one probe.
    #[test]
    fn a_device_that_holds_the_budget_keeps_it() {
        let asked = 25 * GIB;
        assert_eq!(probe(asked, 18 * GIB, 28 * GIB), (asked, vec![asked]));
        assert_eq!(probe(asked, 18 * GIB, asked), (asked, vec![asked]));
    }

    /// A device whose limit sits under the budget settles on a ceiling it held, within the
    /// redundancy buffer of its limit, never asked about one past the budget.
    #[test]
    fn a_budget_past_the_limit_settles_just_under_it() {
        let (asked, held) = (25 * GIB + GIB / 3, 18 * GIB);
        for limit in [held + 1, 20 * GIB, 23 * GIB + GIB / 2, asked - 1] {
            let (settled, asks) = probe(asked, held, limit);
            assert!(settled <= limit, "{settled} past the limit {limit}");
            assert!(
                limit - settled <= REDUNDANCY_BYTES,
                "{settled} is {} under the limit {limit}",
                limit - settled,
            );
            assert!(asks.iter().all(|&c| (held..=asked).contains(&c)));
            // Bisection: the probes are logarithmic in the gap, not linear.
            let gap = (asked - held).div_ceil(REDUNDANCY_BYTES);
            assert!(
                asks.len() <= 2 + gap.ilog2() as usize,
                "{} probes",
                asks.len()
            );
        }
    }

    /// A device that holds none of the ceilings returns the one known to fit, and the caller's
    /// budget guard names what does not.
    #[test]
    fn a_device_that_holds_nothing_returns_what_is_resident() {
        let (settled, _) = probe(25 * GIB, 18 * GIB, 0);
        assert_eq!(settled, 18 * GIB);
    }

    /// A probe that fails for a reason other than memory stops the search with its error.
    #[test]
    fn a_failing_probe_stops_the_search() {
        let mut asks = 0;
        let settled = held_ceiling(25 * GIB, 18 * GIB, |_| {
            asks += 1;
            Err::<bool, _>("device lost")
        });
        assert_eq!((settled, asks), (Err("device lost"), 1));
    }
}
