// SPDX-License-Identifier: Apache-2.0
//! Per-request GDN recurrent-state slot allocator.
//!
//! A GDN layer keeps one recurrent-state slot per concurrently-resident
//! sequence (see [`crate::layout::GdnStateLayout`]). Unlike the
//! paged KV cache there is no block paging: each active sequence owns exactly
//! one slot for its whole lifetime, and the slot is recycled when the sequence
//! finishes.
//!
//! This is the host-side bookkeeping that the worker drives each step to build
//! the `state_indices` tensor the `gdn_*` kernels consume. It carries no GPU
//! state, so it is unconditional (not feature-gated) and unit-tested on CPU.
//!
//! ## The "degeneration after N requests" hazard
//!
//! Git history (`scratchy: Qwen3-Next GDN state pool slot allocator — fix !!!
//! degeneration after N requests`) records the failure mode this type exists
//! to prevent: once every slot has been used, a *recycled* slot still holds a
//! prior (now-finished) sequence's recurrent state. If the new owner continues
//! from that stale state, output degenerates into garbage. The fix is the
//! `is_fresh` flag below: the first forward of any request — including one
//! that claims a recycled slot — is flagged fresh, and the GDN op MUST
//! zero-initialize the slot's state on a fresh step rather than read it.
//!
//! ## Speculative decoding
//!
//! A verify step runs a sequence's drafts through its recurrent state, so a rejected draft would
//! stay in it. The verify step leaves the state it started from in the slot and records its rows
//! in the sequence's draft lane ([`crate::pool`]); [`GdnSlotAllocator::verified`]
//! records how many drafts were kept, and the request's next step replays its rows up to the last
//! kept one.
//!
//! A sequence holds a lane from the step it drafts in ([`GdnSlotAllocator::hold_lane`], or a
//! verify step that finds it without one) through the next step it runs that does not verify:
//! that step replays the lane's records, so the lane goes back to the free list once the step's
//! inputs are built — a verify step built beside it cannot take the lane it reads, and a lane is
//! first written by a step after the one it is taken in.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use scratchy_core_common::RequestId;
use scratchy_core_common::bounded::{Bound, Bounded};

use crate::pool::{
    CheckpointRows, DraftLane, DraftLanes, GDN_SAVES, GdnSave, GdnSeqSlots, GdnSlot, GdnStart,
    GdnStep, RecordArea,
};

/// Why a step's GDN inputs could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnStepError {
    /// Every slot is owned: the scheduler admitted more concurrent sequences than `max_num_seqs`.
    Exhausted { capacity: usize },
    /// A verify step carries more drafts than a lane keeps checkpoints for.
    Drafts {
        drafts: usize,
        checkpoint_rows: CheckpointRows,
    },
    /// Every draft lane is held: more sequences verify than the pool keeps draft state for.
    Lanes { capacity: u16 },
    /// A sequence starts past its first token with no state anywhere: it owns no slot, restores
    /// no snapshot, and its admitting step was not refused. A prefix-cache hit without a
    /// snapshot, refused here instead of run on a zeroed state.
    MissingState { tokens_before: u32 },
    /// A verify step restores or saves a snapshot: its rows include drafts a rejection takes
    /// back, and its slot entry holds the state it started from.
    SnapshotInVerify,
}

impl std::fmt::Display for GdnStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exhausted { capacity } => write!(
                f,
                "GDN state-slot pool exhausted (capacity {capacity}): scheduler admitted more \
                 concurrent sequences than max_num_seqs"
            ),
            Self::Drafts {
                drafts,
                checkpoint_rows,
            } => write!(
                f,
                "verify step carries {drafts} drafts but each GDN draft lane keeps {} checkpoints",
                checkpoint_rows.0
            ),
            Self::Lanes { capacity } => write!(
                f,
                "GDN draft lanes exhausted (capacity {capacity}): more sequences verify drafts \
                 than the pool keeps draft state for"
            ),
            Self::MissingState { tokens_before } => write!(
                f,
                "a sequence resumes at token {tokens_before} with no recurrent state: a \
                 prefix-cache hit on a recurrent model must restore a state snapshot"
            ),
            Self::SnapshotInVerify => {
                write!(f, "a verify step cannot restore or save a state snapshot")
            }
        }
    }
}

/// One sequence of a step, as [`GdnSlotAllocator::step_into`] takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnRow {
    pub request_id: RequestId,
    /// Its draft tokens this step (a verify step's).
    pub drafts: usize,
    /// Its tokens computed before this step (`num_computed_tokens`).
    pub tokens_before: u32,
    /// The absolute slot of the snapshot a prefix-cache hit resumes from.
    pub restore: Option<GdnSlot>,
    /// Snapshot stores this step, as [`GdnSeqSlots::saves`].
    pub saves: [Option<GdnSave>; GDN_SAVES],
    /// The step that admitted it was refused before it ran (`InputBatch::refused`), and the
    /// engine is aborting it: its state never existed here.
    pub refused: bool,
}

impl GdnRow {
    /// A sequence with no snapshot work.
    pub fn new(request_id: RequestId, drafts: usize, tokens_before: u32) -> Self {
        Self {
            request_id,
            drafts,
            tokens_before,
            restore: None,
            saves: [None; GDN_SAVES],
            refused: false,
        }
    }
}

/// One step's GDN inputs, as its forward reads them ([`GdnSlotAllocator::step_into`]): each
/// sequence's [`GdnSeqSlots::words`] (`state_indices`), flattened, and its [`GdnStep`] code, in
/// `cu_seqlens` order. Its stores take their room once, for the most sequences a step brings, and
/// each step rewrites them in place.
#[derive(Debug)]
pub struct GdnStepRecords {
    words: Bounded<i32>,
    codes: Bounded<u32>,
}

impl GdnStepRecords {
    /// None yet, with room for a step of at most `seqs` sequences.
    pub fn with_room(seqs: Bound) -> Self {
        Self {
            words: Bounded::new(Bound::new(seqs.get() * GdnSeqSlots::WORDS)),
            codes: Bounded::new(seqs),
        }
    }

    /// `[num_seqs * GdnSeqSlots::WORDS]`: each sequence's record.
    pub fn words(&self) -> &[i32] {
        &self.words
    }

    /// `[num_seqs]`: each sequence's step code.
    pub fn codes(&self) -> &[u32] {
        &self.codes
    }
}

/// Maps live request/sequence ids to GDN state slots, recycling on release.
#[derive(Debug)]
pub struct GdnSlotAllocator {
    num_slots: usize,
    /// The state pool's draft lanes; `None` when the model drafts nothing.
    lanes: Option<DraftLanes>,
    /// Free slot ids (LIFO stack).
    free: Vec<u32>,
    /// Free draft lanes (LIFO stack).
    free_lanes: Vec<DraftLane>,
    /// The lanes a step's sequences give back, held until every sequence's inputs are built
    /// (module docs): room for every lane, taken when the allocator is made.
    released: Bounded<DraftLane>,
    /// request_id → owned slot and its state, for the request's lifetime.
    assigned: HashMap<RequestId, (u32, SlotState)>,
}

/// Where a slot's next step starts, and the sequence's draft lane with its current record area.
#[derive(Clone, Copy, Debug)]
struct SlotState {
    start: GdnStart,
    records: RecordArea,
    lane: Option<DraftLane>,
}

impl GdnSlotAllocator {
    /// Create an allocator with `num_slots` slots (= `max_num_seqs`) over a state pool keeping
    /// `lanes` draft lanes.
    pub fn new(num_slots: usize, lanes: Option<DraftLanes>) -> Self {
        // Hand out low ids first (descending stack so pop() yields 0,1,2,…).
        let free = (0..num_slots as u32).rev().collect();
        let free_lanes = lanes.into_iter().flat_map(|l| l.lanes().rev()).collect();
        let released = Bounded::new(Bound::new(lanes.map_or(0, |l| usize::from(l.count()))));
        Self {
            num_slots,
            lanes,
            free,
            free_lanes,
            released,
            assigned: HashMap::new(),
        }
    }

    /// One step's GDN inputs, for its sequences in `cu_seqlens` order, written over `out`'s: each
    /// sequence's [`GdnSeqSlots`] (`state_indices`) and its [`GdnStep`] code. A verify step (`drafts > 0`)
    /// keeps what a rejected draft needs undone (`pool` module docs) in the sequence's draft
    /// lane; a sequence whose step does not verify gives its lane back, once every sequence's
    /// inputs are built (module docs).
    ///
    /// ⭐ WHERE A SEQUENCE'S STATE STARTS COMES FROM WHERE IT STANDS, not from whether this
    /// allocator has seen the id before:
    /// * a restore starts from its snapshot ([`GdnSeqSlots::source`]);
    /// * token 0 starts from zero, whatever the slot held — a recycled slot's new owner (the
    ///   degeneration guard), and a preempted request whose release never reached the worker;
    /// * a sequence that owns its slot continues as the slot says (a later chunk, a decode, the
    ///   step after a verify step);
    /// * a refused sequence starts from zero with no snapshot work: its output is dropped;
    /// * anything else has no state to start from: [`GdnStepError::MissingState`].
    pub fn step_into(
        &mut self,
        rows: impl IntoIterator<Item = GdnRow>,
        out: &mut GdnStepRecords,
    ) -> Result<(), GdnStepError> {
        out.words.clear();
        out.codes.clear();
        let built = self.build_step(rows, out);
        self.free_lanes.extend_from_slice(&self.released);
        self.released.clear();
        built
    }

    /// [`Self::step_into`]'s inputs, the lanes its sequences give back in `self.released`.
    fn build_step(
        &mut self,
        rows: impl IntoIterator<Item = GdnRow>,
        out: &mut GdnStepRecords,
    ) -> Result<(), GdnStepError> {
        let capacity = self.num_slots;
        let lane_rows = self.lanes.map_or(CheckpointRows::NONE, DraftLanes::rows);
        let lane_capacity = self.lanes.map_or(0, DraftLanes::count);
        for row in rows {
            let (request_id, drafts) = (row.request_id, row.drafts);
            let checkpoint_rows = u8::try_from(drafts)
                .map(CheckpointRows)
                .ok()
                .filter(|&rows| rows <= lane_rows)
                .ok_or(GdnStepError::Drafts {
                    drafts,
                    checkpoint_rows: lane_rows,
                })?;
            let snapshots = row.restore.is_some() || row.saves.iter().any(Option::is_some);
            if snapshots && drafts > 0 {
                return Err(GdnStepError::SnapshotInVerify);
            }
            let owned = self.assigned.contains_key(&request_id);
            let start = if row.refused {
                Some(GdnStart::Fresh)
            } else if row.restore.is_some() {
                Some(GdnStart::Slot)
            } else if row.tokens_before == 0 {
                Some(GdnStart::Fresh)
            } else if owned {
                None
            } else {
                return Err(GdnStepError::MissingState {
                    tokens_before: row.tokens_before,
                });
            };
            let free_lanes = &mut self.free_lanes;
            let (slot, state) = (Self::claim_slot(&mut self.free, &mut self.assigned, request_id))
                .ok_or(GdnStepError::Exhausted { capacity })?;
            let slot = GdnSlot::new(slot as usize);
            let start = start.unwrap_or(state.start);
            state.start = GdnStart::Slot;
            if drafts > 0 && state.lane.is_none() {
                state.lane = Some(Self::take_lane(free_lanes, &mut state.records).ok_or(
                    GdnStepError::Lanes {
                        capacity: lane_capacity,
                    },
                )?);
            }
            let replays = matches!(start, GdnStart::Checkpoint(_));
            let lane = match (drafts > 0 || replays, state.lane) {
                (false, _) => None,
                (true, Some(lane)) => Some(lane),
                // `verified` starts a sequence from a checkpoint only after a verify step, which
                // held its lane through this step.
                (true, None) => unreachable!("request {request_id} replays without its lane"),
            };
            let entry = match (row.refused, row.restore) {
                (true, _) => GdnSeqSlots::plain(slot),
                (false, None) => GdnSeqSlots::plain(slot).saving(row.saves),
                (false, Some(source)) => {
                    GdnSeqSlots::plain(slot).restoring(source).saving(row.saves)
                }
            };
            out.words.extend_from_slice(&entry.words());
            let step = GdnStep {
                start,
                checkpoint_rows,
                records: state.records,
                lane,
            };
            state.records = step.after();
            if let Some(lane) = state.lane.take_if(|_| drafts == 0) {
                self.released.push(lane);
            }
            out.codes.push(step.encode());
        }
        Ok(())
    }

    /// Hold a draft lane for `request_id`, which drafts in the step being built: `false` when it
    /// owns no slot or every lane is held — it does not draft. A sequence that holds one keeps it.
    pub fn hold_lane(&mut self, request_id: RequestId) -> bool {
        let Some((_, state)) = self.assigned.get_mut(&request_id) else {
            return false;
        };
        if state.lane.is_none() {
            state.lane = Self::take_lane(&mut self.free_lanes, &mut state.records);
        }
        state.lane.is_some()
    }

    /// A free lane, its records starting from the first area (no verify step wrote it for this
    /// sequence yet).
    fn take_lane(free: &mut Vec<DraftLane>, records: &mut RecordArea) -> Option<DraftLane> {
        let lane = free.pop()?;
        *records = RecordArea::First;
        Some(lane)
    }

    /// A verify step kept `accepted` of `request_id`'s `drafts`. The slot still holds the state
    /// the step started from, so the next step replays its rows through the last kept one —
    /// row `accepted` (row 0 is the sequence's own token), every draft kept or not.
    pub fn verified(&mut self, request_id: RequestId, accepted: usize, drafts: usize) {
        debug_assert!(accepted <= drafts, "{accepted} of {drafts} drafts kept");
        if let Some((_, state)) = self.assigned.get_mut(&request_id) {
            let row = u8::try_from(accepted).expect("accepted ≤ drafts ≤ CheckpointRows (u8)");
            state.start = GdnStart::Checkpoint(row);
        }
    }

    /// The slot `request_id` owns — claiming a free one the first time — and the slot's state:
    /// its draft lane and record area, and where its next step starts as the slot knows it
    /// ([`GdnStart::Slot`], or [`GdnStart::Checkpoint`] after a verify step, [`Self::verified`]).
    /// [`Self::step_into`] decides the start from where the sequence stands and overrides this where it
    /// must.
    ///
    /// Returns `None` when the pool is exhausted — the scheduler must never
    /// admit more GDN sequences than `num_slots`.
    fn claim_slot<'a>(
        free: &mut Vec<u32>,
        assigned: &'a mut HashMap<RequestId, (u32, SlotState)>,
        request_id: RequestId,
    ) -> Option<(u32, &'a mut SlotState)> {
        let (slot, state) = match assigned.entry(request_id) {
            Entry::Occupied(owned) => owned.into_mut(),
            Entry::Vacant(new) => {
                let fresh = SlotState {
                    start: GdnStart::Fresh,
                    records: RecordArea::First,
                    lane: None,
                };
                new.insert((free.pop()?, fresh))
            }
        };
        Some((*slot, state))
    }

    /// Release a finished request's slot, and any draft lane it holds, back to the free lists. The
    /// state in that slot is now stale; the next request to claim it is flagged fresh. No-op if
    /// the request held no slot.
    pub fn release(&mut self, request_id: RequestId) {
        if let Some((slot, state)) = self.assigned.remove(&request_id) {
            self.free.push(slot);
            self.free_lanes.extend(state.lane);
        }
    }

    /// Total slot capacity (`max_num_seqs`).
    pub fn capacity(&self) -> usize {
        self.num_slots
    }

    /// Number of currently-assigned (live) sequences.
    pub fn num_active(&self) -> usize {
        self.assigned.len()
    }

    /// Whether `request_id` currently owns a slot.
    pub fn is_assigned(&self, request_id: RequestId) -> bool {
        self.assigned.contains_key(&request_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One step of `a` over `rows`: its records' words and codes.
    fn step(
        a: &mut GdnSlotAllocator,
        rows: impl IntoIterator<Item = GdnRow>,
    ) -> Result<(Vec<i32>, Vec<u32>), GdnStepError> {
        let mut out = GdnStepRecords::with_room(Bound::new(8));
        a.step_into(rows, &mut out)?;
        Ok((out.words().to_vec(), out.codes().to_vec()))
    }

    /// The slot `request_id` steps in at `tokens_before` and where it starts, through `step`.
    fn take_start(
        a: &mut GdnSlotAllocator,
        request_id: u64,
        tokens_before: u32,
    ) -> Option<(u32, GdnStart)> {
        let (words, codes) = step(a, [GdnRow::new(id(request_id), 0, tokens_before)]).ok()?;
        Some((words[0] as u32, GdnStep::decode(codes[0]).start))
    }

    /// A sequence's row past its first token, drafting `drafts`.
    fn at(request_id: u64, drafts: usize) -> GdnRow {
        GdnRow::new(id(request_id), drafts, 10)
    }

    /// The test's request `n`.
    fn id(n: u64) -> RequestId {
        RequestId::named(&n.to_string())
    }

    /// The records' words of plain slots `slots`.
    fn plain(slots: &[usize]) -> Vec<i32> {
        slots
            .iter()
            .flat_map(|&s| GdnSeqSlots::plain(GdnSlot::new(s)).words())
            .collect()
    }

    /// A save into `snapshot` after `rows` rows.
    fn save(rows: u32, snapshot: usize) -> Option<GdnSave> {
        Some(GdnSave {
            rows_through: std::num::NonZeroU32::new(rows).expect("rows"),
            snapshot: GdnSlot::new(snapshot),
        })
    }

    #[test]
    fn test_fresh_then_continue() {
        let mut a = GdnSlotAllocator::new(4, None);
        // First forward of req 7 → fresh.
        let (s, fresh) = take_start(&mut a, 7, 0).unwrap();
        assert_eq!(fresh, GdnStart::Fresh, "first forward must be fresh");
        // Subsequent decode steps reuse the same slot, not fresh.
        let (s2, fresh2) = take_start(&mut a, 7, 12).unwrap();
        assert_eq!(s, s2);
        assert_eq!(
            fresh2,
            GdnStart::Slot,
            "continuing forward must not be fresh"
        );
        assert_eq!(a.num_active(), 1);
    }

    #[test]
    fn test_distinct_requests_get_distinct_slots() {
        let mut a = GdnSlotAllocator::new(4, None);
        let (s0, _) = take_start(&mut a, 100, 0).unwrap();
        let (s1, _) = take_start(&mut a, 200, 0).unwrap();
        let (s2, _) = take_start(&mut a, 300, 0).unwrap();
        assert_ne!(s0, s1);
        assert_ne!(s1, s2);
        assert_ne!(s0, s2);
        assert_eq!(a.num_active(), 3);
    }

    /// Regression for the "degeneration after N requests" bug: a recycled slot
    /// must be flagged fresh for its new owner so stale recurrent state can't
    /// bleed across sequences.
    #[test]
    fn test_recycled_slot_is_fresh_no_degeneration() {
        let mut a = GdnSlotAllocator::new(2, None);
        let (s_a, fa) = take_start(&mut a, 1, 0).unwrap();
        let (_s_b, fb) = take_start(&mut a, 2, 0).unwrap();
        assert_eq!((fa, fb), (GdnStart::Fresh, GdnStart::Fresh));
        assert_eq!(a.num_active(), 2);
        // Pool full. Finish req 1, freeing its slot.
        a.release(id(1));
        assert_eq!(a.num_active(), 1);
        // New req 3 must reuse the freed slot AND be flagged fresh.
        let (s_c, fc) = take_start(&mut a, 3, 0).unwrap();
        assert_eq!(s_c, s_a, "freed slot should be recycled");
        assert_eq!(
            fc,
            GdnStart::Fresh,
            "recycled slot MUST be fresh — else stale state degenerates output"
        );
    }

    #[test]
    fn test_exhaustion() {
        let mut a = GdnSlotAllocator::new(2, None);
        assert!(take_start(&mut a, 1, 0).is_some());
        assert!(take_start(&mut a, 2, 0).is_some());
        // Third distinct request with no release → exhausted.
        assert_eq!(
            step(&mut a, [GdnRow::new(id(3), 0, 0)]),
            Err(GdnStepError::Exhausted { capacity: 2 })
        );
        // But an already-assigned request still resolves.
        assert!(take_start(&mut a, 1, 8).is_some());
    }

    /// Long churn well past capacity never exhausts as long as active ≤ cap,
    /// and every first-touch is flagged fresh.
    #[test]
    fn test_long_churn_recycles_cleanly() {
        let cap = 3usize;
        let mut a = GdnSlotAllocator::new(cap, None);
        for round in 0..1000u64 {
            let rid = round; // each round a brand-new request id
            let (_slot, fresh) = take_start(&mut a, rid, 0).expect("never exhausts at active=1");
            assert_eq!(
                fresh,
                GdnStart::Fresh,
                "each brand-new request must be fresh"
            );
            // one decode step (not fresh), then it finishes
            let (_s2, fresh2) = take_start(&mut a, rid, 5).unwrap();
            assert_eq!(fresh2, GdnStart::Slot);
            a.release(id(rid));
            assert_eq!(a.num_active(), 0);
        }
        // No leak: all slots back in the free list.
        assert_eq!(a.free.len(), cap);
    }

    /// The code of a step.
    fn code(
        start: GdnStart,
        checkpoint_rows: CheckpointRows,
        records: RecordArea,
        lane: Option<DraftLane>,
    ) -> u32 {
        GdnStep {
            start,
            checkpoint_rows,
            records,
            lane,
        }
        .encode()
    }

    #[test]
    fn token_zero_starts_fresh_even_on_a_slot_still_owned() {
        let mut a = GdnSlotAllocator::new(2, None);
        let (s, _) = take_start(&mut a, 1, 0).unwrap();
        assert_eq!(take_start(&mut a, 1, 16), Some((s, GdnStart::Slot)));
        // Preempted, its release never seen, re-run from token 0: zero-init, same slot.
        assert_eq!(take_start(&mut a, 1, 0), Some((s, GdnStart::Fresh)));
    }

    #[test]
    fn a_restore_reads_its_snapshot_and_writes_its_own_slot() {
        let mut a = GdnSlotAllocator::new(2, None);
        let saves = [save(96, 9), None];
        let row = GdnRow {
            restore: Some(GdnSlot::new(7)),
            saves,
            ..GdnRow::new(id(5), 0, 512)
        };
        let (words, codes) = step(&mut a, [row]).unwrap();
        assert_eq!(
            words,
            GdnSeqSlots::plain(GdnSlot::new(0))
                .restoring(GdnSlot::new(7))
                .saving(saves)
                .words()
        );
        assert_eq!(GdnStep::decode(codes[0]).start, GdnStart::Slot);
        // Its next step continues in its own slot.
        assert_eq!(take_start(&mut a, 5, 600), Some((0, GdnStart::Slot)));
    }

    #[test]
    fn a_sequence_past_token_zero_with_no_state_is_refused() {
        let mut a = GdnSlotAllocator::new(2, None);
        assert_eq!(
            step(&mut a, [GdnRow::new(id(5), 0, 256)]),
            Err(GdnStepError::MissingState { tokens_before: 256 })
        );
        assert_eq!(a.num_active(), 0, "a refused row claims nothing");
    }

    #[test]
    fn a_row_whose_admitting_step_was_refused_runs_fresh_with_no_snapshot_work() {
        let mut a = GdnSlotAllocator::new(2, None);
        let row = GdnRow {
            refused: true,
            restore: Some(GdnSlot::new(3)),
            saves: [save(16, 4), None],
            ..GdnRow::new(id(5), 0, 256)
        };
        let (words, codes) = step(&mut a, [row]).unwrap();
        assert_eq!(words, plain(&[0]));
        assert_eq!(GdnStep::decode(codes[0]).start, GdnStart::Fresh);
    }

    #[test]
    fn a_verify_step_takes_no_snapshot() {
        let mut a = GdnSlotAllocator::new(2, DraftLanes::new(CheckpointRows(2), 2));
        take_start(&mut a, 5, 0).unwrap();
        let row = GdnRow {
            saves: [save(1, 4), None],
            ..at(5, 2)
        };
        assert_eq!(step(&mut a, [row]), Err(GdnStepError::SnapshotInVerify));
    }

    /// A verify step makes the request's next step — and only that one — replay its rows through
    /// the last kept one, whether it kept every draft or none: the slot holds the state the verify
    /// step started from. A verify step moves the records to the other area of its lane; a step
    /// that verifies nothing leaves them, and gives the lane back.
    #[test]
    fn test_verify_resumes_from_the_kept_row() {
        use RecordArea::{First as R0, Second as R1};
        let rows = CheckpointRows(3);
        let lanes = DraftLanes::new(rows, 2);
        let lane = lanes.and_then(|l| l.lanes().next());
        let mut a = GdnSlotAllocator::new(2, lanes);
        let none = CheckpointRows::NONE;
        let fresh = code(GdnStart::Fresh, none, R0, None);
        assert_eq!(
            step(&mut a, [GdnRow::new(id(5), 0, 0), GdnRow::new(id(6), 0, 0)]),
            Ok((plain(&[0, 1]), vec![fresh; 2]))
        );
        let ok = |start, records| Ok((plain(&[0]), vec![code(start, rows, records, lane)]));
        assert_eq!(step(&mut a, [at(5, 3)]), ok(GdnStart::Slot, R0));
        a.verified(id(5), 1, 3);
        // Replay R1's rows 0..=1, record to R0.
        assert_eq!(step(&mut a, [at(5, 3)]), ok(GdnStart::Checkpoint(1), R1));
        a.verified(id(5), 3, 3);
        // Every draft kept: still a replay, of all four rows.
        assert_eq!(step(&mut a, [at(5, 3)]), ok(GdnStart::Checkpoint(3), R0));
        a.verified(id(5), 0, 3);
        // A decode after a verify step replays and updates the slot in place.
        let decode = code(GdnStart::Checkpoint(0), none, R1, lane);
        assert_eq!(step(&mut a, [at(5, 0)]), Ok((plain(&[0]), vec![decode])));
        let slot = code(GdnStart::Slot, none, R1, None);
        assert_eq!(step(&mut a, [at(5, 0)]), Ok((plain(&[0]), vec![slot])));
        assert_eq!(a.free_lanes.len(), 2, "the replay gave the lane back");

        assert_eq!(
            step(&mut a, [at(6, 4)]),
            Err(GdnStepError::Drafts {
                drafts: 4,
                checkpoint_rows: rows
            })
        );
    }

    /// A lane a step's replay reads is free only for the steps after it: a verify step built beside
    /// that replay takes another lane, or none — the step then cannot be built.
    #[test]
    fn a_replayed_lane_is_free_after_its_step_not_in_it() {
        let rows = CheckpointRows(2);
        let lanes = DraftLanes::new(rows, 1);
        let lane = lanes.and_then(|l| l.lanes().next());
        let first = [GdnRow::new(id(1), 0, 0), GdnRow::new(id(2), 0, 0)];
        let mut a = GdnSlotAllocator::new(3, lanes);
        assert!(step(&mut a, first).is_ok());
        assert!(step(&mut a, [at(1, 2)]).is_ok());
        a.verified(id(1), 2, 2);
        // 1 replays its one lane while 2 would verify: no lane is left for 2.
        assert_eq!(
            step(&mut a, [at(1, 0), at(2, 2)]),
            Err(GdnStepError::Lanes { capacity: 1 })
        );
        let mut a = GdnSlotAllocator::new(3, lanes);
        assert!(step(&mut a, first).is_ok());
        assert!(step(&mut a, [at(1, 2)]).is_ok());
        a.verified(id(1), 2, 2);
        let replay = code(
            GdnStart::Checkpoint(2),
            CheckpointRows::NONE,
            RecordArea::Second,
            lane,
        );
        let slot = code(
            GdnStart::Slot,
            CheckpointRows::NONE,
            RecordArea::First,
            None,
        );
        assert_eq!(
            step(&mut a, [at(1, 0), at(2, 0)]),
            Ok((plain(&[0, 1]), vec![replay, slot]))
        );
        // The step after it: 2 verifies in the lane 1 replayed.
        let verify = code(GdnStart::Slot, rows, RecordArea::First, lane);
        assert_eq!(step(&mut a, [at(2, 2)]), Ok((plain(&[1]), vec![verify])));
    }

    /// A sequence holds a lane from the step it drafts in, across steps it does not run, until a
    /// step of its own that verifies nothing; drafting finds no lane when every one is held, and a
    /// released request gives its lane back.
    #[test]
    fn a_drafting_sequence_holds_its_lane_until_a_step_without_drafts() {
        let rows = CheckpointRows(2);
        let lanes = DraftLanes::new(rows, 2);
        let mut a = GdnSlotAllocator::new(4, lanes);
        let first = [1, 2, 3].map(|n| GdnRow::new(id(n), 0, 0));
        assert!(step(&mut a, first).is_ok());
        assert!(
            !a.hold_lane(id(9)),
            "a request without a slot drafts nothing"
        );
        assert!(
            a.hold_lane(id(1)) && a.hold_lane(id(1)),
            "a held lane stays held"
        );
        assert!(a.hold_lane(id(2)));
        assert!(!a.hold_lane(id(3)), "both lanes are held");
        // 1 is skipped for a step; 2 runs one without its drafts and gives its lane back.
        assert!(step(&mut a, [at(2, 0)]).is_ok());
        assert!(a.hold_lane(id(3)));
        let first = lanes.and_then(|l| l.lanes().next());
        let verify = code(GdnStart::Slot, rows, RecordArea::First, first);
        assert_eq!(step(&mut a, [at(1, 2)]), Ok((plain(&[0]), vec![verify])));
        a.release(id(1));
        assert_eq!(a.free_lanes, Vec::from_iter(first));
    }

    #[test]
    fn test_release_unknown_is_noop() {
        let mut a = GdnSlotAllocator::new(2, None);
        a.release(id(999)); // never assigned
        assert_eq!(a.num_active(), 0);
        assert_eq!(a.free.len(), 2);
    }
}
