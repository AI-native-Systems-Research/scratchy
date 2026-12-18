// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Executor trait defining the interface between the engine core and GPU
//! workers.
//!
//! The executor is responsible for:
//! - Managing worker processes
//! - Executing model forward passes
//! - Managing GPU memory and KV cache initialization
//!
//! Port of: `vllm/v1/executor/abstract.py`

use std::collections::HashMap;

use scratchy_core_common::engine_io::EmbeddingData;

#[cfg(test)]
use scratchy_core_common::TokenLogprob;
use scratchy_core_common::bounded::{Bound, Bounded};
use scratchy_core_common::{LogprobsOutput, RequestId};
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;

use crate::error::EngineResult;

// ---------------------------------------------------------------------------
// ModelRunnerOutput
// ---------------------------------------------------------------------------

/// ⭐ #32 (C) — ONE DEFERRED STEP'S ANSWER: the tokens the drain lands for each
/// piece of the step ([`OwedPiece::land`], from the executor thread's
/// `drain_knock` pump answering a [`crate::core_client::DrainDoor`] knock),
/// waited on by the step's output ([`LandedTokens::resolve`]) — or read in the
/// call when nothing defers the step ([`OpenStep::take_into`]).
///
/// ⭐ THE ANSWER IS THE STEP'S, NOT ONE PIECE'S. A step's pieces — a decode
/// batch, a prompt's final chunk, a wave of tails — each land their own rows of
/// the step's output, and the step is answered once its last owed piece has
/// landed, or once one has failed. A piece lands once BY OWNERSHIP: its
/// [`OwedPiece`] is moved into the landing, and one dropped unlanded fails its
/// step, so no reader can park on a piece nobody will collect.
///
/// The resolver knocks, then waits — the deadlock fix's own order (a resolver
/// that WAITED first would block the one thread that can land the step).
pub struct StepAnswer {
    state: std::sync::Mutex<AnswerState>,
    landed: std::sync::Condvar,
}

/// A step's answer as it stands.
struct AnswerState {
    /// One token per row of the step's output, in its order — `None` for a row
    /// no piece answers (a prompt's middle chunk).
    tokens: Vec<Option<u32>>,
    /// The pieces owed and not yet landed.
    owed: usize,
    /// The first failure among the step's pieces.
    failed: Option<String>,
}

impl AnswerState {
    /// The step is answered: every owed piece landed, or one failed.
    fn answered(&self) -> bool {
        self.owed == 0 || self.failed.is_some()
    }

    /// The answer laid into `rows` by `lay` (the output's rows, or the in-call
    /// exit's sampled list), or the step's failure.
    fn read(&self, lay: impl FnOnce(&[Option<u32>])) -> Result<(), String> {
        match &self.failed {
            Some(e) => Err(e.clone()),
            None => {
                lay(&self.tokens);
                Ok(())
            }
        }
    }
}

impl StepAnswer {
    fn unanswered() -> Self {
        Self {
            state: std::sync::Mutex::new(AnswerState {
                tokens: Vec::new(),
                owed: 0,
                failed: None,
            }),
            landed: std::sync::Condvar::new(),
        }
    }

    /// The answer's lock. Every critical section writes whole plain fields, so a guard poisoned by
    /// a panic elsewhere on its thread still holds a whole state.
    fn lock(&self) -> std::sync::MutexGuard<'_, AnswerState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Park until the step is answered, then `read` it.
    fn wait<R>(&self, read: impl FnOnce(&AnswerState) -> R) -> R {
        let mut s = self.lock();
        while !s.answered() {
            s = self
                .landed
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        read(&s)
    }

    /// Settle one owed piece: its rows' tokens, or its failure.
    fn settle(&self, landing: Result<&mut dyn Iterator<Item = (usize, u32)>, String>) {
        let mut s = self.lock();
        match landing {
            Ok(rows) => {
                for (row, token) in rows {
                    if s.tokens.len() <= row {
                        s.tokens.resize(row + 1, None);
                    }
                    s.tokens[row] = Some(token);
                }
            }
            Err(e) => {
                s.failed.get_or_insert(e);
            }
        }
        s.owed -= 1;
        drop(s);
        self.landed.notify_all();
    }
}

/// ⭐ A DEFERRING WORKER'S STEP ANSWERS, kept for the worker's life. Every step
/// it runs opens one ([`Self::open`]): an answer nobody else holds any more —
/// its step's output resolved or dropped, every piece of it landed — is
/// re-armed in place, so from its second step on a worker answers into its
/// own cells and token rows, never a fresh allocation. The executor thread
/// owns this list; a reader holds only its own step's answer.
#[derive(Default)]
pub struct StepAnswers {
    answers: Vec<std::sync::Arc<StepAnswer>>,
}

impl StepAnswers {
    /// Open the next step's answer: no piece owed yet, no token laid.
    pub fn open(&mut self) -> OpenStep {
        for held in &mut self.answers {
            // Only this list holds it: no output waits on it and no piece can land on it.
            if let Some(free) = std::sync::Arc::get_mut(held) {
                let s = free
                    .state
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                s.tokens.clear();
                s.owed = 0;
                s.failed = None;
                return OpenStep {
                    answer: held.clone(),
                };
            }
        }
        let answer = std::sync::Arc::new(StepAnswer::unanswered());
        self.answers.push(answer.clone());
        OpenStep { answer }
    }
}

/// ⭐ A STEP BEING RUN, its answer open for the pieces it owes ([`Self::owe`]).
/// Its exit says who reads the answer: the step's output ([`Self::defer`]), the
/// call itself ([`Self::take_into`]), or nobody (a step that owes no token
/// drops it).
pub struct OpenStep {
    answer: std::sync::Arc<StepAnswer>,
}

impl OpenStep {
    /// One more piece for the drain to land: the rows it answers are its own.
    pub fn owe(&self) -> OwedPiece {
        self.answer.lock().owed += 1;
        OwedPiece {
            answer: Some(self.answer.clone()),
        }
    }

    /// The step defers: its output waits the landing its resolver knocks for through `door`.
    pub fn defer(self, door: crate::core_client::DrainDoor) -> LandedTokens {
        LandedTokens {
            answer: self.answer,
            door,
        }
    }

    /// The step answers in the call, its pieces drained already: each landed token laid at
    /// its row of `sampled`. `Err`: a piece failed.
    pub fn take_into(self, sampled: &mut [Option<u32>]) -> Result<(), String> {
        self.answer.wait(|s| {
            s.read(|tokens| {
                for (slot, token) in sampled.iter_mut().zip(tokens) {
                    if token.is_some() {
                        *slot = *token;
                    }
                }
            })
        })
    }
}

/// ⭐ ONE PIECE OF A STEP, OWED: what the drain that collects the piece lands
/// ([`Self::land`]) or fails ([`Self::fail`]) — once, by ownership. A piece
/// dropped unsettled (a queue torn down under it) fails its step, so the step's
/// reader is answered either way.
pub struct OwedPiece {
    answer: Option<std::sync::Arc<StepAnswer>>,
}

impl OwedPiece {
    /// The piece's tokens, each at its row of the step's output.
    pub fn land(mut self, rows: impl IntoIterator<Item = (usize, u32)>) {
        if let Some(answer) = self.answer.take() {
            answer.settle(Ok(&mut rows.into_iter()));
        }
    }

    /// The piece failed: so does its step.
    pub fn fail(mut self, e: impl std::fmt::Display) {
        if let Some(answer) = self.answer.take() {
            answer.settle(Err(e.to_string()));
        }
    }
}

impl Drop for OwedPiece {
    fn drop(&mut self) {
        if let Some(answer) = self.answer.take() {
            answer.settle(Err(
                "a piece of this step was dropped before a drain collected it".into(),
            ));
        }
    }
}

/// ⭐ A DEFERRED STEP'S TOKENS, landed by its worker's drain: what a deferred
/// output carries ([`ModelRunnerOutput::rearm_landed`]). Resolving it knocks
/// the drain door for the step, then waits the landing.
pub struct LandedTokens {
    answer: std::sync::Arc<StepAnswer>,
    door: crate::core_client::DrainDoor,
}

impl LandedTokens {
    /// Knock for the step, wait for it to land, and lay each row's token into `rows` (the
    /// output's rows, in its order). `Err`: the executor thread is gone, or a piece failed.
    pub fn resolve(self, rows: &mut StepTokens) -> Result<(), String> {
        self.door
            .knock(self.answer.clone())
            .map_err(|e| e.to_string())?;
        self.answer.wait(|s| {
            s.read(|tokens| {
                for (row, token) in rows.rows_mut().iter_mut().zip(tokens) {
                    if let Some(t) = *token {
                        row.push(t);
                    }
                }
            })
        })
    }
}

/// ⭐ THE KNOCK'S OWN VIEW OF A STEP — the one surface the knock protocol
/// needs: has the step it was knocked for been answered ([`drain_knock`]'s
/// harvest), and can the knock fail it when the step cannot be answered. The
/// knock never reads the answer itself, so what a resolver knocks with and the
/// pump polls is this trait, not the tokens.
pub trait KnockCell: Send + Sync {
    /// Has this cell been filled? The knock loop's own ask — it drains only
    /// while the step it was knocked for is unanswered.
    fn is_filled(&self) -> bool;

    /// Fail the cell — the knock's own error path (the queue emptied before
    /// the knocked step, the model dropped under it). A step the knock
    /// cannot answer must be failed, never left parked; the failure carries
    /// no payload, so it is the knock's to give whatever the cell holds.
    fn fill_err(&self, e: crate::error::EngineError);
}

impl KnockCell for StepAnswer {
    fn is_filled(&self) -> bool {
        self.lock().answered()
    }

    fn fill_err(&self, e: crate::error::EngineError) {
        let mut s = self.lock();
        s.failed.get_or_insert_with(|| e.to_string());
        drop(s);
        self.landed.notify_all();
    }
}

/// ⭐ THE ROOM EVERY STEP'S OUTPUT TAKES, ONCE: the most sequences a step runs and the most drafts
/// a sequence verifies, so the most tokens a sequence's row holds — its drafts it kept and the
/// target's next. Minted where both facts are known: the scheduler's running width
/// (`max_num_seqs`) and the proposer's drafts a step ([`crate::spec_decode::ProposerConfig`], none
/// without one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputBound {
    seqs: Bound,
    drafts: Bound,
}

impl OutputBound {
    /// The room of a step of at most `seqs` sequences, each verifying at most `drafts`.
    pub const fn new(seqs: Bound, drafts: Bound) -> Self {
        Self { seqs, drafts }
    }

    /// The most sequences a step runs.
    pub const fn seqs(self) -> Bound {
        self.seqs
    }

    /// The most drafts a sequence verifies, and so the most a proposer drafts for it.
    pub const fn drafts(self) -> Bound {
        self.drafts
    }

    /// The most tokens a step gives a sequence: its drafts and the target's next.
    pub const fn tokens(self) -> Bound {
        Bound::new(self.drafts.get() + 1)
    }
}

/// ⭐ EACH SEQUENCE'S TOKENS OF ONE STEP, a row a sequence in the output's order, in room taken
/// once ([`OutputBound`]): a row for every sequence a step can run, each holding at most a
/// sequence's tokens. Laying a step ([`ModelRunnerOutput::lay`]) empties the rows it uses and never
/// drops one, so a steady step writes its tokens into the rows the step before it wrote.
pub struct StepTokens {
    rows: Box<[Bounded<u32>]>,
    /// The rows this step's sequences use: the first `live`.
    live: usize,
    /// The room the rows were made with.
    bound: OutputBound,
}

impl StepTokens {
    pub(crate) fn with_room(bound: OutputBound) -> Self {
        Self {
            rows: (0..bound.seqs().get())
                .map(|_| Bounded::new(bound.tokens()))
                .collect(),
            live: 0,
            bound,
        }
    }

    /// `seqs` rows, each empty: past the room, a slice-index panic.
    pub(crate) fn lay(&mut self, seqs: usize) {
        let used = self.live.max(seqs);
        self.rows[..used].iter_mut().for_each(Bounded::clear);
        self.live = seqs;
    }

    /// The rows of the step's sequences, each its tokens so far, for the worker to write.
    pub fn rows_mut(&mut self) -> &mut [Bounded<u32>] {
        &mut self.rows[..self.live]
    }

    /// Sequence `i`'s tokens, if the step ran an `i`-th sequence.
    pub(crate) fn get(&self, i: usize) -> Option<&[u32]> {
        self.rows[..self.live].get(i).map(|r| r.as_slice())
    }

    /// Each sequence's tokens, in the output's order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u32]> + '_ {
        self.rows[..self.live].iter().map(|r| r.as_slice())
    }

    /// How many sequences the step ran.
    pub(crate) fn len(&self) -> usize {
        self.live
    }

    /// The step ran no sequence.
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }
}

#[cfg(test)]
impl StepTokens {
    /// Rows holding `rows`, with room for `drafts` drafts a row.
    pub(crate) fn of(rows: &[&[u32]], drafts: usize) -> Self {
        let mut t = Self::with_room(OutputBound::new(
            Bound::new(rows.len().max(1)),
            Bound::new(drafts),
        ));
        t.lay(rows.len());
        for (row, tokens) in t.rows_mut().iter_mut().zip(rows) {
            row.extend_from_slice(tokens);
        }
        t
    }
}

impl std::ops::Index<usize> for StepTokens {
    type Output = [u32];

    fn index(&self, i: usize) -> &[u32] {
        &self.rows[..self.live][i]
    }
}

impl std::fmt::Debug for StepTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// ⭐ THE DRAFTS A STEP MADE FOR ITS SEQUENCES' NEXT, a row a sequence that drafted, in room taken
/// once ([`OutputBound`]): at most a row a sequence, each at most a sequence's drafts. Whether the
/// step drafted at all ([`Self::drafted`]) is its own fact: a worker whose head ran but kept no
/// draft still drafted.
pub struct DraftRows {
    ids: Bounded<RequestId>,
    rows: Box<[Bounded<u32>]>,
    drafted: bool,
}

impl DraftRows {
    /// None yet, with room for a step's every sequence's drafts.
    pub(crate) fn with_room(bound: OutputBound) -> Self {
        Self {
            ids: Bounded::new(bound.seqs()),
            rows: (0..bound.seqs().get())
                .map(|_| Bounded::new(bound.drafts()))
                .collect(),
            drafted: false,
        }
    }

    /// No drafts, and the step drafted none.
    pub fn clear(&mut self) {
        self.ids.clear();
        self.drafted = false;
    }

    /// The step drafted, whether or not any sequence keeps a draft ([`Self::open`]).
    pub fn mark_drafted(&mut self) {
        self.drafted = true;
    }

    /// `id`'s row, empty, for its drafts: the step drafted.
    pub fn open(&mut self, id: RequestId) -> &mut Bounded<u32> {
        self.drafted = true;
        let at = self.ids.len();
        self.ids.push(id);
        let row = &mut self.rows[at];
        row.clear();
        row
    }

    /// `id`'s drafts, written as one row.
    pub fn put(&mut self, id: RequestId, drafts: &[u32]) {
        self.open(id).extend_from_slice(drafts);
    }

    /// Whether the step drafted ([`Self::mark_drafted`], [`Self::open`]).
    pub fn drafted(&self) -> bool {
        self.drafted
    }

    /// `id`'s drafts, if the step drafted for it.
    pub fn get(&self, id: RequestId) -> Option<&[u32]> {
        let at = self.ids.iter().position(|&r| r == id)?;
        Some(&self.rows[at])
    }

    /// Each sequence's drafts, in the order they were written.
    pub fn iter(&self) -> impl Iterator<Item = (RequestId, &[u32])> + '_ {
        (self.ids.iter().copied()).zip(self.rows.iter().map(|r| r.as_slice()))
    }

    /// No sequence has a row.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

#[cfg(test)]
impl DraftRows {
    /// Each row, by its request.
    pub(crate) fn to_map(&self) -> HashMap<RequestId, Vec<u32>> {
        self.iter().map(|(id, d)| (id, d.to_vec())).collect()
    }
}

impl std::fmt::Debug for DraftRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

/// Output from one model execution step.
///
/// This is the Rust equivalent of `vllm/v1/outputs.py::ModelRunnerOutput`.
/// Unlike the Python version which uses parallel arrays optimized for GPU
/// tensor operations, the Rust version uses per-request maps for clarity.
///
/// ⭐ ONE OUTPUT A [`StepCarrier`], FOR THE ENGINE'S LIFE: its id list, its index and its rows are
/// private and take their room once ([`OutputBound`]), so no crate outside this one writes an
/// output as a literal, and a worker answers a step by writing the output it is handed
/// ([`Self::lay`], then its rows), never by building one. The ids, the index and the rows change
/// together, in [`Self::lay`] alone: no writer reorders one without the others.
///
/// Fields related to torch tensors (pooler_output, etc.) are represented
/// as opaque byte buffers or omitted until Phase 5 (tensor infrastructure).
pub struct ModelRunnerOutput {
    /// Ordered list of request IDs that were processed ([`Self::req_ids`]).
    req_ids: Vec<RequestId>,

    /// Request ID to index mapping (for fast lookup, [`Self::index_of`]).
    req_id_to_index: HashMap<RequestId, usize>,

    /// Per-request generated token IDs, a row per request in `req_ids` order.
    ///
    /// Each request may produce multiple tokens per step (e.g., speculative
    /// decoding). A row has one entry per generated token.
    tokens: StepTokens,

    /// Per-request log-probabilities (if requested).
    ///
    /// Outer vec is indexed by request (same order as `req_ids`).
    /// Inner vec has one entry per generated token position.
    /// `None` if no request in this batch requested logprobs.
    pub logprobs: Option<Vec<Option<Vec<LogprobsOutput>>>>,

    /// Prompt log-probabilities for requests that requested them.
    ///
    /// Maps request ID to per-position logprobs for the prompt tokens.
    pub prompt_logprobs_dict: HashMap<RequestId, Vec<LogprobsOutput>>,

    /// Draft token IDs for speculative decoding: each request's drafts for its next step, and
    /// whether the worker drafted at all.
    drafts: DraftRows,

    /// Owned-data seed bundle for `DraftModelProposer`'s K-step chain.
    /// `Some` when the worker ran a target verify with a draft model
    /// loaded; carries the lockstep-prefill inputs + per-req attn state
    /// the chain needs. The proposer runs in `EngineCore::finalize_step`
    /// against this bundle via `spec_decode_backend()`.
    pub draft_seed_inputs: Option<crate::spec_decode::DraftSeedInputs>,

    /// Pooling output (embedding data) for requests in pooling mode.
    ///
    /// Maps request ID to the embedding data (single or multi-vector).
    /// `None` when the engine is not in pooling mode.
    pub pooler_output: Option<HashMap<RequestId, EmbeddingData>>,

    /// ⭐ WHAT THE WORKER'S KV ACTUALLY LOOKS LIKE, per request — the slots its blocks must cover and
    /// the leading tokens a token-indexed prefix cache may claim ([`scratchy_core_common::KvExtent`]).
    ///
    /// Empty for every backend whose KV sits at its token positions: there the span IS the
    /// token count and the whole computed prefix is cacheable, so the scheduler's own arithmetic is
    /// already right and reporting would be a second source for it.
    ///
    /// Non-empty for a backend whose batched write appends every row of a batch at ONE slot per step: a
    /// request shorter than its batch-mates then spreads its keys over more slots than it has tokens, and
    /// past that hole token `t` is no longer at slot `t` — so the scheduler must allocate by the span and
    /// must not hash a block over anything past the hole. Both numbers are facts about the history the
    /// worker just wrote, which is why they come back from the worker rather than being re-derived from
    /// the batch composition the scheduler chose.
    pub kv_extent: HashMap<RequestId, scratchy_core_common::KvExtent>,
    /// THE POOL-WIDE REACH: the deepest slot ANY live request will occupy on its own account, which is the
    /// slot a batched step's shared write lands at or before.
    ///
    /// ⛔ SEPARATE FROM `kv_extent` BECAUSE IT IS ABOUT REQUESTS THAT HAVE NO ENTRY THERE. `kv_extent` is
    /// keyed by request id, so it can only size a request the worker has already run — and a request being
    /// ADMITTED is sized by its token count alone. If it then joins a batch whose shared write slot is
    /// already deep, its write page is past every block the host gave it, and the worker must serve that
    /// page from a reserve of its own. This number is what lets the HOST own that page instead.
    ///
    /// `None` for every backend whose KV is token-addressed: there the write slot IS the token
    /// count and a new request's own allocation already covers it.
    pub kv_pool_reach: Option<scratchy_core_common::KvSlotSpan>,
    /// HOW MANY BLOCKS OF EACH KV STORE THE WORKER HAS BACKED WITH MEMORY after this step. `Some` only from
    /// a worker that declared [`scratchy_core_common::KvBacking::OnFirstUse`], for the allocator to
    /// spend the prefix cache's free blocks before a block that would map more.
    pub kv_backed: Option<scratchy_core_common::KvBackedBlocks>,
    /// ⛔ THE SNAPSHOT SLOTS THE WORKER COULD NOT READ BACK FROM DISK this step (`SnapshotDiskOps`
    /// fills). No request ran on one: the request a fill is for waits for its step. The scheduler
    /// forgets each, so that request, and the next hit on its prefix, resume cold
    /// ([`Scheduler::forget_failed_fills`]).
    ///
    /// [`Scheduler::forget_failed_fills`]: scratchy_serving_scheduler::scheduler::Scheduler::forget_failed_fills
    pub failed_fills: Vec<usize>,

    /// Deferred D2H read. When present, the token rows are empty until `resolve()` waits for the
    /// device and writes them — or learns the step failed on the device.
    ///
    /// Matches Python's `AsyncOutput` pattern: the GPU enqueues a D2H copy
    /// on a transfer stream and returns immediately.
    pub d2h_resolver: Option<D2hResolve>,
}

/// ⭐ A DEFERRED STEP'S READ, ONCE ITS DEVICE WORK IS DONE: its tokens written into the output's own
/// rows (a row a request, in `req_ids` order, laid empty) and its drafts into its draft rows. `Err`
/// if that work failed. A worker keeps its readbacks in a ring made once ([`Readbacks`]) and re-arms
/// one a step, so a deferred step allocates nothing for its read.
///
/// `Self` is a readback's room, kept across the steps it reads; [`Self::Step`] is what it reads,
/// the step's own, let go when the ring re-arms the readback ([`Readbacks::open`]).
pub trait StepReadback: Send + Sync + 'static {
    /// The step a read reads: what it keeps alive until its readback is re-armed.
    type Step: Send + Sync + 'static;
    fn read_into(
        &self,
        step: &Self::Step,
        rows: &mut StepTokens,
        drafts: &mut DraftRows,
    ) -> Result<(), StepReadFailed>;
}

/// ⭐ A DEFERRED STEP'S READ FAILED: its device work did, and its tokens are not to be used. It
/// carries the worker's own error, whatever its type, and reads as that error does.
#[derive(Debug)]
pub struct StepReadFailed(Box<dyn std::error::Error + Send + Sync>);

impl StepReadFailed {
    /// The read failed with `error`.
    pub fn new(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self(error.into())
    }
}

impl std::fmt::Display for StepReadFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// ⭐ HOW MANY STEPS' READS CAN BE HELD AT ONCE, the engine's fact, stated once for every worker:
/// a read is held by the outputs the engine has not resolved — the steps in flight
/// ([`scratchy_core_common::STEPS_IN_FLIGHT`]), each resolved as it comes back, before the step
/// behind it is sent — and by the worker, until it reads the step itself once the steps behind it
/// run: as many again. Beside them, the step being answered and a spare. A ring of this depth
/// ([`Readbacks`]) opens a step's read where the read of the step this many before it was, which
/// nothing holds any more.
pub const READBACK_DEPTH: usize = 2 * scratchy_core_common::STEPS_IN_FLIGHT.get() + 2;

/// One readback of a [`Readbacks`] ring: its room, and the step it reads. It is made armed — the
/// ring's first open of it ([`Readbacks::open`]) — and every open after re-arms it in place, the
/// step before let go as the next is written: no state of it holds no step. Only the ring sees
/// one: every holder holds an [`Armed`].
struct ReadSlot<R: StepReadback> {
    room: R,
    step: R::Step,
}

/// A held read as an output's resolve reads it, whatever its worker ([`D2hResolve::Readback`]).
trait HeldRead: Send + Sync {
    fn read_into(
        &self,
        rows: &mut StepTokens,
        drafts: &mut DraftRows,
    ) -> Result<(), StepReadFailed>;
}

impl<R: StepReadback> HeldRead for ReadSlot<R> {
    fn read_into(
        &self,
        rows: &mut StepTokens,
        drafts: &mut DraftRows,
    ) -> Result<(), StepReadFailed> {
        self.room.read_into(&self.step, rows, drafts)
    }
}

/// ⭐ AN ARMED READ: a readback of a [`Readbacks`] ring as every holder holds it, with the step it
/// reads. Minted only by [`Readbacks::open`], and while one exists the ring cannot re-arm it.
pub struct Armed<R: StepReadback>(std::sync::Arc<ReadSlot<R>>);

impl<R: StepReadback> Clone for Armed<R> {
    fn clone(&self) -> Self {
        Self(std::sync::Arc::clone(&self.0))
    }
}

impl<R: StepReadback> Armed<R> {
    /// Its room, as its arming wrote it.
    pub fn room(&self) -> &R {
        &self.0.room
    }

    /// The step it reads.
    pub fn step(&self) -> &R::Step {
        &self.0.step
    }

    /// Its step's tokens into `rows` and drafts into `drafts` ([`StepReadback::read_into`]).
    pub fn read_into(
        &self,
        rows: &mut StepTokens,
        drafts: &mut DraftRows,
    ) -> Result<(), StepReadFailed> {
        self.0.read_into(rows, drafts)
    }
}

/// ⭐ A WORKER'S READBACKS, a ring of [`READBACK_DEPTH`] made when the worker is, opened in turn:
/// each step's read is the one the step [`READBACK_DEPTH`] steps before it used, re-armed in
/// place ([`Self::open`]). A readback is made armed, at its first open, from a room made with the
/// ring; the step it reads is let go when the ring re-arms it.
pub struct Readbacks<R: StepReadback> {
    /// The readbacks opened so far, in the order they were first opened: room for all
    /// [`READBACK_DEPTH`] taken with the ring.
    ring: Vec<std::sync::Arc<ReadSlot<R>>>,
    /// The rooms of the readbacks not yet opened, each taken by its first open.
    rooms: std::array::IntoIter<R, READBACK_DEPTH>,
    /// The steps opened so far: once every room is taken, the next re-arms
    /// `ring[opened % READBACK_DEPTH]`.
    opened: usize,
}

impl<R: StepReadback> Readbacks<R> {
    /// The ring, each readback's room made by `make`, none opened yet.
    pub fn new(mut make: impl FnMut() -> R) -> Self {
        Self {
            ring: Vec::with_capacity(READBACK_DEPTH),
            rooms: std::array::from_fn::<R, READBACK_DEPTH, _>(|_| make()).into_iter(),
            opened: 0,
        }
    }

    /// The next readback in turn, armed with the step `arm` returns, which writes its room in
    /// place: made armed at its first open, re-armed in place at every open after, the step it
    /// read before let go.
    ///
    /// # Panics
    /// If something still holds it: a read held past the [`READBACK_DEPTH`] steps the engine's
    /// pipeline keeps — an engine whose depth that constant does not state.
    pub fn open(&mut self, arm: impl FnOnce(&mut R) -> R::Step) -> Armed<R> {
        let at = self.opened % READBACK_DEPTH;
        self.opened = self.opened.wrapping_add(1);
        if let Some(mut room) = self.rooms.next() {
            let step = arm(&mut room);
            let slot = std::sync::Arc::new(ReadSlot { room, step });
            self.ring.push(std::sync::Arc::clone(&slot));
            return Armed(slot);
        }
        let slot = &mut self.ring[at];
        let read = std::sync::Arc::get_mut(slot)
            .expect("a read is held no longer than READBACK_DEPTH steps");
        read.step = arm(&mut read.room);
        Armed(std::sync::Arc::clone(slot))
    }
}

/// The answer of a step that sampled ONE token for each request it ran, written into its rows:
/// the `i`-th token is the `i`-th request's.
pub fn push_one_per_row(rows: &mut StepTokens, tokens: impl IntoIterator<Item = u32>) {
    for (row, t) in rows.rows_mut().iter_mut().zip(tokens) {
        row.push(t);
    }
}

/// How a deferred output resolves.
pub enum D2hResolve {
    /// Its worker's drain lands the step's tokens; resolving knocks for them and waits.
    Landed(LandedTokens),
    /// Its worker's readback waits for the step's device work and reads it back.
    Readback(HeldReadback),
}

/// An [`Armed`] read as an output holds it, its worker's type erased.
pub struct HeldReadback(std::sync::Arc<dyn HeldRead>);

impl std::fmt::Debug for ModelRunnerOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelRunnerOutput")
            .field("req_ids", &self.req_ids)
            .field("sampled_token_ids", &self.tokens)
            .field("is_deferred", &self.d2h_resolver.is_some())
            .finish()
    }
}

impl ModelRunnerOutput {
    /// An empty output with room for any step's ([`OutputBound`]): only a [`StepCarrier`] makes
    /// one.
    fn with_room(bound: OutputBound) -> Self {
        Self {
            req_ids: Vec::with_capacity(bound.seqs().get()),
            req_id_to_index: HashMap::with_capacity(bound.seqs().get()),
            tokens: StepTokens::with_room(bound),
            logprobs: None,
            prompt_logprobs_dict: HashMap::new(),
            drafts: DraftRows::with_room(bound),
            draft_seed_inputs: None,
            pooler_output: None,
            kv_extent: HashMap::new(),
            kv_pool_reach: None,
            kv_backed: None,
            failed_fills: Vec::new(),
            d2h_resolver: None,
        }
    }

    /// Whether this output has a deferred D2H transfer that needs resolving.
    pub fn is_deferred(&self) -> bool {
        self.d2h_resolver.is_some()
    }

    /// Resolve the deferred D2H transfer, writing the token rows (and a speculative step's drafts).
    ///
    /// Waits for the device and reads the sampled token IDs back. No-op if the output is already resolved. `Err`: the step
    /// failed on the device, and its tokens are not to be used.
    pub fn resolve(&mut self) -> Result<(), String> {
        match self.d2h_resolver.take() {
            None => {}
            Some(D2hResolve::Landed(landed)) => landed.resolve(&mut self.tokens)?,
            Some(D2hResolve::Readback(HeldReadback(read))) => {
                (read.read_into(&mut self.tokens, &mut self.drafts)).map_err(|e| e.to_string())?
            }
        }
        Ok(())
    }

    /// Each request's tokens, a row each in `req_ids` order.
    pub fn sampled(&self) -> &StepTokens {
        &self.tokens
    }

    /// Each request's row, for the worker answering the step to write.
    pub fn sampled_mut(&mut self) -> &mut StepTokens {
        &mut self.tokens
    }

    /// The drafts the worker made for each request's next step.
    pub fn drafts(&self) -> &DraftRows {
        &self.drafts
    }

    /// The draft rows, for the worker answering the step to write.
    pub fn drafts_mut(&mut self) -> &mut DraftRows {
        &mut self.drafts
    }

    /// The step's tokens, read, beside its draft rows, written: a worker drafting from what its
    /// step sampled.
    pub fn sampled_and_drafts(&mut self) -> (&StepTokens, &mut DraftRows) {
        (&self.tokens, &mut self.drafts)
    }

    /// Get the sampled token IDs for a specific request.
    pub fn get_tokens(&self, req_id: RequestId) -> Option<&[u32]> {
        self.index_of(req_id).and_then(|idx| self.tokens.get(idx))
    }

    /// The requests the step ran, in the order of its rows.
    pub fn req_ids(&self) -> &[RequestId] {
        &self.req_ids
    }

    /// Where `req_id` sits among the step's requests: its row, and its entry of every per-request
    /// column (`logprobs`).
    pub fn index_of(&self, req_id: RequestId) -> Option<usize> {
        self.req_id_to_index.get(&req_id).copied()
    }

    /// Number of requests in this output.
    pub fn num_requests(&self) -> usize {
        self.req_ids.len()
    }

    /// Whether this output is empty (no requests processed).
    pub fn is_empty(&self) -> bool {
        self.req_ids.is_empty()
    }

    /// An empty output with this one's room, in a box of its own: what an executor that hands a
    /// step to more than one worker gives the ones whose output it does not keep.
    pub fn twin(&self) -> StepOutput {
        StepOutput(Box::new(Self::with_room(self.tokens.bound)))
    }

    /// ⭐ REFILL THE OUTPUT IN PLACE: one row per request in `req_ids` order, each holding its
    /// `tokens` entry (`None`: a row that sampled nothing, an intermediate prefill chunk). Every
    /// buffer the output holds — the id list, the index, each request's row — is reused, so a worker
    /// answers a step without allocating while the batch fits the room it took.
    pub fn refill_ordered(
        &mut self,
        req_ids: impl IntoIterator<Item = RequestId>,
        tokens: impl IntoIterator<Item = Option<u32>>,
    ) {
        self.lay(req_ids);
        for (row, t) in self.tokens.rows_mut().iter_mut().zip(tokens) {
            if let Some(t) = t {
                row.push(t);
            }
        }
    }

    /// ⭐ RE-ARM THE OUTPUT AS A DEFERRED ONE, in place: the rows laid empty, one per request in
    /// `req_ids` order, for the step's drain to land when the step is resolved
    /// ([`Self::resolve`], [`LandedTokens::resolve`]).
    pub fn rearm_landed(
        &mut self,
        req_ids: impl IntoIterator<Item = RequestId>,
        landed: LandedTokens,
    ) {
        self.lay(req_ids);
        self.d2h_resolver = Some(D2hResolve::Landed(landed));
    }

    /// ⭐ RE-ARM THE OUTPUT AS A DEFERRED ONE, in place: the rows laid empty, one per request in
    /// `req_ids` order, for `read` to write when the step is resolved ([`Self::resolve`]).
    pub fn rearm_readback<R: StepReadback>(
        &mut self,
        req_ids: impl IntoIterator<Item = RequestId>,
        read: Armed<R>,
    ) {
        self.lay(req_ids);
        self.d2h_resolver = Some(D2hResolve::Readback(HeldReadback(read.0)));
    }

    /// THE ONE LAYING OF AN OUTPUT: every field emptied, its buffers kept — named field by field, so a
    /// field added to the output fails this build until its refill is stated — then the id list, its
    /// index and one empty row per request. A step of more requests than the output's room is a
    /// slice-index panic ([`StepTokens`]).
    pub fn lay(&mut self, ids: impl IntoIterator<Item = RequestId>) {
        let Self {
            req_ids,
            req_id_to_index,
            tokens,
            logprobs,
            prompt_logprobs_dict,
            drafts,
            draft_seed_inputs,
            pooler_output,
            kv_extent,
            kv_pool_reach,
            kv_backed,
            failed_fills,
            d2h_resolver,
        } = self;
        req_ids.clear();
        req_ids.extend(ids);
        req_id_to_index.clear();
        req_id_to_index.extend(req_ids.iter().enumerate().map(|(i, &id)| (id, i)));
        tokens.lay(req_ids.len());
        *logprobs = None;
        prompt_logprobs_dict.clear();
        drafts.clear();
        *draft_seed_inputs = None;
        *pooler_output = None;
        kv_extent.clear();
        *kv_pool_reach = None;
        *kv_backed = None;
        failed_fills.clear();
        *d2h_resolver = None;
    }
}

/// ⭐ A STEP'S OUTPUT, IN A BOX OF ITS OWN THAT NEVER EMPTIES: the box moves — to a worker thread
/// and back ([`Executor::execute_model`]) — and the output in it never does. Made only with its
/// [`StepCarrier`] (or as a [`ModelRunnerOutput::twin`] of one).
pub struct StepOutput(Box<ModelRunnerOutput>);

impl std::ops::Deref for StepOutput {
    type Target = ModelRunnerOutput;

    fn deref(&self) -> &ModelRunnerOutput {
        &self.0
    }
}

impl std::ops::DerefMut for StepOutput {
    fn deref_mut(&mut self) -> &mut ModelRunnerOutput {
        &mut self.0
    }
}

impl std::fmt::Debug for StepOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Why a step has no output for the engine to finalize.
#[derive(Debug)]
pub enum StepFailed {
    /// The executor failed the step.
    Executing(crate::error::EngineError),
    /// The step's device work failed, or its read panicked ([`ModelRunnerOutput::resolve`]).
    Resolving(String),
}

impl std::fmt::Display for StepFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Executing(e) => e.fmt(f),
            Self::Resolving(e) => f.write_str(e),
        }
    }
}

impl From<StepFailed> for crate::error::EngineError {
    fn from(failed: StepFailed) -> Self {
        match failed {
            StepFailed::Executing(e) => e,
            StepFailed::Resolving(e) => Self::Executor(e),
        }
    }
}

/// ⭐ ONE STEP, IN ONE BOX THAT CIRCULATES between an engine's step loop and its executor thread:
/// the schedule the step runs, the output it answers into, and whether it failed. The loop
/// refills the box it got back with its next schedule ([`Self::reuse`]), the executor writes the
/// output in place ([`Self::execute`]), and the loop settles it ([`Self::settle`]) and finalizes
/// from it where it lies ([`SettledStep`]) — so a steady step moves a pointer, never its schedule
/// or its output, and allocates neither.
#[derive(Debug)]
pub struct StepCarrier {
    pub sched: SchedulerOutput,
    out: StepOutput,
    failed: Option<StepFailed>,
}

impl StepCarrier {
    /// A fresh box, its output's room `bound`'s.
    pub fn new(bound: OutputBound) -> Box<Self> {
        Box::new(Self {
            sched: SchedulerOutput::make_empty(),
            out: StepOutput(Box::new(ModelRunnerOutput::with_room(bound))),
            failed: None,
        })
    }

    /// The box for the next step: `held`, the box a finalized step came back in, whose `sched` the
    /// next schedule is written over ([`crate::engine_core::EngineCore::schedule_next_into`]);
    /// a fresh box of `bound`'s room before any step has come back.
    pub fn reuse(held: Option<Box<Self>>, bound: OutputBound) -> Box<Self> {
        held.unwrap_or_else(|| Self::new(bound))
    }

    /// Run the step on `executor`, its output written in place.
    pub fn execute(&mut self, executor: &mut dyn Executor) {
        self.failed = executor
            .execute_model(&self.sched, &mut self.out)
            .err()
            .map(StepFailed::Executing);
    }

    /// Wait out a deferred output's device work and read it back, in place; a read that fails
    /// fails the step.
    pub fn resolve(&mut self) {
        if self.failed.is_none()
            && let Err(e) = self.out.resolve()
        {
            self.failed = Some(StepFailed::Resolving(e));
        }
    }

    /// Fail the step: its read panicked.
    pub fn fail(&mut self, message: String) {
        self.failed = Some(StepFailed::Resolving(message));
    }

    /// ⭐ THE STEP, SETTLED: a [`SettledStep`] whose output is there to finalize, or why the step
    /// has none, beside its box for the next step to ride in.
    pub fn settle(mut self: Box<Self>) -> Result<SettledStep, (StepFailed, Box<Self>)> {
        match self.failed.take() {
            None => Ok(SettledStep(self)),
            Some(failed) => Err((failed, self)),
        }
    }

    /// The step's output, for an executor to answer a schedule held elsewhere into.
    pub fn output_mut(&mut self) -> &mut StepOutput {
        &mut self.out
    }
}

/// ⭐ A STEP THAT DID NOT FAIL ([`StepCarrier::settle`]): its schedule and its output, read where
/// they lie, and its box, spent once the step is finalized ([`Self::spend`]).
#[derive(Debug)]
pub struct SettledStep(Box<StepCarrier>);

impl SettledStep {
    /// The schedule the step ran.
    pub fn sched(&self) -> &SchedulerOutput {
        &self.0.sched
    }

    /// The step's output.
    pub fn output(&self) -> &ModelRunnerOutput {
        &self.0.out
    }

    /// The step's box, for the next step to ride in.
    pub fn spend(self) -> Box<StepCarrier> {
        self.0
    }
}

// ---------------------------------------------------------------------------
// Executor trait
// ---------------------------------------------------------------------------

/// Trait defining the executor interface.
///
/// The executor manages worker processes and dispatches model execution
/// to them. The engine core calls into the executor to run model forward
/// passes and collect outputs.
///
/// Port of: `vllm/v1/executor/abstract.py::Executor`
pub trait Executor: Send {
    /// Execute the model with the given scheduler output, answering in `out`: the output of the
    /// step's [`StepCarrier`], laid by the worker ([`ModelRunnerOutput::lay`]) and written in
    /// place. Its box, never the output, may move to another thread and back while the step runs.
    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut StepOutput,
    ) -> EngineResult<()>;

    /// Get the maximum number of concurrent batches.
    ///
    /// Returns > 1 for pipeline parallelism or async scheduling.
    fn max_concurrent_batches(&self) -> usize {
        1
    }

    /// Whether the executor runs a speculative step scheduled behind one still in flight
    /// ([`crate::worker::Worker::pipelines_speculative_steps`]).
    fn pipelines_speculative_steps(&self) -> bool {
        false
    }

    /// Initialize KV cache on workers with the given configuration.
    fn initialize_cache(
        &mut self,
        num_gpu_blocks: usize,
        num_cpu_blocks: usize,
    ) -> EngineResult<()>;

    /// Determine available GPU memory for KV cache (in bytes).
    ///
    /// Returns one value per worker.
    fn determine_available_memory(&mut self) -> EngineResult<Vec<usize>>;

    /// ⭐⭐⭐ HOW THE WORKER ADDRESSES ITS KV — asked ONCE, when the engine builds the block tracker.
    ///
    /// Forwarded from [`crate::worker::Worker::kv_addressing`]. `ByToken` for token-addressed KV; a paged
    /// pool may share one write slot per batched step, and the scheduler must know that BEFORE it allocates for
    /// the first step. Asked of the executor rather than passed through `EngineCoreConfig` because the
    /// worker is the thing that knows, and a config field is one more place for the answer to be wrong.
    fn kv_addressing(&self) -> scratchy_core_common::KvAddressing {
        scratchy_core_common::KvAddressing::ByToken
    }

    /// Forwarded from [`crate::worker::Worker::hybrid_kv_stores`], asked when the engine builds the block
    /// tracker, beside [`Self::kv_addressing`].
    fn hybrid_kv_stores(&self) -> scratchy_core_common::HybridKvStores {
        scratchy_core_common::HybridKvStores::Shared
    }

    /// Forwarded from [`crate::worker::Worker::kv_backing`], asked when the engine builds the block
    /// tracker, beside [`Self::hybrid_kv_stores`].
    fn kv_backing(&self) -> scratchy_core_common::KvBacking {
        scratchy_core_common::KvBacking::Allocated
    }

    /// ⭐ HOW THE WORKER'S RECURRENT-STATE SNAPSHOTS SHARE THE KV BUDGET — asked once, when the
    /// engine builds the block tracker, for the same reason as [`Self::kv_addressing`].
    ///
    /// Forwarded from [`crate::worker::Worker::snapshot_budget`]. `None` (the default) for every
    /// executor that does not forward it: the tracker then tracks no recurrent state, and
    /// `initialize_core` keeps prefix caching off for a recurrent-hybrid model.
    fn snapshot_budget(&self) -> Option<scratchy_serving_scheduler::scheduler::SnapshotBudget> {
        None
    }

    /// Hand the serving tokenizer and the engine's stop tokens to the worker that samples
    /// ([`crate::worker::Worker::set_grammar_vocab`]): the engine calls it once, as it is built.
    /// `EngineCore` stops a request on the same ids, so the two can't disagree. No default: an
    /// executor that kept them from its workers would leave their grammars with no vocabulary.
    fn set_grammar_vocab(&mut self, vocab: Option<&crate::grammar_vocab::GrammarVocab>);

    /// Check whether the executor is healthy.
    ///
    /// Returns `Ok(())` if healthy, or an error describing the problem.
    fn check_health(&self) -> EngineResult<()> {
        Ok(())
    }

    /// Put the executor to sleep to free GPU memory.
    ///
    /// `level` controls how aggressively resources are freed.
    fn sleep(&mut self, _level: u32) -> EngineResult<()> {
        Ok(())
    }

    /// Wake the executor from sleep.
    ///
    /// If `tags` is `None`, wake all resources. Otherwise, only wake
    /// the specified resource tags (e.g., "weights", "kv_cache").
    fn wake_up(&mut self, _tags: Option<&[String]>) -> EngineResult<()> {
        Ok(())
    }

    /// ⭐ #32 (C) — HAND THE WORKER THE DRAIN DOOR. The pipelined client mints
    /// the door at `start_pipeline` (a sender clone onto its executor thread)
    /// and hands it down through here, so a deferred output's resolver can
    /// KNOCK — ask the thread that owns the queue to drain until the step it
    /// is waiting on lands. Default no-op: an executor whose worker never
    /// defers has nothing to knock on.
    fn set_drain_door(&mut self, _door: crate::core_client::DrainDoor) {}

    /// ⭐ RUN THE CALLING THREAD WHERE THIS EXECUTOR'S DEVICES WANT THE THREAD THAT DRIVES THEM:
    /// the first act of the thread that runs the decode loop (the pipelined client's executor
    /// thread, `scr serve`'s). A multi-card worker answers with its cards' NUMA node. Default: nothing
    /// to place.
    fn pin_driving_thread(&self) -> EngineResult<()> {
        Ok(())
    }

    /// ⭐ #32 (C) — A KNOCK'S NON-BLOCKING HALF: drain every step whose landing
    /// has already fired, in submission order, stopping at the first that has
    /// not, and say whether `cell` is filled. The knock's caller runs this in
    /// [`drain_knock`]'s pump — feeding the executor every message that arrives
    /// while the knock waits — so a queued Step's submit is never made to wait
    /// behind the collect of a step already on the card. The pop inside the
    /// worker's drain stays the single authority: a popped piece's
    /// [`OwedPiece`] is moved into its landing, so no two drains can land one.
    /// Default: nothing to drain — an executor whose worker never defers has no
    /// knock to answer.
    fn drain_ready(&mut self, _cell: &std::sync::Arc<dyn KnockCell>) -> bool {
        true
    }

    /// Whether the executor is currently sleeping.
    fn is_sleeping(&self) -> bool {
        false
    }

    /// Compute embeddings for the given token ID sequences.
    ///
    /// Returns one embedding vector per input sequence.
    /// Default implementation returns an error.
    fn embed(&mut self, _token_id_seqs: Vec<Vec<u32>>) -> EngineResult<Vec<Vec<f32>>> {
        Err(crate::error::EngineError::Executor(
            "embedding not supported".into(),
        ))
    }

    /// Mutable access to the spec-decode backend, if this executor
    /// exposes one. Used by `EngineCore::finalize_step` to thread a
    /// `&mut dyn SpecDecodeBackend` into `ProposerStepCtx::backend` so
    /// `DraftModelProposer` can run the lockstep prefill + K-step
    /// chain via `forward_argmax_blocking` against the executor's
    /// driver worker.
    ///
    /// Default returns `None` — only single-worker executors that own
    /// a worker (UniProcExecutor, ThreadPoolExecutor's driver
    /// shard) need to override.
    fn spec_decode_backend(&mut self) -> Option<&mut dyn crate::spec_decode::SpecDecodeBackend> {
        None
    }

    /// Shut down the executor and all workers.
    fn shutdown(&mut self);
}

/// ⭐ WHAT THE KNOCK'S PUMP LEARNED FROM THE CHANNEL: a message ran (keep
/// feeding), another knock arrived (it joins the pending set), nothing is
/// waiting (harvest what has landed), or the loop must stop — the teardown
/// arrived, or the channel died, and the caller honors it through its own.
pub enum Pumped {
    /// A message ran — a Step fed the executor, or a side channel answered.
    Ran,
    /// Another knock arrived: the pump queues it with the rest.
    Knock(std::sync::Arc<dyn KnockCell>),
    /// Nothing is waiting on the channel.
    Idle,
    /// The teardown arrived mid-pump.
    Stop,
}

/// ⭐ THE KNOCK'S PARK SLICE — the one latency constant of the feed-before-harvest
/// loop ([`drain_knock`]). Long enough that an idle pump's wakeups stay off the
/// profile (4 kHz per knocked step at most), short enough that a landing between
/// slices costs well under a step's own host time; the park never holds the
/// executor's thread, so the slice only paces how often the channel and the
/// landings are re-checked.
const KNOCK_PARK_SLICE: std::time::Duration = std::time::Duration::from_micros(250);

/// ⭐ FEED BEFORE HARVEST — the knock's drain loop, the one statement of the law.
///
/// A knock asks the executor to drain until its cell lands; a Step queued behind
/// it asks to be submitted. The drain's park only ever waits on the device, and
/// the device can only complete MORE work if the queued Step is submitted first
/// — so while a knocked cell is unfilled, every message that arrives RUNS (a
/// Step feeds the card; a later knock joins the pending set; the teardown stops
/// the pump), only LANDED steps are harvested ([`Executor::drain_ready`], in
/// submission order, never parking), and the loop sleeps a slice between
/// attempts instead of parking the executor's one thread. FIFO is otherwise both
/// callers' law; this is its one permitted reordering, safe because a Step's own
/// churn drain fills cells through the same pop the knock takes — the pop in the
/// worker's drain is the single authority over which drain owns a step.
///
/// Returns `true` when every knocked cell is filled, `false` when the teardown
/// arrived (the caller breaks to its own shutdown tail).
pub fn drain_knock(
    executor: &mut dyn Executor,
    knocks: &mut Vec<std::sync::Arc<dyn KnockCell>>,
    mut pump: impl FnMut(&mut dyn Executor) -> Pumped,
) -> bool {
    loop {
        // FEED: everything that arrived runs before anything is harvested.
        match pump(executor) {
            Pumped::Ran => continue,
            Pumped::Knock(cell) => {
                knocks.push(cell);
                continue;
            }
            Pumped::Stop => return false,
            Pumped::Idle => {}
        }
        // HARVEST: the oldest unfilled knock, and only what has landed.
        knocks.retain(|c| !c.is_filled());
        let Some(oldest) = knocks.first().cloned() else {
            return true;
        };
        if executor.drain_ready(&oldest) {
            continue;
        }
        // PARK A SLICE: nothing landed, nothing queued — the device is still
        // running the knocked step. The next round feeds the channel first: the
        // Step that arrives is what keeps the device busy past this landing.
        std::thread::sleep(KNOCK_PARK_SLICE);
    }
}

// ---------------------------------------------------------------------------
// NoopExecutor -- a minimal executor for testing
// ---------------------------------------------------------------------------

/// A no-op executor that generates dummy tokens.
///
/// Used for testing the engine core logic without requiring actual GPU
/// workers.
pub struct NoopExecutor {
    /// Number of GPU blocks to report.
    num_gpu_blocks: usize,
    /// The tokens it samples.
    tokens: NoopTokens,
    /// Whether the executor has been shut down.
    is_shutdown: bool,
    /// Reports [`Executor::pipelines_speculative_steps`].
    pipelines: bool,
}

impl NoopExecutor {
    /// Create a new no-op executor.
    pub fn new(num_gpu_blocks: usize) -> Self {
        Self {
            num_gpu_blocks,
            tokens: NoopTokens::Counting {
                next: NOOP_FIRST_TOKEN,
            },
            is_shutdown: false,
            pipelines: false,
        }
    }

    /// One that reports running a speculative step behind one still in flight.
    pub fn with_pipelining(self) -> Self {
        Self {
            pipelines: true,
            ..self
        }
    }

    /// One whose every request's sampled tokens repeat with `period` ([`NoopTokens::Cycling`]),
    /// so an n-gram proposer finds each request's next tokens in its own history and drafts.
    pub fn cycling(self, period: std::num::NonZeroU32) -> Self {
        Self {
            tokens: NoopTokens::Cycling { period, step: 0 },
            ..self
        }
    }
}

/// The first token a [`NoopExecutor`] samples.
const NOOP_FIRST_TOKEN: u32 = 1000;

/// The tokens a [`NoopExecutor`] samples, one a request a step.
enum NoopTokens {
    /// A new token a row: `next`, `next + 1`, … across a step's rows and on through the steps.
    Counting { next: u32 },
    /// One token for every row of step `step`, `NOOP_FIRST_TOKEN + step % period`: each
    /// request's tokens repeat with `period`.
    Cycling {
        period: std::num::NonZeroU32,
        step: u32,
    },
}

impl Executor for NoopExecutor {
    /// It samples no grammar.
    fn set_grammar_vocab(&mut self, _vocab: Option<&crate::grammar_vocab::GrammarVocab>) {}

    fn pipelines_speculative_steps(&self) -> bool {
        self.pipelines
    }

    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut StepOutput,
    ) -> EngineResult<()> {
        let req_ids = scheduler_output.num_scheduled_tokens.keys().copied();
        match &mut self.tokens {
            NoopTokens::Counting { next } => {
                let first = *next;
                let n = scheduler_output.num_scheduled_tokens.len() as u32;
                *next += n;
                out.refill_ordered(req_ids, (first..first + n).map(Some));
            }
            NoopTokens::Cycling { period, step } => {
                let token = NOOP_FIRST_TOKEN + *step % period.get();
                *step += 1;
                out.refill_ordered(req_ids, std::iter::repeat(Some(token)));
            }
        }
        Ok(())
    }

    fn initialize_cache(
        &mut self,
        _num_gpu_blocks: usize,
        _num_cpu_blocks: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn determine_available_memory(&mut self) -> EngineResult<Vec<usize>> {
        Ok(vec![self.num_gpu_blocks * 16 * 1024]) // fake bytes
    }

    fn shutdown(&mut self) {
        self.is_shutdown = true;
    }

    fn is_sleeping(&self) -> bool {
        self.is_shutdown
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A step is answered once its LAST owed piece lands, each piece at its own rows — a row no
    /// piece answers stays empty — and the knock reads unanswered until then.
    #[test]
    fn a_step_is_answered_once_every_piece_has_landed() {
        let mut answers = StepAnswers::default();
        let step = answers.open();
        let (batch, tail) = (step.owe(), step.owe());
        let knock: std::sync::Arc<dyn KnockCell> = step.answer.clone();
        assert!(!knock.is_filled());
        batch.land([(0, 7), (1, 8)]);
        assert!(!knock.is_filled(), "one piece is still owed");
        tail.land([(3, 9)]);
        assert!(knock.is_filled());
        let mut sampled = [None; 4];
        step.take_into(&mut sampled).unwrap();
        assert_eq!(sampled, [Some(7), Some(8), None, Some(9)]);
    }

    /// A piece that fails fails its step, and so does one dropped before any drain collected it:
    /// the step's reader gets the failure, never a park on a piece nobody will land.
    #[test]
    fn a_failed_or_dropped_piece_fails_its_step() {
        let mut answers = StepAnswers::default();
        let step = answers.open();
        let (failed, landed) = (step.owe(), step.owe());
        failed.fail("boom");
        landed.land([(0, 1)]);
        let err = step.take_into(&mut [None]).unwrap_err();
        assert!(err.contains("boom"), "{err}");

        let step = answers.open();
        drop(step.owe());
        let err = step.take_into(&mut [None]).unwrap_err();
        assert!(err.contains("dropped"), "{err}");
    }

    /// A deferred step's output knocks for its step FIRST, then parks until the drain lands it —
    /// and the landing's tokens are laid into the output's own rows.
    #[test]
    fn a_landed_step_knocks_then_waits_for_its_landing() {
        let mut answers = StepAnswers::default();
        let step = answers.open();
        let piece = step.owe();
        let (knocked, knock) = std::sync::mpsc::channel();
        let door = crate::core_client::DrainDoor::from_knock(move |cell| {
            let _ = knocked.send(cell.is_filled());
            Ok(())
        });
        let landed = step.defer(door);
        let resolver = std::thread::spawn(move || {
            let mut rows = StepTokens::with_room(OutputBound::new(Bound::new(2), Bound::new(0)));
            rows.lay(2);
            landed
                .resolve(&mut rows)
                .map(|()| rows.iter().map(<[u32]>::to_vec).collect::<Vec<_>>())
        });
        assert!(
            !knock.recv().unwrap(),
            "the knock found the step unanswered"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            !resolver.is_finished(),
            "the resolver waits for the landing"
        );
        piece.land([(1, 42)]);
        assert_eq!(resolver.join().unwrap().unwrap(), [vec![], vec![42]]);
    }

    /// An answer nobody holds any more is reopened in place — its cell and token rows the next
    /// step's — while one still held (a deferred output, an owed piece) is never reused.
    #[test]
    fn an_answer_nobody_holds_is_reopened_in_place() {
        let mut answers = StepAnswers::default();
        let step = answers.open();
        step.owe().land([(0, 5)]);
        let mut sampled = [None];
        step.take_into(&mut sampled).unwrap();
        assert_eq!(sampled, [Some(5)]);

        let next = answers.open();
        assert_eq!(answers.answers.len(), 1, "the spent answer was reopened");
        let mut sampled = [None];
        next.take_into(&mut sampled).unwrap();
        assert_eq!(sampled, [None], "a reopened answer starts empty");

        let held = answers.open();
        let piece = held.owe();
        drop(held);
        let _other = answers.open();
        assert_eq!(
            answers.answers.len(),
            2,
            "an answer an owed piece holds is not reopened"
        );
        piece.land([(0, 1)]);
    }

    /// A carrier's output takes its room once: it lays a step's rows, each with the tokens written
    /// into it, and a later step of fewer requests keeps every row it does not use.
    #[test]
    fn an_output_lays_its_rows_in_the_room_it_took() {
        let mut carrier = StepCarrier::new(OutputBound::new(Bound::new(4), Bound::new(1)));
        let out = &mut carrier.out;
        assert!(out.is_empty());
        assert_eq!(out.num_requests(), 0);
        assert!(out.get_tokens(RequestId::mint()).is_none());

        let [r1, r2, r3] = std::array::from_fn(|_| RequestId::mint());
        out.lay([r1, r2]);
        out.sampled_mut().rows_mut()[0].extend_from_slice(&[100, 101]);
        out.sampled_mut().rows_mut()[1].push(200);
        assert_eq!(out.num_requests(), 2);
        assert!(!out.is_empty());
        assert_eq!(out.get_tokens(r1).unwrap(), &[100, 101]);
        assert_eq!(out.get_tokens(r2).unwrap(), &[200]);
        assert!(out.get_tokens(r3).is_none());

        out.refill_ordered([r3], [Some(7)]);
        assert_eq!(out.get_tokens(r3).unwrap(), &[7]);
        assert!(out.get_tokens(r1).is_none());
        assert_eq!(out.sampled().len(), 1);
        out.lay([r1, r2]);
        assert!(
            out.sampled().iter().all(<[u32]>::is_empty),
            "a laid row is empty"
        );
    }

    /// A step of more requests than its output's room, or a row of more tokens than a request's,
    /// is a slice-index panic: the output never grows.
    #[test]
    #[should_panic]
    fn an_output_never_grows_past_its_room() {
        let mut carrier = StepCarrier::new(OutputBound::new(Bound::new(1), Bound::new(0)));
        carrier.out.lay([RequestId::mint(), RequestId::mint()]);
    }

    /// The draft rows of a step are written in place: a row a drafting request, `drafted` whether
    /// or not any keeps a draft, and laying the output clears both.
    #[test]
    fn draft_rows_are_written_in_place() {
        let mut carrier = StepCarrier::new(OutputBound::new(Bound::new(2), Bound::new(3)));
        let [r1, r2] = std::array::from_fn(|_| RequestId::mint());
        let drafts = carrier.out.drafts_mut();
        assert!(!drafts.drafted());
        drafts.mark_drafted();
        assert!(drafts.drafted() && drafts.is_empty());
        drafts.put(r2, &[5, 6, 7]);
        drafts.open(r1).push(9);
        assert_eq!(drafts.get(r2), Some(&[5, 6, 7][..]));
        assert_eq!(drafts.get(r1), Some(&[9][..]));
        carrier.out.lay([r1]);
        assert!(!carrier.out.drafts().drafted() && carrier.out.drafts().get(r2).is_none());
    }

    /// A readback ring re-arms a readback no output holds, never one an output still holds, and
    /// the resolve writes the step's rows and drafts in place.
    #[test]
    fn a_readback_is_rearmed_once_no_output_holds_it() {
        struct Fixed;
        impl StepReadback for Fixed {
            type Step = u32;
            fn read_into(
                &self,
                step: &u32,
                rows: &mut StepTokens,
                drafts: &mut DraftRows,
            ) -> Result<(), StepReadFailed> {
                push_one_per_row(rows, [*step]);
                drafts.mark_drafted();
                Ok(())
            }
        }
        let mut ring = Readbacks::new(|| Fixed);
        let r1 = RequestId::mint();
        let mut held = StepCarrier::new(OutputBound::new(Bound::new(1), Bound::new(0)));
        let read = ring.open(|_| 7);
        held.out.rearm_readback([r1], read);
        held.resolve();
        let settled = held.settle().expect("the read succeeds");
        assert_eq!(settled.output().get_tokens(r1), Some(&[7][..]));
        assert!(settled.output().drafts().drafted());
        // Every step after it re-arms the next in turn, and the ring comes round to the first,
        // which the resolved output no longer holds.
        for step in 1..=READBACK_DEPTH {
            drop(ring.open(|_| step as u32));
        }
        let held = ring.open(|_| 9);
        // The rest of the ring comes round again without touching the held one.
        for step in 1..READBACK_DEPTH {
            drop(ring.open(|_| step as u32));
        }
        let (mut rows, mut drafts) = (
            StepTokens::of(&[&[]], 0),
            DraftRows::with_room(OutputBound::new(Bound::new(1), Bound::new(0))),
        );
        held.read_into(&mut rows, &mut drafts).expect("reads");
        assert_eq!(&rows[0], &[9], "a held readback is never re-armed");
        assert_eq!(*held.step(), 9);
    }

    #[test]
    fn test_logprobs_output() {
        let logprob = LogprobsOutput {
            sampled: TokenLogprob {
                token_id: 42,
                logprob: -0.5,
                rank: 1,
            },
            top_logprobs: vec![
                TokenLogprob {
                    token_id: 42,
                    logprob: -0.5,
                    rank: 1,
                },
                TokenLogprob {
                    token_id: 43,
                    logprob: -1.2,
                    rank: 2,
                },
            ],
        };

        assert_eq!(logprob.sampled.token_id, 42);
        assert_eq!(logprob.top_logprobs.len(), 2);
    }

    #[test]
    fn test_noop_executor_basic() {
        let mut executor = NoopExecutor::new(1024);

        // Initialize cache.
        executor.initialize_cache(1024, 0).unwrap();

        // Check available memory.
        let mem = executor.determine_available_memory().unwrap();
        assert_eq!(mem.len(), 1);

        // Create a scheduler output with one request.
        let r1 = RequestId::mint();
        let mut num_scheduled = std::collections::HashMap::new();
        num_scheduled.insert(r1, 100);

        let sched_output = SchedulerOutput {
            num_scheduled_tokens: num_scheduled,
            total_num_scheduled_tokens: 100,
            ..SchedulerOutput::make_empty()
        };

        let mut carrier = StepCarrier::new(OutputBound::new(Bound::new(4), Bound::new(0)));
        carrier.sched = sched_output;
        carrier.execute(&mut executor);
        let settled = carrier.settle().expect("the noop executes");
        let output = settled.output();
        assert_eq!(output.num_requests(), 1);
        assert_eq!(output.get_tokens(r1).unwrap(), &[1000]);

        // Second execution generates different token IDs.
        let mut carrier = settled.spend();
        carrier.execute(&mut executor);
        let settled = carrier.settle().expect("the noop executes");
        assert_eq!(settled.output().get_tokens(r1).unwrap(), &[1001]);
    }

    #[test]
    fn test_noop_executor_shutdown() {
        let mut executor = NoopExecutor::new(512);
        assert!(!executor.is_sleeping());
        executor.shutdown();
        assert!(executor.is_sleeping());
    }

    #[test]
    fn test_noop_executor_multiple_requests() {
        let mut executor = NoopExecutor::new(1024);

        let mut num_scheduled = std::collections::HashMap::new();
        num_scheduled.insert(RequestId::mint(), 50);
        num_scheduled.insert(RequestId::mint(), 30);
        num_scheduled.insert(RequestId::mint(), 20);

        let sched_output = SchedulerOutput {
            num_scheduled_tokens: num_scheduled,
            total_num_scheduled_tokens: 100,
            ..SchedulerOutput::make_empty()
        };

        let mut carrier = StepCarrier::new(OutputBound::new(Bound::new(4), Bound::new(0)));
        carrier.sched = sched_output;
        carrier.execute(&mut executor);
        let settled = carrier.settle().expect("the noop executes");
        let output = settled.output();
        assert_eq!(output.num_requests(), 3);

        // Each request should get a unique token.
        let tokens: std::collections::HashSet<u32> = output
            .req_ids
            .iter()
            .filter_map(|&id| output.get_tokens(id))
            .flat_map(|v| v.iter().copied())
            .collect();
        assert_eq!(tokens.len(), 3);
    }

    #[test]
    fn test_noop_executor_health() {
        let executor = NoopExecutor::new(512);
        assert!(executor.check_health().is_ok());
    }

    #[test]
    fn test_noop_executor_sleep_wake() {
        let mut executor = NoopExecutor::new(512);
        assert!(!executor.is_sleeping());
        executor.sleep(1).unwrap();
        executor.wake_up(None).unwrap();
    }
}
