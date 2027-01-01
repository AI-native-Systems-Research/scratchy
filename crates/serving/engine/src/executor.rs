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
    pub fn resolve(self, rows: &mut [Vec<u32>]) -> Result<(), String> {
        self.door
            .knock(self.answer.clone())
            .map_err(|e| e.to_string())?;
        self.answer.wait(|s| {
            s.read(|tokens| {
                for (row, token) in rows.iter_mut().zip(tokens) {
                    row.extend(*token);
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

/// Output from one model execution step.
///
/// This is the Rust equivalent of `vllm/v1/outputs.py::ModelRunnerOutput`.
/// Unlike the Python version which uses parallel arrays optimized for GPU
/// tensor operations, the Rust version uses per-request maps for clarity.
///
/// Fields related to torch tensors (pooler_output, etc.) are represented
/// as opaque byte buffers or omitted until Phase 5 (tensor infrastructure).
pub struct ModelRunnerOutput {
    /// Ordered list of request IDs that were processed.
    pub req_ids: Vec<RequestId>,

    /// Request ID to index mapping (for fast lookup).
    pub req_id_to_index: HashMap<RequestId, usize>,

    /// Per-request generated token IDs.
    ///
    /// Each request may produce multiple tokens per step (e.g., speculative
    /// decoding). Inner vec has one entry per generated token.
    pub sampled_token_ids: Vec<Vec<u32>>,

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

    /// Draft token IDs for speculative decoding.
    ///
    /// Maps request ID to draft token sequences.
    pub draft_token_ids: Option<HashMap<RequestId, Vec<u32>>>,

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

    /// Deferred D2H resolver. When present, `sampled_token_ids` contains
    /// placeholders. Call `resolve()` to synchronize the D2H transfer and
    /// populate the real token IDs — or learn the step failed on the device.
    ///
    /// Matches Python's `AsyncOutput` pattern: the GPU enqueues a D2H copy
    /// on a transfer stream and returns immediately. The closure waits for
    /// the device and reads the sampled tokens back.
    pub d2h_resolver: Option<D2hResolve>,
}

/// A deferred step's tokens once its device work is done, written into the output's own rows: one
/// empty row per request, in `req_ids` order, laid when the output was built
/// ([`ModelRunnerOutput::deferred`]), each taking that request's token. `Err` if that work
/// failed.
pub type D2hResolver = Box<dyn FnOnce(&mut [Vec<u32>]) -> Result<(), String> + Send>;

/// The answer of a step that sampled ONE token for each request it ran, written into a deferred
/// output's rows ([`D2hResolver`]): the `i`-th token is the `i`-th request's.
pub fn push_one_per_row(rows: &mut [Vec<u32>], tokens: impl IntoIterator<Item = u32>) {
    for (row, t) in rows.iter_mut().zip(tokens) {
        row.push(t);
    }
}

/// A deferred speculative step's outputs once its device work is done: each request's tokens, in
/// `req_ids` order — the drafts it kept and the target's next — and the drafts it made for its
/// next step; `Err` if that work failed.
pub type SpecResolver =
    Box<dyn FnOnce() -> Result<(Vec<Vec<u32>>, HashMap<RequestId, Vec<u32>>), String> + Send>;

/// How a deferred output resolves.
pub enum D2hResolve {
    /// Its resolver reads the step's tokens back itself.
    Tokens(D2hResolver),
    /// Its worker's drain lands the step's tokens; resolving knocks for them and waits.
    Landed(LandedTokens),
    Speculative(SpecResolver),
}

impl std::fmt::Debug for ModelRunnerOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelRunnerOutput")
            .field("req_ids", &self.req_ids)
            .field("sampled_token_ids", &self.sampled_token_ids)
            .field("is_deferred", &self.d2h_resolver.is_some())
            .finish()
    }
}

impl ModelRunnerOutput {
    /// Create an empty ModelRunnerOutput.
    pub fn empty() -> Self {
        Self {
            req_ids: Vec::new(),
            req_id_to_index: HashMap::new(),
            sampled_token_ids: Vec::new(),
            logprobs: None,
            prompt_logprobs_dict: HashMap::new(),
            draft_token_ids: None,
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

    /// Resolve the deferred D2H transfer, populating `sampled_token_ids`.
    ///
    /// Waits for the device and reads the sampled token IDs back. No-op if the output is already resolved. `Err`: the step
    /// failed on the device, and its tokens are not to be used.
    pub fn resolve(&mut self) -> Result<(), String> {
        match self.d2h_resolver.take() {
            None => {}
            Some(D2hResolve::Tokens(resolver)) => resolver(&mut self.sampled_token_ids)?,
            Some(D2hResolve::Landed(landed)) => landed.resolve(&mut self.sampled_token_ids)?,
            Some(D2hResolve::Speculative(resolver)) => {
                let (tokens, drafts) = resolver()?;
                self.sampled_token_ids = tokens;
                self.draft_token_ids = Some(drafts);
            }
        }
        Ok(())
    }

    /// Get the sampled token IDs for a specific request.
    pub fn get_tokens(&self, req_id: RequestId) -> Option<&[u32]> {
        self.req_id_to_index
            .get(&req_id)
            .and_then(|&idx| self.sampled_token_ids.get(idx))
            .map(|v| v.as_slice())
    }

    /// Number of requests in this output.
    pub fn num_requests(&self) -> usize {
        self.req_ids.len()
    }

    /// Whether this output is empty (no requests processed).
    pub fn is_empty(&self) -> bool {
        self.req_ids.is_empty()
    }

    /// Helper: build from a simple request-to-tokens map.
    ///
    /// Useful for testing and for simple executor implementations.
    pub fn from_token_map(token_map: HashMap<RequestId, Vec<u32>>) -> Self {
        let mut req_ids = Vec::with_capacity(token_map.len());
        let mut req_id_to_index = HashMap::with_capacity(token_map.len());
        let mut sampled_token_ids = Vec::with_capacity(token_map.len());
        for (id, tokens) in token_map {
            let idx = req_ids.len();
            req_id_to_index.insert(id, idx);
            req_ids.push(id);
            sampled_token_ids.push(tokens);
        }
        Self {
            req_ids,
            req_id_to_index,
            sampled_token_ids,
            logprobs: None,
            prompt_logprobs_dict: HashMap::new(),
            draft_token_ids: None,
            draft_seed_inputs: None,
            pooler_output: None,
            kv_extent: HashMap::new(),
            kv_pool_reach: None,
            kv_backed: None,
            failed_fills: Vec::new(),
            d2h_resolver: None,
        }
    }

    /// Build from pre-ordered req_ids and per-request token IDs.
    ///
    /// More efficient than `from_token_map` — avoids the intermediate HashMap.
    /// The `i`-th token is the `i`-th request's ([`Self::refill_ordered`]).
    pub fn from_ordered(req_ids: Vec<RequestId>, token_ids: Vec<u32>) -> Self {
        let mut out = Self::empty();
        out.refill_ordered(req_ids, token_ids.into_iter().map(Some));
        out
    }

    /// Build a deferred output whose token IDs will be resolved lazily.
    ///
    /// The `resolver` closure is called by `resolve()` to synchronize the
    /// device and write the sampled token IDs into the output's rows.
    /// Until resolved, every row of `sampled_token_ids` is empty.
    pub fn deferred(req_ids: Vec<RequestId>, resolver: D2hResolver) -> Self {
        let mut out = Self::empty();
        out.lay(req_ids);
        out.d2h_resolver = Some(D2hResolve::Tokens(resolver));
        out
    }

    /// A speculative step committed without waiting for it: its tokens and drafts once `resolver`
    /// runs ([`Self::resolve`]).
    pub fn deferred_speculative(req_ids: Vec<RequestId>, resolver: SpecResolver) -> Self {
        Self {
            d2h_resolver: Some(D2hResolve::Speculative(resolver)),
            ..Self::deferred(req_ids, Box::new(|_| Ok(())))
        }
    }

    /// ⭐ REFILL A SPENT OUTPUT IN PLACE: one row per request in `req_ids` order, each holding its
    /// `tokens` entry (`None`: a row that sampled nothing, an intermediate prefill chunk). Every
    /// buffer the output already holds — the id list, the index, each request's row — is reused,
    /// so a worker handed back the output it answered last step ([`Executor::recycle_output`])
    /// answers this one without allocating while the batch fits what it held.
    pub fn refill_ordered(
        &mut self,
        req_ids: impl IntoIterator<Item = RequestId>,
        tokens: impl IntoIterator<Item = Option<u32>>,
    ) {
        self.lay(req_ids);
        for (row, t) in self.sampled_token_ids.iter_mut().zip(tokens) {
            row.extend(t);
        }
    }

    /// ⭐ RE-ARM A SPENT OUTPUT AS A DEFERRED ONE, in place: the rows laid empty, one per request in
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

    /// THE ONE LAYING OF AN OUTPUT: every field emptied, its buffers kept — named field by field, so a
    /// field added to the output fails this build until its refill is stated — then the id list, its
    /// index and one empty row per request.
    fn lay(&mut self, ids: impl IntoIterator<Item = RequestId>) {
        let Self {
            req_ids,
            req_id_to_index,
            sampled_token_ids,
            logprobs,
            prompt_logprobs_dict,
            draft_token_ids,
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
        sampled_token_ids.truncate(req_ids.len());
        sampled_token_ids.iter_mut().for_each(Vec::clear);
        sampled_token_ids.resize_with(req_ids.len(), Vec::new);
        *logprobs = None;
        prompt_logprobs_dict.clear();
        *draft_token_ids = None;
        *draft_seed_inputs = None;
        *pooler_output = None;
        kv_extent.clear();
        *kv_pool_reach = None;
        *kv_backed = None;
        failed_fills.clear();
        *d2h_resolver = None;
    }
}

/// ⭐ ONE STEP'S CARRIERS, IN ONE BOX THAT CIRCULATES between an engine's step loop and its executor
/// thread: the schedule the step runs, and the output of a step the loop finalized before it, spent —
/// handed back for the executor to answer a later step with ([`Executor::recycle_output`]). The loop
/// refills the box it got back with its next schedule ([`Self::load`]), so a steady batch moves its
/// schedule, and the output's buffers, without allocating either.
pub struct StepCarrier {
    pub sched: SchedulerOutput,
    pub spent: Option<ModelRunnerOutput>,
}

impl StepCarrier {
    /// The box for the next step: `held`, the box a finalized step came back in, whose `sched` the
    /// next schedule is written over ([`crate::engine_core::EngineCore::schedule_next_into`]);
    /// a fresh box before any step has come back.
    pub fn reuse(held: Option<Box<Self>>) -> Box<Self> {
        held.unwrap_or_else(|| {
            Box::new(Self {
                sched: SchedulerOutput::make_empty(),
                spent: None,
            })
        })
    }

    /// Run the step on `executor`: the spent output handed back first, then the schedule executed.
    pub fn execute(&mut self, executor: &mut dyn Executor) -> EngineResult<ModelRunnerOutput> {
        if let Some(spent) = self.spent.take() {
            executor.recycle_output(spent);
        }
        executor.execute_model(&self.sched)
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
    /// Execute the model with the given scheduler output.
    ///
    /// Returns the model runner output containing generated tokens.
    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
    ) -> EngineResult<ModelRunnerOutput>;

    /// ⭐ A FINALIZED STEP'S OUTPUT, HANDED BACK: the engine is done reading it, so its buffers are
    /// the executor's to answer a later step with ([`ModelRunnerOutput::refill_ordered`],
    /// [`ModelRunnerOutput::rearm_landed`]). Forwarded to the worker
    /// ([`crate::worker::Worker::recycle_output`]); an executor whose worker builds each output
    /// afresh lets it drop.
    fn recycle_output(&mut self, spent: ModelRunnerOutput) {
        drop(spent);
    }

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
    /// The teardown arrived mid-pump. Its payload is the ack a sender asked for with its
    /// teardown ([`crate::core_client::PipelineMsg::Shutdown`]), or `None` from every arm that
    /// stopped without one (a channel close, a server's shutdown message); the loop's own
    /// shutdown tail runs the executor's shutdown and fires the ack — so its sender learns the
    /// device is idle and its residency released without waiting for the release walk that
    /// follows ([`InprocClient::shutdown`](crate::core_client::InprocClient::shutdown)).
    Stop(Option<std::sync::mpsc::SyncSender<()>>),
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
            Pumped::Stop(_) => return false,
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
    /// Next token ID to generate.
    next_token_id: u32,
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
            next_token_id: 1000,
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
    ) -> EngineResult<ModelRunnerOutput> {
        let n = scheduler_output.num_scheduled_tokens.len();
        let mut req_ids = Vec::with_capacity(n);
        let mut req_id_to_index = HashMap::with_capacity(n);
        let mut sampled_token_ids = Vec::with_capacity(n);
        for (i, &req_id) in scheduler_output.num_scheduled_tokens.keys().enumerate() {
            req_id_to_index.insert(req_id, i);
            req_ids.push(req_id);
            sampled_token_ids.push(vec![self.next_token_id]);
            self.next_token_id += 1;
        }
        Ok(ModelRunnerOutput {
            req_ids,
            req_id_to_index,
            sampled_token_ids,
            logprobs: None,
            prompt_logprobs_dict: HashMap::new(),
            draft_token_ids: None,
            draft_seed_inputs: None,
            pooler_output: None,
            kv_extent: HashMap::new(),
            kv_pool_reach: None,
            kv_backed: None,
            failed_fills: Vec::new(),
            d2h_resolver: None,
        })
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
            let mut rows = vec![Vec::new(), Vec::new()];
            landed.resolve(&mut rows).map(|()| rows)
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

    #[test]
    fn test_model_runner_output_empty() {
        let output = ModelRunnerOutput::empty();
        assert!(output.is_empty());
        assert_eq!(output.num_requests(), 0);
        assert!(output.get_tokens(RequestId::mint()).is_none());
    }

    #[test]
    fn test_model_runner_output_from_token_map() {
        let [r1, r2, r3] = std::array::from_fn(|_| RequestId::mint());
        let mut map = HashMap::new();
        map.insert(r1, vec![100, 101]);
        map.insert(r2, vec![200]);

        let output = ModelRunnerOutput::from_token_map(map);
        assert_eq!(output.num_requests(), 2);
        assert!(!output.is_empty());

        let tokens1 = output.get_tokens(r1).unwrap();
        assert_eq!(tokens1, &[100, 101]);

        let tokens2 = output.get_tokens(r2).unwrap();
        assert_eq!(tokens2, &[200]);

        assert!(output.get_tokens(r3).is_none());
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

        let output = executor.execute_model(&sched_output).unwrap();
        assert_eq!(output.num_requests(), 1);
        assert_eq!(output.get_tokens(r1).unwrap(), &[1000]);

        // Second execution generates different token IDs.
        let output2 = executor.execute_model(&sched_output).unwrap();
        assert_eq!(output2.get_tokens(r1).unwrap(), &[1001]);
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

        let output = executor.execute_model(&sched_output).unwrap();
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
