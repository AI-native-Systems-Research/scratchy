// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Engine core client: the interface between the API server and the engine
//! core.
//!
//! The client runs `EngineCore` in-process: direct function calls, no IPC.
//!
//! Port of: `vllm/v1/engine/core_client.py`

pub use scratchy_core_common::STEPS_IN_FLIGHT;
use scratchy_core_common::{EngineCoreOutputs, EngineCoreRequest, Request, RequestId};
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;
use scratchy_serving_transport::messages::PauseMode;
use tracing::info;

use crate::engine_core::{EngineCore, EngineCoreConfig, StepOutcome, StepOutputs};
use crate::error::{EngineError, EngineResult};
use crate::executor::{
    Executor, ModelRunnerOutput, OutputBound, Pumped, SettledStep, StepCarrier, StepFailed,
    drain_knock,
};

// ---------------------------------------------------------------------------
// EngineCoreClient trait
// ---------------------------------------------------------------------------

/// The interface between the API server front-end and the engine core.
///
/// Implemented in-process (direct calls into `EngineCore`).
///
/// Port of: `vllm/v1/engine/core_client.py::EngineCoreClient`
pub trait EngineCoreClient {
    /// Get the output from the latest engine step.
    ///
    /// For the in-process client, this runs a step and returns the outputs.
    ///
    /// See [`StepOutcome`] — a stall is a VARIANT, not a flag, so a step loop cannot reach the
    /// outputs without deciding what it does when nothing happened.
    fn get_output(&mut self) -> EngineResult<StepOutcome<EngineCoreOutputs>>;

    /// Add a new inference request.
    fn add_request(&mut self, request: EngineCoreRequest) -> EngineResult<()>;

    /// Abort requests by ID.
    fn abort_requests(&mut self, request_ids: &[RequestId]) -> EngineResult<()>;

    /// Abort all currently running requests.
    ///
    /// Used when a persistent executor error (OOM, shape mismatch) makes it
    /// impossible to continue processing the current batch. Drains the
    /// scheduler's running queue and frees their KV blocks.
    fn abort_running_requests(&mut self);

    /// Shut down the engine.
    fn shutdown(&mut self) -> EngineResult<()>;

    /// Reset the prefix cache.
    fn reset_prefix_cache(&mut self) -> EngineResult<bool>;

    /// Pause the scheduler.
    fn pause_scheduler(&mut self, mode: PauseMode) -> EngineResult<()>;

    /// Resume the scheduler.
    fn resume_scheduler(&mut self) -> EngineResult<()>;

    /// Whether the scheduler is paused.
    fn is_scheduler_paused(&self) -> bool;

    /// The most sequences the scheduler runs in one step (`SchedulerConfig::max_num_seqs`).
    fn max_num_seqs(&self) -> usize;

    /// The window the engine serves every request in: each request's
    /// [`EngineCoreRequest::token_bound`] is minted from it.
    fn token_window(&self) -> scratchy_core_common::TokenWindow;

    /// Put the engine to sleep, freeing GPU memory.
    fn sleep(&mut self, level: u32) -> EngineResult<()>;

    /// Wake the engine from sleep.
    fn wake_up(&mut self, tags: Option<&[String]>) -> EngineResult<()>;

    /// Whether the engine is currently sleeping.
    fn is_sleeping(&self) -> bool;

    /// Compute embeddings for the given token ID sequences.
    ///
    /// Bypasses the scheduler — embedding is a single prefill pass with no
    /// KV cache or decode loop.
    fn embed(&mut self, _token_id_seqs: Vec<Vec<u32>>) -> EngineResult<Vec<Vec<f32>>> {
        Err(crate::error::EngineError::Executor(
            "embedding not supported".into(),
        ))
    }

    // -------------------------------------------------------------------
    // Async scheduling split ops (default: unsupported)
    // -------------------------------------------------------------------

    /// Take the executor out for use on a dedicated thread.
    fn take_executor(&mut self) -> Option<Box<dyn Executor>> {
        None
    }

    /// Post-execution processing: update state from model output, written over the outputs a step
    /// before handed out ([`EngineCore::finalize_step_into`]).
    fn finalize_step_into<'o>(
        &mut self,
        _sched: &SchedulerOutput,
        _model: &ModelRunnerOutput,
        _outputs: &'o mut EngineCoreOutputs,
    ) -> EngineResult<Option<&'o EngineCoreOutputs>> {
        Err(crate::error::EngineError::Executor(
            "finalize_step not supported".into(),
        ))
    }

    /// Run scheduling if there is work to do, writing the step over `sched`
    /// ([`EngineCore::schedule_next_into`]).
    fn schedule_next_into(&mut self, sched: &mut SchedulerOutput) -> EngineResult<bool>;

    /// The room every step's output takes ([`EngineCore::output_bound`]): what a step loop makes
    /// its carriers with ([`StepCarrier::new`]).
    fn output_bound(&self) -> OutputBound;

    /// A step the executor failed, never to be finalized: it leads no more and its requests are
    /// aborted, with any a step behind it admitted onto the KV it was to write
    /// ([`EngineCore::abandon_step`]). Returns every request aborted. No default: the server's
    /// step loop aborts a failed step's requests through it alone, so a client that took the
    /// executor and kept a no-op here would leave them running.
    fn abandon_step(&mut self, sched: &SchedulerOutput) -> Vec<RequestId>;

    /// Whether async scheduling is enabled on the underlying engine.
    fn async_scheduling(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// InprocClient
// ---------------------------------------------------------------------------

/// In-process engine core client.
///
/// Directly calls methods on an `EngineCore` instance. When async scheduling
/// is enabled, spawns a background executor thread with a 2-batch pipeline
/// to overlap CPU scheduling with GPU execution (matching Python's
/// `EngineCore.step_with_batch_queue()`).
///
/// Port of: `vllm/v1/engine/core_client.py::InprocClient`
pub struct InprocClient {
    engine: EngineCore,
    /// Pipeline state for async scheduling. `None` when async scheduling is
    /// disabled (falls back to synchronous `step()`).
    pipeline: Option<PipelineState>,
}

/// Background executor thread state for pipelined execution.
struct PipelineState {
    sched_tx: std::sync::mpsc::SyncSender<PipelineMsg>,
    result_rx: std::sync::mpsc::Receiver<PipelineResult>,
    /// The steps on the executor thread, and what may go out behind them.
    steps: StepPipeline,
    _thread: std::thread::JoinHandle<()>,
}

/// ⭐ EVERY STEP LOOP'S RULES, IN ONE PLACE: up to [`STEPS_IN_FLIGHT`] steps go out ahead of the
/// one finalized; none goes out behind a step that drafts or verifies until that step comes back
/// ([`SchedulerOutput::is_speculative`]: the next step's positions depend on it); and a finalized
/// step's box carries the next step ([`StepCarrier`]: a steady step allocates no carrier). The
/// server's serve loop, the pipelined client ([`InprocClient`]) and the allocation meters
/// ([`SerialServeLoop`]) each move steps to and from their executor their own way, and ask this
/// alone what goes out and when.
#[derive(Debug)]
pub struct StepPipeline {
    /// Steps sent that have not come back.
    in_flight: usize,
    /// The last step sent drafts or verifies, and is in flight: nothing goes out behind it.
    awaits_step: bool,
    /// The last finalized (or failed) step's box: the next step sent rides in it.
    spent: Option<Box<StepCarrier>>,
    /// The room a fresh box's output takes, before any step has come back.
    output_bound: OutputBound,
}

impl StepPipeline {
    /// No step in flight; boxes of `output_bound`'s room ([`EngineCore::output_bound`]).
    pub fn new(output_bound: OutputBound) -> Self {
        Self {
            in_flight: 0,
            awaits_step: false,
            spent: None,
            output_bound,
        }
    }

    /// Whether a step sent has not come back.
    pub fn any_in_flight(&self) -> bool {
        self.in_flight > 0
    }

    /// Whether the last step sent drafts or verifies and is in flight.
    pub fn awaits_step(&self) -> bool {
        self.awaits_step
    }

    /// The next step to send, `schedule` writing it over the box the last finalized step left: a
    /// step returned is in flight from here, for the caller to send. None once [`STEPS_IN_FLIGHT`]
    /// are out or a step that drafts or verifies is, or when `schedule` places nothing (the box
    /// kept for the next); `schedule`'s error, the box kept too.
    pub fn next_step<E>(
        &mut self,
        schedule: impl FnOnce(&mut SchedulerOutput) -> Result<bool, E>,
    ) -> Result<Option<Box<StepCarrier>>, E> {
        if self.in_flight >= STEPS_IN_FLIGHT.get() || self.awaits_step {
            return Ok(None);
        }
        let mut carrier = StepCarrier::reuse(self.spent.take(), self.output_bound);
        match schedule(&mut carrier.sched) {
            Ok(true) => {
                self.in_flight += 1;
                self.awaits_step =
                    carrier.sched.is_speculative() && !carrier.sched.spec_pipeline.leads;
                Ok(Some(carrier))
            }
            Ok(false) => {
                self.spent = Some(carrier);
                Ok(None)
            }
            Err(e) => {
                self.spent = Some(carrier);
                Err(e)
            }
        }
    }

    /// A step sent came back, settled or failed. Once none is in flight the last one sent has, so
    /// nothing is left to wait on: here, not at finalize, as a failed step is never finalized and
    /// a wait it set would hold every step behind it for good (#477).
    pub fn came_back(&mut self) {
        self.in_flight -= 1;
        self.awaits_step &= self.in_flight > 0;
    }

    /// Finalize `step` with `finalize`, then keep its box for the next step.
    pub fn finalize<R>(
        &mut self,
        step: SettledStep,
        finalize: impl FnOnce(&SchedulerOutput, &ModelRunnerOutput) -> R,
    ) -> R {
        let finalized = finalize(step.sched(), step.output());
        self.spent = Some(step.spend());
        finalized
    }

    /// Keep a failed step's box for the next step.
    pub fn keep(&mut self, carrier: Box<StepCarrier>) {
        self.spent = Some(carrier);
    }
}

/// ⭐ THE SERVE LOOP'S ORDER, ON ONE THREAD: each turn finalizes the step that came back the turn
/// before, sends what the [`StepPipeline`] lets go out, and takes back the oldest, resolved and
/// settled — the order `EngineService`'s serve loop keeps. Its executor runs each step as it is
/// sent, before the step ahead of it is resolved, as the serve loop's executor thread runs it
/// while the loop waits. What the allocation meters step an engine with: no tokio, no thread.
pub struct SerialServeLoop {
    steps: StepPipeline,
    executor: Box<dyn Executor>,
    /// The steps sent, executed, oldest first.
    sent: std::collections::VecDeque<Box<StepCarrier>>,
    /// The step taken back last turn, for this turn to finalize.
    came_back: Option<SettledStep>,
    /// The outputs each finalized step is written over.
    outputs: EngineCoreOutputs,
}

/// The step a [`SerialServeLoop`] turn finalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finalized {
    /// The requests it decoded a token for.
    pub decoded: Decoded,
    /// Whether it verified drafts.
    pub speculative: bool,
}

/// How many requests a finalized step decoded a token for: counted off the step's outputs, and
/// compared with the count a caller expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decoded(usize);

impl PartialEq<usize> for Decoded {
    fn eq(&self, requests: &usize) -> bool {
        self.0 == *requests
    }
}

impl SerialServeLoop {
    /// The loop over `engine`'s executor, taken out of it; none if it was taken already.
    pub fn new(engine: &mut EngineCore) -> Option<Self> {
        let executor = engine.take_executor()?;
        Some(Self {
            steps: StepPipeline::new(engine.output_bound()),
            executor,
            sent: std::collections::VecDeque::with_capacity(STEPS_IN_FLIGHT.get()),
            came_back: None,
            outputs: EngineCoreOutputs::default(),
        })
    }

    /// One turn: the step it finalized, none on the first; the step taken back failed instead,
    /// abandoned in `engine` ([`EngineCore::abandon_step`]), on the turn after it came back.
    pub fn turn(&mut self, engine: &mut EngineCore) -> Result<Option<Finalized>, StepFailed> {
        let finalized = match self.came_back.take() {
            Some(step) => Some(self.steps.finalize(step, |sched, output| {
                let decoded = (engine.finalize_step_into(sched, output, &mut self.outputs))
                    .map_or(0, |outputs| outputs.outputs.len());
                Finalized {
                    decoded: Decoded(decoded),
                    speculative: sched.is_speculative(),
                }
            })),
            None => None,
        };
        while let Ok(Some(mut carrier)) = self
            .steps
            .next_step(|sched| Ok::<_, std::convert::Infallible>(engine.schedule_next_into(sched)))
        {
            carrier.execute(&mut *self.executor);
            self.sent.push_back(carrier);
        }
        if let Some(mut carrier) = self.sent.pop_front() {
            self.steps.came_back();
            carrier.resolve();
            match carrier.settle() {
                Ok(settled) => self.came_back = Some(settled),
                Err((failed, carrier)) => {
                    engine.abandon_step(&carrier.sched);
                    self.steps.keep(carrier);
                    return Err(failed);
                }
            }
        }
        Ok(finalized)
    }
}

/// A cloneable, Send+Sync handle for computing embeddings via the
/// background executor pipeline. Obtained from [`InprocClient::embed_sender`].
#[derive(Clone)]
pub struct EmbedSender {
    tx: std::sync::mpsc::SyncSender<PipelineMsg>,
}

impl EmbedSender {
    /// Compute embeddings for the given token ID sequences.
    /// Blocks until the executor thread returns the result.
    pub fn embed(&self, token_id_seqs: Vec<Vec<u32>>) -> EngineResult<Vec<Vec<f32>>> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(PipelineMsg::Embed(token_id_seqs, reply_tx))
            .map_err(|_| EngineError::Executor("executor thread exited".into()))?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::Executor("executor thread exited".into()))?
    }
}

/// Messages sent to the background executor thread.
enum PipelineMsg {
    /// Execute a model step ([`StepCarrier::execute`]).
    Step(Box<StepCarrier>),
    /// Compute embeddings (bypasses scheduler).
    Embed(
        Vec<Vec<u32>>,
        std::sync::mpsc::SyncSender<EngineResult<Vec<Vec<f32>>>>,
    ),
    /// ⭐ #32 (C) — A KNOCK: drain the worker's in-flight queue until the named
    /// cell is filled. Sent by a deferred output's resolver (another thread);
    /// handled by [`executor_bg_loop`] through [`crate::executor::drain_knock`]'s
    /// pump, which feeds the executor every message that arrives while the
    /// knock waits — a queued Step is submitted before the knock parks on a
    /// step the card is still running.
    Knock(std::sync::Arc<dyn crate::executor::KnockCell>),
    /// ⭐ #32 (C) — TEARDOWN. The worker holds a [`DrainDoor`] (a sender
    /// clone) for exactly this channel, so dropping the client's sender alone
    /// would never close it — the thread would outlive the client and a join
    /// would deadlock. This message ends the loop; the thread then runs the
    /// worker's own shutdown (whose drain flushes every in-flight step).
    Shutdown,
}

/// ⭐ #32 (C) — THE DRAIN DOOR: the knock a deferred output's resolver sends
/// to the thread that owns the in-flight queue, handed DOWN to the worker
/// (through [`crate::executor::Executor::set_drain_door`]) so the resolver
/// can ask that thread to drain until the step it is waiting on lands.
/// The payload is a CLOSURE, not a channel: the pipelined client's door is
/// its `SyncSender<PipelineMsg>` clone ([`DrainDoor::over_channel`]), and
/// `scr serve`'s step loop builds one from a raw closure over its own tokio
/// executor channel ([`DrainDoor::from_knock`]) — one door shape, two
/// owners. Clone by
/// design: the worker's copy outlives the client's, which is exactly why
/// teardown is a MESSAGE ([`PipelineMsg::Shutdown`]) rather than a channel
/// close.
#[derive(Clone)]
pub struct DrainDoor {
    knock: std::sync::Arc<
        dyn Fn(std::sync::Arc<dyn crate::executor::KnockCell>) -> EngineResult<()> + Send + Sync,
    >,
}

impl DrainDoor {
    /// A door over the pipelined client's own scheduler channel. The
    /// sender is a `SyncSender` clone, so the knock is a plain blocking
    /// send — the caller is a resolver on any thread. Private to this
    /// module: the message type is this module's own.
    fn over_channel(tx: std::sync::mpsc::SyncSender<PipelineMsg>) -> Self {
        Self::from_knock(move |cell| {
            tx.send(PipelineMsg::Knock(cell)).map_err(|_| {
                EngineError::Executor("drain door: the executor thread is gone".into())
            })
        })
    }

    /// A door from a raw knock closure — for owners whose executor thread
    /// is fed by a channel this crate cannot name (`scr serve`'s step loop
    /// builds one over its own tokio executor channel). The closure must
    /// deliver the knock to the ONE thread that owns the worker's
    /// in-flight queue; a `tokio` sender inside it may only be driven by
    /// `blocking_send` from a blocking thread (see the server's
    /// construction site for the panic-hazard contract).
    pub fn from_knock(
        knock: impl Fn(std::sync::Arc<dyn crate::executor::KnockCell>) -> EngineResult<()>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            knock: std::sync::Arc::new(knock),
        }
    }

    /// Knock: drain until `cell` is filled. Returns `Err` only when the
    /// executor thread is gone — a resolver that cannot knock resolves its
    /// cell with the error rather than hang.
    pub fn knock(&self, cell: std::sync::Arc<dyn crate::executor::KnockCell>) -> EngineResult<()> {
        (self.knock)(cell)
    }
}

/// Results from the background executor thread.
enum PipelineResult {
    /// The step's carrier, its output written — or its failure — in place.
    Step(Box<StepCarrier>),
}

// A step's result crosses the channel as one pointer: its carrier, never its output.
const _: () = assert!(std::mem::size_of::<PipelineResult>() == std::mem::size_of::<usize>());

/// ⭐ ONE DISPATCH, BOTH CALLERS OF IT. Every `PipelineMsg` this channel can
/// carry is handled here, once — the loop's own `recv` and the knock's pump
/// ([`crate::executor::drain_knock`]) both route through this statement, so a
/// new variant is written in exactly one place per channel, never once per
/// caller. The verdict is the pump's own vocabulary: a message ran, a knock
/// joins the pending set, or the loop must stop (the teardown arrived, or the
/// client is gone — the caller breaks to its own shutdown tail).
fn dispatch_pipeline_msg(
    executor: &mut dyn Executor,
    tx: &std::sync::mpsc::SyncSender<PipelineResult>,
    msg: PipelineMsg,
) -> Pumped {
    match msg {
        PipelineMsg::Step(mut carrier) => {
            carrier.execute(executor);
            if tx.send(PipelineResult::Step(carrier)).is_err() {
                // The client is gone: the loop's own exit tail runs the
                // shutdown drain.
                return Pumped::Stop;
            }
            Pumped::Ran
        }
        PipelineMsg::Embed(token_id_seqs, reply) => {
            let _ = reply.send(executor.embed(token_id_seqs));
            Pumped::Ran
        }
        PipelineMsg::Knock(cell) => Pumped::Knock(cell),
        PipelineMsg::Shutdown => Pumped::Stop,
    }
}

/// Background executor thread loop: receives scheduler outputs, runs
/// `execute_model`, and sends back results.
fn executor_bg_loop(
    mut executor: Box<dyn Executor>,
    rx: std::sync::mpsc::Receiver<PipelineMsg>,
    tx: std::sync::mpsc::SyncSender<PipelineResult>,
) {
    use std::sync::mpsc::TryRecvError;
    // First act: run where the executor's devices want their driver. A refusal ends the thread
    // by name; the client's next receive reports the thread gone.
    if let Err(e) = executor.pin_driving_thread() {
        tracing::error!("executor thread: {e}");
        executor.shutdown();
        return;
    }
    // The pending knocks, one buffer for the thread's life: a knock's drain returns only once every
    // knock it held is answered, so each knock starts from an empty set.
    let mut knocks = Vec::new();
    while let Ok(msg) = rx.recv() {
        match dispatch_pipeline_msg(&mut *executor, &tx, msg) {
            Pumped::Ran => {}
            // ⭐ FEED BEFORE HARVEST ([`drain_knock`]): while this knock waits
            // for its landing, every message that arrives runs first — the
            // card is fed before it is harvested, so a queued Step's submit
            // never waits behind the collect of a step already on the card.
            // Without the pump, the knock for step N lands ahead of the
            // pre-scheduled Step for N+1 (the resolver resolves before the next
            // call pre-sends), the executor parks on N's landing, and decode
            // serializes at depth 1 with the card idle behind every collect.
            Pumped::Knock(cell) => {
                knocks.push(cell);
                let answered = drain_knock(&mut *executor, &mut knocks, |ex| match rx.try_recv() {
                    Ok(msg) => dispatch_pipeline_msg(ex, &tx, msg),
                    Err(TryRecvError::Empty) => Pumped::Idle,
                    Err(TryRecvError::Disconnected) => Pumped::Stop,
                });
                if !answered {
                    break;
                }
            }
            Pumped::Stop => break,
            // Only the pump's channel-empty arm produces this; a dispatched
            // message never does.
            Pumped::Idle => {}
        }
    }
    executor.shutdown();
}

impl Drop for InprocClient {
    fn drop(&mut self) {
        // Deterministic pipeline teardown. The background executor thread
        // runs `executor.shutdown()` (→ worker teardown, which flushes the
        // one-time aligned-sidecar cache) only when its scheduler channel
        // closes. The thread handle was previously dropped without a join,
        // so a short-lived process (`scr chat -q …`) exited the instant
        // the blocking task returned and KILLED that teardown mid-write —
        // the cache never persisted, so every launch re-paid the cold
        // realign-copy. Drop the sender to end the loop, then JOIN so the
        // caller actually waits for shutdown to finish. (regression: c54955a3)
        if let Some(pipeline) = self.pipeline.take() {
            let PipelineState {
                sched_tx, _thread, ..
            } = pipeline;
            // ⭐ #32 (C) — SHUTDOWN IS A MESSAGE, NOT A CLOSE. The worker
            // holds a DrainDoor (a sender clone) onto this channel for the
            // whole session, so dropping ours alone would leave the channel
            // open and the join below deadlocked. The message ends the loop;
            // the thread's own exit path then runs the worker's shutdown
            // drain (every in-flight step's fence and bookkeeping).
            let _ = sched_tx.send(PipelineMsg::Shutdown);
            drop(sched_tx);
            let _ = _thread.join();
        }
    }
}

impl InprocClient {
    /// Create a new in-process client, initializing the engine core.
    ///
    /// When `async_scheduling` is enabled, the pipeline thread is started
    /// lazily on the first `get_output()` call. This allows the server path
    /// to call `take_executor()` first for its own background thread.
    pub fn new(config: EngineCoreConfig, executor: Box<dyn Executor>) -> Self {
        Self {
            engine: EngineCore::new(config, executor),
            pipeline: None,
        }
    }

    /// Start the background executor pipeline for overlapping CPU scheduling
    /// with GPU execution. Called explicitly by the LLM path.
    ///
    /// Does nothing if the pipeline is already started or the executor has
    /// been taken by the server path.
    pub fn start_pipeline(&mut self) {
        // Speculative decoding that drafts on the host (no async scheduling) steps synchronously;
        // a worker-side head's pipeline queues nothing behind a step that drafts or verifies.
        if self.pipeline.is_some() || !self.engine.async_scheduling() {
            return;
        }
        if let Some(mut executor) = self.engine.take_executor() {
            info!("InprocClient: spawning background executor thread for pipelined execution");
            let (sched_tx, sched_rx) = std::sync::mpsc::sync_channel::<PipelineMsg>(2);
            let (result_tx, result_rx) = std::sync::mpsc::sync_channel(2);
            // ⭐ #32 (C) — THE DOOR, HANDED DOWN BEFORE THE MOVE. The worker's
            // deferred resolvers knock through this clone; without it a
            // deferred output has no way to wake the one thread that can fill
            // its cell, and deferral would be a hang instead of an overlap.
            executor.set_drain_door(DrainDoor::over_channel(sched_tx.clone()));
            let thread = std::thread::Builder::new()
                .name("scratchy-serving-worker".into())
                .spawn(move || executor_bg_loop(executor, sched_rx, result_tx))
                .expect("failed to spawn executor thread");
            self.pipeline = Some(PipelineState {
                sched_tx,
                result_rx,
                steps: StepPipeline::new(self.engine.output_bound()),
                _thread: thread,
            });
        }
    }

    /// Get an [`EmbedSender`] for computing embeddings via the pipeline.
    /// Returns `None` if the pipeline has not been started.
    pub fn embed_sender(&self) -> Option<EmbedSender> {
        self.pipeline.as_ref().map(|p| EmbedSender {
            tx: p.sched_tx.clone(),
        })
    }

    /// Get a reference to the inner engine core.
    pub fn engine(&self) -> &EngineCore {
        &self.engine
    }

    /// Whether there are unfinished requests (including pipelined in-flight).
    pub fn has_unfinished_requests(&self) -> bool {
        if self.engine.has_unfinished_requests() {
            return true;
        }
        if let Some(ref pipeline) = self.pipeline
            && pipeline.steps.any_in_flight()
        {
            return true;
        }
        false
    }

    /// Get a mutable reference to the inner engine core.
    pub fn engine_mut(&mut self) -> &mut EngineCore {
        &mut self.engine
    }

    /// Convert an `EngineCoreRequest` to a `Request` and add it.
    fn convert_and_add(&mut self, ec_request: EngineCoreRequest) -> EngineResult<()> {
        let params = ec_request.sampling_params.unwrap_or_default();
        let prompt_token_ids = ec_request.prompt_token_ids.unwrap_or_default();

        let mut request = Request::new(
            ec_request.request_id,
            prompt_token_ids,
            params,
            ec_request.arrival_time,
            ec_request.client_index,
            ec_request.priority,
            ec_request.cache_salt,
            ec_request.token_bound,
        );
        request.is_pooling = ec_request.is_pooling;
        request.mm_data = ec_request.mm_data;
        request.block_annotations = ec_request.block_annotations;
        request.seal = ec_request.seal;
        request.volatile = ec_request.volatile;
        request.cache_breakpoints = ec_request.cache_breakpoints;

        self.engine.add_request(request);
        Ok(())
    }

    /// Pipelined get_output matching Python's `step_with_batch_queue`.
    ///
    /// 1. Pre-schedule: fill the pipeline up to [`STEPS_IN_FLIGHT`] batches.
    /// 2. Block on the oldest batch, resolve and finalize it — while the one
    ///    queued behind it runs — and return its outputs. A finished batch's
    ///    tokens never wait on a later batch.
    fn get_output_pipelined(
        engine: &mut EngineCore,
        pipeline: &mut PipelineState,
    ) -> EngineResult<StepOutcome<StepOutputs>> {
        // 1. Pre-schedule: fill pipeline up to `STEPS_IN_FLIGHT` batches.
        // PIPE TRACE (SCRATCHY_PIPE_TRACE): the loop's own state per call — gif at entry,
        // each iteration's outcome — beside the scheduler's SCRATCHY_SCHED_TRACE lines it
        // names which world ran: gif=1 at entry is the pre-send firing (a step sent while
        // the previous is in flight), gif=0 with a `None` on the second iteration is the
        // starved pipeline. Same read-only diag-print practice as SCRATCHY_TTFT_PHASE.
        let pipe_trace = std::env::var_os("SCRATCHY_PIPE_TRACE").is_some();
        if pipe_trace {
            eprintln!(
                "[pipe-trace] call gif={} awaits={}",
                pipeline.steps.in_flight,
                pipeline.steps.awaits_step()
            );
        }
        while let Some(carrier) = (pipeline.steps)
            .next_step(|sched| Ok::<_, std::convert::Infallible>(engine.schedule_next_into(sched)))
            .unwrap_or_else(|never| match never {})
        {
            if pipeline.sched_tx.send(PipelineMsg::Step(carrier)).is_err() {
                return Err(EngineError::Executor("executor thread exited".into()));
            }
            if pipe_trace {
                eprintln!("[pipe-trace]   sent gif={}", pipeline.steps.in_flight);
            }
        }
        if pipe_trace {
            eprintln!(
                "[pipe-trace]   none more gif={} awaits={}",
                pipeline.steps.in_flight,
                pipeline.steps.awaits_step()
            );
        }

        // 2. Block on the oldest batch. A deferred output resolves here: its
        //    device work is done, and the batch behind it is already queued.
        if pipeline.steps.any_in_flight() {
            let PipelineResult::Step(mut carrier) = pipeline
                .result_rx
                .recv()
                .map_err(|_| EngineError::Executor("executor thread exited".into()))?;
            pipeline.steps.came_back();
            carrier.resolve();
            let settled = match carrier.settle() {
                Ok(settled) => settled,
                Err((failed, carrier)) => {
                    engine.abandon_step(&carrier.sched);
                    pipeline.steps.keep(carrier);
                    return Err(failed.into());
                }
            };
            let outputs = pipeline
                .steps
                .finalize(settled, |sched, output| engine.finalize_step(sched, output));
            return Ok(StepOutcome::Progressed {
                outputs,
                model_executed: true,
            });
        }

        // PROGRESS ON THIS PATH IS "the pipeline is turning": a batch was
        // finalized. None ⇒ the pipeline is empty while requests are
        // outstanding, i.e. `schedule_next` placed nothing — the same stall the
        // synchronous path names, reached by a different route.
        if engine.has_unfinished_requests() {
            Ok(StepOutcome::Stalled)
        } else {
            Ok(StepOutcome::Idle)
        }
    }
}

impl EngineCoreClient for InprocClient {
    fn get_output(&mut self) -> EngineResult<StepOutcome<EngineCoreOutputs>> {
        // TTFT ATTRIBUTION (SCRATCHY_TTFT_PHASE): say WHICH path ran. The `[ttft-step]` breakdown
        // lives in `EngineCore::step`, so on the pipelined path it never prints and the absence of it
        // would otherwise look like the probe failing rather than a different code path being taken.
        let _ttft_phase = std::env::var_os("SCRATCHY_TTFT_PHASE").is_some();
        let _t_go = std::time::Instant::now();
        let _pipelined = self.pipeline.is_some();
        let outcome = if let Some(ref mut pipeline) = self.pipeline {
            // Pipelined path: overlap CPU scheduling with GPU execution.
            Self::get_output_pipelined(&mut self.engine, pipeline)?
        } else {
            // Synchronous path.
            self.engine.step()?
        };
        // A stall or an idle step carries no outputs to merge — forward the variant unchanged so
        // the CALLER decides, which is the whole reason this is an enum and not a flag.
        let StepOutcome::Progressed {
            outputs,
            model_executed,
        } = outcome
        else {
            return Ok(outcome.map(|_| EngineCoreOutputs::default()));
        };
        if _ttft_phase && model_executed && _t_go.elapsed().as_secs_f64() > 0.005 {
            eprintln!(
                "[ttft-step] get_output={:.2} ms  path={}",
                _t_go.elapsed().as_secs_f64() * 1e3,
                if _pipelined { "PIPELINED" } else { "sync" },
            );
        }

        // Take this client's outputs. Empty is not a fallback for a missing answer: it IS the
        // answer for a step that PROGRESSED without producing client output — one that retired a
        // finished request. `Progressed` already carries that distinction, so the empty set needs
        // no second encoding, and the `is_empty` pre-check this replaces was the same test twice.
        Ok(StepOutcome::Progressed {
            outputs: outputs.unwrap_or_default(),
            model_executed,
        })
    }

    fn add_request(&mut self, request: EngineCoreRequest) -> EngineResult<()> {
        self.convert_and_add(request)
    }

    fn abort_requests(&mut self, request_ids: &[RequestId]) -> EngineResult<()> {
        self.engine.abort_requests(request_ids);
        Ok(())
    }

    fn abort_running_requests(&mut self) {
        self.engine.abort_running_requests();
    }

    fn shutdown(&mut self) -> EngineResult<()> {
        self.engine.shutdown();
        Ok(())
    }

    fn reset_prefix_cache(&mut self) -> EngineResult<bool> {
        Ok(self.engine.reset_prefix_cache())
    }

    fn pause_scheduler(&mut self, mode: PauseMode) -> EngineResult<()> {
        self.engine.pause_scheduler(mode)?;
        Ok(())
    }

    fn resume_scheduler(&mut self) -> EngineResult<()> {
        self.engine.resume_scheduler();
        Ok(())
    }

    fn is_scheduler_paused(&self) -> bool {
        self.engine.is_scheduler_paused()
    }

    fn max_num_seqs(&self) -> usize {
        self.engine.max_num_seqs()
    }

    fn token_window(&self) -> scratchy_core_common::TokenWindow {
        self.engine.token_window()
    }

    fn sleep(&mut self, level: u32) -> EngineResult<()> {
        self.engine.sleep(level)
    }

    fn wake_up(&mut self, tags: Option<&[String]>) -> EngineResult<()> {
        self.engine.wake_up(tags)
    }

    fn is_sleeping(&self) -> bool {
        self.engine.is_sleeping()
    }

    fn embed(&mut self, token_id_seqs: Vec<Vec<u32>>) -> EngineResult<Vec<Vec<f32>>> {
        if let Some(ref pipeline) = self.pipeline {
            // Route through the background executor thread.
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            pipeline
                .sched_tx
                .send(PipelineMsg::Embed(token_id_seqs, reply_tx))
                .map_err(|_| EngineError::Executor("executor thread exited".into()))?;
            reply_rx
                .recv()
                .map_err(|_| EngineError::Executor("executor thread exited".into()))?
        } else {
            self.engine.embed(token_id_seqs)
        }
    }

    fn take_executor(&mut self) -> Option<Box<dyn Executor>> {
        self.engine.take_executor()
    }

    fn finalize_step_into<'o>(
        &mut self,
        sched: &SchedulerOutput,
        model: &ModelRunnerOutput,
        outputs: &'o mut EngineCoreOutputs,
    ) -> EngineResult<Option<&'o EngineCoreOutputs>> {
        Ok(self.engine.finalize_step_into(sched, model, outputs))
    }

    fn schedule_next_into(&mut self, sched: &mut SchedulerOutput) -> EngineResult<bool> {
        Ok(self.engine.schedule_next_into(sched))
    }

    fn output_bound(&self) -> OutputBound {
        self.engine.output_bound()
    }

    fn abandon_step(&mut self, sched: &SchedulerOutput) -> Vec<RequestId> {
        self.engine.abandon_step(sched)
    }

    fn async_scheduling(&self) -> bool {
        self.engine.async_scheduling()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::NoopExecutor;
    use scratchy_core_common::{KvBlockTokens, SamplingParams};
    use scratchy_core_config::{SchedulerConfig, SchedulerPolicy};

    fn make_test_config() -> EngineCoreConfig {
        EngineCoreConfig {
            scheduler_config: SchedulerConfig {
                max_num_batched_tokens: 8192,
                max_num_seqs: 256,
                max_num_scheduled_tokens: None,
                policy: SchedulerPolicy::Fcfs,
                enable_chunked_prefill: true,
                long_prefill_token_threshold: 0,
                ..Default::default()
            },
            max_model_len: 4096,
            num_gpu_blocks: 1024,
            block_size: KvBlockTokens::new(16).expect("16 > 0"),
            engine_index: 0,
            async_scheduling: false,
            use_spec_decode: false,
            proposer_config: None,
            eos_token_ids: vec![],
            grammar_tokens: None,
            is_pooling: false,
            enable_prefix_caching: false,
            hybrid_kv: None,
        }
    }

    fn make_ec_request(id: &str, num_tokens: usize) -> EngineCoreRequest {
        EngineCoreRequest {
            request_id: RequestId::named(id),
            prompt_token_ids: Some((0..num_tokens as u32).collect()),
            sampling_params: Some(SamplingParams {
                max_tokens: Some(16),
                ..Default::default()
            }),
            arrival_time: 0.0,
            client_index: 0,
            priority: 0,
            cache_salt: None,
            data_parallel_rank: None,
            is_pooling: false,
            mm_data: None,
            block_annotations: None,
            seal: false,
            volatile: false,
            cache_breakpoints: Vec::new(),
            token_bound: any_request(),
        }
    }

    /// The bound of any request the tests' engines serve: a window past each of theirs, filled,
    /// with lookahead for any of their drafts.
    fn any_request() -> scratchy_core_common::TokenBound {
        let block =
            scratchy_core_common::KvBlockTokens::new(16).expect("a test block size is nonzero");
        scratchy_core_common::TokenWindow::new(1 << 15, 8, block).rows()
    }

    #[test]
    fn test_inproc_client_new() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let client = InprocClient::new(config, executor);
        assert!(!client.engine().is_shutdown());
    }

    #[test]
    fn test_inproc_add_and_get_output() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        // Add a request.
        client.add_request(make_ec_request("req-1", 10)).unwrap();

        // Get output (triggers a step).
        let (outputs, model_executed) = client.get_output().unwrap().into_tuple();
        assert!(!outputs.outputs.is_empty());
        assert!(model_executed);
    }

    #[test]
    fn test_inproc_empty_output() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        // No requests, should return empty outputs.
        let (outputs, model_executed) = client.get_output().unwrap().into_tuple();
        assert!(outputs.outputs.is_empty());
        assert!(!model_executed);
    }

    #[test]
    fn test_inproc_abort() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        client.add_request(make_ec_request("req-1", 10)).unwrap();
        client.add_request(make_ec_request("req-2", 10)).unwrap();

        client.abort_requests(&[RequestId::named("req-1")]).unwrap();

        assert_eq!(client.engine().num_unfinished_requests(), 1);
    }

    #[test]
    fn test_inproc_pause_resume() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        assert!(!client.is_scheduler_paused());

        client.pause_scheduler(PauseMode::Keep).unwrap();
        assert!(client.is_scheduler_paused());

        client.resume_scheduler().unwrap();
        assert!(!client.is_scheduler_paused());
    }

    #[test]
    fn test_inproc_reset_prefix_cache() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        assert!(client.reset_prefix_cache().unwrap());
    }

    #[test]
    fn test_inproc_shutdown() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        client.shutdown().unwrap();
        assert!(client.engine().is_shutdown());
    }

    #[test]
    fn test_inproc_multiple_steps() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        client.add_request(make_ec_request("req-1", 10)).unwrap();

        // First step should produce output.
        let (outputs, _) = client.get_output().unwrap().into_tuple();
        assert!(!outputs.outputs.is_empty());

        // Subsequent steps should not error (request may or may not produce
        // output depending on scheduler state).
        for _ in 0..4 {
            let _ = client.get_output().unwrap();
        }
    }

    #[test]
    fn test_inproc_multiple_requests() {
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client = InprocClient::new(config, executor);

        for i in 0..10 {
            client
                .add_request(make_ec_request(&format!("req-{i}"), 10))
                .unwrap();
        }

        let (outputs, _) = client.get_output().unwrap().into_tuple();
        assert!(outputs.outputs.len() >= 10);
    }

    #[test]
    fn test_trait_object() {
        // Ensure InprocClient can be used as a trait object.
        let config = make_test_config();
        let executor = Box::new(NoopExecutor::new(1024));
        let mut client: Box<dyn EngineCoreClient> = Box::new(InprocClient::new(config, executor));

        client.add_request(make_ec_request("req-1", 10)).unwrap();
        let (outputs, _) = client.get_output().unwrap().into_tuple();
        assert!(!outputs.outputs.is_empty());
        client.shutdown().unwrap();
    }

    /// An executor whose head drafts two tokens for every request it runs for, and that pipelines
    /// speculative steps, so a verify step that drafts again leads. Its `fail_at`-th step fails.
    struct DraftingExecutor {
        inner: NoopExecutor,
        steps: usize,
        fail_at: usize,
    }

    impl Executor for DraftingExecutor {
        fn set_grammar_vocab(&mut self, vocab: Option<&crate::grammar_vocab::GrammarVocab>) {
            self.inner.set_grammar_vocab(vocab);
        }

        fn pipelines_speculative_steps(&self) -> bool {
            true
        }

        fn execute_model(
            &mut self,
            sched: &SchedulerOutput,
            out: &mut crate::executor::StepOutput,
        ) -> EngineResult<()> {
            self.steps += 1;
            if self.steps == self.fail_at {
                return Err(EngineError::Executor(
                    "simulated forward pass failure".into(),
                ));
            }
            self.inner.execute_model(sched, out)?;
            let drafts = out.drafts_mut();
            drafts.mark_drafted();
            for &r in &sched.draft_req_ids {
                drafts.put(r, &[7, 8]);
            }
            Ok(())
        }

        fn initialize_cache(&mut self, gpu: usize, cpu: usize) -> EngineResult<()> {
            self.inner.initialize_cache(gpu, cpu)
        }

        fn determine_available_memory(&mut self) -> EngineResult<Vec<usize>> {
            self.inner.determine_available_memory()
        }

        fn shutdown(&mut self) {
            self.inner.shutdown();
        }
    }

    /// A step the pipeline fails is released: it leads no more, so a request added after it is
    /// admitted, and the failed step's request is aborted, so a later call does not drive it on
    /// (#575: an `LLM` reused after a failed call stopped admitting requests).
    #[test]
    fn a_failed_pipelined_step_is_released() {
        let mut config = make_test_config();
        config.async_scheduling = true;
        config.scheduler_config.async_scheduling = Some(true);
        config.use_spec_decode = true;
        config.proposer_config = Some(crate::spec_decode::ProposerConfig::Mtp(
            crate::spec_decode::MtpProposerConfig {
                num_speculative_tokens: 2,
                max_seqs: 2,
                max_model_len: 4096,
            },
        ));
        let greedy = |id: &str| EngineCoreRequest {
            sampling_params: Some(SamplingParams {
                max_tokens: Some(50),
                temperature: 0.0,
                ..Default::default()
            }),
            ..make_ec_request(id, 4)
        };
        // Step 1 is "a"'s prompt, which drafts; step 2 verifies those drafts and drafts again, so
        // it leads.
        let executor = DraftingExecutor {
            inner: NoopExecutor::new(1024),
            steps: 0,
            fail_at: 2,
        };
        let mut client = InprocClient::new(config, Box::new(executor));
        client.start_pipeline();

        client.add_request(greedy("a")).unwrap();
        let (outputs, _) = client.get_output().unwrap().into_tuple();
        assert_eq!(outputs.outputs[0].request_id, "a", "the prompt step");
        assert!(client.get_output().is_err(), "the leading verify fails");
        for _ in 0..8 {
            if !client.has_unfinished_requests() {
                break;
            }
            let _ = client.get_output();
        }
        assert!(
            !client.has_unfinished_requests(),
            "the failed step's request is aborted"
        );

        client.add_request(greedy("b")).unwrap();
        let outcome = client.get_output().unwrap();
        let StepOutcome::Progressed { outputs, .. } = outcome else {
            panic!("b is admitted: {outcome:?}");
        };
        assert_eq!(outputs.outputs[0].request_id, "b");
    }

    /// The synchronous path — an engine that never starts the pipeline, as one without async
    /// scheduling — releases a failed step the same way: its request is aborted, so a later call
    /// does not drive it on, and a request added after it runs.
    #[test]
    fn a_failed_sync_step_is_released() {
        // Without a proposer, the executor's drafts go unread: it only fails its second step.
        let executor = DraftingExecutor {
            inner: NoopExecutor::new(1024),
            steps: 0,
            fail_at: 2,
        };
        let mut client = InprocClient::new(make_test_config(), Box::new(executor));

        client.add_request(make_ec_request("a", 4)).unwrap();
        let (outputs, _) = client.get_output().unwrap().into_tuple();
        assert_eq!(outputs.outputs[0].request_id, "a", "the prompt step");
        assert!(client.get_output().is_err(), "the decode step fails");
        assert!(
            !client.has_unfinished_requests(),
            "the failed step's request is aborted"
        );

        client.add_request(make_ec_request("b", 4)).unwrap();
        let outcome = client.get_output().unwrap();
        let StepOutcome::Progressed { outputs, .. } = outcome else {
            panic!("b runs: {outcome:?}");
        };
        assert_eq!(outputs.outputs[0].request_id, "b");
    }
}
