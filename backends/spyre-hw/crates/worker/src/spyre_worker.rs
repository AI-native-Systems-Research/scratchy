// SPDX-License-Identifier: Apache-2.0
//! `SpyreWorker` — PLUMBING. The struct, its construction, and the factory the
//! engine resolves a `--device spyre` worker through. Nothing else.
//!
//! ⛔ THE WORKER IS NOT WHERE A MODEL LIVES. It looks the model up in
//! `inventory` (the emitted `SpyreArchRegistration`) and invokes
//! it; every model fact reaches it as GENERATED data. The jobs that used to sit
//! in this one file are now the things they are:
//!
//! | module | what it is |
//! |---|---|
//! | [`crate::spyre_types`] | the nouns — `BundleMeta`, `Loaded`, `ReqState` |
//! | [`crate::spyre_load`] | resolve the generated wiring, stage the generated weights |
//! | [`crate::spyre_forward`] | play the forward tape — one chunk or one step |
//! | `card::pool` (card) | cut the paged KV pool, bind a request's pages |
//! | [`crate::spyre_exec`] | the `Worker` trait: scheduling and the step loop |
//!
//! It was 7,148 lines when they were all one file. The split is not cosmetic:
//! `spyre_forward` cannot reach into scheduling state and `spyre_exec` cannot
//! stage an activation, so the boundaries the architecture claims are boundaries
//! the compiler now enforces.

// Force the linker to keep the compiled models (and thus their `SpyreArchRegistration`
// `inventory::submit!`s) — otherwise, referenced only via the inventory registry, they get
// dead-stripped and `try_load` finds an empty registry.
extern crate scratchy_target_spyre_models as _;

use std::collections::HashMap;
use std::path::Path;

use crate::spyre_types::*;
use scratchy_core_common::RequestId;
use scratchy_core_model::weight::HfModelConfig;

use scratchy_serving_worker::error::ExecutorError;
use scratchy_serving_worker::worker::{Worker, WorkerConfig};

pub(crate) fn werr(msg: impl Into<String>) -> ExecutorError {
    ExecutorError::WorkerExecution(msg.into())
}

/// ⭐ `werr` OVER A WHOLE `anyhow` CHAIN — `{e}` (Display) states only the error's own top
/// context, so a `werr(format!("…: {e}"))` built over a context-wrapped error swallows every
/// cause under it: the tp/8 boot failure of 2026-11-12 surfaced as far as "…dxp session:
/// rank 0" and the refusal under `rank 0` — the line that named the bug — never reached any
/// log. This joins the chain's messages on one line so the terminal states the failure in
/// plain words, per the same law that bans unnamed failed terminals.
// ⛔ HW-ONLY: both callers build SuperDSC dxp sessions (spyre_load's card path), which the
// emulator builds its own way — under `spyre-emu` alone the function would be dead code.
#[cfg(feature = "spyre-hw")]
pub(crate) fn werr_chain(msg: &str, e: &anyhow::Error) -> ExecutorError {
    let chain: Vec<String> = e.chain().map(|c| c.to_string()).collect();
    werr(format!("{msg}: {}", chain.join(" — ")))
}

/// Host-only KTIR serving worker, over the card role `R` its sessions run on.
///
/// ⭐ `R` NAMES THE RUNTIME, NEVER PICKS ONE. It is `PfRuntime` by default — every existing
/// construction site, and the whole engine above the factory, sees exactly the worker they
/// always did — and becomes `VfRuntime<'static>` at exactly one door: the factory's `--vf`
/// arm (law S2). No enum, no dyn: the role is a compile-time fact the whole load path is
/// generic over, and the PF-only facts that remain (peer linking, landing slots, capacity)
/// are doors on [`crate::spyre_types::SessionRole`]'s supertrait, each role's impl stating
/// its own world's fact.
///
/// Crate-private by the crate's own contract (its lib.rs): a binary that serves on spyre
/// links this crate, and the serving crates above it reach the worker only through
/// `SpyreWorkerFactory` in the registry — nothing outside names the type, so the role
/// parameter's sealed trait never leaks past the crate boundary.
pub(crate) struct SpyreWorker<R: SessionRole = DefaultRole> {
    pub(crate) config: WorkerConfig,
    /// HF repo id or local dir (resolved to on-disk weights + `config.json`).
    pub(crate) model_path: String,
    pub(crate) is_shutdown: bool,
    pub(crate) model: Option<Loaded<R>>,
    pub(crate) requests: HashMap<RequestId, ReqState>,
    /// ⭐ #32 (c4) / §3.3 — THE IN-FLIGHT STEP QUEUE: submitted-but-uncollected steps,
    /// oldest first — every kind a schedule submits (a decode batch, a prompt's final
    /// chunk, a wave of tails), in submission order. A step whose driver can defer waits
    /// here for the drain (its output's resolver knocks the drain door), and one that
    /// cannot is drained in-call through the SAME pop — the door decides WHERE the drain
    /// runs, never WHETHER the step is submitted.
    #[cfg(feature = "spyre-hw")]
    pub(crate) in_flight: std::collections::VecDeque<QueuedStep>,
    /// Every step's answer, kept for the worker's life: each step opens one, and its pieces'
    /// drains land on it ([`scratchy_serving_engine::executor::StepAnswers`]).
    #[cfg(feature = "spyre-hw")]
    pub(crate) answers: scratchy_serving_engine::executor::StepAnswers,
    /// The drain's buffers, kept across steps ([`crate::card::exec::DrainScratch`]).
    #[cfg(feature = "spyre-hw")]
    pub(crate) drain: crate::card::exec::DrainScratch,
    /// ⭐ #32 (c4) — THE ENGINE'S DRAIN DOOR, handed down by the pipeline's `start_pipeline`.
    /// `None` on every synchronous driver (no pipelined engine thread), which is exactly the
    /// "cannot defer" case: those steps still submit and defer, then drain themselves in-call.
    #[cfg(feature = "spyre-hw")]
    pub(crate) drain_door: Option<scratchy_serving_engine::core_client::DrainDoor>,
    /// ⭐ #32 (c4b) — THE LAST BATCHED STEP'S SEATING: which rung ran, and which request id sat in
    /// each launch slot (dense `live i runs in slot i` order). The SEED LAW's churn test: a step
    /// whose seating is IDENTICAL binds no chain seeds (the card's own ChainStage writes are every
    /// seat's seed), and any difference — a join, a leave, a rung switch, a changed pad set — is
    /// the churn that re-seats requests onto sticks holding the PREVIOUS occupant's pick, so those
    /// steps drain first and bind seeds from the collected picks. `None` before the first batched
    /// step (everything churns).
    #[cfg(feature = "spyre-hw")]
    pub(crate) seating: Option<(crate::spyre_types::RungId, Vec<RequestId>)>,
    /// The decode batch's host lists, kept across steps ([`crate::spyre_exec::DecodeScratch`]).
    #[cfg(feature = "spyre-hw")]
    pub(crate) decode_scratch: crate::spyre_exec::DecodeScratch,
    /// The step exit's buffers and the output the engine handed back, kept across steps
    /// ([`crate::spyre_exec::ExitScratch`]).
    pub(crate) exit: crate::spyre_exec::ExitScratch,
    /// ⭐ THE HOST'S PER-REQUEST BLOCK TABLE, IN THE STRUCT THE ENGINE ALREADY DEFINES FOR IT.
    ///
    /// `InputBatch` (`crates/serving/engine/src/input_batch.rs`) is backend-neutral and is what the GPU target
    /// stores its block tables in; its `update_blocks` carries the rule a private copy in this
    /// worker got wrong — *"The scheduler ships the FULL table each step, so this REPLACES (not
    /// appends)"*. This path used to keep its own `Vec<usize>` per request (and before that, pages the
    /// worker ALLOCATED ITSELF from a free list, which is what made a prefix-cache hit meaningless).
    ///
    /// The tokens and the token count live here too; `ReqState` keeps only a request's draw.
    pub(crate) input_batch: scratchy_serving_engine::input_batch::InputBatch,
    /// HOW DEEP ONE REQUEST MAY GO — `--max-model-len`, as the CLI gave it. `None` falls back to the
    /// model's own `max_position_embeddings`. The bake's KV pool must hold it, or the load refuses.
    pub(crate) declared_context: Option<usize>,
    /// WHAT FRACTION OF THE CARD THIS RUN MAY SPEND — `--gpu-memory-utilization`, as the CLI gave it.
    ///
    /// ⛔ SPYRE IGNORED THIS FLAG ENTIRELY, because its KV budget was a constant and a constant has no
    /// fraction to take. The GPU target sizes from `total_memory * utilization`, so the flag meant
    /// something on one backend and not the other.
    pub(crate) gpu_memory_utilization: f64,
}

impl<R: SessionRole> SpyreWorker<R> {
    pub fn new(config: WorkerConfig, model_path: String) -> Self {
        Self {
            config,
            model_path,
            is_shutdown: false,
            model: None,
            requests: HashMap::new(),
            #[cfg(feature = "spyre-hw")]
            in_flight: Default::default(),
            #[cfg(feature = "spyre-hw")]
            answers: Default::default(),
            #[cfg(feature = "spyre-hw")]
            drain: Default::default(),
            #[cfg(feature = "spyre-hw")]
            drain_door: None,
            #[cfg(feature = "spyre-hw")]
            seating: None,
            #[cfg(feature = "spyre-hw")]
            decode_scratch: Default::default(),
            exit: Default::default(),
            input_batch: scratchy_serving_engine::input_batch::InputBatch::new(),
            declared_context: None,
            // Matches the CLI's own `--gpu-memory-utilization` default; `declare_workload` overwrites
            // it with what the run actually asked for.
            gpu_memory_utilization: 0.9,
        }
    }

    /// Tell this worker its declared workload — `--max-model-len`, which the bake's KV pool must hold,
    /// and `--gpu-memory-utilization`, the card fraction the sessions may spend — before `load_model`
    /// checks both. The concurrency is the decode ladder's to state (`Worker::max_num_seqs_override`).
    pub fn declare_workload(&mut self, max_model_len: Option<usize>, gpu_memory_utilization: f64) {
        self.declared_context = max_model_len;
        self.gpu_memory_utilization = gpu_memory_utilization;
    }

    /// Parsed HF config — available after [`Worker::load_model`]. `create_worker`
    /// needs it for engine-side scheduling/cache sizing.
    pub fn hf_config(&self) -> Option<&HfModelConfig> {
        self.model.as_ref().map(|m| &m.hf_config)
    }

    /// On-disk model dir (weights + `config.json`), available after load.
    pub fn model_dir(&self) -> Option<&Path> {
        self.model.as_ref().map(|m| m.model_dir.as_path())
    }

    /// KV-cache element size: the spyre host path is f32 end-to-end.
    pub fn resolved_dtype_elem_bytes(&self) -> usize {
        4
    }
}

/// Spyre / KTIR backend factory. Registered with `inventory::submit!` so the
/// backend-neutral `create_worker` (engine's `WorkerFactory` registry) finds it
/// without naming `SpyreWorker`: a spyre binary links this worker and no other, so it is the
/// factory that binary serves through.
pub struct SpyreWorkerFactory;

/// ⭐ THE SPYRE FACTORY'S OWN ROLE CONFIG (law S2) — the one runtime fact the compile cannot
/// know: whether this serve rides a virtual function. The spyre target's OWN CLI states it
/// (its `--vf` flag, the target-local door the shared `scratchy_cli` surface does not carry),
/// and the factory reads it here, once, and names it. The shared crates never see a VF: a
/// backend with no SR-IOV has no flag to ignore.
static SERVE_VF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// State the role the spyre CLI chose — [`SERVE_VF`]'s one writer, called once before the
/// shared commands run. No env: a run is either on the PF or on a VF, never both.
pub fn set_serve_on_vf(serve: bool) {
    SERVE_VF.store(serve, std::sync::atomic::Ordering::Relaxed);
}

/// [`SERVE_VF`]'s one reader — the factory's `create`, the door that selects the role.
pub fn serve_on_vf() -> bool {
    SERVE_VF.load(std::sync::atomic::Ordering::Relaxed)
}

impl scratchy_serving_engine::worker_factory::WorkerFactory for SpyreWorkerFactory {
    fn name(&self) -> &'static str {
        "spyre"
    }

    /// ⭐ TRUE, AND THE TWO THINGS THAT MAKE IT TRUE. What a cache hit needs is that the reusing
    /// request's keys for the shared prefix ARE the earlier request's keys:
    ///
    /// 1. **A REQUEST'S PAGES ARE THE SCHEDULER'S BLOCKS.** Every launch stages its paged step from
    ///    the block table in `InputBatch` (`paged_step::page_of_block`), so a hit hands both requests
    ///    the same physical page, and nothing on this side allocates one.
    /// 2. **EVERY KEY IS TOKEN-ADDRESSED.** A row writes its key at its own token position, so a block
    ///    the host hashed over tokens holds those tokens' keys.
    ///
    /// ⛔ THE GATE IS A CACHING-ON RUN DIFFED AGAINST CACHING-OFF, not a run that fails to crash: the
    /// original symptom was fluent WRONG output from rows attending an incomplete prefix.
    fn supports_prefix_caching(&self) -> bool {
        true
    }

    /// The pool's page IS the KV block, so the scheduler's `slot = block_id * block_size + offset` and
    /// the worker's page map address the same cells. Sourced from the page the forward's attention
    /// walks (`paged_step::SchedulerBlockTokens::REFERENCE.get()`, its kernels' `BLOCK_SIZE`), the one constant the bake sized
    /// the pools by.
    fn required_block_size(&self) -> Option<scratchy_core_common::KvBlockTokens> {
        // The typed conversion of the bake's own block constant — NOT a mint: `REFERENCE` is
        // nonzero by its own `const` construction, and widening a `NonZeroU32` to the engine's
        // block-size type is lossless and total, so no `usize` is ever classified here.
        Some(scratchy_core_common::KvBlockTokens::from_nonzero_u32(
            scratchy_target_spyre::paged_step::SchedulerBlockTokens::REFERENCE.nz(),
        ))
    }

    fn create(
        &self,
        cfg: scratchy_serving_engine::worker_factory::WorkerCreateConfig,
    ) -> anyhow::Result<scratchy_serving_engine::worker_factory::WorkerCreationResult> {
        // ⭐ THE ONE DOOR THAT SELECTS A ROLE (law S2). `--vf` is a runtime fact the compile
        // cannot know, so it is chosen here, once, and named — never re-read below: everything
        // past this point is generic over `R`. The two arms differ ONLY in the role they name;
        // the whole construct→init→load body is one generic function.
        if serve_on_vf() {
            #[cfg(feature = "spyre-hw")]
            {
                return Self::build::<scratchy_target_spyre_card::vf::VfRuntime<'static, World>>(
                    cfg,
                );
            }
            // The emulator has no SR-IOV: a `--vf` run on it is a named refusal at the door,
            // not a silent fallthrough to a PF it does not have.
            #[cfg(not(feature = "spyre-hw"))]
            anyhow::bail!(
                "--vf serves on a Spyre virtual function; this build targets the emulator, which has no SR-IOV"
            );
        }
        Self::build::<DefaultRole>(cfg)
    }
}

impl SpyreWorkerFactory {
    /// The whole construct→init→load→extract body, over the card role `R` the run serves on.
    /// Both of `create`'s arms are this one function with a different role named — the body
    /// itself never branches on which.
    fn build<R: SessionRole>(
        cfg: scratchy_serving_engine::worker_factory::WorkerCreateConfig,
    ) -> anyhow::Result<scratchy_serving_engine::worker_factory::WorkerCreationResult> {
        use anyhow::Context as _;
        let worker_config = WorkerConfig {
            local_rank: cfg.tp_rank,
            rank: cfg.tp_rank,
            is_driver_worker: cfg.tp_rank == 0,
            distributed_init_method: String::new(),
            hub: cfg.hub.clone(),
            gguf_file: cfg.gguf_file.clone(),
        };
        let mut worker = SpyreWorker::<R>::new(worker_config, cfg.model_path.clone());
        // BEFORE `load_model`, which checks the declared context against the baked pool and the
        // sessions against the card fraction.
        worker.declare_workload(cfg.max_model_len, cfg.gpu_memory_utilization);
        worker.init_device().context("spyre init_device")?;
        worker.load_model().context("spyre load_model")?;
        let hf_config = worker
            .hf_config()
            .context("spyre model config not available after load")?
            .clone();
        let model_dir = worker.model_dir().map(|p| p.to_path_buf());
        let dtype_elem_bytes = worker.resolved_dtype_elem_bytes();
        Ok((Box::new(worker), hf_config, model_dir, dtype_elem_bytes))
    }
}

inventory::submit!(
    &SpyreWorkerFactory as &dyn scratchy_serving_engine::worker_factory::WorkerFactory
);

#[cfg(feature = "spyre-hw")]
pub(crate) use crate::card::exec::{InFlightStep, QueuedStep};
