// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Worker trait defining the interface for device-level execution.
//!
//! A worker is responsible for a single device (GPU). It handles:
//! - Device initialization
//! - Model loading
//! - KV cache initialization
//! - Model forward pass execution
//! - Memory profiling
//!
//! Port of: `vllm/v1/worker/worker_base.py::WorkerBase`

#[cfg(test)]
use std::collections::HashMap;

use crate::executor::ModelRunnerOutput;
#[cfg(test)]
use crate::executor::{OutputBound, StepCarrier};
use scratchy_serving_scheduler::scheduler::SnapshotBudget;
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;

use crate::error::ExecutorResult;

/// What a model keeps for each sequence it serves ([`Worker::sequence_state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceState {
    /// Its KV cache only, which a cached prefix restores.
    Kv,
    /// A recurrent (conv + ssm) state beside its KV: a Gated DeltaNet or Mamba-2 hybrid.
    KvAndRecurrent,
}

// ---------------------------------------------------------------------------
// Worker trait
// ---------------------------------------------------------------------------

/// Configuration for initializing a worker.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Local device index (e.g., GPU 0, 1, 2, ...).
    pub local_rank: usize,
    /// Global rank in the distributed group.
    pub rank: usize,
    /// Whether this is the driver worker (rank 0 of TP group).
    pub is_driver_worker: bool,
    /// Distributed initialization method (e.g., "tcp://host:port").
    pub distributed_init_method: String,
    /// The HF Hub access a fetch of the model takes (`fetch` builds: token, progress sink),
    /// forwarded to `resolve_model_path`.
    pub hub: scratchy_core_hub::Hub,
}

/// Trait defining the worker interface.
///
/// Workers are the device-level execution units. Each worker manages one
/// device (GPU) and handles model execution, KV cache operations, and
/// memory management.
///
/// Port of: `vllm/v1/worker/worker_base.py::WorkerBase`
pub trait Worker: Send {
    /// Initialize the device.
    fn init_device(&mut self) -> ExecutorResult<()>;

    /// Load the model onto the device.
    fn load_model(&mut self) -> ExecutorResult<()>;

    /// Initialize KV cache from configuration.
    ///
    /// Called after memory profiling to set up the actual KV cache
    /// with the determined number of blocks.
    fn initialize_cache(
        &mut self,
        num_gpu_blocks: usize,
        num_cpu_blocks: usize,
    ) -> ExecutorResult<()>;

    /// Determine available memory for KV cache (in bytes).
    ///
    /// This typically involves a memory profiling step where a dummy
    /// forward pass is run and the remaining memory is measured.
    fn determine_available_memory(&mut self) -> ExecutorResult<usize>;

    /// Execute the model for one step.
    ///
    /// Takes the scheduler output describing which requests to process and answers in `out`, the
    /// step's own output ([`crate::executor::StepCarrier`]): laid for the step's requests
    /// ([`ModelRunnerOutput::lay`]), then its generated tokens and optional logprobs written in
    /// place.
    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut ModelRunnerOutput,
    ) -> ExecutorResult<()>;

    /// Compile or warm up the model for inference.
    ///
    /// This may include JIT compilation, etc.
    fn compile_or_warm_up_model(&mut self) -> ExecutorResult<()> {
        Ok(())
    }

    /// Largest prefill bucket the device can afford, if the backend prunes a
    /// compiled bucket ladder target-reactively (see `select_prefill_bucket`).
    /// The engine clamps `SchedulerConfig::max_num_batched_tokens` to this so a
    /// single forward never exceeds the largest resident bucket (which would
    /// otherwise hit `NoBucketFits` mid-run). `None` = no cap (keep the
    /// configured value); valid only after `determine_available_memory`.
    fn prefill_bucket_max_m(&self) -> Option<u32> {
        None
    }

    /// Maximum sequence length (tokens) this backend's paged-attention kernels
    /// can ADDRESS with the cache [`Self::initialize_cache`] built, when that
    /// binds before the pool's own `num_gpu_blocks × block_size` (a fixed pool: what
    /// the pool funds per request and the prefix mask baked). The engine caps
    /// `max_model_len` to the smaller of the two, so an over-long prompt is
    /// rejected, not silently truncated by the kernel. `None` = the pool binds
    /// first (a budget-sized pool sizes each block-table row to hold it). Valid after
    /// `initialize_cache`.
    fn kv_max_addressable_tokens(&self) -> Option<usize> {
        None
    }

    /// HARD CAP on the scheduler's total `num_gpu_blocks`, if the backend's KV
    /// pool is a FIXED-SIZE resident allocation rather than a memory-budget-derived
    /// one. The uniform `compute_num_blocks` sizes `num_gpu_blocks` from the memory
    /// budget (`determine_available_memory`), which can exceed a backend whose pool
    /// is a baked, fixed number of physical blocks. A baked PAGED path has
    /// a resident on-device KV pool of exactly `nblk` blocks of `block_size` slots;
    /// the scheduler's block allocator MUST NOT hand out a block id ≥ `nblk` (it
    /// would index past the pool → silent KV corruption / on-card fault). When this
    /// returns `Some(n)` the engine sets `num_gpu_blocks = min(computed, n)`. `None`
    /// = no cap (the pool is sized from the memory budget). Valid after
    /// `load_model`.
    fn kv_cache_num_blocks_override(&self) -> Option<usize> {
        None
    }

    /// Bytes one block of `block` tokens costs in this worker's KV pool,
    /// when that is not the dense row the engine derives from the HF config
    /// (`layers × 2 × kv_heads × head_dim × dtype`): a model built with
    /// int8 stores codes, and a hybrid-SWA model's block is a page
    /// in each group-shared tensor plus its int8 global store. The engine
    /// sizes `num_gpu_blocks` from the memory budget by this instead. `None` =
    /// the dense row. Valid after `load_model`.
    ///
    /// ⭐ THE BLOCK ARRIVES TYPED, as the scheduler's own [`KvBlockTokens`] — for a
    /// backend that declares [`required_block_size`](WorkerFactory::required_block_size)
    /// it is the very value the backend declared (`effective_block_size` threads the
    /// declaration through), so "a block is this pool's page" is a fact of construction
    /// the type carries, not a number each impl re-asserts against its own constant.
    fn kv_block_bytes(&self, _block: scratchy_core_common::KvBlockTokens) -> Option<usize> {
        None
    }

    /// HARD CAP on the scheduler's `max_num_seqs`, if the backend can only DECODE a bounded number of
    /// sequences in one batched step.
    ///
    /// ⛔ IT EXISTS BECAUSE A BAKED DECODE-WIDTH LADDER CANNOT GROW. A backend with one picks a decode
    /// width from a discrete ladder of rungs, takes the smallest entry `>= live`, and falls back to a
    /// slower correct path when nothing is wide enough. A ladder fixed at BAKE time cannot grow to meet `max_num_seqs`, so the
    /// backend holds *"the fast path always covers the configured concurrency"* from the other end: it
    /// reports the widest width it can batch and the scheduler admits no more than that.
    ///
    /// It also ANSWERS an unset `--max-num-seqs`, which is why a budget-sized backend reports here too: when the
    /// caller named nothing, a worker that resolved a memory-affordable default (the GDN slot count, the
    /// device tier) hands the scheduler the value it actually built its pools at, so
    /// `WorkerCreateConfig::max_num_seqs = None` never resolves to two different numbers in one process.
    ///
    /// ⭐ CAPPING, NOT REFUSING — no backend should refuse a `max_num_seqs`. Exceeding
    /// the ladder is a THROUGHPUT cliff, not a correctness bound: a baked ladder's own fallback is one launch per
    /// request (~93 µs each) and stays correct. The cap keeps a run on the batched path instead of
    /// silently dropping it onto the slow one; it is not protecting against corruption.
    ///
    /// `None` = no cap and no worker-decided default (use the caller's value). Valid after `load_model`.
    fn max_num_seqs_override(&self) -> Option<usize> {
        None
    }

    /// Align this worker's resolved width with the NARROWEST rank in the
    /// process (or, multi-node, the all-reduced narrowest width) — called
    /// BEFORE `initialize_cache` / `compile_or_warm_up_model`, so every
    /// rank's pools, sampler arenas, and capture ladders build at ONE width.
    ///
    /// Each TP rank resolves an unset `--max-num-seqs` against its own
    /// `mem_get_info`, so two ranks can land on 205 and 210 — and then build
    /// `auto_capture_sizes` ladders that top out differently (batch 203 runs
    /// eager on one rank, padded to 208 on the other → mismatched all-reduce
    /// shapes). The engine collects the MIN and hands it back through here.
    ///
    /// ⛔ DOWNWARD ONLY, and only for an UNSET flag: `min(resolved, width)`.
    /// An explicit ask is identical on every rank by construction and is
    /// never re-clamped here — capping-is-not-validating applies across
    /// ranks too. The default no-op serves backends whose width is fixed at
    /// BAKE time (a baked rung ladder ignores it entirely).
    fn align_max_num_seqs(&mut self, _width: usize) {}

    /// ⭐⭐⭐ HOW THIS WORKER ADDRESSES ITS KV — a CAPABILITY, declared before it runs a step.
    ///
    /// `ByToken` (the default) is every backend whose key `n` sits at slot `n`. A worker whose
    /// batched step appends EVERY row at one shared slot returns `OneSharedWriteSlot`, and the scheduler then
    /// sizes each request by the step's reach rather than by its own token count — which is what lets the host
    /// own every page the launch writes instead of the worker covering them from a reserve of its own.
    ///
    /// ⛔ IT LIVES HERE, BESIDE `kv_cache_num_blocks_override`, BECAUSE IT IS THE SAME KIND OF FACT: a
    /// property of the backend, known at `load_model` time. It was previously inferred from whether the
    /// worker had ever REPORTED a pool reach — a value that first exists after a step has been scheduled and
    /// allocated, so the answer arrived one step late and every allocation before it used the wrong rule.
    fn kv_addressing(&self) -> scratchy_core_common::KvAddressing {
        scratchy_core_common::KvAddressing::ByToken
    }

    /// Where a hybrid sliding-window model's global group keeps its KV, known at `load_model` time like
    /// [`Self::kv_addressing`]: the block tracker gives a group in a store of its own an ID space of its
    /// own, so neither store is mapped for blocks only the other uses.
    fn hybrid_kv_stores(&self) -> scratchy_core_common::HybridKvStores {
        scratchy_core_common::HybridKvStores::Shared
    }

    /// How this worker backs a hybrid model's KV blocks with memory, known at `load_model` time like
    /// [`Self::hybrid_kv_stores`]. A worker that declares [`scratchy_core_common::KvBacking::OnFirstUse`]
    /// reports what it has backed after every step (`ModelRunnerOutput::kv_backed`).
    fn kv_backing(&self) -> scratchy_core_common::KvBacking {
        scratchy_core_common::KvBacking::Allocated
    }

    /// How many blocks of each KV store this worker has backed with memory, as of the step it last ran:
    /// `Some` only from a worker that declared [`scratchy_core_common::KvBacking::OnFirstUse`]. The
    /// executor attaches it to every step's output (`ModelRunnerOutput::kv_backed`).
    fn kv_backed(&self) -> Option<scratchy_core_common::KvBackedBlocks> {
        None
    }

    /// ⭐⭐⭐ HOW MANY SNAPSHOTS OF ITS MODEL'S RECURRENT STATE THIS WORKER KEEPS FOR THE PREFIX CACHE
    /// — a CAPABILITY, known once `initialize_cache` has allocated them.
    ///
    /// A Gated-DeltaNet or Mamba-2 hybrid (Qwen3.5 / Qwen3.6, Nemotron-H) carries a per-sequence
    /// scan state that a cached KV prefix cannot rebuild, so a prefix hit on it must also restore a
    /// snapshot of that state, and the scheduler — which owns the snapshots as it owns KV blocks —
    /// needs to know how they share the KV budget: how the worker maps and releases KV and
    /// snapshot memory, and how many slots it can address. `None` (the default) means this worker
    /// cannot snapshot one: every worker without recurrent state, and every backend whose
    /// recurrent kernels do not save and restore snapshots. For a recurrent-hybrid
    /// model that keeps prefix caching off, which is the only correct answer a backend without
    /// snapshots has.
    fn snapshot_budget(&self) -> Option<SnapshotBudget> {
        None
    }

    /// What this worker's model keeps for a sequence, as its compiled model states it: a Gated
    /// DeltaNet or Mamba-2 hybrid keeps a recurrent (conv + ssm) state beside its KV, which a
    /// cached KV prefix cannot rebuild, so a prefix hit on it is correct only where a snapshot of
    /// that state ([`Self::snapshot_budget`]) is restored with it. Known at `load_model` time.
    /// Every worker states it: a worker that serves a compiled model answers from that model.
    fn sequence_state(&self) -> SequenceState;

    /// Every layer's KV geometry for a model with sliding-window layers — whether each slides
    /// (and its window), its KV heads and head dim — as the worker's compiled model states it.
    /// The scheduler lays the hybrid KV pool out from it, the same geometry the worker lays its
    /// own pool out from, so the two never disagree on the groups. `None` (the default): one
    /// uniform pool.
    fn kv_layer_geometry(&self) -> Option<Vec<scratchy_core_config::LayerKvGeometry>> {
        None
    }

    /// Whether this worker's DECODE path implements the hybrid sliding-window
    /// KV layout — separate paged cache groups per sliding window, addressed by
    /// the `sliding_groups` per-request block tables. A per-group decode wires this; a
    /// decode that reads a single block table for EVERY layer must run on the
    /// uniform single-pool layout instead (correct for any context up to the
    /// sliding window). When this returns false the scheduler keeps
    /// gemma4 (and other hybrid-SWA arches) on the uniform pool so the worker's
    /// single-block-table decode never reads a sliding layer's KV from the
    /// global group's blocks. Default true (per-group decodes + uniform arches).
    fn supports_hybrid_swa_kv(&self) -> bool {
        true
    }

    /// Whether this worker scores a prompt's rows for `prompt_logprobs`: it fills
    /// `ModelRunnerOutput::prompt_logprobs_dict` for a request that asks, which takes the lm_head
    /// over every prompt row, not only the rows a step samples. `false` (the default): a request
    /// asking for prompt logprobs is refused rather than answered with none (#874).
    fn scores_prompts(&self) -> bool {
        false
    }

    /// Check whether the worker is healthy.
    fn check_health(&self) -> ExecutorResult<()> {
        Ok(())
    }

    /// Put the worker to sleep, freeing device memory.
    ///
    /// `level` controls aggressiveness: 1 = free KV cache, 2 = free model weights.
    fn sleep(&mut self, _level: u32) -> ExecutorResult<()> {
        Ok(())
    }

    /// Wake the worker from sleep, restoring device memory.
    ///
    /// `tags` specifies which resources to restore. `None` = restore all.
    fn wake_up(&mut self, _tags: Option<&[String]>) -> ExecutorResult<()> {
        Ok(())
    }

    /// Compute embeddings for the given token ID sequences.
    ///
    /// Each inner slice is a single input to embed. Returns one embedding
    /// vector (as `Vec<f32>`) per input.
    ///
    /// Default implementation returns an error — override in workers that
    /// support embedding.
    fn embed(&mut self, _token_id_seqs: &[&[u32]]) -> ExecutorResult<Vec<Vec<f32>>> {
        Err(crate::error::ExecutorError::WorkerExecution(
            "embedding not supported".into(),
        ))
    }

    /// What guided grammars are built from: the serving tokenizer and the tokens the engine stops a
    /// request on (`EngineCoreConfig::eos_token_ids`), handed over once, as the engine is built,
    /// before its first step. A worker that applies guided grammars builds them over these
    /// ([`crate::grammar::build_parser_factory`]), so a finished grammar allows what stops the
    /// request. `None` when there is none to build them from (no tokenizer, or no stop token in its
    /// vocab): grammar requests then decode unconstrained. No default: a worker that applies
    /// grammars must keep it.
    fn set_grammar_vocab(&mut self, vocab: Option<&crate::grammar_vocab::GrammarVocab>);

    /// Take the pre-loaded tokenizer, if one was loaded during `load_model()`.
    ///
    /// Workers that support parallel tokenizer loading will parse `tokenizer.json`
    /// on a background thread during weight loading. This method retrieves (and
    /// consumes) that tokenizer so the caller can avoid a redundant load.
    fn take_preloaded_tokenizer(&mut self) -> Option<tokenizers::Tokenizer> {
        None
    }

    /// Return the resolved model architecture name (e.g. "LlamaForCausalLM").
    ///
    /// Available after `load_model()` has been called.
    fn architecture(&self) -> Option<String> {
        None
    }

    /// Mutable access to the worker's spec-decode backend. Default
    /// returns `None`; a worker with a spec-decode backend overrides to return
    /// `Some(&mut *self as &mut dyn SpecDecodeBackend)` so the
    /// engine-side `DraftModelProposer` can issue lockstep prefill +
    /// K-step decode calls against it.
    fn spec_decode_backend(&mut self) -> Option<&mut dyn crate::spec_decode::SpecDecodeBackend> {
        None
    }

    /// Whether the worker runs a speculative step scheduled behind one still in flight
    /// (`SpecPipeline::behind`): it picks that step's positions, tokens and drafts on the device
    /// from the outcome of the one before it.
    fn pipelines_speculative_steps(&self) -> bool {
        false
    }

    /// Shut down the worker and release all resources.
    fn shutdown(&mut self);

    /// ⭐ #32 (C) — KEEP THE DRAIN DOOR. The pipelined client hands it down at
    /// `start_pipeline` (through the executor); a worker that defers decode
    /// steps resolves them by knocking through it. Default no-op: a worker
    /// that never defers has nothing to knock on.
    fn set_drain_door(&mut self, _door: crate::core_client::DrainDoor) {}

    /// Run the calling thread where this worker's devices want the thread that drives its steps
    /// (the executor trait's [`crate::executor::Executor::pin_driving_thread`], through to the
    /// worker that owns the devices). Default: nothing to place.
    fn pin_driving_thread(&self) -> ExecutorResult<()> {
        Ok(())
    }

    /// ⭐ #32 (C) — A KNOCK'S NON-BLOCKING HALF: the worker's spelling of the
    /// executor trait's hook — drain every landed step in submission order,
    /// stop at the first whose landing has not fired, and say whether `cell`
    /// is filled. The knock's caller ([`crate::executor::drain_knock`]) feeds
    /// the executor every message that arrives while the knock waits, so this
    /// drain never parks the executor's one thread behind a step the device is
    /// still running. The pop is the single authority over which drain owns a
    /// step. Default: nothing to drain — a worker that never defers has no
    /// knock to answer.
    fn drain_ready(&mut self, _cell: &std::sync::Arc<dyn crate::executor::KnockCell>) -> bool {
        true
    }

    /// The worker's global rank.
    fn rank(&self) -> usize;

    /// The worker's local device rank.
    fn local_rank(&self) -> usize;

    /// Whether this is the driver worker.
    fn is_driver_worker(&self) -> bool;
}

/// The narrowest width the given workers report, as ONE collection — TP
/// paths each clamp an unset `--max-num-seqs` on their own memory query,
/// so the scheduler must admit no more than the narrowest rank's pools
/// hold. A rank reporting nothing leaves the answer unchanged (not
/// `usize::MAX` — that would hand the scheduler an unbounded width).
pub fn min_max_num_seqs(workers: &[Box<dyn Worker>]) -> Option<usize> {
    workers.iter().flat_map(|w| w.max_num_seqs_override()).min()
}

/// Align every worker in the collection to the narrowest reported width
/// (`min_max_num_seqs`), BEFORE `initialize_cache` /
/// `compile_or_warm_up_model` — pools, sampler arenas, and capture
/// ladders then all build at ONE width, so no batch can replay a graph
/// on one rank and run eager on another (mismatched all-reduce shapes).
/// No-op when no worker reported a width.
pub fn align_all_max_num_seqs(workers: &mut [Box<dyn Worker>]) {
    if let Some(w) = min_max_num_seqs(workers) {
        for worker in workers.iter_mut() {
            worker.align_max_num_seqs(w);
        }
    }
}

// ---------------------------------------------------------------------------
// NoopWorker -- a minimal worker for testing
// ---------------------------------------------------------------------------

/// A no-op worker for testing executor logic without a real GPU.
///
/// Generates sequential dummy token IDs and reports fake available memory.
pub struct NoopWorker {
    config: WorkerConfig,
    /// Fake available memory in bytes.
    available_memory: usize,
    /// Next token ID to generate (increments per request per step).
    next_token_id: u32,
    /// Whether the worker is initialized.
    initialized: bool,
    /// Whether the worker has been shut down.
    is_shutdown: bool,
}

impl NoopWorker {
    /// Create a new no-op worker.
    pub fn new(config: WorkerConfig, available_memory: usize) -> Self {
        Self {
            config,
            available_memory,
            next_token_id: 1000,
            initialized: false,
            is_shutdown: false,
        }
    }

    /// Create a no-op worker with default config (rank 0, driver).
    pub fn with_defaults(available_memory: usize) -> Self {
        Self::new(
            WorkerConfig {
                local_rank: 0,
                rank: 0,
                is_driver_worker: true,
                distributed_init_method: "tcp://localhost:0".to_string(),
                hub: scratchy_core_hub::Hub::default(),
            },
            available_memory,
        )
    }
}

impl Worker for NoopWorker {
    /// It samples no grammar.
    fn set_grammar_vocab(&mut self, _vocab: Option<&crate::grammar_vocab::GrammarVocab>) {}

    fn init_device(&mut self) -> ExecutorResult<()> {
        self.initialized = true;
        Ok(())
    }

    fn load_model(&mut self) -> ExecutorResult<()> {
        if !self.initialized {
            return Err(crate::error::ExecutorError::WorkerInit(
                "device not initialized".to_string(),
            ));
        }
        Ok(())
    }

    fn initialize_cache(
        &mut self,
        _num_gpu_blocks: usize,
        _num_cpu_blocks: usize,
    ) -> ExecutorResult<()> {
        Ok(())
    }

    fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
        Ok(self.available_memory)
    }

    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut ModelRunnerOutput,
    ) -> ExecutorResult<()> {
        let first = self.next_token_id;
        let n = scheduler_output.num_scheduled_tokens.len() as u32;
        self.next_token_id += n;
        out.refill_ordered(
            scheduler_output.num_scheduled_tokens.keys().copied(),
            (first..first + n).map(Some),
        );
        Ok(())
    }

    fn shutdown(&mut self) {
        self.is_shutdown = true;
    }

    fn rank(&self) -> usize {
        self.config.rank
    }

    fn local_rank(&self) -> usize {
        self.config.local_rank
    }

    fn is_driver_worker(&self) -> bool {
        self.config.is_driver_worker
    }

    /// It runs no model, so it keeps no recurrent state.
    fn sequence_state(&self) -> SequenceState {
        SequenceState::Kv
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_core_common::RequestId;

    /// A worker that answers an unset `--max-num-seqs` with a fixed width
    /// and tracks what `align_max_num_seqs` told it — the shape a budget-sized worker
    /// presents after `load_model` resolves the flag.
    struct WidthWorker {
        width: Option<usize>,
        aligned_to: Vec<usize>,
    }

    impl Worker for WidthWorker {
        /// It samples no grammar.
        fn set_grammar_vocab(&mut self, _vocab: Option<&crate::grammar_vocab::GrammarVocab>) {}

        fn init_device(&mut self) -> ExecutorResult<()> {
            Ok(())
        }
        fn load_model(&mut self) -> ExecutorResult<()> {
            Ok(())
        }
        fn initialize_cache(&mut self, _gpu: usize, _cpu: usize) -> ExecutorResult<()> {
            Ok(())
        }
        fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
            Ok(0)
        }
        fn execute_model(
            &mut self,
            _scheduler_output: &SchedulerOutput,
            out: &mut ModelRunnerOutput,
        ) -> ExecutorResult<()> {
            out.lay([]);
            Ok(())
        }
        fn shutdown(&mut self) {}
        fn rank(&self) -> usize {
            0
        }
        fn local_rank(&self) -> usize {
            0
        }
        fn is_driver_worker(&self) -> bool {
            true
        }
        /// It runs no model.
        fn sequence_state(&self) -> SequenceState {
            SequenceState::Kv
        }
        fn max_num_seqs_override(&self) -> Option<usize> {
            self.width
        }
        fn align_max_num_seqs(&mut self, width: usize) {
            // Mirror the real impls: a rank that never reported a width
            // (nothing was sized by the flag) stays silent under align.
            if self.width.is_some() {
                self.aligned_to.push(width);
                self.width = Some(self.width.unwrap_or(width).min(width));
            }
        }
    }

    /// THE ONE-NUMBER-PER-PROCESS INVARIANT, wired: the MIN of the ranks'
    /// reported widths is what every rank ends up at after alignment, and a
    /// rank that reports nothing neither caps nor aligns anyone. Runs the
    /// REAL collection/alignment the init paths use — not a re-implementation
    /// of it.
    #[test]
    fn ranks_align_to_the_narrowest_reported_width() {
        let mut ranks: Vec<Box<dyn Worker>> = vec![
            Box::new(WidthWorker {
                width: Some(210),
                aligned_to: vec![],
            }),
            Box::new(WidthWorker {
                width: Some(205),
                aligned_to: vec![],
            }),
            Box::new(WidthWorker {
                width: None,
                aligned_to: vec![],
            }),
        ];
        assert_eq!(
            min_max_num_seqs(&ranks),
            Some(205),
            "the narrowest reporting rank wins"
        );
        align_all_max_num_seqs(&mut ranks);
        let widths: Vec<_> = ranks.iter().map(|w| w.max_num_seqs_override()).collect();
        // Both reporting ranks now sit at ONE width; the silent rank stays
        // silent (its pools were never sized by the flag's default).
        assert_eq!(widths, vec![Some(205), Some(205), None]);
    }

    #[test]
    fn test_worker_config() {
        let config = WorkerConfig {
            local_rank: 0,
            rank: 0,
            is_driver_worker: true,
            distributed_init_method: "tcp://localhost:29500".to_string(),
            hub: scratchy_core_hub::Hub::default(),
        };
        assert_eq!(config.rank, 0);
        assert!(config.is_driver_worker);
    }

    #[test]
    fn test_noop_worker_lifecycle() {
        let mut worker = NoopWorker::with_defaults(1024 * 1024 * 1024);

        assert_eq!(worker.rank(), 0);
        assert_eq!(worker.local_rank(), 0);
        assert!(worker.is_driver_worker());

        // Init device.
        worker.init_device().unwrap();

        // Load model.
        worker.load_model().unwrap();

        // Profile memory.
        let memory = worker.determine_available_memory().unwrap();
        assert_eq!(memory, 1024 * 1024 * 1024);

        // Initialize cache.
        worker.initialize_cache(512, 0).unwrap();

        // Health check.
        worker.check_health().unwrap();

        // Shutdown.
        worker.shutdown();
        assert!(worker.is_shutdown);
    }

    #[test]
    fn test_noop_worker_load_before_init() {
        let mut worker = NoopWorker::with_defaults(1024);
        // Load model before init_device should fail.
        let result = worker.load_model();
        assert!(result.is_err());
    }

    #[test]
    fn test_noop_worker_execute() {
        let mut worker = NoopWorker::with_defaults(1024);
        worker.init_device().unwrap();

        let (r1, r2) = (RequestId::mint(), RequestId::mint());
        let mut num_scheduled = HashMap::new();
        num_scheduled.insert(r1, 50);
        num_scheduled.insert(r2, 30);

        let sched_output = SchedulerOutput {
            num_scheduled_tokens: num_scheduled,
            total_num_scheduled_tokens: 80,
            ..SchedulerOutput::make_empty()
        };

        let mut carrier = StepCarrier::new(OutputBound::new(
            scratchy_core_common::Bound::new(4),
            scratchy_core_common::Bound::new(0),
        ));
        worker
            .execute_model(&sched_output, carrier.output_mut())
            .unwrap();
        let output = carrier.output_mut();
        assert_eq!(output.num_requests(), 2);

        let t1 = output.get_tokens(r1).unwrap();
        let t2 = output.get_tokens(r2).unwrap();
        assert_eq!(t1.len(), 1);
        assert_eq!(t2.len(), 1);
        // Tokens should be different.
        assert_ne!(t1[0], t2[0]);
    }

    #[test]
    fn test_noop_worker_sequential_tokens() {
        let mut worker = NoopWorker::with_defaults(1024);
        worker.init_device().unwrap();

        let r1 = RequestId::mint();
        let mut num_scheduled = HashMap::new();
        num_scheduled.insert(r1, 10);

        let sched_output = SchedulerOutput {
            num_scheduled_tokens: num_scheduled,
            total_num_scheduled_tokens: 10,
            ..SchedulerOutput::make_empty()
        };

        let mut carrier = StepCarrier::new(OutputBound::new(
            scratchy_core_common::Bound::new(4),
            scratchy_core_common::Bound::new(0),
        ));
        worker
            .execute_model(&sched_output, carrier.output_mut())
            .unwrap();
        let t1 = carrier.output_mut().get_tokens(r1).unwrap()[0];
        worker
            .execute_model(&sched_output, carrier.output_mut())
            .unwrap();

        // Token IDs should increment.
        let t2 = carrier.output_mut().get_tokens(r1).unwrap()[0];
        assert_eq!(t2, t1 + 1);
    }

    #[test]
    fn test_noop_worker_sleep_wake() {
        let mut worker = NoopWorker::with_defaults(1024);
        worker.sleep(1).unwrap();
        worker.wake_up(None).unwrap();
    }

    #[test]
    fn test_noop_worker_compile() {
        let mut worker = NoopWorker::with_defaults(1024);
        worker.compile_or_warm_up_model().unwrap();
    }
}
