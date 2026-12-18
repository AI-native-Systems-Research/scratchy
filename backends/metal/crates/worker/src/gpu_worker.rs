// SPDX-License-Identifier: Apache-2.0
//! `MetalWorker`: the `Worker` implementation backed by the Metal runtime
//! (scratchy-forward-compiler `MetalWorkerPool` + scratchy-target-metal).

// Force the linker to keep the compiled models — their emitted modules
// register with `inventory::submit!` for auto-discovery by
// `scratchy_target_metal::try_load`. Without this, the linker gc's the
// crate (nothing names its symbols directly) and the inventory comes up
// empty.
extern crate scratchy_target_metal_models as _;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use scratchy_core_common::{RequestId, SamplingParams};
use scratchy_target_metal::interpreter::metal::Onto;
use scratchy_target_metal::interpreter::metal::{GuestArena, TerminalReads};
use scratchy_target_metal::model::FollowupError;
use scratchy_target_metal::tape::ids::NumTokens;
// Read only by the metal embeddings path below (it walks a
// StorageModeShared arena slot via `buf.contents()`), so the import follows
// that gate rather than being carried on every backend.
use scratchy_core_common::engine_io::EmbeddingData;
use scratchy_core_model::weight::HfModelConfig;
use scratchy_serving_engine::executor::ModelRunnerOutput;
use scratchy_serving_engine::spec_decode::{DraftBudget, Drafting};
use scratchy_serving_scheduler::scheduler::SnapshotBudget;
use scratchy_serving_scheduler::scheduler::output::{SchedulerOutput, StateSnapshotOp};
use tracing::info;

use scratchy_core_common::bounded::{Bound, Bounded};
use scratchy_serving_engine::worker_factory::VerifySeqs;
use scratchy_state_decoder_gdn::pool::{DraftLanes, GdnSave, GdnSlot, GdnStatePool};
use scratchy_state_decoder_gdn::slots::{GdnRow, GdnSlotAllocator, GdnStepRecords};
use scratchy_target_metal::dtype::DType as GpuDType;
use scratchy_target_metal::kv_cache::KvCachePool;

use scratchy_target_metal::OwnedTensor;
use scratchy_target_metal::interpreter::metal::{
    Deferral, DeviceInput, ForwardError, ForwardReads as Reads, InFlight,
};
use std::sync::Arc;

// Types used by metal lifecycle bodies. `GpuDevice` carries `device + queue +
// allocator`; `MetalAllocator` is the metal-side `BackendAllocator`; `MetalMem` wraps `metal::Buffer`
// for the metal arm of the KV/GDN pools.
use ::objc2_metal::{MTLBuffer as _, MTLDevice as _};
use scratchy_target_metal::MetalWeightsExt;
use scratchy_target_metal::weights::GpuWeights;
use scratchy_target_metal::{GpuDevice, GpuTensor, MetalAllocator, MetalMem, TensorView};

use scratchy_serving_worker::error::{ExecutorError, ExecutorResult};
use scratchy_serving_worker::input_batch::InputBatch;
#[cfg(feature = "vision")]
use scratchy_serving_worker::input_batch::PreparedInputs;
use scratchy_serving_worker::worker::{SequenceState, Worker};
use scratchy_serving_worker::worker_factory::Draft;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

// `WorkerCreateConfig` lives in the neutral `worker_factory` module so the
// dispatch path compiles without a backend feature; re-exported here for the
// gated worker code that constructs it.
pub use scratchy_serving_worker::worker_factory::WorkerCreateConfig;

/// Per-image MRoPE metadata in seq space, used by
/// `build_mrope_positions_2d` to walk the entire seq for
/// each MM-bearing req (including the cached-prefix portion) so the
/// cursor lands at the same position the encoder used to encode KV.
///
/// Tuple is `(seq_offset, length, grid_t, grid_h_merged, grid_w_merged)`
/// where `seq_offset` is relative to the req's full sequence start (NOT
/// batch start) — the same coordinate system as `PlaceholderRange.offset`.
pub type SeqMmInfo = (u32, u32, u32, u32, u32);

// ---------------------------------------------------------------------------
// Model enum (dispatches to LLaMA / Qwen2 / Gemma2)
// ---------------------------------------------------------------------------

/// Host-gathered grammar allow-masks for one decode step: a dense vocab
/// bitset per constrained request (`allow_bits`, row-major,
/// `words_per_row` u32 per row, bit set = token allowed) plus the logits
/// batch row each bitset masks (`rows`). Built in `execute_model` where
/// the req_id -> batch-row mapping is known, then uploaded + dispatched
/// before argmax in `forward_argmax_blocking`.
#[cfg(feature = "guided-decoding")]
struct GrammarMaskHost {
    rows: Vec<u32>,
    allow_bits: Vec<u32>,
}

/// GPU-resident form of [`GrammarMaskHost`]: the uploaded bitset / row
/// buffers and the worker's mask kernels, lent for the forward, captured by
/// the forward followup closure to dispatch the grammar mask just before argmax.
#[cfg(feature = "guided-decoding")]
struct GrammarMaskGpu<'k> {
    allow_bits: scratchy_target_metal::grammar_mask::Buffer,
    rows: scratchy_target_metal::grammar_mask::Buffer,
    num_rows: u32,
    kernels: &'k mut scratchy_target_metal::grammar_mask::GrammarMaskKernels,
}

/// A deferred step's [`Deferral`] and its device inputs, behind one box from the first deferred
/// step on: the step that sets it, the forward that commits under it and the room it goes back to
/// pass the box, never the deferral's bytes.
type StepDeferral = (Deferral, Vec<DeviceInput>);

/// A worker backed by the GPU runtime (metal) for
/// zero-allocation inference.
pub struct MetalWorker {
    // ---------------------------------------------------------------
    // Backend-neutral state (cfg-mutexed only by transitive types).
    // ---------------------------------------------------------------
    config: WorkerCreateConfig,
    kv_cache: Option<KvCachePool>,
    /// Gated-DeltaNet recurrent-state pool for hybrid arches (Qwen3.5 /
    /// Qwen3-Next). `Some(_)` only when the loaded model's
    /// `recurrent_state()` is `Some` (built in `initialize_cache`).
    /// The non-paged sibling of `kv_cache`: the metal forward binds its
    /// per-linear-layer conv/ssm buffers into the runtime through
    /// `ForwardCtx::recurrent_state`.
    gdn_state: Option<GdnStatePool<scratchy_target_metal::PoolMem>>,
    /// Per-request GDN state-slot allocator (one slot per concurrently
    /// resident sequence, recycled on finish — the "degeneration after
    /// N requests" guard). `Some` iff the model is hybrid; drives the
    /// per-step `recurrent_state_indices` / `recurrent_is_fresh` the forward reads.
    gdn_slot_allocator: Option<GdnSlotAllocator>,
    /// Per-step GDN scratch: each batched sequence's state record (`GdnSeqSlots::words`) and step
    /// code, refilled in `execute_model` in cu_seqlens order ([`GdnRecords::refill`]) and taken
    /// by the target forward ([`GdnRecords::take`]) to populate `ForwardCtx::{recurrent_state_indices,
    /// recurrent_is_fresh}`. Its room, the most sequences a step brings, is taken once the cache
    /// is (`initialize_cache`).
    gdn_records: GdnRecords,
    /// The step's rows as `gdn_step` reads them, and the snapshot slots it saves (at most two a
    /// sequence), with the same room.
    gdn_rows: Bounded<GdnRow>,
    gdn_saved: Bounded<(usize, u64)>,
    /// The rows an MTP head's or block drafter's forward samples where its request names none
    /// (each sequence's last), refilled a forward at a time. Its room, the step's, is taken once
    /// the cache is (`initialize_cache`).
    head_sampled: ::scratchy_serving_engine::spec_decode::SampledRows,
    /// The rows a forward of the spec-decode backend samples where its request names none (each
    /// sequence's last), and a draft model's K-step chain's: room as [`Self::head_sampled`]'s.
    forward_sampled: ::scratchy_serving_engine::spec_decode::SampledRows,
    /// A head forward's device inputs — a block drafter's commit's (a captured row run a sequence,
    /// and the cycle's retained counts), an MTP head's pass 1's (the target's tokens and hidden row
    /// runs) — refilled a forward at a time in the room taken once the cache is built, grown to
    /// the widest pass's.
    head_inputs: Vec<DeviceInput>,
    /// How the loaded model's KV stores are backed ([`Worker::kv_backing`]), read off the model
    /// when it loads: a recurrent model's allocated whole at startup, every other's on first use.
    kv_backing: scratchy_core_common::KvBacking,
    /// The step's host vectors ([`StepScratch`]), built once the cache is (`initialize_cache`);
    /// lent to each `execute_model` and handed back on every path out of it — boxed, so the lend
    /// moves a pointer, not the scratch.
    step_scratch: Option<Box<StepScratch>>,
    /// How many recurrent-state snapshot slots the prefix cache can address: past the live ones in
    /// every GDN state buffer, all mapped at startup and never remapped. 0 without recurrent state
    /// or prefix caching.
    gdn_snapshot_cap: usize,
    /// The prefix hash each snapshot slot was last saved under. A restore whose key differs is a
    /// scheduler/worker disagreement, refused rather than run on another prefix's state.
    gdn_snapshot_keys: Vec<Option<u64>>,
    /// The GDN state buffers' placement-sparse pages: the live slots and the snapshot slots (from
    /// `gdn_snapshots_from`) as ONE grown range, mapped once at startup and never remapped.
    gdn_state_stores: Option<scratchy_target_metal::sparse_kv::SparseStores>,
    /// The first snapshot slot: past the live ones.
    gdn_snapshots_from: usize,
    /// The snapshots' disk tier (`SnapshotDiskOps`): `None` without snapshot slots, or without
    /// disk space for one.
    gdn_snapshot_disk: Option<crate::snapshot_disk::SnapshotDisk>,
    /// Requests resumed short of their KV hit (`CachedKvOp`): the position below which their KV
    /// is the cached blocks', which their steps leave unwritten.
    kv_cached_through: HashMap<RequestId, usize>,
    model_dir: Option<PathBuf>,
    hf_config: Option<HfModelConfig>,
    /// How `/v1/embeddings` turns this step's hidden states into one
    /// vector. Resolved once at load from `config.pooling_strategy`
    /// (`"auto"` consults the model's `1_Pooling/config.json`); read
    /// only on the `config.is_pooling` path.
    pooling_strategy: scratchy_core_model::embedding::PoolingStrategy,
    /// Second KV cache pool, sized for the draft model. Lives on the
    /// same `MetalAllocator` / residency set as the target's pool —
    /// one allocator covers all weights + both pools.
    #[allow(dead_code)]
    draft_kv_cache: Option<KvCachePool>,
    model_dtype: GpuDType,
    resolved_architecture: Option<String>,
    is_shutdown: bool,
    /// Per-request block annotations for span-aware RoPE.
    annotation_buffers: HashMap<RequestId, scratchy_core_common::BlockAnnotations>,
    /// Spans Phase 2: per-request logical block indices that are reused cache
    /// hits (shared via §a) → skip rewriting their KV (slot_mapping u32::MAX);
    /// the cached block already holds valid position-independent K.
    reused_block_buffers: HashMap<RequestId, std::collections::HashSet<usize>>,
    /// Per-request multimodal data (images), only populated for requests
    /// scheduled at first as image-bearing.
    mm_data_buffers: HashMap<RequestId, scratchy_core_common::MultimodalData>,
    sampling_params_map: HashMap<RequestId, SamplingParams>,
    input_batch: InputBatch,
    preloaded_tokenizer: Option<tokenizers::Tokenizer>,
    /// Per-request seeded RNGs for deterministic sampling.
    seeded_rngs: HashMap<RequestId, rand::rngs::StdRng>,
    /// Optional progress callback for startup initialization.
    #[allow(clippy::type_complexity)]
    progress_callback: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,

    // ---------------------------------------------------------------
    // Metal-only state (Phase F: cfg-mutex extension).
    // ---------------------------------------------------------------
    /// Shared `MetalDevice` handle. Set in `init_device`; carries
    /// `recommended_max_working_set_size` / `current_allocated_size`
    /// for `determine_available_memory`'s pre-load profile path.
    metal_device: Option<std::sync::Arc<scratchy_target_metal::device::MetalDevice>>,
    /// Device + command queue + caching allocator. Built lazily in
    /// `load_model` from `metal_device.device.clone()` once we know we
    /// will be loading weights through scratchy. Holds the `GpuWeights`
    /// allocator (via `Arc<MetalAllocator>` shared with the per-arch
    /// `Weights::load` upload path) plus the per-step CommandQueue.
    gpu_device: Option<GpuDevice>,
    /// Largest prefill bucket this device can afford, chosen at load time by
    /// `select_prefill_bucket` from the compiled ladder + the memory budget.
    /// Used to clamp the scheduler's `max_num_batched_tokens` so a single
    /// forward never exceeds the largest resident (pruned) bucket. `None` until
    /// `determine_available_memory` runs / on arches without a cost table.
    metal_prefill_bucket_max_m: Option<u32>,
    /// ⭐⭐⭐ THE RESOLVED `max_num_seqs` — the width every worker-side
    /// consumer actually builds at (GDN state pool slots, sampler-arena
    /// rows, spec-decode chain bounds). Set at the END of `load_model` by
    /// [`MetalWorker::resolve_max_num_seqs`]: the caller's explicit ask, or
    /// (unset) the device tier clamped to what this device's memory affords
    /// where the model carries per-sequence GDN state. Reported to the
    /// engine via [`Worker::max_num_seqs_override`] so the scheduler admits
    /// exactly this many — one process, one number. `None` until
    /// `load_model` resolves it.
    resolved_max_num_seqs: Option<usize>,
    /// Loaded scratchy-forward-compiler weights — `Box<dyn MetalWeights>`
    /// dispatched through `try_load`. The trait `forward` body
    /// collapses to the per-canonical metal `forward` fn; the worker
    /// calls it through the trait vtable.
    model: Option<scratchy_target_metal::RingModel>,
    /// Vision tower for multimodal arches (Qwen3.5-VL). Loaded by
    /// `load_model` via `try_load_mm` alongside the text weights; `None`
    /// for text-only models / checkpoints without `visual.*` tensors.
    /// `execute_model` calls `mm.vision_forward` when the batch carries
    /// `mm_data` and parks the result in `mm_pending`.
    #[cfg(feature = "vision")]
    mm: Option<Box<dyn scratchy_target_metal::MultimodalForward>>,
    /// Vision-encoder output staged this step in `execute_model` for the
    /// upcoming TARGET forward: `(mm_embeds [n_img_tokens, hidden],
    /// embed_patches)`. Consumed (`.take()`) in `forward_argmax_blocking`
    /// into `ForwardCtx::{mm_embeds, embed_patches}` to drive the
    /// `Instruction::Embed` splice. Mirrors the `gdn_records` hand-off ([`GdnRecords::take`]).
    mm_pending: Option<(OwnedTensor, Vec<scratchy_target_metal::EmbedPatch>)>,
    /// The draft for speculative decoding, fixed when it loads: its weights and how it drafts — a
    /// head of the target or a model of its own, on the device it runs on ([`DraftState`]).
    draft: Option<DraftState>,
    /// Compiled greedy-sampling pipeline. Cached once at load_model
    /// to avoid recompiling the MSL kernel each step.
    argmax_kernels: Option<scratchy_target_metal::argmax::ArgmaxKernels>,
    /// The argmax baked for the draft model's logits (its forwards and chain).
    draft_argmax_kernels: Option<scratchy_target_metal::argmax::ArgmaxKernels>,
    /// The OpenAI logprobs of emitted tokens, baked for the target's logits.
    logprobs_kernels: Option<scratchy_target_metal::logprobs::LogprobsKernels>,
    /// The step's logprobs entries and their scores, grown to the widest step.
    logprobs_buffer: Option<scratchy_target_metal::residency::Pinned>,
    /// This step's logprobs entries, set by `execute_model` for the target forward to score.
    logprobs_step: Option<LogprobsStep>,
    /// The raw logits rows a grammar-masked step's logprobs score, grown to the widest step.
    logprobs_raw: Option<scratchy_target_metal::residency::Pinned>,
    /// A scoring step's prompt entries and their scores, and its rows' next prompt tokens, grown
    /// to the widest step.
    prompt_logprobs_buffer: Option<scratchy_target_metal::residency::Pinned>,
    /// Each scoring request's prompt logprobs so far, from its second prompt token: handed to the
    /// engine whole with its last prompt chunk, the step that emits its first token.
    prompt_logprobs_acc:
        std::collections::HashMap<RequestId, Vec<scratchy_core_common::LogprobsOutput>>,
    /// A multi-token-prediction head drafting over a prefix of its target's vocabulary: the rest
    /// of the target's lm_head, for the steps that draft over all of it ([`vocab_suffix_draft`]).
    draft_vocab_suffix: Option<scratchy_target_metal::vocab_suffix::SuffixDraft>,
    /// The passes of a multi-token-prediction head (a `draft_model` that reads the target's
    /// hidden states), run at the end of a step the engine planned drafts for.
    mtp_drafter: Option<::scratchy_serving_engine::spec_decode::MtpDrafter>,
    /// Splash's DFlash2 drafter (a `draft_model` that drafts a block a pass), run at the end of a
    /// step the engine planned drafts for.
    dflash2: Option<Dflash2>,
    /// Compiled on-GPU token sampler (temperature / top-k / top-p / min-p +
    /// penalties). Cached once at load_model alongside `argmax_kernels`; used
    /// only for non-greedy requests (greedy decode stays on the argmax path).
    sampler_kernels: Option<scratchy_target_metal::sampling::SamplerKernels>,
    /// The sampler's persistent GPU arena (buffers + argument tables), built
    /// once at load_model — vocab, max rows and history bounds are
    /// compile-time facts of the loaded config, so per-step allocation was
    /// pure waste. Buffers are pinned in the allocator's residency set, so
    /// every forward command buffer sees them resident.
    sampler_arena: Option<std::sync::Arc<scratchy_target_metal::sampling::SamplerArena>>,
    /// Terminal logits slot + its runtime column count, captured by the
    /// `forward_argmax_blocking` followup on the last TARGET forward. The
    /// sampler reads sampling requests' logits rows out of this buffer (on the
    /// GPU) after the forward completes; `None` until the first forward. The
    /// arena slot is a persistent buffer reused across forwards, so holding a
    /// retained clone is cheap and stays valid until the next forward overwrites
    /// it (which is after we sample this step).
    sampler_logits: Option<(scratchy_target_metal::mtl4_dispatch::Buffer, u32)>,
    /// This step's non-greedy sampler work, prepared (buffers + arg tables,
    /// pinned resident) BEFORE the target forward so the sampler can be encoded
    /// onto the forward's OWN command buffer (in the `forward_argmax_blocking`
    /// followup, after argmax) — one commit, one host wait, instead of a second
    /// `Mtl4DispatchBatch`. `Some` only between `execute_model`'s pre-forward
    /// setup and the followup that consumes it; `None` for greedy-only steps.
    pending_sampler: Option<scratchy_target_metal::sampling::PendingSampler>,
    /// The greedy argmax's outputs, one per step: a step takes one nothing else
    /// holds — no step in flight, no output the engine has not resolved — and
    /// grows it only when the step has more rows.
    argmax_slots: Vec<Arc<ArgmaxSlot>>,
    /// This step's [`Deferral`], set by `execute_model` for
    /// `forward_argmax_blocking` to commit the target forward under, with the
    /// input tokens still on the device; `None` for a step the host waits for.
    deferral: Option<Box<StepDeferral>>,
    /// The room of the last deferred step's [`Deferral`] and device inputs, which the next one's
    /// are refilled in: its selections' tables and list, and its tokens still on the device.
    deferral_room: Option<Box<StepDeferral>>,
    /// The deferred forward `forward_argmax_blocking` committed, back for
    /// `execute_model`.
    committed: Option<(InFlight, Arc<ArgmaxSlot>)>,
    /// The chain buffer and layout `execute_model` laid this step's head passes out in, and whether
    /// the step is behind a speculative one in flight, for `forward_argmax_then`.
    pending_chain: Option<(ChainLayout, Arc<ChainBuffer>, bool)>,
    /// When the last blocking forward returned: the host's time from there to the next forward's
    /// start is time the GPU waits on it (logged at debug with each forward's own).
    last_forward_end: Option<std::time::Instant>,
    /// The chain of the deferred step `forward_argmax_then` committed, back for `execute_model`, and
    /// whether that step is behind a speculative one in flight (as `pending_chain` had it).
    committed_chain: Option<(ChainLayout, Arc<ChainBuffer>, bool)>,
    /// The last speculative step committed without waiting: what a step behind it reads.
    spec_tail: Option<SpecTail>,
    /// Steps committed without waiting for them, oldest first.
    in_flight: std::collections::VecDeque<::scratchy_serving_engine::executor::Armed<StepRead>>,
    /// The weights being made resident (`make_resident`, then `make_regions_resident`), joined at
    /// shutdown.
    weights_resident: Vec<std::thread::JoinHandle<()>>,
    /// Whether the first forward is still to start its weights regions' residency.
    regions_resident_pending: bool,
    /// Per-request grammar FSM state for constrained / guided decoding
    /// (`guided_grammar` / `response_format`). Keyed by req_id; created
    /// the first time a request with a grammar is scheduled and dropped
    /// when the request finishes. Empty (zero overhead) otherwise.
    #[cfg(feature = "guided-decoding")]
    grammar_states: HashMap<RequestId, scratchy_serving_engine::grammar::GrammarGuide>,
    /// Shared llguidance parser factory, lazily built over [`Self::grammar_vocab`] the first time
    /// a grammar request appears.
    #[cfg(feature = "guided-decoding")]
    grammar_factory: Option<std::sync::Arc<scratchy_serving_engine::grammar::LlgParserFactory>>,
    /// The serving tokenizer and the tokens the engine stops a request on, which every grammar is
    /// built over and ends on (`Worker::set_grammar_vocab`).
    #[cfg(feature = "guided-decoding")]
    grammar_vocab: Option<scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    /// Compiled grammar-mask kernel (forces disallowed logits to -inf
    /// before argmax). Built alongside `argmax_kernels` at load_model.
    #[cfg(feature = "guided-decoding")]
    grammar_mask_kernels: Option<scratchy_target_metal::grammar_mask::GrammarMaskKernels>,
    /// This step's gathered grammar allow-masks (host-side), built in
    /// `execute_model` and consumed (`.take()`) in
    /// `forward_argmax_blocking` to dispatch the mask before argmax.
    #[cfg(feature = "guided-decoding")]
    grammar_pending: Option<GrammarMaskHost>,
    /// The grammar mask's allow-bitsets and row map, reused across
    /// decode steps (memcpy per step) and grown only when a batch needs more.
    #[cfg(feature = "guided-decoding")]
    grammar_buf_allow: Option<scratchy_target_metal::residency::Pinned>,
    #[cfg(feature = "guided-decoding")]
    grammar_buf_rows: Option<scratchy_target_metal::residency::Pinned>,
    /// Phase 6 chain-advance kernel. One small kernel that bumps
    /// per-req `runtime.positions` / `slot_mapping` / `seqused_k` in
    /// place between K-step chain iters. Cached at load_model so the
    /// pipeline is built once.
    chain_advance_kernel: Option<scratchy_target_metal::chain_advance::ChainAdvanceKernel>,
    /// The chain advance baked for the draft model's KV block size.
    draft_chain_advance_kernel: Option<scratchy_target_metal::chain_advance::ChainAdvanceKernel>,
    /// An MTP head's chain between its passes, and the buffer its inputs and outputs live in
    /// ([`HeadPasses`](::scratchy_serving_engine::spec_decode::HeadPasses)).
    mtp_chain_kernel: Option<scratchy_target_metal::mtp_chain::MtpChainKernel>,
    /// One a step, free when no step in flight holds it ([`free_chain_buffer`]).
    mtp_chain_buffers: Vec<Arc<ChainBuffer>>,
    /// Whether the target drafts: a step's inputs may be picked on the device by the step before
    /// it, which may still be in flight ([`scratchy_target_metal::select_rows`]).
    drafts: bool,
    /// The target's weight-store refs, snapshot before the target's load consumed them, when a
    /// draft is configured: a multi-token-prediction head is lent the target's token embedding
    /// and lm_head from them (same mmap, so nothing is uploaded twice).
    target_tensor_refs: Option<scratchy_target_metal::weights::TensorRefs>,
    /// One placement-sparse MTLBuffer per (layer, K/V) for the target KV pool
    /// — `layer * 2 + kv_idx` indexing. The pool's logical chunks are byte
    /// offsets within these buffers, whose pages are mapped in only as the
    /// pool grows (`sparse_kv`). Always populated on the metal path (the
    /// alternative — one MTLBuffer per chunk — exposed too many distinct VA
    /// ranges to the GPU's UAT, costing ~5% per decode forward via the
    /// kernel's `chunk_table[chunk]` device load).
    target_kv_stores: Option<scratchy_target_metal::sparse_kv::SparseStores>,
    /// Maps both KV pools' chunks as they grow; waited out before a forward
    /// reads them. Set in `init_cache`.
    kv_mapper: Option<std::sync::Arc<scratchy_target_metal::sparse_kv::KvMapper>>,
    /// Page-unified block size of the FULL KV-cache group (group 0) for hybrid
    /// SWA arches (gemma4: 32); equals `config.block_size` on uniform models.
    /// The worker encodes the full group's slot_mapping with this so it matches
    /// the kernel's baked `GLOBAL_BLOCK_SIZE`. Set in `init_cache`.
    kv_full_block_size: usize,
    /// `true` iff this worker runs a hybrid-SWA KV layout (gemma4): the shared
    /// pool spans multiple chunks and the fp16 sliding tensors must be grown to
    /// cover the live block set. Uniform pools (incl. uniform int8) are
    /// single-chunk and never grow. The right discriminator for both the grow
    /// gate and `max_chunks` (`kv_full_block_size` is nonzero on uniform too, so
    /// it can't distinguish them). Set in `init_cache`.
    kv_is_hybrid: bool,
    /// What a step behind a speculative one stages that its models fix ([`BehindShape`]), read
    /// once they are loaded.
    behind_shape: BehindShape,
    /// Same as `target_kv_stores` for the draft pool. Required so
    /// the `AttentionViaCache` pipeline's `chunk_table[0]` always points
    /// at the layer base — both target's and draft's pipelines see the
    /// same kernel function constants (set process-wide by lowering).
    draft_kv_stores: Option<scratchy_target_metal::sparse_kv::SparseStores>,
}

// Safety: MetalWorker contains raw GPU pointers (via GpuDevice, model weights,
// KV cache) and raw pointer fields in OwnedTensor. All GPU resources are
// allocated on a single device and accessed exclusively from the worker
// thread. Send is required because the worker is created on the main thread
// and moved to its dedicated worker thread via the executor's spawn.
unsafe impl Send for MetalWorker {}

// `resolve_model_path` is backend-agnostic HF-hub plumbing; it lives in the
// neutral `worker_factory` module and is re-exported here for the gated
// worker load paths.
pub use scratchy_serving_worker::worker_factory::resolve_model_path;

/// MRoPE position builders — `build_mrope_positions_2d` is pure index math over
/// `PreparedInputs` + per-req patch grids, and `build_per_req_mm_seq_info_metal`
/// builds per-req seq-space MM info from the `MultimodalForward` handle.
impl MetalWorker {
    /// Build `[3, n_tokens]` u32 MRoPE positions for an image-bearing
    /// batch. Mirrors Python vLLM's
    /// `Qwen2VLForConditionalGeneration.get_input_positions_tensor`:
    /// text tokens get `(cursor, cursor, cursor)` with `cursor`
    /// incrementing by 1; image tokens scan the post-spatial-merge
    /// grid in `(t, h, w)` row-major and emit `(st+t, st+h, st+w)`
    /// where `st` is the cursor at image entry; cursor advances by
    /// `max(grid_t, grid_h_merged, grid_w_merged)` after each image.
    ///
    /// Walks **every** seq position from 0 to `tokens_before + q_len`,
    /// advancing the cursor through preceding image patches even when
    /// they lie entirely in the cached prefix. Positions are written
    /// only for tokens in the current q range — but the cursor that
    /// gets written is the same one the encoder used to encode the
    /// cached KV, so `cached==prompt-1` (Bug 3) decodes correctly.
    /// Reqs with no patches get the linear cursor for every row —
    /// numerically identical to text-only 1D rope through the kernel's
    /// broadcast path, but in the 2D shape so a mixed batch (text req +
    /// image req) can share one positions tensor.
    #[cfg(feature = "vision")]
    fn build_mrope_positions_2d(
        prepared: &PreparedInputs,
        per_req_mm: &[Vec<SeqMmInfo>],
    ) -> Vec<u32> {
        let n_tokens = prepared.flat_positions.len();
        let mut t_row = vec![0u32; n_tokens];
        let mut h_row = vec![0u32; n_tokens];
        let mut w_row = vec![0u32; n_tokens];
        let meta = &prepared.attn_meta;

        for (req_idx, req_patches) in per_req_mm.iter().enumerate() {
            let req_start_batch = meta.query_start_loc[req_idx];
            let q_len = meta.q_lens[req_idx] as u32;
            let num_computed = meta.tokens_before[req_idx] as u32;
            let q_seq_end = num_computed + q_len;

            let mut cursor = 0u32;
            let mut seq_pos = 0u32;
            let mut patch_iter = req_patches.iter().peekable();

            while seq_pos < q_seq_end {
                if let Some(&&(s_off, length, gt, mh, mw)) = patch_iter.peek()
                    && s_off == seq_pos
                {
                    let st = cursor;
                    let stride_hw = mh * mw;
                    for img_idx in 0..length {
                        let pos_seq = seq_pos + img_idx;
                        if pos_seq >= num_computed && pos_seq < q_seq_end {
                            let local_q = (pos_seq - num_computed) as usize;
                            let flat_idx = req_start_batch + local_q;
                            let t = img_idx / stride_hw;
                            let rem = img_idx % stride_hw;
                            let h = rem / mw;
                            let w = rem % mw;
                            t_row[flat_idx] = st + t;
                            h_row[flat_idx] = st + h;
                            w_row[flat_idx] = st + w;
                        }
                    }
                    cursor = st + gt.max(mh).max(mw);
                    seq_pos += length;
                    patch_iter.next();
                    continue;
                }
                if seq_pos >= num_computed {
                    let local_q = (seq_pos - num_computed) as usize;
                    let flat_idx = req_start_batch + local_q;
                    t_row[flat_idx] = cursor;
                    h_row[flat_idx] = cursor;
                    w_row[flat_idx] = cursor;
                }
                cursor += 1;
                seq_pos += 1;
            }
        }

        let mut out = Vec::with_capacity(3 * n_tokens);
        out.extend_from_slice(&t_row);
        out.extend_from_slice(&h_row);
        out.extend_from_slice(&w_row);
        out
    }

    /// Metal twin of [`Self::build_per_req_mm_seq_info`]: builds per-req
    /// seq-space MM info from the `MultimodalForward` handle directly
    /// (the metal worker holds `self.mm: Option<Box<dyn MultimodalForward>>`). Same tuple/semantics: empty inner
    /// `Vec` for reqs without mm_data, all-empty outer `Vec` (caller
    /// falls back to 1D positions) for a text-only batch.
    #[cfg(feature = "vision")]
    fn build_per_req_mm_seq_info_metal(
        mm: &dyn scratchy_target_metal::MultimodalForward,
        mm_data_buffers: &HashMap<RequestId, scratchy_core_common::MultimodalData>,
        prepared: &PreparedInputs,
    ) -> Vec<Vec<SeqMmInfo>> {
        let mut per_req: Vec<Vec<SeqMmInfo>> = vec![Vec::new(); prepared.req_inputs.len()];
        let mut any = false;
        for (i, req) in prepared.req_inputs.iter().enumerate() {
            let Some(mm_data) = mm_data_buffers.get(&req.req_id) else {
                continue;
            };
            if mm_data.images.is_empty() {
                continue;
            }
            let pixel_inputs: Vec<scratchy_target_metal::PixelInput<'_>> = mm_data
                .images
                .iter()
                .map(|img| scratchy_target_metal::PixelInput {
                    pixels: &img.pixels,
                    height: img.height as u32,
                    width: img.width as u32,
                })
                .collect();
            let grids = mm.embed_patch_grids(&pixel_inputs);
            for (ph, &(gt, mh, mw)) in mm_data.image_placeholders.iter().zip(grids.iter()) {
                per_req[i].push((ph.offset as u32, ph.length as u32, gt, mh, mw));
            }
            per_req[i].sort_by_key(|t| t.0);
            any = true;
        }
        if !any {
            return Vec::new();
        }
        per_req
    }
}

/// One step's per-token KV write targets, in the kernels' `slot_mapping`
/// encoding: the slot, with [`UNROTATED_BLOCK_BIT`] for a span block, or
/// `u32::MAX` to write nothing. A slot has at most one writer per step. Two
/// sequences can be handed the same block for tokens they both compute (a full
/// prefix-cache hit backs off one block but keeps the hit block), and a second
/// write races with the first (int8's prefill staging re-rotates the row
/// in place), so a later writer skips and reads the first writer's keys like
/// any cached row.
///
/// [`UNROTATED_BLOCK_BIT`]: scratchy_target_metal::UNROTATED_BLOCK_BIT
///
/// One is built per KV group with the step's room (`tokens`, its most rows) and begun again each
/// step ([`Self::begin`]): a write past its room is a slice-index panic ([`Bounded`]).
struct StepSlotMapping {
    slots: Bounded<u32>,
    written: std::collections::HashSet<u32>,
}

impl StepSlotMapping {
    const SKIP: u32 = u32::MAX;

    fn with_room(tokens: Bound) -> Self {
        Self {
            slots: Bounded::new(tokens),
            written: std::collections::HashSet::with_capacity(tokens.get()),
        }
    }

    /// A new step's: no token written yet, the room kept.
    fn begin(&mut self) {
        self.slots.clear();
        self.written.clear();
    }

    /// The next token writes its K/V to `slot`, K unrotated if `unrotated`.
    fn write(&mut self, slot: usize, unrotated: bool) {
        let bit = scratchy_target_metal::UNROTATED_BLOCK_BIT;
        let slot = u32::try_from(slot)
            .ok()
            .filter(|s| s & bit == 0)
            .expect("KV slot below the unrotated-block bit");
        if !self.written.insert(slot) {
            return self.skip();
        }
        self.slots.push(if unrotated { slot | bit } else { slot });
    }

    /// The next token writes no K/V.
    fn skip(&mut self) {
        self.slots.push(Self::SKIP);
    }

    /// Each token's slot, in order.
    fn slots(&self) -> &[u32] {
        &self.slots
    }
}

/// A hybrid arch's GDN step records ([`GdnStepRecords`]) as one value: this step's, not yet read
/// by its target forward (`Pending`), or no step's (`Idle`) — between steps, after the forward
/// took them, or for a non-hybrid arch. Their room is kept in either; a reader reaches them only
/// through `Pending`.
enum GdnRecords {
    Idle(GdnStepRecords),
    Pending(GdnStepRecords),
}

impl GdnRecords {
    /// None pending, with room for a step of at most `seqs` sequences.
    fn with_room(seqs: Bound) -> Self {
        Self::Idle(GdnStepRecords::with_room(seqs))
    }

    /// The records, moved into the state `to` makes of them: only their headers move (a store of
    /// no room, which allocates nothing, stands in during the move).
    fn moved_to(&mut self, to: fn(GdnStepRecords) -> Self) -> &mut GdnStepRecords {
        let stand_in = Self::Idle(GdnStepRecords::with_room(Bound::new(0)));
        let (Self::Idle(records) | Self::Pending(records)) = std::mem::replace(self, stand_in);
        *self = to(records);
        let (Self::Idle(records) | Self::Pending(records)) = self;
        records
    }

    /// None pending: the step before's, had its forward not taken them, are no step's.
    fn settle(&mut self) {
        self.moved_to(Self::Idle);
    }

    /// This step's records, refilled by `fill`: pending for its forward once `fill` succeeds.
    fn refill<E>(
        &mut self,
        fill: impl FnOnce(&mut GdnStepRecords) -> Result<(), E>,
    ) -> Result<(), E> {
        fill(self.moved_to(Self::Idle))?;
        self.moved_to(Self::Pending);
        Ok(())
    }

    /// This step's records, before its forward takes them.
    fn pending(&self) -> Option<&GdnStepRecords> {
        match self {
            Self::Pending(records) => Some(records),
            Self::Idle(_) => None,
        }
    }

    /// This step's records, taken by its target forward: no later reader reads them as pending.
    fn take(&mut self) -> Option<&GdnStepRecords> {
        match self {
            Self::Pending(_) => Some(self.moved_to(Self::Idle)),
            Self::Idle(_) => None,
        }
    }
}

/// A step's host vectors in `execute_model`, refilled each step in the room taken once the cache
/// is built (`initialize_cache`): `tokens` the most rows a step brings (the largest prefill
/// bucket's, which the engine clamps its batched tokens to), `seqs` the most sequences, `stride`
/// a block-table row. A write past its room is a slice-index panic ([`Bounded`]).
struct StepScratch {
    /// The step's flat inputs, prepared in place ([`PreparedInputs`]).
    inputs: ::scratchy_serving_worker::input_batch::StepInputs,
    /// The full KV group's slot mapping.
    slot_mapping: StepSlotMapping,
    /// Each sliding KV group's (gemma4 SWA) slot mapping and block table.
    sliding: Vec<(StepSlotMapping, Bounded<u32>)>,
    /// `[seqs, stride]`, the full group's block table.
    block_table: Bounded<u32>,
    /// `[seqs + 1]` cumulative query bounds, `[seqs]` used KV lengths.
    cu_seqlens: Bounded<u32>,
    seqused_k: Bounded<u32>,
    /// Each sequence: scores its prompt this step.
    scores_prompt: Bounded<bool>,
    /// The rows the step samples.
    sampled: ::scratchy_serving_engine::spec_decode::SampledRows,
    /// The rows a draft model's lockstep forward over the step samples: each sequence's last.
    draft_sampled: ::scratchy_serving_engine::spec_decode::SampledRows,
    /// Each sequence: verified drafts this step.
    was_spec_decode: Bounded<bool>,
    /// Each sequence's prompt length and its history's (prompt and generated).
    prompt_lens: Bounded<u32>,
    history_lens: Bounded<u32>,
    /// What the step's passes after its target leave ([`HeadOutcome`]).
    head_outcome: HeadOutcome,
    /// A block drafter's passes over the step ([`BlockStep`]), built at its first such step.
    block_step: Option<BlockStep>,
    /// Each sequence's snapshot saves a block drafter's step plans, a row each.
    dflash_saves: Vec<Vec<u32>>,
    /// Each sequence's context as a block drafter's step reads it: empty between steps, its room
    /// kept ([`recycled`]).
    dflash_contexts: Vec<::scratchy_serving_engine::spec_decode::block::SequenceContext<'static>>,
    /// The readbacks of steps committed without waiting ([`StepRead`]), each with room for a row
    /// of every sequence, re-armed in place a step.
    readbacks: ::scratchy_serving_engine::executor::Readbacks<StepRead>,
}

/// `v` emptied, its room kept, for contexts that borrow another step's: an in-place collect of a
/// vector into one of the same layout keeps its allocation.
fn recycled<'b>(
    mut v: Vec<::scratchy_serving_engine::spec_decode::block::SequenceContext<'_>>,
) -> Vec<::scratchy_serving_engine::spec_decode::block::SequenceContext<'b>> {
    v.clear();
    // Nothing of `v` is kept: the collect reuses its room in place (`map_while` over its own
    // `IntoIter`, stopping at its first), whatever it held.
    v.into_iter().map_while(|_| None).collect()
}

impl StepScratch {
    fn with_room(tokens: Bound, seqs: Bound, stride: usize, sliding_groups: usize) -> Self {
        let table = Bound::new(seqs.get() * stride);
        Self {
            inputs: Default::default(),
            slot_mapping: StepSlotMapping::with_room(tokens),
            sliding: (0..sliding_groups)
                .map(|_| (StepSlotMapping::with_room(tokens), Bounded::new(table)))
                .collect(),
            block_table: Bounded::new(table),
            cu_seqlens: Bounded::new(Bound::new(seqs.get() + 1)),
            seqused_k: Bounded::new(seqs),
            scores_prompt: Bounded::new(seqs),
            sampled: ::scratchy_serving_engine::spec_decode::SampledRows::with_room(tokens, seqs),
            draft_sampled: ::scratchy_serving_engine::spec_decode::SampledRows::with_room(
                tokens, seqs,
            ),
            was_spec_decode: Bounded::new(seqs),
            prompt_lens: Bounded::new(seqs),
            history_lens: Bounded::new(seqs),
            head_outcome: HeadOutcome::default(),
            block_step: None,
            dflash_saves: Vec::new(),
            dflash_contexts: Vec::with_capacity(seqs.get()),
            readbacks: ::scratchy_serving_engine::executor::Readbacks::new(|| {
                StepRead::with_room(seqs)
            }),
        }
    }
}

/// Bytes per element of a metal KV pool's dense rows: bf16 and f16 are both 2.
const METAL_KV_ELEM_BYTES: usize = 2;

/// The most rows a step samples — and a decode or verify step brings — as the metal device
/// carries it: a row for each of `max_num_seqs` sequences, plus the drafts of the ones that verify
/// them: the most a head's budget drafts a step ([`DraftBudget::draft_rows`]), beside sequences
/// that run plain in the same step, or an n-gram or draft model's every sequence's. The rows the
/// int8 decode split's partials, the sampler and the logits hold.
fn decode_rows(
    verify_seqs: VerifySeqs,
    max_num_seqs: usize,
) -> scratchy_target_metal::tape::ids::DecodeRows {
    let rows = match verify_seqs {
        VerifySeqs::Off => max_num_seqs,
        VerifySeqs::Head(budget) => max_num_seqs + budget.draft_rows(max_num_seqs),
        VerifySeqs::Every { drafts } => max_num_seqs.saturating_mul(1 + drafts),
    };
    scratchy_target_metal::tape::ids::DecodeRows(u32::try_from(rows).unwrap_or(u32::MAX))
}

// A block drafter's step drafts the lanes the device's verify budget prices: the engine's lane cap
// is the metal target's.
const _: () = assert!(
    scratchy_serving_engine::spec_decode::BLOCK_LANES
        == scratchy_target_metal::dflash2::BUDGET_LANES
        && scratchy_serving_engine::spec_decode::BLOCK_LANES
            == scratchy_forward_compiler::DFLASH2_BLOCK_LANES,
    "a block drafter drafts the lanes its verify budget prices and its buckets bake"
);

/// The drafts a compiled head makes a step's sequences ([`DraftBudget`]): its registration's
/// counts.
fn draft_budget(head: &scratchy_forward_compiler::HeadRegistration) -> DraftBudget {
    DraftBudget {
        drafts: usize::from(head.drafts),
        verify_rows: usize::from(head.verify_rows),
        block: head.drafting == scratchy_forward_compiler::HeadDrafting::Block,
    }
}

/// The draft lanes of a hybrid target's Gated-DeltaNet pool (`scratchy_state_decoder_gdn::pool`'s
/// module docs), no more than `max_num_seqs`: twice the sequences a head's budget drafts for — a
/// step's drafting sequences hold one each, and as many again may wait, skipped by the scheduler,
/// to replay theirs; the head drafts nothing for a sequence that finds every lane held — or one a
/// sequence when an n-gram or draft model drafts for each. `None` when the run drafts nothing (or
/// the target's kernels keep no draft state).
fn gdn_draft_lanes(
    verify_seqs: VerifySeqs,
    cfg: &scratchy_state_decoder_gdn::layout::GdnRuntimeConfig,
    max_num_seqs: usize,
) -> Option<DraftLanes> {
    let count = match verify_seqs {
        VerifySeqs::Off => return None,
        VerifySeqs::Head(budget) => max_num_seqs.min(2 * budget.max_seqs()),
        VerifySeqs::Every { .. } => max_num_seqs,
    };
    let count = u16::try_from(count.min(usize::from(DraftLanes::MAX))).expect("≤ MAX fits a u16");
    DraftLanes::new(cfg.checkpoint_rows(), count)
}

/// Per-block KV bytes for one model: layers × (its K row + its V row) × block_size ×
/// [`METAL_KV_ELEM_BYTES`].
fn kv_per_block_bytes(model: &dyn scratchy_target_metal::MetalWeights, block_size: usize) -> usize {
    let elt_bytes = METAL_KV_ELEM_BYTES;
    // An arch with sliding-window layers sizes each layer by its own KV heads × head_dim
    // (`kv_layer_geometry`); every other arch uses the single product. Mis-summing here mis-sizes
    // the scheduler's KV budget.
    if let Some(layers) = model.kv_layer_geometry() {
        return layers
            .iter()
            .map(|l| (l.k_elems() + l.v_elems()).saturating_mul(block_size))
            .sum::<usize>()
            .saturating_mul(elt_bytes);
    }
    block_size.saturating_mul(pool_bytes_per_token(
        model,
        scratchy_target_metal::MetalKvCodec::Dense,
        elt_bytes,
    ))
}

/// One paged block of one layer of `model`'s pool, in each of its K and V stores (its
/// compiled `kv_row`).
fn store_block(
    model: &dyn scratchy_target_metal::MetalWeights,
    block_size: usize,
) -> scratchy_target_metal::kv_cache::BlockElems {
    let row = model.kv_row();
    scratchy_target_metal::kv_cache::BlockElems {
        k: row.map_or(0, |r| r.k_elems()) * block_size,
        v: row.map_or(0, |r| r.v_elems()) * block_size,
    }
}

/// `kv_bytes_per_token` at `model`'s pool geometry: every layer that holds KV
/// ([`kv_pool_tensors`]), its KV heads and head_dim, `dense_elem_bytes` wide when
/// `codec` is dense.
fn pool_bytes_per_token(
    model: &dyn scratchy_target_metal::MetalWeights,
    codec: scratchy_target_metal::MetalKvCodec,
    dense_elem_bytes: usize,
) -> usize {
    scratchy_target_metal::kv_int8::kv_bytes_per_token(
        codec,
        model
            .kv_cache_layers()
            .map_or(model.num_hidden_layers() as usize, <[u32]>::len),
        model.kv_row(),
        dense_elem_bytes,
    )
}

/// The KV pool's physical tensors for `model`: `hybrid`'s group-shared
/// positions (gemma4), else one per layer that holds KV — a recurrent hybrid's
/// attention layers (`kv_cache_layers`), mapped by
/// `compact_kv_layer_to_tensor` — else one per layer (`None` map).
fn kv_pool_tensors(
    model: &dyn scratchy_target_metal::MetalWeights,
    hybrid: Option<&scratchy_core_config::HybridKvLayout>,
) -> (usize, Option<Vec<usize>>) {
    let layers = model.num_hidden_layers() as usize;
    match (hybrid, model.kv_cache_layers()) {
        (Some(h), _) => (h.group_size, Some(h.layer_to_tensor.clone())),
        (None, Some(kv)) => (
            kv.len(),
            Some(scratchy_core_config::compact_kv_layer_to_tensor(layers, kv)),
        ),
        (None, None) => (layers, None),
    }
}

/// vLLM group-shared hybrid KV layout: the model's sliding-window layers in groups of their own,
/// computed from its compiled per-layer geometry (`kv_layer_geometry`) — the same geometry the
/// scheduler's `hybrid_kv` is laid out from (`Worker::kv_layer_geometry`), so the two never
/// disagree on group count. `None` → one physical tensor per layer (the uniform pool).
fn hybrid_kv_layout(
    model: &dyn scratchy_target_metal::MetalWeights,
    block_size: scratchy_core_common::KvBlockTokens,
    elem_bytes: usize,
) -> Option<scratchy_core_config::HybridKvLayout> {
    // `available` is irrelevant here — the pool sizes from the passed
    // `num_gpu_blocks`; callers only read the grouping fields.
    scratchy_core_config::compute_hybrid_kv_layout(
        &model.kv_layer_geometry()?,
        block_size,
        usize::MAX / 2,
        elem_bytes,
    )
}

/// A model built with int8 KV: its every layer's KV lives in int8 codes and the fp16 pool is a
/// one-chunk seed (`initialize_cache`).
fn int8_kv(model: &dyn scratchy_target_metal::MetalWeights) -> bool {
    model.kv_codec().is_int8()
}

/// A DFlash2 checkpoint's context window — the ONE read of its config's
/// `dflash_config.swa_window_size` (and the `hidden_size` its bytes need), consumed by the
/// drafter's own load and by every site that prices a snapshot's window before that load
/// runs (the width resolver).
fn dflash2_window(config: &HfModelConfig) -> Option<scratchy_target_metal::dflash2::WindowLayout> {
    let window = config
        .extra
        .get("dflash_config")
        .and_then(|d| d.get("swa_window_size"))
        .and_then(|v| v.as_u64())? as u32;
    let hidden = config.hidden_size()?;
    Some(scratchy_target_metal::dflash2::WindowLayout { window, hidden })
}

/// Bytes one block of the TARGET pool costs: built with int8 KV, every layer's codes and
/// scales at its class's geometry and the scratch of the widest; otherwise a hybrid model's
/// page in each of its group-shared tensors, every other model's dense rows.
fn target_block_bytes(
    model: &dyn scratchy_target_metal::MetalWeights,
    block_size: scratchy_core_common::KvBlockTokens,
) -> usize {
    if let Some(layout) = hybrid_kv_layout(model, block_size, METAL_KV_ELEM_BYTES) {
        if !model.kv_codec().is_int8() {
            return layout.page_size_bytes * layout.group_size;
        }
        // What `build_int8_provision` allocates per block: each layer's codes and scales at its
        // class's geometry — the full class's `full_block_size` tokens, a sliding one's
        // `block_size` — and one layer's scratch of the widest.
        let geometry = model.kv_layer_geometry().unwrap_or_default();
        let bytes = |g: &scratchy_core_config::LayerKvGeometry| {
            let tokens = match g.is_sliding {
                true => block_size.get(),
                false => layout.full_block_size(),
            };
            scratchy_target_metal::kv_int8::Int8BlockBytes::of(tokens, g.num_kv_heads, g.head_size)
        };
        let stores: usize = (geometry.iter().map(bytes))
            .map(|b| 2 * (b.codes() + b.scales()))
            .sum();
        let scratch = (geometry.iter().map(|g| bytes(g).scratch()))
            .max()
            .unwrap_or(0);
        return stores + 2 * scratch;
    }
    if int8_kv(model) {
        block_size.get().saturating_mul(pool_bytes_per_token(
            model,
            model.kv_codec(),
            METAL_KV_ELEM_BYTES,
        ))
    } else {
        kv_per_block_bytes(model, block_size.get())
    }
}

/// Bytes one block of the DRAFT pool costs: a dense draft's rows; an int8 one's codes and
/// scales (its dense pool a one-chunk seed, as the target's: `initialize_draft_cache_metal`) and
/// its fp16 scratch — none of the scratch when it stages through its target's
/// ([`DraftScratch::Target`]).
fn draft_block_bytes(
    model: &dyn scratchy_target_metal::MetalWeights,
    block_size: usize,
    scratch: DraftScratch,
) -> usize {
    let codec = model.kv_codec();
    if !codec.is_int8() {
        return kv_per_block_bytes(model, block_size);
    }
    let lent = match scratch {
        DraftScratch::Own => 0,
        DraftScratch::Target => {
            (model.kv_row()).map_or(0, scratchy_target_metal::kv_int8::scratch_bytes_per_token)
        }
    };
    let per_token = pool_bytes_per_token(model, codec, METAL_KV_ELEM_BYTES).saturating_sub(lent);
    block_size.saturating_mul(per_token)
}

/// Where a int8 draft stages its KV: its own fp16 scratch, or — a head, which runs after its
/// target and never beside it, of the target's KV geometry — the target's
/// (`HostArena::kv_scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftScratch {
    Own,
    Target,
}

// `compute_available_kv_bytes`, `PrefillBucketSelection`, and
// `select_prefill_bucket` are backend-neutral; they live in
// `scratchy-serving-engine` so any worker can reach them without a
// dependency cycle. Re-exported here so callers
// naming `gpu_worker::{...}` keep resolving.
pub use scratchy_serving_engine::gpu_budget::{
    PrefillBucketSelection, compute_available_kv_bytes, select_prefill_bucket,
};

/// The share of the headroom past what is resident a prefill bucket's activations may take; the
/// KV cache takes the rest.
const METAL_ARENA_FRACTION: f64 = 0.6;

/// The bytes past the resident set and the activations the KV budget also subtracts: 64 MiB of
/// runtime and staging buffers, 150 MiB of redundancy.
const METAL_ACTIVATION_PAD: u64 = (64 + 150) * 1024 * 1024;

/// What a pool pruned to one prefill bucket allocates beside its KV cache
/// ([`MetalWorker::metal_bucket_prices`]): every arena that runs at the bucket, and the KV cap
/// rungs' scratch at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MetalBucketPrice {
    bucket_m: u32,
    arena: u64,
    scratch: u64,
    /// The pools' step inputs and the regions their command buffers stage through
    /// ([`MetalWorker::metal_input_bytes`]).
    inputs: u64,
}

impl MetalBucketPrice {
    fn bytes(self) -> u64 {
        (self.arena.saturating_add(self.scratch)).saturating_add(self.inputs)
    }
}

/// The memory a prefill bucket is selected under ([`MetalWorker::metal_select_bucket`]): the
/// whole budget, and the bytes already resident in it.
#[derive(Clone, Copy, Debug)]
struct MetalBudget {
    total: usize,
    resident: usize,
}

// ---------------------------------------------------------------------------
// MetalWorker constructor + `Worker` impl
// ---------------------------------------------------------------------------

// The shared unset-`--max-num-seqs` resolver is backend-neutral; it lives in
// `scratchy-serving-engine` (cycle-free for every worker) and is re-exported here.
pub use scratchy_serving_engine::gpu_budget::resolve_default_max_num_seqs;
use scratchy_serving_engine::gpu_budget::{
    MaxNumSeqsFacts, SnapshotPoolFacts, snapshot_pool_slots,
};

impl MetalWorker {
    pub fn new(config: WorkerCreateConfig) -> Self {
        let input_batch = InputBatch::new(config.block_size);
        Self {
            config,
            kv_cache: None,
            gdn_state: None,
            gdn_slot_allocator: None,
            gdn_records: GdnRecords::with_room(Bound::new(0)),
            gdn_rows: Bounded::new(Bound::new(0)),
            gdn_saved: Bounded::new(Bound::new(0)),
            kv_backing: scratchy_core_common::KvBacking::OnFirstUse,
            step_scratch: None,
            head_sampled: ::scratchy_serving_engine::spec_decode::SampledRows::with_room(
                Bound::new(0),
                Bound::new(0),
            ),
            forward_sampled: ::scratchy_serving_engine::spec_decode::SampledRows::with_room(
                Bound::new(0),
                Bound::new(0),
            ),
            head_inputs: Vec::new(),
            gdn_snapshot_cap: 0,
            gdn_snapshot_keys: Vec::new(),
            gdn_state_stores: None,
            gdn_snapshots_from: 0,
            gdn_snapshot_disk: None,
            kv_cached_through: HashMap::new(),
            model_dir: None,
            hf_config: None,
            pooling_strategy: scratchy_core_model::embedding::PoolingStrategy::Last,
            // Metal forward currently produces f16 outputs; scratchy-target-metal's
            // shaders are specialized on f16 and the worker only needs
            // this dtype to size KV cache slots, which Step 3 will revise.
            model_dtype: GpuDType::F16,
            resolved_architecture: None,
            is_shutdown: false,
            annotation_buffers: HashMap::new(),
            reused_block_buffers: HashMap::new(),
            mm_data_buffers: HashMap::new(),
            sampling_params_map: HashMap::new(),
            input_batch,
            preloaded_tokenizer: None,
            seeded_rngs: HashMap::new(),
            progress_callback: None,
            metal_device: None,
            gpu_device: None,
            metal_prefill_bucket_max_m: None,
            resolved_max_num_seqs: None,
            model: None,
            #[cfg(feature = "vision")]
            mm: None,
            mm_pending: None,
            draft: None,
            draft_kv_cache: None,
            argmax_kernels: None,
            draft_argmax_kernels: None,
            logprobs_kernels: None,
            logprobs_buffer: None,
            logprobs_step: None,
            logprobs_raw: None,
            prompt_logprobs_buffer: None,
            prompt_logprobs_acc: Default::default(),
            draft_vocab_suffix: None,
            mtp_drafter: None,
            dflash2: None,
            sampler_kernels: None,
            sampler_arena: None,
            sampler_logits: None,
            pending_sampler: None,
            argmax_slots: Vec::new(),
            deferral: None,
            deferral_room: None,
            pending_chain: None,
            last_forward_end: None,
            committed_chain: None,
            spec_tail: None,
            committed: None,
            in_flight: std::collections::VecDeque::new(),
            weights_resident: Vec::new(),
            regions_resident_pending: false,
            #[cfg(feature = "guided-decoding")]
            grammar_states: HashMap::new(),
            #[cfg(feature = "guided-decoding")]
            grammar_factory: None,
            #[cfg(feature = "guided-decoding")]
            grammar_vocab: None,
            #[cfg(feature = "guided-decoding")]
            grammar_mask_kernels: None,
            #[cfg(feature = "guided-decoding")]
            grammar_pending: None,
            #[cfg(feature = "guided-decoding")]
            grammar_buf_allow: None,
            #[cfg(feature = "guided-decoding")]
            grammar_buf_rows: None,
            chain_advance_kernel: None,
            draft_chain_advance_kernel: None,
            mtp_chain_kernel: None,
            mtp_chain_buffers: Vec::new(),
            drafts: false,
            target_kv_stores: None,
            target_tensor_refs: None,
            kv_mapper: None,
            kv_full_block_size: 0,
            kv_is_hybrid: false,
            behind_shape: BehindShape::default(),
            draft_kv_stores: None,
        }
    }

    /// Set the progress callback for startup loading.
    pub fn set_progress_callback(&mut self, cb: std::sync::Arc<dyn Fn(&str) + Send + Sync>) {
        self.progress_callback = Some(cb);
    }

    /// Expose the HF config after load_model. scratchy-serving-api reads this to drive `compute_num_blocks`
    /// and the cache-init path.
    pub fn hf_config(&self) -> Option<&HfModelConfig> {
        self.hf_config.as_ref()
    }

    /// Expose the model directory after load_model.
    pub fn model_dir(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    /// Lazily build the shared llguidance parser factory over the serving tokenizer
    /// ([`Self::grammar_vocab`]). Called the first time a request with a grammar is scheduled, so
    /// models that never use constrained decoding pay nothing. Idempotent: a no-op once the
    /// factory exists. Without a grammar vocabulary, or on failure, the factory stays `None` and
    /// grammar requests fall back to unconstrained decoding with a logged warning rather than
    /// failing the whole batch.
    #[cfg(feature = "guided-decoding")]
    fn ensure_grammar_factory(&mut self) {
        if self.grammar_factory.is_some() {
            return;
        }
        let Some(vocab) = &self.grammar_vocab else {
            tracing::warn!(
                "guided-decoding: no grammar vocabulary (no tokenizer, or no stop token in its \
                 vocab); grammar requests will be unconstrained"
            );
            return;
        };
        match scratchy_serving_engine::grammar::build_parser_factory(vocab) {
            Ok(factory) => {
                info!("guided-decoding: built grammar parser factory over the serving tokenizer");
                self.grammar_factory = Some(factory);
            }
            Err(e) => {
                tracing::warn!("guided-decoding: build_parser_factory failed: {e}");
            }
        }
    }

    /// Runtime per-sequence block-table capacity (the KV pool's
    /// `max_blocks_per_seq`): the number of paged blocks one sequence can span,
    /// derived from the resolved `max_model_len` rather than the compile-time
    /// `MAX_BLOCKS_PER_SEQ` (default 128 ≈ 2k tokens, which silently truncated
    /// long context). `min`-capped at `num_blocks` (the pool capacity actually
    /// allocated) and floored at 1. The same value must drive the kernel's
    /// `MaxBlocksPerSeq` function constant, the host block-table row stride, and
    /// the rope-once scratch — all three read the pool's stored field so they
    /// agree. `max_model_len` resolves the same way as `load_model`:
    /// CLI override → HF `max_position_embeddings` → 4096.
    fn kv_block_cap(&self, num_blocks: usize) -> usize {
        self.max_model_len()
            .div_ceil(self.config.block_size.get())
            .min(num_blocks)
            .max(1)
    }

    /// The longest context: `--max-model-len`, else the checkpoint's, else 4096.
    fn max_model_len(&self) -> usize {
        self.config
            .max_model_len
            .or_else(|| {
                self.hf_config
                    .as_ref()
                    .and_then(|c| c.max_position_embeddings())
            })
            .unwrap_or(4096)
    }

    /// ⭐⭐⭐ THE UNSET `--max-num-seqs` ANSWER — called at the END of `load_model`,
    /// after weights are resident and `model.recurrent_state()` is answerable, and BEFORE every
    /// consumer of the width (the sampler arena below, the GDN state pool + slot allocator in
    /// `initialize_cache`, the spec-decode chain bounds).
    ///
    /// * `Some(n)` (the caller asked): `n`, verbatim. An ask the device cannot afford is the OOM
    ///   guard's to refuse loudly at `determine_available_memory` — never silently replaced here
    ///   (capping-is-not-validating).
    /// * `None` (nobody asked): the shared backend-neutral resolver
    ///   ([`resolve_default_max_num_seqs`]) — the base 128 (metal reports no
    ///   device facts, so no tier answer; any tier bump is a separate,
    ///   measured decision) clamped to what this device's budget affords,
    ///   counting EVERY term the OOM guard counts: allocated weights, the
    ///   peak-activation estimate (bucket arena + rung scratch + 64 MiB),
    ///   the 150 MiB redundancy pad, the GDN per-slot bytes, AND the sampler
    ///   arena's per-row bytes — the width sizes the very arena allocated
    ///   right after this resolves. The clamp leaves the same
    ///   [`scratchy_serving_engine::gpu_budget::KV_FLOOR_BYTES`] the guard's
    ///   flag hint reserves, so a default never trips the guard it is sized
    ///   against (the Qwen3.5-MoE-35B "!!!!" incident: on main the base 128
    ///   × 61 MiB = 7.9 GiB of f32 recurrent state REFUSED loudly on a
    ///   squeezed box; the default now answers an affordable width and runs).
    ///
    /// The resolved value lands in [`Self::resolved_max_num_seqs`] and is reported through
    /// [`Worker::max_num_seqs_override`] so the scheduler admits exactly the width the pools were
    /// built at. (Unlike `WorkerCreateConfig::max_num_seqs`, `self.config` keeps the REQUEST: the
    /// OOM guard's "pass --max-num-seqs N" hint must speak about what the CALLER asked, not the
    /// default this method substituted.)
    fn resolve_max_num_seqs(
        &mut self,
        model: &dyn scratchy_target_metal::MetalWeights,
        arch: &str,
        gpu_device: &scratchy_target_metal::GpuDevice,
        draft_hf_config: Option<&HfModelConfig>,
    ) -> ExecutorResult<()> {
        if self.resolved_max_num_seqs.is_some() {
            return Ok(());
        }
        let resolved = match self.config.max_num_seqs {
            Some(asked) => asked,
            None => {
                // Facts for the shared resolver — everything the guard's
                // arithmetic names, gathered here so the resolver stays
                // backend-neutral arithmetic (no near-copy can grow in any
                // target crate).
                // A slot's GDN state, and its draft lanes: under a head's gate fixed bytes (twice
                // the gate, whatever the width), when every sequence drafts a lane a slot.
                let gdn = model.recurrent_state();
                let gdn_bytes = |slots, lanes| {
                    gdn.as_ref().map_or(0, |cfg| {
                        GdnStatePool::<scratchy_target_metal::PoolMem>::reserve_bytes(
                            cfg.num_linear_layers(),
                            slots,
                            lanes,
                            cfg.state_dims(),
                            scratchy_target_metal::gdn_state::GDN_SSM_STATE_DTYPE,
                        )
                    })
                };
                let verify_seqs = self.config.verify_seqs;
                let lanes = |width| {
                    gdn.as_ref()
                        .and_then(|c| gdn_draft_lanes(verify_seqs, c, width))
                };
                let (gdn_per_slot, gdn_lanes) = match verify_seqs {
                    VerifySeqs::Every { .. } => (gdn.as_ref().map(|_| gdn_bytes(1, lanes(1))), 0),
                    _ => (
                        gdn.as_ref().map(|_| gdn_bytes(1, None)),
                        gdn_bytes(0, lanes(usize::MAX)),
                    ),
                };
                // The width resolver does not see `gdn_reserve` (that fold happens later, in
                // `determine_available_memory`, from the width this picks) — so it prices a
                // sequence's LIVE slot here (its documented meaning in
                // `MaxNumSeqsFacts::recurrent_per_slot_bytes`, metered once by `gdn_reserve`),
                // and the snapshot pool beside it through the ONE law's facts below, at
                // whatever width the resolver tests.
                let (budget, allocated) = self
                    .metal_device
                    .as_ref()
                    .map(|dev| {
                        (
                            (dev.device.recommendedMaxWorkingSetSize() as f64
                                * self.config.gpu_memory_utilization)
                                as usize,
                            dev.device.currentAllocatedSize(),
                        )
                    })
                    // No device = no budget to clamp against: the base
                    // constant survives as-is (the OOM guard still refuses
                    // an unaffordable pool at determine_available_memory).
                    .map(|(b, a)| (Some(b), a))
                    .unwrap_or((None, 0));
                // The ONE peak-activation estimate this worker has (see
                // `metal_peak_activation_estimate`) — already draft-doubled
                // and rung-summed; the resolver and the OOM guard share it.
                // The target is still a local here, not `self.model` (see
                // the helper's parameter doc).
                let peak = self.metal_peak_activation_estimate(
                    Some(model),
                    Some(gpu_device),
                    None,
                    self.kv_block_cap(usize::MAX),
                )?;
                // The sampler arena allocated right AFTER this resolves is
                // sized by the width itself: n·(vocab + 2·max_hist)·4 plus
                // the sliced buffers' terms — count its per-row cost so the
                // default accounts for what it triggers.
                let max_model_len = self.max_model_len();
                let sampler_row = scratchy_target_metal::sampling::SamplerArena::bytes_per_row(
                    u32::try_from(model.vocab_size()).unwrap_or(u32::MAX),
                    u32::try_from(max_model_len.max(1)).unwrap_or(u32::MAX),
                );
                // The arena's rows beyond one a sequence are the drafts of the sequences that
                // draft, the most a compiled head's budget drafts a step whatever the width:
                // fixed bytes.
                let draft_rows = scratchy_forward_compiler::heads_of(arch)
                    .map(|h| draft_budget(&h).draft_rows(usize::MAX))
                    .max()
                    .unwrap_or(0);
                let facts = MaxNumSeqsFacts {
                    // Metal reports no device facts — the base constant, the
                    // SAME default as before the resolver existed.
                    device_total_bytes: None,
                    device_name: None,
                    device_budget_bytes: budget,
                    allocated_bytes: allocated + draft_rows * sampler_row + gdn_lanes,
                    peak_activation_bytes: peak,
                    recurrent_per_slot_bytes: gdn_per_slot,
                    snapshot_pool: self.snapshot_pool_facts(Some(model), draft_hf_config),
                    sampler_bytes_per_row: sampler_row,
                };
                resolve_default_max_num_seqs(&facts, false)
            }
        };
        info!(
            "ScratchyWorker(metal): max_num_seqs = {resolved} ({}; pass \
             --max-num-seqs to override)",
            if self.config.max_num_seqs.is_some() {
                "requested"
            } else {
                "default"
            }
        );
        self.resolved_max_num_seqs = Some(resolved);
        Ok(())
    }

    /// The peak-activation estimate BOTH the unset-`--max-num-seqs` resolver
    /// (at the end of `load_model`) and the OOM guard
    /// (`determine_available_memory`) budget against — ONE record of the
    /// fact: the arenas of the prefill bucket the budget affords
    /// ([`Self::metal_select_bucket`]), plus the KV cap rungs' scratch at it at
    /// `block_cap` blocks a sequence ([`Self::metal_rung_scratch`]), and the
    /// 64 MiB runtime/staging pad.
    fn metal_peak_activation_estimate(
        &self,
        // `load_model` runs this BEFORE `self.model`/`self.gpu_device` take
        // the loaded target (width consumers sit between the two), so the
        // caller hands the just-loaded pair in — `determine_available_memory`
        // (after field assignment) passes `None` and the fields serve.
        model: Option<&dyn scratchy_target_metal::MetalWeights>,
        gpu_device: Option<&scratchy_target_metal::GpuDevice>,
        // The budget the bucket selection prunes against. `None` = the raw
        // `working_set × utilization` figure past what is allocated now —
        // the load-time `--max-num-seqs` resolver's view, which wants the
        // conservative pre-floor estimate and prices the GDN state per slot
        // apart. `determine_available_memory` passes its KV-floored total
        // and the resident bytes its KV split subtracts, so the bucket
        // selected here is the one its ladder will actually run (and the KV
        // split subtracts exactly its activations, not a stale bucket's).
        budget: Option<MetalBudget>,
        block_cap: usize,
    ) -> ExecutorResult<usize> {
        let model = model
            .or(self.model.as_deref())
            .ok_or_else(|| ExecutorError::WorkerInit("peak estimate: model not loaded".into()))?;
        let dev = gpu_device.or(self.gpu_device.as_ref()).ok_or_else(|| {
            ExecutorError::WorkerInit("peak estimate: gpu_device not initialized".into())
        })?;
        let budget = budget.unwrap_or_else(|| {
            let device = self.metal_device.as_ref();
            MetalBudget {
                total: device.map_or(0, |dev| {
                    (dev.device.recommendedMaxWorkingSetSize() as f64
                        * self.config.gpu_memory_utilization) as usize
                }),
                resident: device.map_or(0, |dev| dev.device.currentAllocatedSize()),
            }
        });
        let selected =
            self.metal_select_bucket(model, dev, budget.total as u64, budget.resident as u64)?;
        let (max_m, arena) = selected.map_or((None, 0), |(sel, price)| {
            (Some(sel.max_bucket_m), price.arena)
        });
        let rung_scratch = self.metal_rung_scratch(model, dev, max_m, block_cap)?;
        let inputs = self.metal_input_bytes(model, dev, max_m, block_cap)?;
        Ok(
            usize::try_from(arena.saturating_add(rung_scratch).saturating_add(inputs))
                .unwrap_or(usize::MAX)
                .saturating_add(64 * 1024 * 1024),
        )
    }

    /// The prefill bucket the memory `budget` affords with `resident` bytes already allocated: the
    /// largest whose whole price — every arena that runs at it and the KV cap rungs' scratch at it
    /// ([`Self::metal_bucket_prices`]) — fits [`METAL_ARENA_FRACTION`] of the headroom past
    /// `resident` and the pads, the KV cache taking the rest. One selection for every reader of
    /// it: the bucket the pool runs, and the activations the KV budget is left beside. `None` for
    /// a model with no buckets.
    fn metal_select_bucket(
        &self,
        target: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
        budget: u64,
        resident: u64,
    ) -> ExecutorResult<Option<(PrefillBucketSelection, MetalBucketPrice)>> {
        let prices = self.metal_bucket_prices(target, dev)?;
        let costs: Vec<(u32, u64)> = (prices.iter()).map(|p| (p.bucket_m, p.bytes())).collect();
        let fixed = resident.saturating_add(METAL_ACTIVATION_PAD);
        let sel = select_prefill_bucket(budget, fixed, &costs, METAL_ARENA_FRACTION);
        let price = prices.into_iter().find(|p| p.bucket_m == sel.max_bucket_m);
        Ok(price.map(|price| (sel, price)))
    }

    /// Each prefill bucket's price ([`MetalBucketPrice`]): every arena that runs at it, and the
    /// KV cap rungs' scratch at it — at the rung a sequence reaches at max_model_len, the most a
    /// pool pruned to the bucket allocates beside its KV cache whatever the cache holds.
    fn metal_bucket_prices(
        &self,
        target: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
    ) -> ExecutorResult<Vec<MetalBucketPrice>> {
        let full_cap = self.kv_block_cap(usize::MAX);
        (self.metal_bucket_costs(target, dev)?.into_iter())
            .map(|(bucket_m, arena)| {
                let scratch = self.metal_rung_scratch(target, dev, Some(bucket_m), full_cap)?;
                let inputs = self.metal_input_bytes(target, dev, Some(bucket_m), full_cap)?;
                Ok(MetalBucketPrice {
                    bucket_m,
                    arena,
                    scratch,
                    inputs,
                })
            })
            .collect()
    }

    /// Each prefill bucket's arena price: the target's, and every arena that runs at it — each the
    /// arena its pool allocates with its ladder pruned to the bucket, the logits held for the most
    /// rows a step samples (`GpuDevice::max_decode_rows`). A draft forward (an MTP head's pass 1,
    /// a draft model's lockstep prefill) runs the target's rows, so it needs the same bucket. A
    /// draft model's arena is its own, at its bucket that holds them ([`DraftModelLadder`]), its
    /// logits at every row (its device bounds no rows, [`DraftState::Model`]); a head's is the
    /// target's, grown to hold it (`ArenaShare::Hosts`), so it adds what the target's arena grows
    /// by.
    fn metal_bucket_costs(
        &self,
        target: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
    ) -> ExecutorResult<Vec<(u32, u64)>> {
        type Model<'m> = &'m dyn scratchy_target_metal::MetalWeights;
        let layout = |m: Model<'_>, bucket_m: u32, rows| {
            ExecutorResult::Ok(Self::metal_pick(m, dev, Some(bucket_m), 1)?.arena_layout(rows))
        };
        let buckets = |m: Model<'_>| -> ExecutorResult<Vec<u32>> {
            let rungs = scratchy_target_metal::interpreter::metal::MetalRungs::of(m.metal_rungs())
                .map_err(|e| ExecutorError::WorkerInit(format!("bucket costs: {e}")))?;
            Ok(rungs.bucket_ms())
        };
        let rows = dev.max_decode_rows;
        (buckets(target)?.into_iter())
            .map(|bucket_m| {
                let own = layout(target, bucket_m, rows)?;
                let draft = match &self.draft {
                    Some(DraftState::Head { model: head, .. }) => {
                        let pick = |m: Model<'_>| Self::metal_pick(m, dev, Some(bucket_m), 1);
                        let guest = pick(head.as_ref())?.guest(rows);
                        pick(target)?.hosting_arena_bytes(rows, &guest)
                    }
                    Some(DraftState::Model { model: draft, .. }) => {
                        let draft = draft.as_ref();
                        let ladder = DraftModelLadder::of(draft, Some(bucket_m))?;
                        match ladder.max_m {
                            Some(m) => layout(draft, m, ladder.decode_rows)?.iter().sum(),
                            None => 0,
                        }
                    }
                    None => 0,
                };
                Ok((bucket_m, own.iter().sum::<u64>() + draft))
            })
            .collect()
    }

    /// The scratch of the KV cap rung each pool runs on at `block_cap` blocks a sequence, its
    /// ladder pruned to `max_m` rows (`None`: every bucket): the target's, and a draft's — a
    /// head's only what the target's scratch grows by to hold it, as its arena.
    fn metal_rung_scratch(
        &self,
        target: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
        max_m: Option<u32>,
        block_cap: usize,
    ) -> ExecutorResult<u64> {
        let pick = |m: &dyn scratchy_target_metal::MetalWeights| {
            Self::metal_pick(m, dev, max_m, block_cap)
        };
        let target_rung = pick(target)?;
        let rows = dev.max_decode_rows;
        let draft_bytes = match &self.draft {
            Some(DraftState::Head { model: head, .. }) => {
                let head_cap = self.head_block_cap(block_cap);
                let guest = Self::metal_pick(head.as_ref(), dev, max_m, head_cap)?;
                target_rung.hosting_scratch_bytes(rows, &guest.guest(rows))
            }
            Some(DraftState::Model { model: draft, .. }) => {
                let draft = draft.as_ref();
                let ladder = DraftModelLadder::of(draft, max_m)?;
                (Self::metal_pick(draft, dev, ladder.max_m, block_cap)?)
                    .scratch_bytes(ladder.decode_rows)
            }
            None => 0,
        };
        Ok(target_rung.scratch_bytes(rows) + draft_bytes)
    }

    /// The bytes the pools' step input sets hold beside the KV cache at `block_cap` blocks a
    /// sequence, their ladders pruned to `max_m` rows (`InputSetLayout::sets_bytes`, a set each of
    /// its role's: a ring slot's for a pool committing its own command buffers, one for a head) —
    /// the target's; its draft's, a head's over the KV its forwards read, a draft model's over its
    /// own at its ladder's rows — and the regions their command buffers stage through, as their
    /// pools hold them: the target's ring slots', each the most a deferred step stages, and a
    /// head's, each the most every forward a step plays onto its target's command buffer stages
    /// ([`Self::onto_plays`]).
    fn metal_input_bytes(
        &self,
        target: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
        max_m: Option<u32>,
        block_cap: usize,
    ) -> ExecutorResult<u64> {
        type Model<'m> = &'m dyn scratchy_target_metal::MetalWeights;
        use scratchy_target_metal::interpreter::metal::{DrafterInputs, HeldBytes, KvGroups};
        use scratchy_target_metal::tape::ids::MaxBlocksPerSeq;
        let bs = self.config.block_size;
        // A KV pool's groups, and its row stride: the KV cap rung it runs on.
        let groups = |m: Model<'_>| {
            KvGroups::from(
                hybrid_kv_layout(m, bs, METAL_KV_ELEM_BYTES).map_or(1, |l| l.num_groups()),
            )
        };
        let stride = |m: Model<'_>, max_m, cap| -> ExecutorResult<MaxBlocksPerSeq> {
            Ok(Self::metal_pick(m, dev, max_m, cap)?.cap)
        };
        let rows = dev.max_decode_rows;
        let (layout, tables) = target.metal_inputs(
            max_m,
            groups(target),
            stride(target, max_m, block_cap)?,
            rows,
        );
        use scratchy_target_metal::interpreter::metal::{onto_staging_bytes, ring_staging_bytes};
        let own = layout.sets_bytes(tables, DrafterInputs::None)
            + ring_staging_bytes(dev.deferred_staging);
        let draft = match &self.draft {
            Some(DraftState::Head { model: head, .. }) => {
                let head = head.as_ref();
                let (kv, cap) = match self.head_reads_target_kv() || self.dflash2.is_some() {
                    true => (target, block_cap),
                    false => (head, self.head_block_cap(block_cap)),
                };
                let drafter = match self.dflash2.is_some() {
                    true => DrafterInputs::Held,
                    false => DrafterInputs::None,
                };
                let (layout, tables) =
                    head.metal_inputs(max_m, groups(kv), stride(kv, max_m, cap)?, rows);
                let onto = layout.onto_staging(tables, drafter, self.onto_plays());
                layout.sets_bytes(tables, drafter) + onto_staging_bytes(onto)
            }
            Some(DraftState::Model { model: draft, .. }) => {
                let draft = draft.as_ref();
                let ladder = DraftModelLadder::of(draft, max_m)?;
                let stride = stride(draft, ladder.max_m, block_cap)?;
                let (layout, tables) =
                    draft.metal_inputs(ladder.max_m, groups(draft), stride, ladder.decode_rows);
                layout.sets_bytes(tables, DrafterInputs::None)
            }
            None => HeldBytes::default(),
        };
        Ok(u64::from(own + draft))
    }

    /// How a step plays its head's forwards onto its target's command buffer: an MTP head's
    /// chained passes, a block drafter's rebuilds, commits and block draft; none without a head.
    fn onto_plays(&self) -> scratchy_target_metal::interpreter::metal::OntoPlays {
        use scratchy_target_metal::interpreter::metal::OntoPlays;
        match (&self.mtp_drafter, &self.dflash2) {
            (_, Some(d)) => OntoPlays::Block {
                drafts: d.drafter.budget.drafts,
                window: d.drafter.window,
                whole_inputs: Dflash2::BLOCK_INPUTS.max(Dflash2::COMMIT_INPUTS),
            },
            (Some(mtp), None) => OntoPlays::Chained {
                drafts: mtp.budget.drafts,
                whole_inputs: ChainLayout::CHAIN_INPUTS.max(ChainLayout::ONE_INPUTS),
            },
            (None, None) => OntoPlays::None,
        }
    }

    /// The most one deferred step stages for its command buffer: its sampler's inputs
    /// (`SamplerArena::deferred_staging`), then its tokens still on the device and — a step behind
    /// a speculative one in flight — its selections' tables and ops ([`BehindLayout`]) at its
    /// head's most drafts `k`, a chain of `k` passes.
    fn deferred_staging(&self) -> scratchy_target_metal::interpreter::metal::StagingBound {
        use scratchy_target_metal::interpreter::metal::StagingBound;
        let sampler =
            (self.sampler_arena.as_ref()).map_or(StagingBound::default(), |a| a.deferred_staging());
        // Then, a dispatch each, the tokens still on the device — one a sequence — and a step
        // behind a speculative one's selections.
        let seqs = self.max_num_seqs_resolved();
        let one = scratchy_target_metal::select_rows::Words::from(1);
        let tokens = (sampler.then(StagingBound::device(std::iter::repeat_n(one, seqs))))
            .then(StagingBound::FLUSH);
        let Some(mtp) = &self.mtp_drafter else {
            return tokens;
        };
        let k = mtp.budget.drafts;
        let behind = self.behind_layout(k, Some(k * (k + 1)));
        tokens.then(StagingBound::select::<{ BehindLayout::DEVICE }>(
            (behind.tables().chain(behind.uniforms()))
                .map(scratchy_target_metal::select_rows::Words::from),
        ))
    }

    /// The tables a step behind a speculative one of `k` drafts stages ([`BehindLayout`]), a chain
    /// of `next` next-pass entries a kept count, or none.
    fn behind_layout(&self, k: usize, next: Option<usize>) -> BehindLayout {
        let BehindShape {
            target_rope,
            head_rope,
            sliding,
        } = self.behind_shape;
        BehindLayout {
            k,
            target_rope,
            head_rope,
            sliding,
            next,
        }
    }

    /// What the loaded models fix of a step behind a speculative one ([`BehindShape`]).
    fn read_behind_shape(&self) -> BehindShape {
        let target = self.model.as_deref();
        let sliding = (target
            .and_then(|t| hybrid_kv_layout(t, self.config.block_size, METAL_KV_ELEM_BYTES)))
        .map_or(0, |l| l.num_groups().saturating_sub(1));
        BehindShape {
            target_rope: RopeRead::of(target),
            head_rope: RopeRead::of(self.draft_model()),
            sliding,
        }
    }

    /// What the target's pool holds for its MTP head (`ArenaShare::Hosts`): the head's arena and
    /// scratch at the bucket cap and KV cap rung its own pool runs on — its KV pool's, or its
    /// target's for a head reading its target's KV. `None` without a head. Handed to the target
    /// model (`MetalWeights::metal_host`) before its pool is built, at its first forward.
    fn metal_head_guest(&self) -> ExecutorResult<Option<GuestArena>> {
        let (Some(head), Some(dev)) = (self.draft_head(), self.gpu_device.as_ref()) else {
            return Ok(None);
        };
        let kv = match self.head_reads_target_kv() || self.dflash2.is_some() {
            true => self.kv_cache.as_ref(),
            false => self.draft_kv_cache.as_ref(),
        };
        let kv = kv.ok_or_else(|| {
            ExecutorError::WorkerInit("MTP head: its KV pool is not initialized".into())
        })?;
        let block_cap = self.head_block_cap(kv.max_blocks_per_seq);
        let rung = Self::metal_pick(head, dev, dev.metal_bucket_max_m, block_cap)?;
        Ok(Some(rung.guest(dev.max_decode_rows)))
    }

    /// The resolved width, floored at 1. Every consumer of the width calls
    /// this — never `self.config.max_num_seqs`, which keeps the REQUEST so
    /// error messages can speak about what the caller asked.
    fn max_num_seqs_resolved(&self) -> usize {
        self.resolved_max_num_seqs.unwrap_or(1).max(1)
    }

    /// The loaded target's Gated-DeltaNet draft lanes ([`gdn_draft_lanes`]), at the resolved
    /// width: what its pool allocates and its budget reserves.
    fn gdn_lanes(
        &self,
        cfg: &scratchy_state_decoder_gdn::layout::GdnRuntimeConfig,
    ) -> Option<DraftLanes> {
        gdn_draft_lanes(self.config.verify_seqs, cfg, self.max_num_seqs_resolved())
    }

    /// The KV cap rung `model`'s pool runs on for a capacity of `block_cap` blocks per sequence,
    /// on this worker's device and workload (`MetalRungs::pick`): `(cap, scratch bytes)`. The cap
    /// is the KV pool's block-table width; the scratch counts in the memory budget.
    fn metal_rung(
        &self,
        model: &dyn scratchy_target_metal::MetalWeights,
        block_cap: usize,
        dev: &scratchy_target_metal::GpuDevice,
    ) -> ExecutorResult<(usize, u64)> {
        let rung = Self::metal_pick(model, dev, dev.metal_bucket_max_m, block_cap)?;
        Ok((
            rung.cap.get() as usize,
            rung.scratch_bytes(dev.max_decode_rows),
        ))
    }

    /// [`Self::metal_rung`]'s pick on `dev`, its buckets those up to `max_m`.
    fn metal_pick(
        model: &dyn scratchy_target_metal::MetalWeights,
        dev: &scratchy_target_metal::GpuDevice,
        max_m: Option<u32>,
        block_cap: usize,
    ) -> ExecutorResult<scratchy_target_metal::interpreter::metal::PickedRung<'static>> {
        let rungs = scratchy_target_metal::interpreter::metal::MetalRungs::of(model.metal_rungs());
        let pick = |r: &scratchy_target_metal::interpreter::metal::MetalRungs| {
            r.pick(&dev.device, max_m, block_cap, dev.kv_addressing)
        };
        rungs
            .and_then(pick)
            .map_err(|e| ExecutorError::WorkerInit(format!("KV cap rung: {e}")))
    }

    /// Bytes per element for the model's KV cache dtype. Metal forces
    /// f16 for both compute and cache, so this is a constant.
    pub fn resolved_dtype_elem_bytes(&self) -> usize {
        self.model_dtype.size_bytes()
    }
}

// Inherent impl block for metal-only helpers that aren't on the
// `Worker` trait — kept separate from the trait impl below so non-
// trait methods don't get implicitly added to `Worker`.
impl MetalWorker {
    /// Spans (rope-on-read): is it SAFE to OR bit 31 into the block_table
    /// / slot_mapping for this run? Only when the loaded model's kernels
    /// mask bit 31 (`W::ROPE_ON_READ`, surfaced via `ScratchyWeights`). A
    /// non-rope-on-read model reads block_table raw, so a stray bit 31
    /// would corrupt the physical block id.
    fn rope_on_read_active(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.rope_on_read())
    }

    /// Whether the loaded draft is a multi-token-prediction head: it reads the target's hidden
    /// states, so it runs after the target, never beside it.
    /// Splash's DFlash2 drafter's runtime pieces: its planner over its `budget`, its cycle's cost
    /// line (its target's verify's and its `model`'s weight bytes), its acceptance kernel
    /// (`kernels`, its bake) and its rings — every layer's keys and values of a sequence's last
    /// window of positions, a slot for each sequence the worker holds — sized from its `config`.
    fn load_dflash2(
        &self,
        (budget, model): (DraftBudget, &dyn scratchy_target_metal::MetalWeights),
        kernels: &scratchy_target_metal::off_tape::OffTapeKernels,
        config: &HfModelConfig,
    ) -> ExecutorResult<Dflash2> {
        let init = |what: &str| ExecutorError::WorkerInit(format!("DFlash2 drafter: {what}"));
        let gpu_device = (self.gpu_device.as_ref()).ok_or_else(|| init("no gpu_device"))?;
        let target = (self.model.as_deref()).ok_or_else(|| init("its target must load first"))?;
        // The weight bytes of a model's forward at the bucket that holds a cycle's verify rows.
        let rows = budget.verify_rows as u32;
        let weight_bytes = |m: &dyn scratchy_target_metal::MetalWeights| {
            let rungs = scratchy_target_metal::interpreter::metal::MetalRungs::of(m.metal_rungs())
                .map_err(|e| init(&format!("its buckets: {e}")))?;
            (rungs.bucket_row(rows))
                .map(|b| b.weight_bytes)
                .map_err(|e| init(&format!("{rows} verify rows: {e}")))
        };
        let cost = scratchy_target_metal::dflash2::VerifyLine::of(
            weight_bytes(target)?,
            weight_bytes(model)?,
        );
        info!(
            "ScratchyWorker(metal): DFlash2 cycle reads {:.2} GiB of weights and {:.3} GiB a verify row",
            cost.fixed, cost.per_row
        );
        let accept =
            scratchy_target_metal::dflash2::DraftAcceptKernel::new(&gpu_device.device, kernels)
                .map_err(|e| init(&format!("acceptance compile: {e:?}")))?
                .ok_or_else(|| init("its bake has no acceptance kernel"))?;
        let copies =
            scratchy_target_metal::dflash2::CycleCopyKernel::new(&gpu_device.device, kernels)
                .map_err(|e| init(&format!("select_rows compile: {e:?}")))?;
        let dflash = config.extra.get("dflash_config");
        // The ONE read of the window (see `dflash2_window`): its tokens size the rings'
        // slots, its bytes the window a snapshot keeps beside the state.
        let window = dflash2_window(config).ok_or_else(|| {
            init("its config names no dflash_config.swa_window_size or hidden_size")
        })?;
        let window_bytes = window.bytes();
        let taps = (dflash.and_then(|d| d.get("target_layer_ids")))
            .and_then(|v| v.as_array())
            .map(|ids| ids.len())
            .ok_or_else(|| init("its config names no dflash_config.target_layer_ids"))?;
        let geometry = (config.num_hidden_layers())
            .zip(config.num_kv_heads())
            .zip(config.head_dim());
        let ((layers, kv_heads), head_dim) =
            geometry.ok_or_else(|| init("its config lacks its layers, KV heads or head dim"))?;
        let slots = self.max_num_seqs_resolved();
        let elem_bytes = size_of::<u16>();
        let slot_bytes = scratchy_target_metal::dflash2::DraftRingPool::slot_bytes(
            kv_heads,
            window.window as usize,
            head_dim,
            elem_bytes,
        );
        let (device, residency) = (&gpu_device.device, gpu_device.allocator.residency());
        let rings = scratchy_target_metal::dflash2::DraftRingPool::new(
            layers,
            slots,
            slot_bytes,
            window_bytes,
            |bytes| Ok(MetalMem::new_pinned(device, residency, bytes)),
        )
        .map_err(|e| init(&format!("rings: {e}")))?;
        residency.commit();
        info!(
            "ScratchyWorker(metal): DFlash2 drafter — {layers} layers' rings of {} positions \
             for {slots} sequences, and their context windows ({} MiB)",
            window.window,
            (2 * layers * slots * slot_bytes + slots * window_bytes) >> 20
        );
        // Every cycle's buffer, at the most lanes a cycle runs: one a sequence holding a ring slot.
        let cycle_layout = scratchy_target_metal::dflash2::CycleLayout::of(
            rings.max_lanes(),
            budget.drafts as u64 + 1,
        );
        let cycle_buffer = residency.pin(scratchy_target_metal::mtl4_dispatch::shared_zeroed(
            device,
            cycle_layout.total as usize,
        ));
        residency.commit();
        let target_kernels =
            scratchy_target_metal::off_tape::OffTapeKernels::of(target.metal_off_tape())
                .map_err(|e| init(&format!("its target's off-tape kernels: {e}")))?;
        let sampling = scratchy_target_metal::dflash2::TargetSamplingKernels::new(
            &gpu_device.device,
            target_kernels,
        )
        .map_err(|e| init(&format!("its target's policy compile: {e:?}")))?
        .ok_or_else(|| init("its target baked no policy for its verify rows"))?;
        Ok(Dflash2 {
            drafter: ::scratchy_serving_engine::spec_decode::BlockDrafter {
                budget,
                max_model_len: self.max_model_len(),
                window: window.window as usize,
            },
            accept,
            copies,
            sampling,
            rings,
            slots: RingSlots::new(slots as u32),
            cycles: vec![None; slots],
            captured_row_bytes: taps * target.hidden_size() as usize * elem_bytes,
            cycle_buffer,
            cycle_layout,
            cost,
            window,
            contexts: HashMap::new(),
            snapshot_windows: None,
        })
    }

    /// The draft's weights, whichever way it drafts ([`DraftState`]).
    fn draft_model(&self) -> Option<&dyn scratchy_target_metal::MetalWeights> {
        (self.draft.as_ref()).map(|d| d.model())
    }

    /// The draft's weights when it is a head of the target ([`DraftState::Head`]).
    fn draft_head(&self) -> Option<&dyn scratchy_target_metal::MetalWeights> {
        match &self.draft {
            Some(DraftState::Head { model, .. }) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Where the draft's int8 KV stages ([`DraftScratch`]): a head whose KV geometry is its
    /// int8 target's stages through the target's scratch, as `build_int8_provision` places it.
    fn draft_scratch(&self) -> DraftScratch {
        let lends = match (self.model.as_deref(), self.draft_head()) {
            (Some(target), Some(head)) => {
                int8_kv(target) && int8_kv(head) && target.kv_row() == head.kv_row()
            }
            _ => false,
        };
        if lends {
            DraftScratch::Target
        } else {
            DraftScratch::Own
        }
    }

    /// Run the vision tower for every MM-bearing request at its first
    /// prefill step and return `(mm_embeds [n_img_tokens, hidden],
    /// embed_patches)`. The `mm` handle is passed
    /// in directly from `self.mm`. `None` when no batched request carries
    /// pixel data this step (text-only / decode steps).
    ///
    /// # Safety
    /// `mm.vision_forward` issues GPU work on `device`; callers must hold
    /// the device for the duration. `pixels`/`placeholders` borrow the
    /// per-request `mm_data` which outlives this call.
    #[cfg(feature = "vision")]
    unsafe fn run_mm_vision_forward_metal(
        mm: &dyn scratchy_target_metal::MultimodalForward,
        mm_data_buffers: &HashMap<RequestId, scratchy_core_common::MultimodalData>,
        prepared: &PreparedInputs,
        device: &mut GpuDevice,
    ) -> Option<(OwnedTensor, Vec<scratchy_target_metal::EmbedPatch>)> {
        let meta = &prepared.attn_meta;
        let mut pixel_inputs: Vec<scratchy_target_metal::PixelInput<'_>> = Vec::new();
        let mut placeholders: Vec<scratchy_target_metal::EmbedPatch> = Vec::new();
        for (i, req) in prepared.req_inputs.iter().enumerate() {
            let Some(mm_data) = mm_data_buffers.get(&req.req_id) else {
                continue;
            };
            // Only run on the first prefill chunk; later steps consume the
            // already-spliced KV cache.
            if meta.tokens_before[i] != 0 {
                continue;
            }
            let batch_offset = meta.query_start_loc[i] as u32;
            for (img, ph) in mm_data.images.iter().zip(mm_data.image_placeholders.iter()) {
                pixel_inputs.push(scratchy_target_metal::PixelInput {
                    pixels: &img.pixels,
                    height: img.height as u32,
                    width: img.width as u32,
                });
                placeholders.push(scratchy_target_metal::EmbedPatch {
                    token_offset: batch_offset + ph.offset as u32,
                    length: ph.length as u32,
                    // Filled by `vision_forward` from per-image grid_thw.
                    grid_t: 0,
                    grid_h_merged: 0,
                    grid_w_merged: 0,
                });
            }
        }
        if pixel_inputs.is_empty() {
            return None;
        }
        let (out, patches) = unsafe {
            mm.vision_forward(
                &pixel_inputs,
                &placeholders,
                scratchy_target_metal::ForwardDeviceHandle::new(device),
            )
        };
        Some((out, patches))
    }

    /// The configured draft's weight store, the architecture its config registers under, and the
    /// config, for a target of architecture `arch` and config `target_config`: a checkpoint of its
    /// own ([`Self::draft_checkpoint`]) or the target's head ([`Self::target_head`]). Built before
    /// the weights set's residency declare starts (`load_model`): a weight file it maps commits to
    /// that set, which waits for a declare in flight.
    fn draft_store(
        &self,
        arch: &str,
        target_config: &HfModelConfig,
        allocator: MetalAllocator,
    ) -> ExecutorResult<(GpuWeights, String, HfModelConfig)> {
        match &self.config.draft {
            Some(Draft::Checkpoint(path)) => self.draft_checkpoint(path, allocator),
            Some(Draft::TargetHead) => self.target_head(arch, target_config, allocator),
            None => Err(ExecutorError::WorkerInit("no draft is configured".into())),
        }
    }

    /// A draft checkpoint of its own ([`Draft::Checkpoint`]): its weight store, the architecture its
    /// config registers under, and the config.
    fn draft_checkpoint(
        &self,
        path: &str,
        allocator: MetalAllocator,
    ) -> ExecutorResult<(GpuWeights, String, HfModelConfig)> {
        let t_resolve = std::time::Instant::now();
        let draft_dir = resolve_model_path(path, &self.config.hub)?;
        info!(
            "ScratchyWorker(metal): resolved draft model dir in {:?} ({})",
            t_resolve.elapsed(),
            draft_dir.display()
        );
        let draft_hf_config = HfModelConfig::from_dir(&draft_dir)
            .map_err(|e| ExecutorError::WorkerInit(format!("draft config parse failed: {e}")))?;
        let draft_arch = draft_hf_config.arch_hint().unwrap_or_default().to_string();
        let t_from_dir = std::time::Instant::now();
        let draft_weights = GpuWeights::from_dir(&draft_dir, allocator)
            .map_err(|e| ExecutorError::WorkerInit(format!("draft weight load failed: {e}")))?;
        info!(
            "ScratchyWorker(metal): draft GpuWeights::from_dir in {:?} ({} tensors)",
            t_from_dir.elapsed(),
            draft_weights.len()
        );
        Ok((draft_weights, draft_arch, draft_hf_config))
    }

    /// The target's compiled multi-token-prediction head ([`Draft::TargetHead`]), which its
    /// checkpoint carries (the server found its tensors before any load; a head published apart
    /// comes as a [`Draft::Checkpoint`]): the tensors under the head's `checkpoint_prefix`, lent
    /// from the target's store under the bare names the head binds (the same mmap: nothing uploads
    /// twice), its config the target's own. A checkpoint whose config names a sidecar file
    /// (`mtp_file`) carries the head there instead — an MLX conversion that strips the head out
    /// of the main shards can still publish it as that file.
    fn target_head(
        &self,
        arch: &str,
        target_config: &HfModelConfig,
        allocator: MetalAllocator,
    ) -> ExecutorResult<(GpuWeights, String, HfModelConfig)> {
        let Some(refs) = self.target_tensor_refs.as_ref() else {
            return Err(ExecutorError::WorkerInit(
                "MTP head: the target must load first (its checkpoint is the head's)".into(),
            ));
        };
        let model = &self.config.model_path;
        // The head a target's checkpoint carries, or a sidecar file of its conversion.
        let head = (scratchy_forward_compiler::heads_of(arch))
            .find(|head| head.checkpoint_prefix.is_some())
            .ok_or_else(|| {
                ExecutorError::WorkerInit(format!(
                    "this build compiled no multi-token-prediction head for {arch} ({model})"
                ))
            })?;
        if let Some(prefix) = head.checkpoint_prefix.filter(|p| refs.holds(p)) {
            let mut weights = GpuWeights::empty(allocator);
            let lent = weights.lend(refs, &[], prefix, "", None).map_err(|e| {
                ExecutorError::WorkerInit(format!("MTP head: lending {prefix}.*: {e}"))
            })?;
            info!(
                "ScratchyWorker(metal): MTP head from the target's checkpoint ({lent} tensors under \
                 {prefix})"
            );
            return Ok((weights, head.arch.to_string(), target_config.clone()));
        }
        // An MLX conversion that strips the head out of the main shards can still publish it as
        // a sidecar file the checkpoint's config names (`mtp_file`, e.g. Nemotron-3 Super
        // OptiQ's `optiq/mtp.safetensors`): its tensors sit under the same `checkpoint_prefix`,
        // so they lend exactly as the in-shard ones do. Each ref carries its own mmap, so the
        // sidecar store can drop here without dangling anything.
        if let Some(file) = target_config.sidecar_file()
            && let Some(prefix) = head.checkpoint_prefix
        {
            let dir = resolve_model_path(model, &self.config.hub)?;
            let path = dir.join(file);
            let sidecar = GpuWeights::from_single_file(&path, allocator.clone()).map_err(|e| {
                ExecutorError::WorkerInit(format!("MTP head sidecar {}: {e}", path.display()))
            })?;
            let sidecar_refs = sidecar.tensor_refs();
            let mut weights = GpuWeights::empty(allocator);
            let lent = weights
                .lend(&sidecar_refs, &[], prefix, "", None)
                .map_err(|e| {
                    ExecutorError::WorkerInit(format!("MTP head: lending {prefix}.*: {e}"))
                })?;
            info!(
                "ScratchyWorker(metal): MTP head from the target's sidecar {file} ({lent} tensors \
                 under {prefix})"
            );
            return Ok((weights, head.arch.to_string(), target_config.clone()));
        }
        Err(ExecutorError::WorkerInit(format!(
            "{model}'s checkpoint holds no tensor under its multi-token-prediction head's \
             prefix ({:?}) and names no sidecar file carrying it",
            head.checkpoint_prefix
        )))
    }

    /// Load the speculative draft model, from its weight store ([`Self::draft_store`]), onto the
    /// same Metal device + allocator + command queue as the target. Called from `load_model` after
    /// the target is fully loaded.
    ///
    /// Skips the metal device setup (reuses `self.gpu_device`), the
    /// argmax kernel compile (per-device, not per-model — `self.argmax_*`
    /// stays target-aligned for batch sizing), and the worker-pool /
    /// SpecializedPipelineCache for the draft is created lazily inside
    /// `scratchy_target_metal::try_load`. Two MetalWeights instances on the
    /// same device → two pipeline caches; that's fine because cache
    /// keys include the library name and each model's synthesized
    /// libraries are derived from its own per-arch macro expansion.
    fn load_draft_model_metal(
        &mut self,
        (mut draft_weights, draft_arch, draft_hf_config): (GpuWeights, String, HfModelConfig),
    ) -> ExecutorResult<()> {
        let gpu_device = self.gpu_device.as_ref().ok_or_else(|| {
            ExecutorError::WorkerInit(
                "gpu_device not initialized — draft load must run after target load".into(),
            )
        })?;
        // A multi-token-prediction head carries no embedding or lm_head: lend it the target's,
        // from the target store's refs, its packed codes as the target's load placed and stored
        // them (no second upload, no second store).
        let mut block_budget = None;
        if let Some(head) = scratchy_forward_compiler::draft_head(&draft_arch) {
            match head.drafting {
                // It drafts over its whole vocabulary until its bake says otherwise (below: a
                // vocabulary suffix).
                scratchy_forward_compiler::HeadDrafting::Chained => {
                    self.mtp_drafter = Some(::scratchy_serving_engine::spec_decode::MtpDrafter {
                        budget: draft_budget(&head),
                        max_model_len: self.max_model_len(),
                        reads_target_kv: head.reads_target_kv,
                        draft_vocab: None,
                    });
                }
                scratchy_forward_compiler::HeadDrafting::Block => {
                    block_budget = Some(draft_budget(&head));
                }
            }
            let (Some(target), Some(refs)) =
                (self.model.as_deref(), self.target_tensor_refs.as_ref())
            else {
                return Err(ExecutorError::WorkerInit(
                    "MTP head: the target must load first (its weight refs lend the head)".into(),
                ));
            };
            let placed = target.metal_lent_codes();
            let borrowed = scratchy_forward_compiler::LentWeight::ALL
                .into_iter()
                .filter_map(|w| head.prefix(w).map(|to| (w, to)));
            for (w, to) in borrowed {
                let from = target.lent_weight_prefix(w).ok_or_else(|| {
                    ExecutorError::WorkerInit(format!("MTP head: the target has no {w:?} to lend"))
                })?;
                let lent = draft_weights
                    .lend(refs, &placed, from, to, head.rows(w))
                    .map_err(|e| {
                        ExecutorError::WorkerInit(format!("MTP head: lending {w:?}: {e}"))
                    })?;
                info!(
                    "ScratchyWorker(metal): MTP head lent the target's {w:?} ({lent} tensors, {from} → {to})"
                );
            }
        }

        let hf_fp = scratchy_forward_compiler::HfFingerprint {
            rope_scaling_type: draft_hf_config
                .extra
                .get("rope_scaling")
                .and_then(|rs| rs.get("rope_type").or_else(|| rs.get("type")))
                .and_then(|v| v.as_str()),
            rope_scaling_hash: draft_hf_config
                .extra
                .get("rope_scaling")
                .map(scratchy_forward_compiler::hash_json_value),
            rope_theta: draft_hf_config.rope_theta,
        };
        let max_model_len = self
            .config
            .max_model_len
            .or(draft_hf_config.max_position_embeddings())
            .unwrap_or(4096);

        let t_try_load = std::time::Instant::now();
        let draft_model = scratchy_target_metal::try_load(
            &mut draft_weights,
            (),
            draft_arch.as_str(),
            1,
            0,
            max_model_len,
            hf_fp,
        )
        .map_err(|e| ExecutorError::WorkerInit(format!("draft try_load: {e}")))?;
        let draft_model = match draft_model {
            scratchy_forward_compiler::ArchLoad::Loaded(m) => m,
            scratchy_forward_compiler::ArchLoad::NoVariantMatched => {
                return Err(ExecutorError::NoVariantMatched(draft_arch.clone()));
            }
            scratchy_forward_compiler::ArchLoad::ArchNotCompiled => {
                return Err(ExecutorError::ArchNotSupported(draft_arch.clone()));
            }
        };

        info!(
            "ScratchyWorker(metal): draft try_load in {:?} ({} via scratchy-forward-compiler, {})",
            t_try_load.elapsed(),
            draft_arch,
            draft_model.arch_name()
        );

        let draft_off_tape =
            scratchy_target_metal::off_tape::OffTapeKernels::of(draft_model.metal_off_tape())
                .map_err(|e| ExecutorError::WorkerInit(format!("draft off-tape kernels: {e}")))?;
        self.draft_argmax_kernels = Some(
            scratchy_target_metal::argmax::ArgmaxKernels::new(&gpu_device.device, draft_off_tape)
                .map_err(|e| ExecutorError::WorkerInit(format!("draft argmax compile: {e:?}")))?,
        );
        self.draft_chain_advance_kernel = Some(
            scratchy_target_metal::chain_advance::ChainAdvanceKernel::new(
                &gpu_device.device,
                draft_off_tape,
            )
            .map_err(|e| {
                ExecutorError::WorkerInit(format!("draft chain_advance compile: {e:?}"))
            })?,
        );
        self.mtp_chain_kernel = scratchy_target_metal::mtp_chain::MtpChainKernel::new(
            &gpu_device.device,
            draft_off_tape,
        )
        .map_err(|e| ExecutorError::WorkerInit(format!("MTP chain compile: {e:?}")))?;
        // A head its expansion baked a vocabulary suffix for drafts over the prefix and, on the
        // steps whose reply is past it, the rest of its target's lm_head.
        self.draft_vocab_suffix = match (&draft_off_tape.vocab_suffix, self.mtp_drafter.as_mut()) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(ExecutorError::WorkerInit(
                    "a vocabulary suffix baked for a model that is no multi-token-prediction head"
                        .into(),
                ));
            }
            (Some(kernels), Some(drafter)) => {
                let (Some(target), Some(refs)) =
                    (self.model.as_deref(), self.target_tensor_refs.as_ref())
                else {
                    return Err(ExecutorError::WorkerInit(
                        "MTP head: its vocabulary suffix reads its target's lm_head".into(),
                    ));
                };
                let suffix =
                    vocab_suffix_draft(gpu_device, target, refs, &mut draft_weights, kernels)
                        .and_then(|draft| {
                            let verify_rows = draft.suffix().verify_rows as usize;
                            match verify_rows == drafter.budget.verify_rows {
                                true => Ok(draft),
                                false => Err(format!(
                                    "baked for {verify_rows} verify rows, drafting {}",
                                    drafter.budget.verify_rows
                                )),
                            }
                        })
                        .map_err(|e| {
                            ExecutorError::WorkerInit(format!("MTP head: vocabulary suffix: {e}"))
                        })?;
                let s = suffix.suffix();
                drafter.draft_vocab = Some(::scratchy_serving_engine::spec_decode::DraftVocab {
                    prefix: s.prefix,
                    window: s.window as usize,
                });
                info!(
                    "ScratchyWorker(metal): MTP head drafts over token ids 0..{} of {}; a step \
                     whose reply is past them drafts over all",
                    s.prefix,
                    s.prefix + s.rows
                );
                Some(suffix)
            }
        };
        // Splash's DFlash2 drafter: its acceptance and its rings, a slot a sequence.
        if let Some(budget) = block_budget {
            let drafter = (budget, &*draft_model);
            self.dflash2 = Some(self.load_dflash2(drafter, draft_off_tape, &draft_hf_config)?);
        }
        // Spec-decode runs the chunked-addressing tape rung: the direct (BPC=0) path has an
        // unresolved interaction with the draft K-step chain on 3B-class+ models (out-of-vocab
        // draft tokens). Every pool picks its rung by this device field — the draft's too, built
        // below from the target's.
        let target_device = (self.gpu_device.as_mut()).ok_or_else(|| {
            ExecutorError::WorkerInit("gpu_device not initialized before the draft".into())
        })?;
        target_device.kv_addressing = scratchy_target_metal::tape::lowered::KvAddressing::Chunked;
        // Phase 8 foundation: a draft model of its own gets a dedicated MTLCommandQueue. Two
        // queues on the same device run concurrently on Apple Silicon; this lets the lockstep
        // prefill overlap the target's verify (separate KV pools → no contention). A
        // multi-token-prediction head reads the target's output, so nothing of it can overlap the
        // target: it runs on the main queue.
        self.draft = Some(DraftState::new(draft_model, target_device)?);
        Ok(())
    }

    /// Whether this step can be committed without waiting for it: its rows
    /// pick their tokens on the GPU from the logits alone, so nothing on the
    /// host needs its tokens before the next step is queued. Penalties (the
    /// token history), grammar, speculative decoding, pooling, multimodal
    /// input, a draft model and live sampler telemetry all do.
    fn deferrable(&self, sched: &SchedulerOutput) -> bool {
        #[cfg(feature = "guided-decoding")]
        let constrained = |req_id: &RequestId| self.grammar_states.contains_key(req_id);
        #[cfg(not(feature = "guided-decoding"))]
        let constrained = |_: &RequestId| false;
        #[cfg(feature = "sampler-telemetry")]
        let telemetry =
            scratchy_core_common::sampler_telemetry::SamplerTelemetry::global().is_enabled();
        #[cfg(not(feature = "sampler-telemetry"))]
        let telemetry = false;
        // A speculative step the engine pipelines: one leading, whose successor reads its outcome
        // on the device, and one behind it, which does. The engine marks only requests that need
        // nothing of the host between steps.
        let pipelined = sched.spec_pipeline.leads || sched.spec_pipeline.behind;
        sched.total_num_scheduled_tokens > 0
            && self.input_batch.num_active() > 0
            && !self.config.is_pooling
            && (pipelined
                || !telemetry
                    && sched.scheduled_spec_decode_tokens.is_empty()
                    // A head runs after the steps it drafts from, so every other step defers; so
                    // does a step whose head only primes KV (`primes_only`) — no chain, nothing
                    // read back.
                    && match self.mtp_drafter {
                        Some(_) => sched.draft_req_ids.is_empty() || sched.primes_only,
                        None => self.draft.is_none(),
                    }
                    && sched.num_scheduled_tokens.keys().all(|req_id| {
                        !self
                            .sampling_params_map
                            .get(req_id)
                            .is_some_and(SamplingParams::reads_history)
                            && !self.mm_data_buffers.contains_key(req_id)
                            && !constrained(req_id)
                    }))
            // A step scoring logprobs reads them back before the next one, and so does a request
            // scoring its prompt's rows (the next step reuses the buffer they land in).
            && !sched.num_scheduled_tokens.keys().any(|req_id| {
                (self.sampling_params_map.get(req_id))
                    .is_some_and(|p| p.logprobs.is_some() || p.prompt_logprobs.is_some())
            })
    }

    /// The step's logprobs, by request index: a request that asked has one a token it emitted
    /// (`sampled_token_ids`), its `logprobs` top tokens each; any other `None`.
    fn read_logprobs(
        &mut self,
        req_ids: &[RequestId],
        sampled_token_ids: &::scratchy_serving_engine::executor::StepTokens,
    ) -> ExecutorResult<Option<Vec<Option<Vec<scratchy_core_common::LogprobsOutput>>>>> {
        use scratchy_core_common::{LogprobsOutput, TokenLogprob};
        let (Some(step), Some(buffer)) = (self.logprobs_step.take(), self.logprobs_buffer.as_ref())
        else {
            return Ok(None);
        };
        let scores = step.layout.read(buffer);
        let mut out: Vec<Option<Vec<LogprobsOutput>>> = vec![None; req_ids.len()];
        let token = |t: &scratchy_target_metal::logprobs::TokenScore| TokenLogprob {
            token_id: t.token,
            logprob: t.logprob,
            rank: t.rank,
        };
        for (&(i, _), score) in step.entries.iter().zip(&scores) {
            // At most the kernel's `TOP` (20, OpenAI's `top_logprobs` maximum): a request asking
            // more gets 20. Refusing it is the API's validation, which no backend runs yet.
            let top = (self.sampling_params_map.get(&req_ids[i]))
                .and_then(|p| p.logprobs)
                .map_or(0, |n| n.max(0) as usize);
            let emitted = &sampled_token_ids[i];
            let tokens = out[i].get_or_insert_with(Vec::new);
            // A verify step scores every row; the request keeps those of the tokens it emitted.
            if tokens.len() < emitted.len() {
                let want = emitted[tokens.len()];
                if score.emitted.token != want {
                    return Err(ExecutorError::WorkerExecution(format!(
                        "logprobs of {}: scored token {}, emitted {want}",
                        req_ids[i], score.emitted.token
                    )));
                }
                tokens.push(LogprobsOutput {
                    sampled: token(&score.emitted),
                    top_logprobs: score.top.iter().take(top).map(token).collect(),
                });
            }
        }
        Ok(Some(out))
    }

    /// ⭐ SCORE A STEP'S PROMPT ROWS, A TILE AT A TIME: each tile of `rows` (their final hidden
    /// states `hidden`, row after row, as the step's forward handed them back) runs the
    /// prompt-scoring bucket's lm_head play — its logits for the tile's rows — and the logprobs
    /// pass at the prompt tokens after them, which land in each scoring request's so far. The tile
    /// is a bucket the model compiles (`PROMPT_SCORING_ROWS`), its logits in the arena the budget
    /// prices; it plays every row, the tile's rows first and stale ones after, of which it scores
    /// the first.
    fn score_prompt_rows(
        &mut self,
        rows: &[PromptRow],
        hidden: &[u8],
        req_ids: &[RequestId],
        block_table_stride: usize,
    ) -> ExecutorResult<()> {
        use ::scratchy_serving_engine::spec_decode::{ForwardArgmaxRequest, KvPoolHandle};
        use scratchy_target_metal::interpreter::metal::PROMPT_SCORING_ROWS;
        if rows.is_empty() {
            return Ok(());
        }
        let row_bytes = hidden.len() / rows.len();
        if row_bytes == 0 || row_bytes * rows.len() != hidden.len() {
            return Err(ExecutorError::WorkerExecution(format!(
                "prompt logprobs: {} bytes of final hidden states for {} rows",
                hidden.len(),
                rows.len()
            )));
        }
        // The tile's inputs as a forward of its rows: none of them reaches the backbone (the
        // play is its lm_head's alone), so no row writes the KV cache.
        let tile = PROMPT_SCORING_ROWS as usize;
        let ids = vec![0u32; tile];
        let positions: Vec<u32> = (0..tile as u32).collect();
        let no_write = vec![u32::MAX; tile];
        let cu = [0u32, tile as u32];
        let used = [tile as u32];
        // One sequence's row of the step's block table, as the KV cap rung reads it: none of it read.
        let table = vec![0u32; block_table_stride.max(1)];
        let every: Vec<u32> = (0..tile as u32).collect();
        let req = ForwardArgmaxRequest {
            input_ids: &ids,
            positions: &positions,
            slot_mapping: &no_write,
            cu_seqlens_q: &cu,
            seqused_k: &used,
            span_ids: None,
            block_table: &table,
            sliding_slot_mappings: &[],
            sliding_block_tables: &[],
            block_table_stride: block_table_stride.max(1),
            max_seqlen_q: tile,
            max_seqlen_k: tile,
            num_tokens: tile,
            sampled_rows: Some(&every),
            target_hidden: None,
        };
        for (n, chunk) in rows.chunks(tile).enumerate() {
            let entries: Vec<PromptEntry> = (chunk.iter().enumerate())
                .map(|(row, r)| PromptEntry {
                    req: r.req,
                    row: row as u32,
                    position: r.position,
                    token: r.token,
                })
                .collect();
            let step = PromptLogprobsStep {
                layout: scratchy_target_metal::logprobs::LogprobsLayout::of(entries.len()),
                entries,
            };
            let from = n * tile * row_bytes;
            let bytes = &hidden[from..from + chunk.len() * row_bytes];
            let then = Then::ScorePrompt {
                step: &step,
                rows: bytes,
            };
            // A prompt-scoring tile runs no passes after it: nothing in its outcome.
            let mut none = HeadOutcome::default();
            self.forward_argmax_then(
                Forward::Target(Some(then)),
                KvPoolHandle::TARGET,
                &req,
                &[],
                &mut none,
            )
            .map_err(|e| ExecutorError::WorkerExecution(format!("prompt logprobs: {e}")))?;
            self.read_prompt_logprobs(req_ids, &step)?;
        }
        // The tiles' logits are no step's to sample.
        self.sampler_logits = None;
        Ok(())
    }

    /// Add a scored tile's prompt logprobs to each scoring request's so far: an entry a prompt
    /// position, the prompt token there and its request's `prompt_logprobs` top tokens.
    fn read_prompt_logprobs(
        &mut self,
        req_ids: &[RequestId],
        step: &PromptLogprobsStep,
    ) -> ExecutorResult<()> {
        use scratchy_core_common::{LogprobsOutput, TokenLogprob};
        let Some(buffer) = self.prompt_logprobs_buffer.as_ref() else {
            return Err(ExecutorError::WorkerExecution(
                "prompt logprobs: no buffer holds a scored tile".into(),
            ));
        };
        let token = |t: &scratchy_target_metal::logprobs::TokenScore| TokenLogprob {
            token_id: t.token,
            logprob: t.logprob,
            rank: t.rank,
        };
        for (e, score) in step.entries.iter().zip(step.layout.read(buffer)) {
            let req_id = req_ids[e.req];
            if score.emitted.token != e.token {
                return Err(ExecutorError::WorkerExecution(format!(
                    "prompt logprobs of {req_id} at {}: scored token {}, prompt {}",
                    e.position, score.emitted.token, e.token
                )));
            }
            // At most the kernel's `TOP`, as `logprobs`.
            let top = (self.sampling_params_map.get(&req_id))
                .and_then(|p| p.prompt_logprobs)
                .map_or(0, |n| n.max(0) as usize);
            let scored = self.prompt_logprobs_acc.entry(req_id).or_default();
            // Position `p`'s entry is the request's `p`-th (position 0 has none): a re-scored
            // position replaces what it had.
            scored.truncate(e.position - 1);
            scored.push(LogprobsOutput {
                sampled: token(&score.emitted),
                top_logprobs: score.top.iter().take(top).map(token).collect(),
            });
        }
        Ok(())
    }

    /// Wait for the oldest step still on the device and append the tokens it
    /// sampled to its requests' histories.
    fn resolve_oldest(&mut self) -> ExecutorResult<()> {
        let step = self.in_flight.pop_front().expect("a step in flight");
        let failed = |e: &dyn std::fmt::Display| {
            ExecutorError::WorkerExecution(format!("deferred forward: {e}"))
        };
        let armed = step.step();
        match &armed.kind {
            ReadKind::Spec(spec) => {
                let (tokens, _) =
                    (spec.read(&armed.done, &armed.argmax)).map_err(|e| failed(&e))?;
                self.input_batch
                    .resolve_rows(spec.req_id, tokens, spec.rows);
                if let Some(alloc) = self.gdn_slot_allocator.as_mut() {
                    alloc.verified(spec.req_id, tokens.len() - 1, spec.rows - 1);
                }
            }
            ReadKind::Plain { lead } => {
                let words = (armed.sampled(lead.as_deref())).map_err(|e| failed(&e))?;
                for &(req_id, row) in step.room().rows.iter() {
                    self.input_batch.resolve(req_id, words[row]);
                }
            }
        }
        Ok(())
    }

    /// The chain buffer a step's head passes lay out in, written with their host tables, and
    /// whether the step is behind a speculative one in flight; `None` without a chain.
    fn lay_out_chain(
        &mut self,
        passes: &::scratchy_serving_engine::spec_decode::HeadPasses,
        behind: bool,
    ) -> ExecutorResult<Option<(ChainLayout, Arc<ChainBuffer>, bool)>> {
        let Some(drafting) = &passes.drafting else {
            return Ok(None);
        };
        let fail = |what: &str| ExecutorError::WorkerExecution(format!("MTP chain: {what}"));
        let device = (self.gpu_device.as_ref()).ok_or_else(|| fail("no device"))?;
        // A head's hidden rows, read and exported, are its target's width.
        let target = (self.model.as_deref()).ok_or_else(|| fail("no target"))?;
        let width = target.hidden_size() as usize;
        let layout = ChainLayout::of(Some(drafting), width, self.behind_shape.head_rope);
        let buffer = free_chain_buffer(
            &mut self.mtp_chain_buffers,
            &device.device,
            device.allocator.residency(),
            layout.bytes,
        );
        layout.write(&drafting.chain, &buffer.0);
        Ok(Some((layout, buffer, behind)))
    }

    /// A step behind the speculative step before it (`spec_tail`), which is still in flight: the
    /// selections that pick, by how many of its `k` drafts that step keeps (`a`), what depends on
    /// it, into `out`, each table written once, in place. The step's one sequence is laid out as if
    /// every draft were kept — its first row's token placeholders, the rest its drafts' — so for
    /// each `a` its rows sit `k - a` positions earlier: their slots, used KV length and rope rows
    /// (or positions), its Gated-DeltaNet start (the checkpoint after row `a`), and its head's
    /// pass 1 inputs and chain tables. Its first token is that step's target token at row `a`,
    /// its drafts that step's.
    fn behind_selections(
        &self,
        positions: &[u32],
        used: &[u32],
        blocks: StepBlocks<'_>,
        passes: Option<&::scratchy_serving_engine::spec_decode::HeadPasses>,
        req_ids: &[RequestId],
        out: &mut scratchy_target_metal::select_rows::Selections,
    ) -> ExecutorResult<()> {
        let StepBlocks {
            full: block_ids,
            full_block_size: block_size,
            sliding,
            sliding_block_size,
        } = blocks;
        use scratchy_target_metal::interpreter::metal::DeviceInputInto as Into;
        use scratchy_target_metal::select_rows::{DeviceSpan, Pick, SelectInto};
        let fail = |what: &str| {
            ExecutorError::WorkerExecution(format!("a step behind a speculative one: {what}"))
        };
        let tail =
            (self.spec_tail.as_ref()).ok_or_else(|| fail("no speculative step before it"))?;
        match req_ids {
            [one] if *one == tail.req_id && used.len() == 1 => {}
            _ => return Err(fail("not the one request the step before it ran")),
        }
        let first = 0usize;
        let k = positions.len() - 1;
        let chain = match (
            &self.pending_chain,
            passes.and_then(|p| p.drafting.as_ref()),
        ) {
            (Some((layout, buffer, _)), Some(drafting)) => Some((layout, buffer, &drafting.chain)),
            _ => None,
        };
        // Its tables' lengths: a chain's next-pass entries are its passes' `[position, slot, used]`.
        let entries = |c: &::scratchy_serving_engine::spec_decode::Chain| {
            c.next.iter().map(Vec::len).sum::<usize>() / 3
        };
        let behind = self.behind_layout(k, chain.map(|(_, _, c)| entries(c)));
        let rows = behind.rows();
        // The selector is how many of its `k` drafts the step before kept: `0..=k`.
        let selector = DeviceSpan::word(&tail.chain.0, tail.accepted_at.into());
        let kept_counts = behind.variants();
        let pick = |stride: usize, len: usize, to: SelectInto, at: usize| Pick {
            stride: stride.into(),
            len: len.into(),
            selector: selector.clone(),
            variants: kept_counts.into(),
            to,
            at: at.into(),
        };
        let slot_in = |group: &[usize], bs: usize, p: u32| -> u32 {
            let p = p as usize;
            (group.get(p / bs)).map_or(u32::MAX, |&b| (b * bs + p % bs) as u32)
        };
        let slot = |p: u32| slot_in(&block_ids[0], block_size, p);
        let slots = |d: u32, w: &mut [u32]| {
            for (w, &p) in w.iter_mut().zip(positions) {
                *w = slot(p - d);
            }
        };
        let useds = |d: u32, w: &mut [u32]| w[0] = used[0] - d;
        let shifted = |lift: u32| {
            move |d: u32, w: &mut [u32]| {
                for (w, &p) in w.iter_mut().zip(positions) {
                    *w = p - d + lift;
                }
            }
        };
        // Rope rows over the window `k` positions before the first row's through its last, each
        // `lift` past: kept count `a` reads `k + 1` rows from row `a`.
        let window_from = |lift: u32| positions[first] - k as u32 + lift;
        let input = SelectInto::Input;
        out.device(
            &tail.argmax.out,
            (tail.first * 4).into(),
            pick(1, 1, input(Into::InputIds), first * 4),
        );
        let drafts = (&*tail.chain.0, tail.drafts_at);
        out.device(
            drafts.0,
            drafts.1.into(),
            pick(0, k, input(Into::InputIds), (first + 1) * 4),
        );
        out.table(
            kept_variants(k, rows, &slots),
            pick(rows, rows, input(Into::SlotMapping), first * 4),
        );
        out.table(
            kept_variants(k, 1, &useds),
            pick(1, 1, input(Into::SeqUsedK), 0),
        );
        // Each sliding KV group's slots (gemma4 SWA), in its own blocks at the sliding block size.
        for (n, group) in sliding.iter().enumerate() {
            let n = u8::try_from(n).map_err(|_| fail("more sliding KV groups than fit a u8"))?;
            let slots = |d: u32, w: &mut [u32]| {
                for (w, &p) in w.iter_mut().zip(positions) {
                    *w = slot_in(&group[0], sliding_block_size, p - d);
                }
            };
            out.table(
                kept_variants(k, rows, &slots),
                pick(rows, rows, input(Into::SlidingSlotMapping(n)), first * 4),
            );
        }
        let (stride, len) = behind.rope(behind.target_rope);
        match behind.target_rope {
            RopeRead::AtPositions => out.table(
                kept_variants(k, rows, &shifted(0)),
                pick(stride, len, input(Into::Positions), first * 4),
            ),
            RopeRead::Rows(table) => out.table(
                rope_window(table, window_from(0), stride),
                pick(stride, len, input(Into::RopeRows), first * stride * 4),
            ),
        }
        if let Some(records) = self.gdn_records.pending() {
            // The step starts from the checkpoint after row `a` of the step before it.
            let code = records.codes()[0] & !0xff;
            let starts = |d: u32, w: &mut [u32]| w[0] = code | (2 + k as u32 - d);
            out.table(
                kept_variants(k, 1, &starts),
                pick(1, 1, input(Into::GdnSteps), 0),
            );
        }
        let Some((layout, buffer, chain)) = chain else {
            return Ok(());
        };
        let to = || SelectInto::Buffer(buffer.0.clone());
        let at = |section: usize| layout.at[section];
        let drafted = pick(0, k, to(), at(ChainLayout::DRAFTED) + first * 4);
        out.device(drafts.0, drafts.1.into(), drafted);
        // A head reading its target's KV writes none, its query one past the row it reads.
        let target_kv = self.head_reads_target_kv();
        let lift = u32::from(target_kv);
        let head_slots = |d: u32, w: &mut [u32]| match target_kv {
            true => w.fill(u32::MAX),
            false => slots(d, w),
        };
        out.table(
            kept_variants(k, rows, &head_slots),
            pick(rows, rows, to(), at(ChainLayout::ONE_SLOTS)),
        );
        out.table(
            kept_variants(k, 1, &useds),
            pick(1, 1, to(), at(ChainLayout::ONE_USED)),
        );
        let (stride, len) = behind.rope(behind.head_rope);
        match behind.head_rope {
            RopeRead::AtPositions => out.table(
                kept_variants(k, rows, &shifted(lift)),
                pick(stride, len, to(), at(ChainLayout::ONE_POSITIONS)),
            ),
            RopeRead::Rows(table) => out.table(
                rope_window(table, window_from(lift), stride),
                pick(stride, len, to(), at(ChainLayout::ONE_ROPE)),
            ),
        }
        let next_slot = |p: u32| if target_kv { u32::MAX } else { slot(p) };
        // The chain's next-pass entries per kept count of this step, the step `k - a` positions
        // earlier: each pass's `[position, slot, used]` (the last pass's zeros stay).
        let entry = |d: u32, e: [u32; 3]| match e {
            [0, 0, 0] => [0; 3],
            [p, _, u] => [p - d, next_slot(p - d), u - d],
        };
        let entries =
            || (chain.next.iter()).flat_map(|pass| pass.as_chunks::<3>().0.iter().copied());
        let next = |d: u32, w: &mut [u32]| {
            for (w, e) in w.as_chunks_mut::<3>().0.iter_mut().zip(entries()) {
                *w = entry(d, e);
            }
        };
        let len = behind.next_words();
        out.table(
            kept_variants(k, len, &next),
            pick(len, len, to(), at(ChainLayout::NEXT)),
        );
        if let RopeRead::Rows(table) = behind.head_rope {
            let row = behind.head_rope.row_words();
            let rope = |d: u32, w: &mut [u32]| {
                for (w, e) in w.chunks_exact_mut(row).zip(entries()) {
                    rope_row(table, entry(d, e)[0], words_as_bytes_mut(w));
                }
            };
            let len = behind.next_rope_words();
            out.table(
                kept_variants(k, len, &rope),
                pick(len, len, to(), at(ChainLayout::ROPE)),
            );
        }
        Ok(())
    }

    /// A step behind a speculative one in flight: each sampled row's uniform, picked on the device
    /// by how many of its `k` drafts that step keeps (`a`), into `out`. An unseeded row's seed
    /// follows its position — the request's tokens before it — which counts that step's as if it
    /// kept every draft, `k - a` more than it does. (A seeded request's draws are its own stream's,
    /// in step order: nothing to pick.)
    fn behind_uniforms(
        &self,
        jobs: &[(usize, u32)],
        req_ids: &[RequestId],
        out: &mut scratchy_target_metal::select_rows::Selections,
    ) -> ExecutorResult<()> {
        use scratchy_target_metal::select_rows::{DeviceSpan, Pick, SelectInto};
        let fail = |what: &str| {
            ExecutorError::WorkerExecution(format!(
                "a sampled step behind a speculative one: {what}"
            ))
        };
        let tail = (self.spec_tail.as_ref()).ok_or_else(|| fail("no step before it"))?;
        let arena = (self.sampler_arena.as_ref()).ok_or_else(|| fail("no sampler"))?;
        let selector = DeviceSpan::word(&tail.chain.0, tail.accepted_at.into());
        for (n, &(i, _)) in jobs.iter().enumerate() {
            let req_id = req_ids[i];
            if self.seeded_rngs.contains_key(&req_id) {
                continue;
            }
            let ahead = jobs[..n].iter().filter(|&&(j, _)| j == i).count();
            let k = (self.input_batch.num_in_flight(req_id).checked_sub(1))
                .ok_or_else(|| fail("nothing of it in flight"))?;
            let laid = self.input_batch.num_generated(req_id) + ahead;
            let (buffer, at) = arena.uniform_slot(n);
            let uniforms = |words: &mut [u32]| {
                for (a, w) in words.iter_mut().enumerate() {
                    let position = (laid - (k - a)) as u32;
                    let seed = scratchy_core_common::fnv_seed(req_id, position);
                    *w = scratchy_core_common::seed_to_uniform(seed).to_bits();
                }
            };
            let pick = Pick {
                stride: 1.into(),
                len: 1.into(),
                selector: selector.clone(),
                // One uniform per kept count `0..=k`.
                variants: (k + 1).into(),
                to: SelectInto::Buffer(buffer.clone()),
                at: at.into(),
            };
            out.table(uniforms, pick);
        }
        Ok(())
    }

    /// A speculative step the engine pipelined, committed without waiting: its one request's rows
    /// in flight, what a step behind it reads ([`SpecTail`]), and its output once its device work is
    /// done — the tokens it keeps and the drafts its head made.
    /// The command buffer a step behind the speculative one before it (`spec_tail`) waits on
    /// before it reads its own: its rows were picked on the device by that one's chain, so if that
    /// one failed, so does it. `None` for a step not behind one. Behind a different request is a
    /// broken pipeline, an error.
    fn lead_of(
        &self,
        behind: bool,
        req_ids: &[RequestId],
    ) -> ExecutorResult<Option<Arc<InFlight>>> {
        match (behind, self.spec_tail.as_ref(), req_ids) {
            (false, _, _) => Ok(None),
            (true, Some(tail), [one]) if tail.req_id == *one => Ok(Some(Arc::clone(&tail.done))),
            (true, tail, ids) => Err(ExecutorError::WorkerExecution(format!(
                "{ids:?}: a step behind a speculative one, but the step before it ran {}",
                tail.map_or_else(|| "none".to_string(), |t| t.req_id.to_string())
            ))),
        }
    }

    fn commit_speculative(
        &mut self,
        // The step's command buffer and the argmax it writes, as `committed` holds them.
        (done, argmax): (InFlight, Arc<ArgmaxSlot>),
        // Its chain, and whether the step is behind the speculative one before it (`spec_tail`).
        (layout, chain, behind): (ChainLayout, Arc<ChainBuffer>, bool),
        req_ids: &[RequestId],
        q_lens: &[usize],
        readbacks: &mut ::scratchy_serving_engine::executor::Readbacks<StepRead>,
        out: &mut ModelRunnerOutput,
    ) -> ExecutorResult<()> {
        let (&[req_id], [rows]) = (req_ids, q_lens) else {
            return Err(ExecutorError::WorkerExecution(format!(
                "a pipelined speculative step of {} requests",
                req_ids.len()
            )));
        };
        let lead = self.lead_of(behind, &[req_id])?;
        let done = Arc::new(done);
        let spec = SpecFlight {
            req_id,
            first: 0,
            rows: *rows,
            k: layout.k,
            chain,
            accepted_at: layout.at[ChainLayout::ACCEPTED],
            drafts_at: layout.at[ChainLayout::DRAFTS],
            lead,
        };
        self.input_batch.commit_in_flight_rows(req_id, *rows, *rows);
        self.spec_tail = Some(SpecTail {
            req_id,
            first: spec.first,
            argmax: Arc::clone(&argmax),
            chain: Arc::clone(&spec.chain),
            accepted_at: spec.accepted_at,
            drafts_at: spec.drafts_at,
            done: Arc::clone(&done),
        });
        let read = readbacks.open(|read| {
            read.rows.clear();
            ArmedRead {
                done,
                argmax,
                kind: ReadKind::Spec(spec),
            }
        });
        self.in_flight.push_back(read.clone());
        out.rearm_readback([req_id], read);
        Ok(())
    }

    /// This step's GDN state records (`GdnSeqSlots::words`, flattened) and step codes, in batch
    /// order, into `gdn_records` ([`GdnSlotAllocator::step_into`]): each sequence's live slot, the snapshot a prefix-cache
    /// hit's scan starts from, and the snapshots its scan stores as it passes their rows — checked
    /// against its chunk and the slots' keys, and mapped before the forward reads them. A row in
    /// a refused step does no snapshot work: its output is dropped.
    fn gdn_step(
        &mut self,
        scheduler_output: &SchedulerOutput,
        prepared: &scratchy_serving_worker::input_batch::PreparedInputs,
    ) -> ExecutorResult<()> {
        let ops = &scheduler_output.recurrent_state;
        let attn = &prepared.attn_meta;
        let snapshots_from = self.gdn_snapshots_from;
        let bad = |what: String| ExecutorError::WorkerExecution(format!("state snapshot: {what}"));
        let cap = self.gdn_snapshot_cap;
        let slot = |op: &StateSnapshotOp| match op.slot < cap {
            true => Ok(GdnSlot::new(snapshots_from + op.slot)),
            false => Err(bad(format!(
                "{} names slot {} of {cap}",
                op.req_id, op.slot
            ))),
        };
        let (rows, saved) = (&mut self.gdn_rows, &mut self.gdn_saved);
        rows.clear();
        saved.clear();
        for (i, (&req_id, input)) in attn.req_ids.iter().zip(&prepared.req_inputs).enumerate() {
            let (before, q_len) = (attn.tokens_before[i] as u32, attn.q_lens[i] as u32);
            let drafts = prepared.drafts(input).len();
            let mut row = GdnRow {
                refused: self.input_batch.refused(req_id),
                ..GdnRow::new(req_id, drafts, before)
            };
            if row.refused {
                rows.push(row);
                continue;
            }
            if let Some(op) = ops.restores.iter().find(|op| op.req_id == req_id) {
                if op.position != before {
                    let at = op.position;
                    return Err(bad(format!(
                        "{req_id} restores {at} but resumes at {before}"
                    )));
                }
                if self.gdn_snapshot_keys.get(op.slot) != Some(&Some(op.key)) {
                    let s = op.slot;
                    return Err(bad(format!(
                        "{req_id} restores slot {s}, saved for another prefix"
                    )));
                }
                row.restore = Some(slot(op)?);
            }
            let saves = ops.saves.iter().filter(|op| op.req_id == req_id);
            for (n, op) in saves.enumerate() {
                let at = op.position;
                let through = (at.checked_sub(before))
                    .filter(|r| *r <= q_len)
                    .and_then(std::num::NonZeroU32::new);
                let Some(rows_through) = through else {
                    return Err(bad(format!(
                        "{req_id} saves {at} from {q_len} rows at {before}"
                    )));
                };
                let Some(save) = row.saves.get_mut(n) else {
                    return Err(bad(format!(
                        "{req_id} saves more than two snapshots in a step"
                    )));
                };
                *save = Some(GdnSave {
                    rows_through,
                    snapshot: slot(op)?,
                });
                saved.push((op.slot, op.key));
            }
            rows.push(row);
        }
        let alloc = (self.gdn_slot_allocator.as_mut()).expect("a recurrent model's allocator");
        let rows = self.gdn_rows.iter().copied();
        (self
            .gdn_records
            .refill(|records| alloc.step_into(rows, records)))
        .map_err(|e| ExecutorError::WorkerExecution(e.to_string()))?;
        for &(s, key) in self.gdn_saved.iter() {
            self.gdn_snapshot_keys[s] = Some(key);
        }
        Ok(())
    }

    /// ⭐ MOVE SNAPSHOTS OUT OF THEIR SLOTS TO THE DISK TIER (`SnapshotDiskOps::spills`), `(slot,
    /// disk, key)`, before the step's memory ops release or rewrite those slots. A spill reads a
    /// ready snapshot, which no step in flight writes: its own step came back before it was ready.
    ///
    /// ⛔ A MOVE THAT FAILS FAILS NO STEP. A spill that fails leaves its disk slot holding nothing,
    /// so a fill from it fails in turn.
    fn spill_snapshots(
        &mut self,
        spills: impl ExactSizeIterator<Item = (usize, usize, u64)>,
    ) -> ExecutorResult<()> {
        if spills.len() == 0 {
            return Ok(());
        }
        let bad = |what: String| ExecutorError::WorkerExecution(format!("snapshot disk: {what}"));
        let t = std::time::Instant::now();
        let (Some(disk), Some(stores), Some(gpu)) = (
            self.gdn_snapshot_disk.as_mut(),
            self.gdn_state_stores.as_ref(),
            self.gpu_device.as_ref(),
        ) else {
            return Err(bad("moves for a worker with no disk tier".into()));
        };
        let (device, residency) = (&*gpu.device, gpu.allocator.residency());
        let windows = (self.dflash2.as_ref()).and_then(|d| d.snapshot_windows.as_ref());
        let mut moved = 0;
        for (slot, d, key) in spills {
            let regions = stores.block_regions(self.gdn_snapshots_from + slot);
            let saved = windows.is_some_and(|w| w.saved.get(slot) == Some(&true));
            let spilled = match self.gdn_snapshot_keys.get(slot) == Some(&Some(key)) {
                true => disk.spill(device, residency, &regions, d, key, saved),
                false => Err("the slot holds another prefix".into()),
            };
            match spilled {
                Ok(()) => moved += 1,
                Err(e) => {
                    tracing::warn!("snapshot disk: slot {slot} out to disk slot {d}: {e}");
                    disk.forget(d);
                }
            }
        }
        info!(
            "ScratchyWorker(metal): {moved} state snapshots out to disk in {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3,
        );
        Ok(())
    }

    /// ⭐ THE SNAPSHOTS THIS STEP READS BACK FROM THE DISK TIER (`SnapshotDiskOps::fills`), `(slot,
    /// disk, key)`, and the steps in flight as it starts. A step that runs tokens (`overlap`) has
    /// each read on a thread of its own while its forward is built; [`Self::finish_fills`] puts
    /// them into their slots once that forward is committed, and their slots hold no prefix until
    /// then.
    fn begin_fills(
        &mut self,
        fills: impl ExactSizeIterator<Item = (usize, usize, u64)>,
        overlap: bool,
    ) -> ExecutorResult<Fills> {
        if fills.len() == 0 {
            return Ok(Fills::default());
        }
        let (Some(disk), Some(gpu)) = (self.gdn_snapshot_disk.as_mut(), self.gpu_device.as_ref())
        else {
            return Err(ExecutorError::WorkerExecution(
                "snapshot disk: moves for a worker with no disk tier".into(),
            ));
        };
        let mut moves = Vec::with_capacity(fills.len());
        for (slot, d, key) in fills {
            self.gdn_snapshot_keys[slot] = None;
            let behind = overlap.then(|| disk.read_behind(&gpu.device, d, key));
            moves.push(Fill {
                slot,
                disk: d,
                key,
                behind,
            });
        }
        Ok(Fills {
            moves,
            ahead: (self.in_flight.iter())
                .map(|s| Arc::clone(&s.step().done))
                .collect(),
        })
    }

    /// ⭐ PUT [`Self::begin_fills`]'S SNAPSHOTS INTO THEIR SLOTS, once the step's forward is
    /// committed and before its output goes back, so the device runs that forward meanwhile: the
    /// request a fill restores runs in a later step, and the step's forward reads no slot a fill
    /// rewrites. A fill rewrites its slot only once the steps that were in flight as the step began
    /// are done, since one of them may still read it. Writes the slots that could not be read back
    /// into `output`.
    ///
    /// ⛔ A FILL THAT FAILS FAILS NO STEP. Its slot is left keyed to nothing, and goes back to the
    /// engine (`ModelRunnerOutput::failed_fills`), which forgets it: the request waiting for it
    /// resumes cold.
    fn finish_fills(&mut self, fills: Fills, output: &mut ModelRunnerOutput) {
        let Fills { moves, ahead } = fills;
        let failed = &mut output.failed_fills;
        let (Some(disk), Some(stores), Some(gpu)) = (
            self.gdn_snapshot_disk.as_mut(),
            self.gdn_state_stores.as_ref(),
            self.gpu_device.as_ref(),
        ) else {
            failed.extend(moves.iter().map(|f| f.slot));
            return;
        };
        let (t, count) = (std::time::Instant::now(), moves.len());
        let mut ahead = Some(&ahead).filter(|a| !a.is_empty());
        let (mut reading, mut waited) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut windows = (self.dflash2.as_mut()).and_then(|d| d.snapshot_windows.as_mut());
        let mut moved = 0;
        for Fill {
            slot,
            disk: d,
            key,
            behind,
        } in moves
        {
            let r = std::time::Instant::now();
            let read = match behind {
                Some(reading) => reading.and_then(|reading| disk.finish_read(reading)),
                None => disk.read(&gpu.device, d, key),
            };
            reading += r.elapsed();
            let restored = read.and_then(|staged| {
                // Read while the steps ahead finish; a step that failed is reported where it is
                // resolved, and done is all a fill needs.
                if let Some(steps) = ahead.take() {
                    let w = std::time::Instant::now();
                    for step in steps {
                        let _ = step.wait();
                    }
                    waited = w.elapsed();
                }
                let regions = stores.block_regions(self.gdn_snapshots_from + slot);
                disk.restore(&gpu.device, gpu.allocator.residency(), &regions, staged)
            });
            let window = windows.as_deref_mut().and_then(|w| w.saved.get_mut(slot));
            match restored {
                Ok(saved) => {
                    if let Some(w) = window {
                        *w = saved;
                    }
                    self.gdn_snapshot_keys[slot] = Some(key);
                    moved += 1;
                }
                Err(e) => {
                    tracing::warn!("snapshot disk: slot {slot} back from disk slot {d}: {e}");
                    if let Some(w) = window {
                        *w = false;
                    }
                    failed.push(slot);
                }
            }
        }
        if count > 0 {
            let total = t.elapsed();
            info!(
                "ScratchyWorker(metal): {moved} state snapshots back from disk in {:.1} ms \
                 ({:.1} ms reading, {:.1} ms for the steps ahead, {:.1} ms copying)",
                total.as_secs_f64() * 1e3,
                reading.as_secs_f64() * 1e3,
                waited.as_secs_f64() * 1e3,
                (total.saturating_sub(reading + waited)).as_secs_f64() * 1e3,
            );
        }
    }

    /// Allocate the draft model's KV pool. Mirrors `initialize_cache`'s
    /// target-pool path: StorageModePrivate buffers pinned into the
    /// allocator's shared residency set so attention reads don't race
    /// the Apple pager.
    /// Reactive KV (2b): map the KV stores through every block the step names before a forward
    /// derefs them — int8's through every group's, the chunked fp16 pool's through the groups it
    /// holds (`max_block`) — mapped, wired and zeroed where they must be by
    /// `SparseStores::grow_to`: on Apple Silicon a GPU read of un-wired device memory does not
    /// raise a recoverable fault, it hangs the command buffer past the watchdog (a reboot).
    fn grow_metal_kv_to_cover(
        &mut self,
        max_block: usize,
        max_full_block: usize,
    ) -> ExecutorResult<()> {
        let (Some(device), Some(mapper)) = (self.gpu_device.as_ref(), self.kv_mapper.as_ref())
        else {
            return Ok(());
        };
        let t_grow = std::time::Instant::now();
        // A grow that failed fails the step: the forward would read what it could not map.
        let refused = |what: &'static str, block: usize| {
            move |e: String| {
                ExecutorError::WorkerExecution(format!("{what} grow to block {block}: {e}"))
            }
        };
        // int8's stores hold every group's blocks (`build_int8_provision`), each as the scheduler
        // numbers its own: mapped through the highest any names (a span block's table entry
        // carries `UNROTATED_BLOCK_BIT`; its ID here does not).
        let registry = device.allocator.sparse_kv.lock();
        let reached = (registry.expect("sparse KV registry"))
            .reach(max_block.max(max_full_block) + 1, mapper);
        if reached.map_err(refused("int8 KV", max_block.max(max_full_block)))? {
            info!(
                "ScratchyWorker(metal): int8 KV mapped through block {} in {:.1} ms",
                max_block.max(max_full_block),
                t_grow.elapsed().as_secs_f64() * 1e3,
            );
        }
        // An int8 model never reads the fp16 KV pool: every layer reads its int8 store and the
        // one-layer fp16 scratch, both provisioned by the RuntimeFactory. The pool stays at its
        // one-chunk seed.
        if self.model.as_ref().is_some_and(|m| int8_kv(m.as_ref())) {
            return Ok(());
        }
        let (Some(kv), Some(stores)) = (self.kv_cache.as_mut(), self.target_kv_stores.as_mut())
        else {
            return Ok(());
        };
        // `grow_to_cover` allocates chunk by chunk, every PHYSICAL TENSOR's K then V
        // in slot order (group-shared: gemma4 has `num_tensors` < `num_layers`), from
        // the chunk after the last one the pool holds whole: views of the stores,
        // mapped first through the chunk it grows to.
        let bpc = scratchy_target_metal::interpreter::metal::BLOCKS_PER_CHUNK as usize;
        let target = kv.growth_target(max_block);
        let through = ((target.min(kv.num_blocks - 1) / bpc + 1) * bpc).min(kv.num_blocks);
        stores
            .grow_to(through, mapper)
            .map_err(refused("KV pool", max_block))?;
        let (n_slots, first) = (kv.num_tensors * 2, kv.allocated_blocks().div_ceil(bpc));
        let alloc_chunk_counter = std::cell::Cell::new(0usize);
        // Returns Ok(n) where n = number of NEW chunks allocated (Ok(0) = the pool
        // already covered it); Err if a chunk's allocation failed, with the pool
        // holding exactly the chunks it held whole before it.
        let grew_result = kv.grow_to_cover(
            target,
            |bytes| {
                let c = alloc_chunk_counter.get();
                alloc_chunk_counter.set(c + 1);
                let (slot, chunk) = (c % n_slots, first + c / n_slots);
                let mem = stores.chunk(slot, chunk * bpc, bytes);
                mem.map_err(|e| anyhow::anyhow!("KV grow slot={slot}: {e}"))
            },
            |m| m.gpu_address(),
        );
        let grew = grew_result.map_err(|e| refused("KV pool", max_block)(e.to_string()))?;
        if grew > 0 {
            info!(
                "ScratchyWorker(metal): KV pool grew {grew} chunks to {} blocks in {:.1} ms",
                kv.allocated_blocks(),
                t_grow.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(())
    }

    /// One live state slot's bytes across every GDN state buffer. `None` without recurrent
    /// state. `load_model` runs the width resolver before `self.model` takes the
    /// loaded target, so the caller hands the just-loaded model in; every later site passes
    /// `None` and the field serves.
    fn recurrent_slot_bytes(
        &self,
        model: Option<&dyn scratchy_target_metal::MetalWeights>,
    ) -> Option<usize> {
        let cfg = model
            .or(self.model.as_deref())
            .and_then(|m| m.recurrent_state())?;
        let dims = cfg.state_dims();
        let bytes = GdnStatePool::<scratchy_target_metal::PoolMem>::reserve_bytes(
            cfg.num_linear_layers(),
            1,
            None,
            dims,
            scratchy_target_metal::gdn_state::GDN_SSM_STATE_DTYPE,
        );
        (bytes > 0).then_some(bytes)
    }

    /// The snapshot pool law's ONE input derivation (the law itself is
    /// `gpu_budget::snapshot_pool_slots`): a snapshot slot's typed bytes, the KV a longest
    /// prompt holds, and the caching mode. `None` without recurrent state.
    ///
    /// `load_model` runs the width resolver before `self.model` takes the target and before a
    /// DFlash2 drafter loads, so the caller hands both in; every later site passes `None`s and
    /// the fields serve.
    fn snapshot_pool_facts(
        &self,
        model: Option<&dyn scratchy_target_metal::MetalWeights>,
        draft_hf_config: Option<&HfModelConfig>,
    ) -> Option<SnapshotPoolFacts> {
        let model = model.or(self.model.as_deref())?;
        let slot = self.recurrent_slot_bytes(Some(model))?;
        let bs = self.config.block_size;
        Some(SnapshotPoolFacts {
            // A snapshot is a slot like any other, without draft lanes; a DFlash2 drafter's
            // context window sits beside the state.
            slot_bytes: slot + self.snapshot_window_bytes(draft_hf_config),
            kv_len_bytes: self.max_model_len().div_ceil(bs.get()) * target_block_bytes(model, bs),
            prefix_caching: self.config.enable_prefix_caching,
        })
    }

    /// A snapshot's DFlash2 context window, in bytes: 0 without a DFlash2 drafter. The drafter
    /// loads after the width resolver, which prices the same window from the same checkpoint
    /// config — hence the parameter.
    fn snapshot_window_bytes(&self, draft_hf_config: Option<&HfModelConfig>) -> usize {
        match (self.dflash2.as_ref(), draft_hf_config) {
            (Some(d), _) => d.window.bytes(),
            (None, Some(c)) => dflash2_window(c).map_or(0, |w| w.bytes()),
            (None, None) => 0,
        }
    }

    /// The MTP head reads its target's KV and has none of its own (Gemma 4's assistant).
    fn head_reads_target_kv(&self) -> bool {
        (self.mtp_drafter.as_ref()).is_some_and(|d| d.reads_target_kv)
    }

    /// The draft model keeps a paged KV pool of its own: neither an MTP head reading its target's
    /// KV nor a block drafter, whose rings are its KV.
    fn draft_keeps_kv(&self) -> bool {
        !self.head_reads_target_kv() && self.dflash2.is_none()
    }

    /// The blocks a sequence the head's tape rung must hold for a KV pool of `block_cap`: none for
    /// a block drafter, which reads no paged KV (its one rung is its ladder's floor).
    fn head_block_cap(&self, block_cap: usize) -> usize {
        match self.dflash2 {
            Some(_) => 0,
            None => block_cap,
        }
    }

    fn initialize_draft_cache_metal(&mut self, num_gpu_blocks: usize) -> ExecutorResult<()> {
        // A head reading its target's KV has no pool: its forwards run on the target's.
        if !self.draft_keeps_kv() {
            return Ok(());
        }
        let draft = self.draft.as_ref().ok_or_else(|| {
            ExecutorError::WorkerInit(
                "initialize_draft_cache_metal called before the draft load".into(),
            )
        })?;
        let model = draft.model();
        // The lockstep proposer needs a
        // 1:1 mirror — every target block has a sibling draft block at the
        // same index. `determine_available_memory` already carved off
        // `draft / (target + draft)` of the KV budget for us, so the
        // engine's `num_gpu_blocks` is the post-split target count and
        // the draft can mirror it exactly.
        let draft_blocks = num_gpu_blocks;
        // The draft pool's block-table width: the draft model's KV cap rung for the target's
        // max_model_len, capped at the draft block count.
        let target_dev = self
            .gpu_device
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerInit("gpu_device not initialized".into()))?;
        // Picked on the device its pool runs on, at its cap: a head's, its target's; a draft
        // model's, its own ([`DraftState`]).
        let draft_dev = match draft {
            DraftState::Head { .. } => target_dev,
            DraftState::Model { device, .. } => &**device,
        };
        let max_m = draft_dev.metal_bucket_max_m;
        let draft_rung =
            Self::metal_pick(model, draft_dev, max_m, self.kv_block_cap(draft_blocks))?;
        let draft_block_cap = draft_rung.cap.get() as usize;

        let cache_dtype = match model.metal_dtype() {
            scratchy_target_metal::interpreter::metal::MetalDtype::Bf16 => GpuDType::BF16,
            scratchy_target_metal::interpreter::metal::MetalDtype::F16 => GpuDType::F16,
        };

        let mtl_device = draft_dev.device.clone();
        let residency = draft_dev.allocator.residency().clone();

        let t_pool = std::time::Instant::now();
        let blocks_per_chunk = scratchy_target_metal::interpreter::metal::BLOCKS_PER_CHUNK as usize;
        let num_layers_draft = model.num_hidden_layers() as usize;
        // One tensor per layer that holds KV ([`kv_pool_tensors`]; the draft
        // pool has no group sharing).
        let (num_tensors_draft, layer_to_tensor_draft) = kv_pool_tensors(model, None);
        let num_chunks_total_draft = draft_blocks.div_ceil(blocks_per_chunk);
        let block_draft = store_block(model, self.config.block_size.get());

        // A int8 draft's dense rows are never read (its KV binds the int8 scratch), so
        // its pool is a one-chunk seed, as the target's (`initialize_cache`).
        let draft_chunks = if int8_kv(model) {
            1
        } else {
            num_chunks_total_draft
        };
        let kv_mapper = self.kv_mapper.clone().ok_or_else(|| {
            ExecutorError::WorkerInit("draft KV pool before the target's KvMapper".into())
        })?;
        let layout: Vec<(usize, bool)> = (0..num_tensors_draft)
            .flat_map(|_| [block_draft.k, block_draft.v])
            .map(|elems| (elems * METAL_KV_ELEM_BYTES, false))
            .collect();
        let seeded = (draft_chunks * blocks_per_chunk).min(draft_blocks);
        let draft_stores = scratchy_target_metal::sparse_kv::SparseStores::new(
            &mtl_device,
            &residency,
            draft_blocks,
            blocks_per_chunk,
            &layout,
        )
        .and_then(|mut s| s.grow_to(seeded, &kv_mapper).map(|_| s))
        .map_err(|e| ExecutorError::WorkerInit(format!("draft KV stores: {e}")))?;
        info!(
            "ScratchyWorker(metal): draft KV layer buffers — {} buffers",
            layout.len()
        );

        let pool = unsafe {
            // Tensor-major iteration: outer for tensor, inner for chunk.
            // Draft uses `initial_chunks = draft_chunks` (eager: the
            // spec-decode draft forward path has no growth hook). The slot
            // formula `(c / (2 * chunks_per_layer)) * 2 + c % 2` matches
            // the call sequence L0_K_c0, L0_V_c0, L0_K_c1, L0_V_c1, ...
            let alloc_chunk_counter = std::cell::Cell::new(0usize);
            let chunks_per_layer = draft_chunks;
            KvCachePool::new_chunked(
                num_layers_draft,
                draft_blocks,
                self.config.block_size.get(),
                block_draft,
                draft_block_cap,
                // Draft pool stays uniform (matching the uniform
                // store sizing above): spec-decode is not
                // enabled for hybrid-attention-geometry arches (Gemma4).
                None,
                // One physical tensor per KV layer (no group sharing on draft).
                layer_to_tensor_draft,
                cache_dtype,
                blocks_per_chunk,
                draft_chunks,
                |bytes| {
                    let c = alloc_chunk_counter.get();
                    alloc_chunk_counter.set(c + 1);
                    let kv = c % 2;
                    let tensor = c / (2 * chunks_per_layer);
                    let (slot, chunk) = (tensor * 2 + kv, (c / 2) % chunks_per_layer);
                    let mem = draft_stores.chunk(slot, chunk * blocks_per_chunk, bytes);
                    mem.map_err(|e| anyhow::anyhow!("draft KV chunk slot={slot}: {e}"))
                },
                |bytes| Ok(MetalMem::new_pinned(&mtl_device, &residency, bytes)),
            )
        }
        .map_err(|e| ExecutorError::WorkerInit(format!("draft KvCachePool: {e}")))?;
        self.draft_kv_stores = Some(draft_stores);
        pool.fill_chunk_tables(|m| m.gpu_address());
        info!(
            "ScratchyWorker(metal): draft KV pool ready in {:?} ({} layers × {} blocks × {} tokens, \
             {} blocks/chunk, 1:1 mirror of target's {} blocks)",
            t_pool.elapsed(),
            model.num_hidden_layers(),
            draft_blocks,
            self.config.block_size.get(),
            blocks_per_chunk,
            num_gpu_blocks,
        );
        self.draft_kv_cache = Some(pool);
        Ok(())
    }

    /// Run the on-GPU token sampler for a set of non-greedy decode rows and
    /// return one sampled token per job (in job order).
    ///
    /// `jobs[j] = (result_index, logits_row)`: `logits_row` is the request's
    /// sample position in the logits buffer captured this step by
    /// `forward_argmax_blocking` (one of its sampled rows); `result_index` is the
    /// caller's slot in `sampled_token_ids` (used only by the caller). `req_ids`
    /// is the full per-batch request-id list (indexed by `result_index`).
    ///
    /// Pipeline: gather each row's logits
    /// (f16/bf16) into a compact f32 scratch, apply repetition / frequency /
    /// presence penalties (only when a row needs them), then top-k/top-p/min-p
    /// sample. All three stages ride ONE MTL4 command buffer with dispatch→
    /// dispatch barriers between the dependent kernels; one host wait at commit.
    fn prepare_gpu_sampler(
        &mut self,
        jobs: &[(usize, u32)],
        req_ids: &[RequestId],
    ) -> ExecutorResult<scratchy_target_metal::sampling::PendingSampler> {
        // `vocab` is the lm_head logits width (== METAL_VOCAB_SIZE == config
        // vocab_size). Take it from the model so the sampler params assemble
        // BEFORE this step's forward; the logits BUFFER itself is bound later,
        // in the forward's followup (it's the forward's own output).
        let vocab = {
            let model = self.model.as_deref().ok_or_else(|| {
                ExecutorError::WorkerExecution("gpu sampler: model not loaded".into())
            })?;
            model.vocab_size() as u32
        };
        let arena = self
            .sampler_arena
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerExecution("gpu sampler: arena not built".into()))?;

        // Assemble this step's sampler inputs (metal's layout) and hand them to the metal
        // sampler. The per-request seed inside comes from the shared
        // `scratchy_core_common::fnv_seed`; the format-assembly + all MTL4 detail live in
        // `scratchy_target_metal`. A step the host does not wait for reads no history
        // (`Self::deferrable`): its rows' policy alone, written on the device.
        let (input_batch, njobs) = (&self.input_batch, jobs.len() as u32);
        let generated = |id| input_batch.num_generated(id);
        match self.deferral.as_deref_mut() {
            Some((deferral, _)) => {
                let rows = scratchy_target_metal::sampling::gather_row_policy(
                    jobs,
                    req_ids,
                    &self.sampling_params_map,
                    &mut self.seeded_rngs,
                    generated,
                );
                let (pending, params) = arena.defer_step(rows);
                deferral.params = Some(params);
                Ok(pending)
            }
            None => {
                let params = scratchy_target_metal::sampling::gather_gpu_sample_params(
                    jobs,
                    req_ids,
                    &self.sampling_params_map,
                    &mut self.seeded_rngs,
                    |id| input_batch.history(id),
                    generated,
                    vocab,
                );
                Ok(arena.prepare_step(params, njobs))
            }
        }
    }
}

/// Phase 6 K-step chain dispatch — the actual work of
/// `MetalWorker::forward_chain_k` extracted into a free fn so the
/// Phase 9 speculative path (worker's lockstep thread, parallel to
/// target verify) can call it too without `&self` access. Caller
/// supplies the model + KV cache + GpuDevice + kernel refs.
///
/// Writes the K steps' argmax and the chain's constants into its device's
/// scratch ([`ChainScratch`](scratchy_target_metal::chain_advance::ChainScratch)),
/// then drives K forwards on one MTL4 CB via
/// `model.metal_chain_with_encoder`. After CB completion, host-reads
/// the K steps' argmax and returns iter-major `[k][num_reqs]`
/// argmax IDs.
fn metal_chain_dispatch(
    model_ref: &dyn scratchy_target_metal::RingForwards,
    kv_cache_ref: &KvCachePool,
    device_mut: &mut GpuDevice,
    (argmax_kernels, chain_kernel): (
        &mut scratchy_target_metal::argmax::ArgmaxKernels,
        &mut scratchy_target_metal::chain_advance::ChainAdvanceKernel,
    ),
    req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>,
    k: usize,
    sampled: &mut ::scratchy_serving_engine::spec_decode::SampledRows,
) -> Result<Vec<Vec<u32>>, String> {
    use ::objc2_metal::MTLBuffer;

    let Some(steps) = std::num::NonZeroUsize::new(k) else {
        return Ok(Vec::new());
    };
    let num_reqs = req.cu_seqlens_q.len().saturating_sub(1);
    if num_reqs == 0 || num_reqs != req.num_tokens {
        return Err(format!(
            "metal_chain_dispatch: K-step decode requires num_tokens == num_reqs \
             (got num_tokens={}, num_reqs={})",
            req.num_tokens, num_reqs
        ));
    }

    // ── 2. The chain's argmax outputs and constants: its device's scratch ──
    // A `u32` a row for each of the K steps (step `i` at `i * rows`), and the constants the
    // kernels read; made by the device's first chain, replaced only by a chain that needs more.
    let rows = req.num_tokens.max(1);
    let row_bytes = (rows * size_of::<u32>()) as u64;
    let residency = device_mut.allocator.residency().clone();
    let scratch = scratchy_target_metal::chain_advance::ChainScratch::reserve(
        &mut device_mut.chain,
        &device_mut.device,
        &residency,
        steps,
        NumTokens::from(rows as u32),
    );
    let (out_buf, consts_buf) = ((*scratch.out).clone(), (*scratch.consts).clone());

    // ── 3. Pack constants ───────────────────────────────────────
    // SAFETY: the chain before this one is done (a chain is one blocking command buffer), so no
    // command buffer reads the constants while the host writes them.
    unsafe {
        let p = consts_buf.contents().as_ptr() as *mut u32;
        *p.add(0) = req.num_tokens as u32;
        *p.add(1) = req.block_table_stride as u32;
    }

    // ── 6. ForwardCtx ───────────────────────────────────────────
    // Draft K-step chain: every forward step decodes 1 token per seq
    // (num_tokens == num_reqs), so it samples every row: its default
    // sampled rows (each sequence's last) are all of them, and the lm_head
    // runs over every row with no slice to gate.
    // Draft K-step chain is single-group (no SWA ring) — no sliding groups.
    // Its iter-0 inputs are the request's host slices, one position a token.
    (sampled.refill_last_rows(req.cu_seqlens_q)).map_err(|e| e.to_string())?;
    let ctx = scratchy_target_metal::ForwardCtx {
        step: scratchy_target_metal::StepInputs::Tokens(scratchy_target_metal::StepTokens {
            num_tokens: NumTokens(req.num_tokens as u32),
            input_ids: req.input_ids,
            positions: scratchy_target_metal::Positions::Flat(req.positions),
            cu_seqlens_q: req.cu_seqlens_q,
            kv: scratchy_target_metal::KvSlots {
                slot_mapping: req.slot_mapping,
                seqused_k: req.seqused_k,
                block_table: req.block_table,
                // This path (non-paged / draft warmup) has no sliding groups.
                sliding_slot_mappings: &[],
                sliding_block_tables: &[],
            },
        }),
        span_ids: None,
        max_seqlen_q: req.max_seqlen_q,
        max_seqlen_k: req.max_seqlen_k,
        kv_cache: kv_cache_ref,
        // Text-only forward — no vision splice / encoder inputs.
        mm_embeds: None,
        embed_patches: &[],
        vision_rope_cos: None,
        vision_rope_sin: None,
        vision_rope_freqs: None,
        pixels: None,
        pos_embeds: None,
        target_hidden: None,
        hidden_out: None,
        vision_cu_seqlens_window: None,
        vision_max_seqlen_full: None,
        vision_max_seqlen_window: None,
        vision_window_index: None,
        vision_reverse_indices: None,
        vision_position_ids: None,
        recurrent_state: None,
        recurrent_state_indices: None,
        recurrent_is_fresh: None,
        draft_ring: None,
        draft: None,
        sampled_rows: sampled.rows(),
        device_inputs: &[],
        deferred: None,
        reads: Reads::Outputs,
        backbone_rows: None,
    };

    let out_buf_for_closure = out_buf.clone();
    let consts_buf_for_closure = consts_buf.clone();

    let num_reqs_u32 = num_reqs as u32;
    let k_usize = k;

    let body: scratchy_target_metal::model::MetalChainBody<'_> =
        Box::new(move |handle, runtime, enc| -> Result<(), FollowupError> {
            // `MetalChainBody` hands the step input set iter 0's inputs were written into through
            // the neutral `MetalRuntimeHandle` (the compiler's chain-body type names no
            // metal-target struct); recover the concrete metal `InputSet` the closure reads buffer
            // addresses off.
            let runtime: &scratchy_target_metal::interpreter::metal::InputSet =
                unsafe { runtime.as_ref() };

            let logits_buf = handle.logits_buf();
            let logits_addr = logits_buf.gpuAddress();
            let consts_addr = consts_buf_for_closure.gpuAddress();
            let next_in_addr = runtime.input_ids.buffer().gpuAddress();
            let chain_bindings = [
                runtime.positions.buffer().gpuAddress(),
                // Spec-9 chain is single-group → KV-cache group 0.
                runtime.slot_mappings[0].buffer().gpuAddress(),
                runtime.seq_used_k.buffer().gpuAddress(),
                runtime.block_tables[0].buffer().gpuAddress(),
                consts_addr + 4,
                consts_addr,
            ];

            for iter in 0..k_usize {
                // A K-step decode samples each sequence's one row.
                let sampled = ::scratchy_target_metal::model::SampledRowCount(num_reqs_u32);
                handle.run_forward_step(enc, num_reqs_u32, sampled)?;

                let out_addr = out_buf_for_closure.gpuAddress() + iter as u64 * row_bytes;
                scratchy_target_metal::argmax::encode_argmax_dual_write_into_mtl4(
                    argmax_kernels,
                    enc,
                    &[logits_addr, out_addr, consts_addr, next_in_addr],
                    num_reqs_u32,
                )
                .map_err(|e| format!("encode argmax_dual_write: {e:?}"))?;

                if iter + 1 < k_usize {
                    scratchy_target_metal::chain_advance::encode_chain_advance_into_mtl4(
                        chain_kernel,
                        enc,
                        &chain_bindings,
                        num_reqs_u32,
                    )
                    .map_err(|e| format!("encode chain_advance: {e:?}"))?;
                }
            }
            Ok(())
        });

    unsafe {
        model_ref.metal_chain_with_encoder(
            scratchy_target_metal::ForwardCtxHandle::new(&ctx),
            scratchy_target_metal::ForwardDeviceHandle::new(device_mut),
            NumTokens::from(req.num_tokens as u32),
            body,
        )
    }
    .map_err(|e| e.to_string())?;

    // SAFETY: the chain's command buffer, which wrote the K steps' rows, is done.
    let all: &[u32] =
        unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const u32, k * rows) };
    Ok(all
        .chunks(rows)
        .map(|step| step[..num_reqs.max(1)].to_vec())
        .collect())
}

impl ::scratchy_serving_engine::spec_decode::SpecDecodeBackend for MetalWorker {
    fn forward_argmax_blocking(
        &mut self,
        model: ::scratchy_serving_engine::spec_decode::ModelHandle,
        kv_pool: ::scratchy_serving_engine::spec_decode::KvPoolHandle,
        req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>,
    ) -> Result<Vec<u32>, ::scratchy_serving_engine::spec_decode::BackendError> {
        self.forward_argmax_hidden_blocking(model, kv_pool, req, &[])
            .map(|(argmax, _)| argmax)
    }

    fn forward_argmax_hidden_blocking(
        &mut self,
        model: ::scratchy_serving_engine::spec_decode::ModelHandle,
        kv_pool: ::scratchy_serving_engine::spec_decode::KvPoolHandle,
        req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>,
        hidden_rows: &[u32],
    ) -> Result<(Vec<u32>, Vec<u8>), ::scratchy_serving_engine::spec_decode::BackendError> {
        use ::scratchy_serving_engine::spec_decode::{BackendError, ModelHandle};
        let forward = match model {
            ModelHandle::TARGET => Forward::Target(None),
            ModelHandle(1) => Forward::Draft,
            _ => return Err(BackendError::UnknownHandle("ModelHandle")),
        };
        // Neither forward runs passes after it: nothing in its outcome.
        let out = self.forward_argmax_then(
            forward,
            kv_pool,
            req,
            hidden_rows,
            &mut HeadOutcome::default(),
        )?;
        Ok((out.tokens().to_vec(), out.hidden))
    }

    /// Phase 6: K-step draft chain in ONE MTL4 command buffer. Forward,
    /// argmax_dual_write, and chain_advance (advances positions /
    /// slot_mapping / seqused_k in-place on the GPU between iters)
    /// for K iters share one CB, one commit, and one host wait. Per
    /// iter we spend ~kernel-time only — no host roundtrip, no per-
    /// iter allocator reset.
    ///
    /// Thin wrapper that resolves handles → refs and delegates to the
    /// free [`metal_chain_dispatch`] helper. The free fn is shared
    /// with the Phase 9 speculative path (worker's lockstep thread),
    /// which can't borrow `&self` while the main thread is mid-
    /// `forward_argmax_blocking` for target verify.
    fn forward_chain_k(
        &mut self,
        model: ::scratchy_serving_engine::spec_decode::ModelHandle,
        kv_pool: ::scratchy_serving_engine::spec_decode::KvPoolHandle,
        req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>,
        _block_size: ::scratchy_core_common::KvBlockTokens,
        k: usize,
    ) -> Result<Vec<Vec<u32>>, ::scratchy_serving_engine::spec_decode::BackendError> {
        use ::scratchy_serving_engine::spec_decode::{BackendError, KvPoolHandle, ModelHandle};

        if k == 0 {
            return Ok(Vec::new());
        }

        // Resolve the model, the device it runs on and its KV pool (handle 1 = draft, 0 =
        // target). Phase 8 routing: a draft chain runs on the draft model's own device, on its own
        // queue ([`DraftState::Model`]), so target verify and draft chain stay disjoint. A head
        // drafts on its target's command buffer, never as a chain of its own.
        let (model_ref, device_mut): (&dyn scratchy_target_metal::RingForwards, &mut GpuDevice) =
            match model {
                ModelHandle::TARGET => (
                    (self.model.as_ref())
                        .ok_or_else(|| BackendError::Backend("target model not loaded".into()))?
                        .forwards(),
                    (self.gpu_device.as_mut()).ok_or_else(|| {
                        BackendError::Backend("gpu_device not initialized".into())
                    })?,
                ),
                ModelHandle(1) => match &mut self.draft {
                    Some(DraftState::Model { model, device }) => (model.forwards(), &mut **device),
                    _ => return Err(BackendError::UnknownHandle("ModelHandle: no draft model")),
                },
                _ => return Err(BackendError::UnknownHandle("ModelHandle")),
            };
        let kv_cache_ref: &KvCachePool =
            match kv_pool {
                KvPoolHandle::TARGET => self.kv_cache.as_ref().ok_or_else(|| {
                    BackendError::Backend("target kv_cache not initialized".into())
                })?,
                KvPoolHandle(1) => self.draft_kv_cache.as_ref().ok_or_else(|| {
                    BackendError::Backend("draft kv_cache not initialized".into())
                })?,
                _ => return Err(BackendError::UnknownHandle("KvPoolHandle")),
            };

        let argmax_kernels = match model {
            ModelHandle::TARGET => &mut self.argmax_kernels,
            _ => &mut self.draft_argmax_kernels,
        }
        .as_mut()
        .ok_or_else(|| BackendError::Backend("argmax_kernels not built".into()))?;
        let chain_kernel = match model {
            ModelHandle::TARGET => &mut self.chain_advance_kernel,
            _ => &mut self.draft_chain_advance_kernel,
        }
        .as_mut()
        .ok_or_else(|| BackendError::Backend("chain_advance_kernel not built".into()))?;

        metal_chain_dispatch(
            model_ref,
            kv_cache_ref,
            device_mut,
            (argmax_kernels, chain_kernel),
            req,
            k,
            &mut self.forward_sampled,
        )
        .map_err(BackendError::Backend)
    }

    // (legacy body folded into the free fn `metal_chain_dispatch` below)

    fn load_secondary_model(
        &mut self,
        _path: &::std::path::Path,
        _dtype: Option<&str>,
    ) -> Result<
        ::scratchy_serving_engine::spec_decode::ModelHandle,
        ::scratchy_serving_engine::spec_decode::BackendError,
    > {
        // Thin wrapper: delegate to the existing helper which pulls
        // path + dtype from `self.config`. Phase 5.4 will tighten this
        // when `DraftModelProposer` takes ownership of the lifecycle and
        // pushes the path/dtype through the trait surface directly.
        let (Some(arch), Some(target_config), Some(gpu_device)) = (
            self.resolved_architecture.as_deref(),
            self.hf_config.as_ref(),
            self.gpu_device.as_ref(),
        ) else {
            return Err(
                ::scratchy_serving_engine::spec_decode::BackendError::Backend(
                    "the target must load before its draft".into(),
                ),
            );
        };
        let backend = |e: ExecutorError| {
            ::scratchy_serving_engine::spec_decode::BackendError::Backend(e.to_string())
        };
        let store = (self.draft_store(arch, target_config, (*gpu_device.allocator).clone()))
            .map_err(backend)?;
        self.load_draft_model_metal(store).map_err(backend)?;
        Ok(::scratchy_serving_engine::spec_decode::ModelHandle(1))
    }

    fn allocate_kv_pool(
        &mut self,
        model: ::scratchy_serving_engine::spec_decode::ModelHandle,
        num_blocks: usize,
    ) -> Result<
        ::scratchy_serving_engine::spec_decode::KvPoolHandle,
        ::scratchy_serving_engine::spec_decode::BackendError,
    > {
        if model != ::scratchy_serving_engine::spec_decode::ModelHandle(1) {
            return Err(
                ::scratchy_serving_engine::spec_decode::BackendError::UnknownHandle(
                    "ModelHandle (only the draft handle 1 supports allocate_kv_pool today)",
                ),
            );
        }
        self.initialize_draft_cache_metal(num_blocks).map_err(|e| {
            ::scratchy_serving_engine::spec_decode::BackendError::Backend(e.to_string())
        })?;
        Ok(::scratchy_serving_engine::spec_decode::KvPoolHandle(1))
    }

    fn kv_per_block_bytes(
        &self,
        model: ::scratchy_serving_engine::spec_decode::ModelHandle,
    ) -> Result<usize, ::scratchy_serving_engine::spec_decode::BackendError> {
        let model_ref: &dyn scratchy_target_metal::MetalWeights = match model {
            ::scratchy_serving_engine::spec_decode::ModelHandle::TARGET => {
                self.model.as_deref().ok_or_else(|| {
                    ::scratchy_serving_engine::spec_decode::BackendError::Backend(
                        "target model not loaded".into(),
                    )
                })?
            }
            ::scratchy_serving_engine::spec_decode::ModelHandle(1) => {
                self.draft_model().ok_or_else(|| {
                    ::scratchy_serving_engine::spec_decode::BackendError::Backend(
                        "draft model not loaded".into(),
                    )
                })?
            }
            _ => {
                return Err(
                    ::scratchy_serving_engine::spec_decode::BackendError::UnknownHandle(
                        "ModelHandle",
                    ),
                );
            }
        };
        Ok(kv_per_block_bytes(model_ref, self.config.block_size.get()))
    }
}

impl MetalWorker {
    /// The forward behind `SpecDecodeBackend::forward_argmax_blocking`; `hidden_rows` empty copies
    /// no hidden rows out. `then`: an MTP head's passes over the step, run in this forward's
    /// command buffer after it, and what they left into `outcome` — the drafts they picked, `k` a
    /// drafting sequence (none without a chain).
    fn forward_argmax_then(
        &mut self,
        forward: Forward<'_>,
        kv_pool: ::scratchy_serving_engine::spec_decode::KvPoolHandle,
        req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>,
        hidden_rows: &[u32],
        outcome: &mut HeadOutcome,
    ) -> Result<Forwarded, ::scratchy_serving_engine::spec_decode::BackendError> {
        use ::scratchy_serving_engine::spec_decode::{BackendError, KvPoolHandle};

        // Whose forward it is decides, in one match, its argmax kernels and what follows it — and
        // what only the target's forward reads: the GDN recurrent state of a hybrid arch (the
        // pool's per-linear-layer conv/ssm buffers, and the per-sequence slot ids / fresh flags
        // `execute_model` left pending in `self.gdn_records`), the vision-encoder output `execute_model`
        // staged (driving the baked `Instruction::Embed` splice; taken so it fires once, on the
        // target prefill) and a step `execute_model` defers (the target forward is committed
        // without waiting for it). The draft is a separate, text-only, non-GDN model, never
        // deferred: its arm cannot name them. Its weights and device are matched below, together.
        // An MTP head's argmax kernels are the draft's: the forward its passes follow lends them.
        let (argmax_kernels, head_argmax, then, gdn_state_ref, gdn_pending, mm_pending, room) =
            match forward {
                Forward::Target(then) => {
                    let gdn_state_ref = self.gdn_state.as_ref();
                    let gdn_pending = gdn_state_ref.and(self.gdn_records.take());
                    (
                        &mut self.argmax_kernels,
                        match then {
                            Some(Then::Mtp(_)) => self.draft_argmax_kernels.as_mut(),
                            _ => None,
                        },
                        then,
                        gdn_state_ref,
                        gdn_pending,
                        self.mm_pending.take(),
                        self.deferral.take(),
                    )
                }
                Forward::Draft => (
                    &mut self.draft_argmax_kernels,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
            };
        let argmax_kernels = (argmax_kernels.as_mut())
            .ok_or_else(|| BackendError::Backend("argmax_kernels not built".into()))?;
        let kv_cache_ref: &KvCachePool =
            match kv_pool {
                KvPoolHandle::TARGET => self.kv_cache.as_ref().ok_or_else(|| {
                    BackendError::Backend("target kv_cache not initialized".into())
                })?,
                KvPoolHandle(1) => self.draft_kv_cache.as_ref().ok_or_else(|| {
                    BackendError::Backend("draft kv_cache not initialized".into())
                })?,
                _ => return Err(BackendError::UnknownHandle("KvPoolHandle")),
            };

        let device_buf = self
            .gpu_device
            .as_ref()
            .ok_or_else(|| BackendError::Backend("gpu_device not initialized".into()))?;
        let mtl_device = device_buf.device.clone();
        // Owned handle to the shared residency set, cloned early (before the
        // later `self.gpu_device.as_mut()` borrow) so the argmax and grammar-mask
        // buffers can be pinned without extending `device_buf`'s borrow.
        let residency = device_buf.allocator.residency().clone();

        // ── 1. Build ForwardCtx + run forward ────────────────────────────
        // Disjoint borrows: `model_ref`/`kv_cache_ref`/`argmax_kernels`
        // are immutable references into `self`; `device_mut` is a
        // mutable borrow of `self.gpu_device` or of the draft's device. NLL accepts the split.
        //
        // Phase 8 routing: a draft forward is a draft model's ([`DraftState::Model`]), on its own
        // device: the same `MTLDevice` + allocator, on its own queue — so its pool attaches its
        // residency set to that queue and its work runs concurrently with the target's. The
        // worker's `gpu_device` is the target's.
        //
        // An MTP head's or block drafter's passes follow the target's forward on its command
        // buffer, on the head's device ([`DraftState::Head`]), in the arena of the target's pool.
        type Head<'w> = &'w scratchy_target_metal::OntoModel;
        let (model_ref, device_mut, head): (
            &scratchy_target_metal::RingModel,
            &mut GpuDevice,
            Option<(Head<'_>, _)>,
        ) = match forward {
            Forward::Draft => match &mut self.draft {
                Some(DraftState::Model { model, device }) => (&*model, &mut **device, None),
                _ => return Err(BackendError::UnknownHandle("ModelHandle: no draft model")),
            },
            Forward::Target(then) => {
                let head = match then {
                    Some(Then::Mtp(_) | Then::Block(_)) => match &mut self.draft {
                        Some(DraftState::Head { model, device }) => Some((&*model, device)),
                        _ => {
                            return Err(BackendError::Backend("head passes without a head".into()));
                        }
                    },
                    Some(Then::ScorePrompt { .. }) | None => None,
                };
                (
                    (self.model.as_ref())
                        .ok_or_else(|| BackendError::Backend("target model not loaded".into()))?,
                    (self.gpu_device.as_mut()).ok_or_else(|| {
                        BackendError::Backend("gpu_device not initialized".into())
                    })?,
                    head,
                )
            }
        };

        // The per-step GDN slot ids / fresh flags, read on the host as the step's other inputs.
        let gdn_inputs = gdn_pending;
        let deferral = room.as_deref().map(|(deferral, _)| deferral);
        let device_inputs = room.as_deref().map_or(&[][..], |(_, inputs)| &inputs[..]);
        // An MTP head's input hidden rows (host bytes; the forward copies them into its runtime
        // buffer) and the rows of this forward's own final hidden states the caller wants back.
        let view_target_hidden = req.target_hidden.map(|bytes| unsafe {
            TensorView::from_raw(GpuTensor::new(
                bytes.as_ptr() as *mut u8,
                &[bytes.len()],
                scratchy_target_metal::dtype::DType::U8,
            ))
        });
        let hidden_capture = std::cell::RefCell::new(Vec::new());
        // The step's sampled rows: the request's, or, where it names none, each sequence's last.
        let sampled_rows = (req.sampled_into(&mut self.forward_sampled))
            .map_err(|e| BackendError::Backend(e.to_string()))?;
        // The step's inputs are the request's host slices: its own positions (MRoPE's `[3, n]`
        // on an image-bearing step) and every KV-cache group's tables.
        let ctx = scratchy_target_metal::ForwardCtx {
            step: scratchy_target_metal::StepInputs::Tokens(scratchy_target_metal::StepTokens {
                num_tokens: NumTokens(req.num_tokens as u32),
                input_ids: req.input_ids,
                positions: scratchy_target_metal::Positions::of_step(
                    req.positions,
                    NumTokens(req.num_tokens as u32),
                ),
                cu_seqlens_q: req.cu_seqlens_q,
                kv: scratchy_target_metal::KvSlots {
                    slot_mapping: req.slot_mapping,
                    seqused_k: req.seqused_k,
                    block_table: req.block_table,
                    sliding_slot_mappings: req.sliding_slot_mappings,
                    sliding_block_tables: req.sliding_block_tables,
                },
            }),
            span_ids: req.span_ids,
            max_seqlen_q: req.max_seqlen_q,
            max_seqlen_k: req.max_seqlen_k,
            kv_cache: kv_cache_ref,
            // Vision splice inputs (text-only forwards leave both empty:
            // `embed_patches.is_empty()` degenerates the splice arm to a
            // plain embedding gather). The encoder ran in `execute_model`.
            mm_embeds: mm_pending.as_ref().map(|(t, _)| t.view()),
            embed_patches: mm_pending
                .as_ref()
                .map(|(_, p)| p.as_slice())
                .unwrap_or(&[]),
            vision_rope_cos: None,
            vision_rope_sin: None,
            vision_rope_freqs: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: view_target_hidden,
            hidden_out: (!hidden_rows.is_empty()).then_some(scratchy_target_metal::HiddenRowsOut {
                rows: hidden_rows,
                out: &hidden_capture,
            }),
            vision_cu_seqlens_window: None,
            vision_max_seqlen_full: None,
            vision_max_seqlen_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            recurrent_state: gdn_state_ref,
            recurrent_state_indices: gdn_inputs.map(GdnStepRecords::words),
            recurrent_is_fresh: gdn_inputs.map(GdnStepRecords::codes),
            draft_ring: None,
            draft: None,
            sampled_rows,
            device_inputs,
            deferred: deferral,
            // A prompt-scoring tile plays its lm_head over the final hidden states it is handed.
            reads: match then {
                Some(Then::ScorePrompt { .. }) => Reads::LmHead,
                _ => Reads::Outputs,
            },
            backbone_rows: match then {
                Some(Then::ScorePrompt { rows, .. }) => Some(rows),
                _ => None,
            },
        };

        // ── 4. Fused argmax via forward_with_metal_followup. ─────────────
        // Phase 6a: argmax encodes onto the SAME MTL4 compute encoder
        // as the forward — forward + argmax share one CB, one commit,
        // one host wait. Pre-6a took the unfused path (separate dispatch
        // + commit + wait + readback) for 5.2a simplicity; this re-folds
        // it. Per call: 2 commit+waits → 1.
        let argmax = free_argmax_slot(
            &mut self.argmax_slots,
            &mtl_device,
            &residency,
            req.num_tokens,
        );
        let argmax_out = (*argmax.out).clone();
        let consts_buf = (*argmax.consts).clone();
        // This step's logprobs: the target's, scored in its command buffer — not a prompt-scoring
        // tile's, whose step's tokens were scored by the step itself.
        // A prompt-scoring tile's prompt logprobs: its rows at the prompt tokens after them.
        let (logprobs, mut prompt_logprobs) = match forward {
            Forward::Target(Some(Then::ScorePrompt { step, .. })) => (
                None,
                prompt_logprobs_pass(
                    Some(step),
                    self.logprobs_kernels.as_mut(),
                    &mut self.prompt_logprobs_buffer,
                    &mtl_device,
                    &residency,
                ),
            ),
            Forward::Target(None | Some(Then::Mtp(_) | Then::Block(_))) => (
                logprobs_pass(
                    self.logprobs_step.as_ref(),
                    self.logprobs_kernels.as_mut(),
                    &mut self.logprobs_buffer,
                    &mtl_device,
                    &residency,
                ),
                None,
            ),
            Forward::Draft => (None, None),
        };
        let head = match (then, head) {
            (Some(Then::Block(step)), Some((model, device))) => {
                Some(HeadEncoder::Block(BlockPassesEncoder {
                    step,
                    sampled: &mut self.head_sampled,
                    inputs: &mut self.head_inputs,
                    model,
                    kv_cache: (self.kv_cache.as_ref())
                        .ok_or_else(|| BackendError::Backend("target kv_cache missing".into()))?,
                    dflash2: (self.dflash2.as_mut()).ok_or_else(|| {
                        BackendError::Backend("DFlash2 drafter not loaded".into())
                    })?,
                    device,
                    onto: None,
                    lanes: None,
                }))
            }
            (Some(Then::Mtp(passes)), Some((model, device))) => {
                let (layout, buffer, behind) = match self.pending_chain.take() {
                    Some((layout, buffer, behind)) => (layout, Some(buffer), behind),
                    None => {
                        let target = (self.model.as_deref())
                            .ok_or_else(|| BackendError::Backend("target not loaded".into()))?;
                        let width = target.hidden_size() as usize;
                        let drafting = passes.drafting.as_ref();
                        // An MRoPE head reads a rotary cos/sin row a token in place of its
                        // position.
                        let rope = self.behind_shape.head_rope;
                        (ChainLayout::of(drafting, width, rope), None, false)
                    }
                };
                // A head reading its target's KV runs on the target's pool, reading each layer's
                // group's table of the step's.
                let reads_target_kv =
                    (self.mtp_drafter.as_ref()).is_some_and(|d| d.reads_target_kv);
                let (kv_cache, sliding) = match reads_target_kv {
                    true => (self.kv_cache.as_ref(), StepTables::of(req)),
                    false => (self.draft_kv_cache.as_ref(), StepTables::default()),
                };
                Some(HeadEncoder::Mtp(Box::new(HeadPassesEncoder {
                    sampled: &mut self.head_sampled,
                    inputs: &mut self.head_inputs,
                    passes,
                    model,
                    kv_cache: kv_cache
                        .ok_or_else(|| BackendError::Backend("MTP head kv_cache missing".into()))?,
                    sliding,
                    argmax_kernels: head_argmax.ok_or_else(|| {
                        BackendError::Backend("draft argmax_kernels not built".into())
                    })?,
                    suffix: self.draft_vocab_suffix.as_mut(),
                    chain_kernel: self.mtp_chain_kernel.as_mut(),
                    buffer,
                    layout,
                    device,
                    behind,
                    onto: None,
                })))
            }
            _ => None,
        };
        let head = std::cell::RefCell::new(head);
        let argmax_out_for_closure = &argmax_out;
        let consts_for_closure = &consts_buf;
        // Stage this step's grammar mask (constrained / guided decoding) into
        // its pinned buffers. The closure binds these by gpuAddress and runs
        // the mask on the forward encoder before argmax.
        #[cfg(feature = "guided-decoding")]
        let grammar_pending = self.grammar_pending.take();
        #[cfg(feature = "guided-decoding")]
        let mut grammar_mask_ctx: Option<GrammarMaskGpu> = if let (Some(h), Some(kernels)) =
            (grammar_pending, self.grammar_mask_kernels.as_mut())
        {
            use ::objc2_metal::MTLBuffer;
            let grew = reserve_pinned(
                &mut self.grammar_buf_allow,
                &mtl_device,
                &residency,
                h.allow_bits.len().max(1) * 4,
            ) | reserve_pinned(
                &mut self.grammar_buf_rows,
                &mtl_device,
                &residency,
                h.rows.len().max(1) * 4,
            );
            if grew {
                residency.commit();
            }
            let allow = self.grammar_buf_allow.as_ref().unwrap();
            let rows = self.grammar_buf_rows.as_ref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    h.allow_bits.as_ptr(),
                    allow.contents().as_ptr() as *mut u32,
                    h.allow_bits.len(),
                );
                std::ptr::copy_nonoverlapping(
                    h.rows.as_ptr(),
                    rows.contents().as_ptr() as *mut u32,
                    h.rows.len(),
                );
            }
            Some(GrammarMaskGpu {
                allow_bits: (**allow).clone(),
                rows: (**rows).clone(),
                num_rows: h.rows.len() as u32,
                kernels,
            })
        } else {
            None
        };
        // Capture the terminal logits slot + its runtime column count for the
        // on-GPU sampler. The followup receives the arena's lm_head-output
        // MTLBuffer (the same one argmax reads); the sampler needs it (resident,
        // by gpuAddress) to gather sampling requests' logits rows AFTER this
        // blocking forward completes. A `RefCell` the followup — a synchronous, single-threaded
        // hook invoked once during the forward — borrows.
        let logits_capture: std::cell::RefCell<
            Option<(scratchy_target_metal::mtl4_dispatch::Buffer, u32)>,
        > = std::cell::RefCell::new(None);
        let logits_capture_cl = &logits_capture;
        // The rows the argmax runs over: the forward's sampled rows, as its followup sees them.
        let argmax_rows = std::cell::Cell::new(0u32);
        let argmax_rows_cl = &argmax_rows;
        // ── Fused on-GPU sampler (peak path) ─────────────────────────────
        // If `execute_model` prepared this step's non-greedy rows, encode the
        // sampler (cast → [penalties] → sample) onto THIS forward's command
        // buffer — in the followup, AFTER argmax — so forward + argmax + sampling
        // are ONE commit + ONE host wait, not a second `Mtl4DispatchBatch`. The
        // closure only borrows the `PendingSampler`, whose buffers stay pinned
        // while it lives, so it outlives the forward and its host wait below.
        let pending_sampler = self.pending_sampler.take();
        let sampler = pending_sampler.as_ref();
        #[cfg(feature = "sampler-telemetry")]
        let sampler_telem = sampler.and_then(|p| p.telemetry_output());
        let mut sampler_kernels = self.sampler_kernels.as_mut();
        let head_cell = &head;
        // A grammar mask overwrites the logits in place: the step's logprobs score the raw rows,
        // set aside before it.
        #[cfg(feature = "guided-decoding")]
        let masked = grammar_mask_ctx.is_some();
        #[cfg(not(feature = "guided-decoding"))]
        let masked = false;
        let mut logprobs = match logprobs {
            Some(pass) if masked => {
                Some(pass.with_raw(&mut self.logprobs_raw, &mtl_device, &residency))
            }
            pass => pass,
        };
        let hook: &mut scratchy_target_metal::model::FollowupHook<'_> =
            &mut move |enc, outputs| -> Result<(), FollowupError> {
                let scratchy_target_metal::model::FollowupOutputs {
                    logits: logits_buf,
                    rows: total_n_actual,
                    vocab: vocab_actual,
                    ..
                } = outputs;
                // Retain a clone of the logits buffer for the post-forward
                // sampler (see `logits_capture` above).
                *logits_capture_cl.borrow_mut() = Some((retained(logits_buf), vocab_actual));
                // Update consts buffer in-place (StorageModeShared).
                let consts_ptr = consts_for_closure.contents().as_ptr() as *mut u32;
                unsafe {
                    *consts_ptr = total_n_actual;
                }
                argmax_rows_cl.set(total_n_actual);
                use ::objc2_metal::MTLBuffer;
                let logits_addr = logits_buf.gpuAddress();
                let out_addr = argmax_out_for_closure.gpuAddress();
                let consts_addr = consts_for_closure.gpuAddress();
                // ── Grammar mask (constrained / guided decoding) ─────────
                // Runs on THIS encoder before argmax: forces every token
                // disallowed by a request's grammar FSM to -inf so the greedy
                // argmax can only pick a grammar-valid token. The mask emits
                // its own pre-barrier (forward-write -> mask-read); argmax's
                // pre-barrier then orders mask-write -> argmax-read.
                // The prompt rows' logprobs, at the prompt tokens after them: off the logits as the
                // forward left them, before anything below writes a row.
                if let Some((pass, tokens)) = prompt_logprobs.as_mut() {
                    pass.encode(enc, logits_addr, *tokens);
                }
                if let Some(pass) = &logprobs {
                    pass.set_aside(enc, logits_buf);
                }
                #[cfg(feature = "guided-decoding")]
                if let Some(gm) = grammar_mask_ctx.as_mut() {
                    // Mask the FULL logits width. The shader treats any slot
                    // beyond the bitset (the lm_head's vocab padding past the
                    // tokenizer vocab) as disallowed, so padded tokens can never
                    // be sampled and the bits[] read stays in bounds.
                    scratchy_target_metal::grammar_mask::encode_grammar_mask_into_mtl4(
                        &mut *gm.kernels,
                        enc,
                        &[
                            logits_addr,
                            gm.allow_bits.gpuAddress(),
                            gm.rows.gpuAddress(),
                        ],
                        gm.num_rows,
                    )
                    .map_err(|e| format!("encode_grammar_mask: {e:?}"))?;
                }
                scratchy_target_metal::argmax::encode_argmax_into_mtl4(
                    argmax_kernels,
                    enc,
                    &[logits_addr, out_addr, consts_addr],
                    total_n_actual,
                )
                .map_err(|e| format!("encode_argmax: {e:?}"))?;
                // Fused sampler: encode cast → [penalties] → sample onto THIS
                // encoder, after argmax, reading the (grammar-masked) logits;
                // each sampled token overwrites its row's argmax.
                if let (Some(ps), Some(kernels)) = (sampler, sampler_kernels.as_deref_mut()) {
                    ps.encode_into(enc, logits_addr, argmax_out_for_closure, kernels);
                }
                // The step's logprobs, of the tokens the sampler left.
                if let Some(pass) = logprobs.as_mut() {
                    pass.encode(enc, logits_addr, out_addr);
                }
                // The head's passes, reading the tokens just picked and what the target left.
                if let Some(h) = head_cell.borrow_mut().as_mut() {
                    h.encode(enc, argmax_out_for_closure, outputs)?;
                }
                Ok(())
            };
        let forward_start = std::time::Instant::now();
        // Its terminal slot is the logits the followup bound; argmax_out is what we read.
        unsafe {
            model_ref.forwards().forward_with_metal_followup(
                scratchy_target_metal::ForwardCtxHandle::new(&ctx),
                scratchy_target_metal::ForwardDeviceHandle::new(device_mut),
                NumTokens::from(req.num_tokens as u32),
                Some(scratchy_target_metal::model::MetalForwardFollowup::new(
                    hook,
                )),
            )
        }
        .map_err(|e| BackendError::Backend(e.0))?;
        // A blocking forward's time (its encoding and the GPU's run), and the host's since the last
        // one returned, which the GPU spent waiting.
        if deferral.is_none() {
            let end = std::time::Instant::now();
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let host = self
                .last_forward_end
                .replace(end)
                .map(|last| ms(forward_start - last));
            let gpu = scratchy_target_metal::interpreter::metal::last_gpu_span();
            tracing::debug!(
                "forward of {} rows: {:.2} ms, gpu {:.3} ms, host {:.2} ms since the last",
                req.num_tokens,
                ms(end - forward_start),
                ms(gpu.0),
                host.unwrap_or(f64::NAN),
            );
        }
        if let Some(mut room) = room {
            let in_flight = room.0.take_in_flight().ok_or_else(|| {
                BackendError::Backend("a deferred forward returned uncommitted".into())
            })?;
            self.committed = Some((in_flight, argmax));
            // The head's worker goes back now, as `head` drops: its staging slot outlives this step.
            self.committed_chain = match head.borrow().as_ref() {
                Some(HeadEncoder::Mtp(h)) => {
                    (h.buffer.clone()).map(|b| (h.layout.clone(), b, h.behind))
                }
                _ => None,
            };
            // Its room is the next deferred step's.
            room.0.recycle();
            self.deferral_room = Some(room);
            return Ok(Forwarded::default());
        }

        // ── 5. Hand back the host-visible argmax buffer: a token a sampled row. ─
        let out = Forwarded {
            argmax: Some(argmax),
            rows: argmax_rows.get() as usize,
            hidden: Vec::new(),
        };
        // Hand the captured logits slot to `execute_model`'s sample block. Only
        // the TARGET forward's logits are used for sampling; a draft/verify
        // forward's capture is harmless (never read for a sampling request).
        // Live "soul" telemetry: read the tiny spill buffers (row 0 only — the
        // max_num_seqs=1 live assumption) and publish the distribution for this
        // token. Rides the same host wait; only present when telemetry was on at
        // prepare time.
        #[cfg(feature = "sampler-telemetry")]
        if let Some((probs_buf, idx_buf, stats_buf, njobs, k)) = sampler_telem {
            use scratchy_core_common::sampler_telemetry::{
                SamplerCandidate, SamplerRecord, SamplerTelemetry,
            };
            let k = k as usize;
            let n = njobs as usize;
            let stats = scratchy_target_metal::mtl4_dispatch::read_slice::<f32>(&stats_buf, n * 2);
            let probs = scratchy_target_metal::mtl4_dispatch::read_slice::<f32>(&probs_buf, n * k);
            let idxs = scratchy_target_metal::mtl4_dispatch::read_slice::<u32>(&idx_buf, n * k);
            let mut top_k = Vec::with_capacity(k);
            for i in 0..k.min(probs.len()).min(idxs.len()) {
                let prob = probs[i];
                if prob <= 0.0 {
                    break; // padding past the real candidate count
                }
                top_k.push(SamplerCandidate {
                    token_id: idxs[i],
                    prob,
                });
            }
            let sampled_token_id = sampler
                .and_then(|p| p.rows().first())
                .map(|&row| out.tokens()[row as usize])
                .unwrap_or_else(|| top_k.first().map(|c| c.token_id).unwrap_or(0));
            SamplerTelemetry::global().publish(SamplerRecord {
                sampled_token_id,
                greedy: false,
                max_prob: stats.first().copied().unwrap_or(f32::NAN),
                entropy_nats: stats.get(1).copied().unwrap_or(f32::NAN),
                top_k,
            });
        }
        self.sampler_logits = logits_capture.borrow_mut().take();
        // What the passes left, once the command buffer is done; then the head's worker goes back
        // (its `Onto` drops).
        if let Some(h) = head.into_inner() {
            h.outcome_into(outcome);
        }
        Ok(Forwarded {
            hidden: hidden_capture.into_inner(),
            ..out
        })
    }
}

/// What [`MetalWorker::forward_argmax_then`] hands back: each row's token, read in place, and the
/// final hidden rows asked for.
#[derive(Default)]
struct Forwarded {
    /// The argmax slot the forward wrote its tokens into, done: held, no step takes it until this
    /// drops ([`free_argmax_slot`]). `None` for a deferred forward, whose tokens are still on the
    /// device.
    argmax: Option<Arc<ArgmaxSlot>>,
    /// Its tokens: a sampled row each.
    rows: usize,
    hidden: Vec<u8>,
}

impl Forwarded {
    /// Each sampled row's token.
    fn tokens(&self) -> &[u32] {
        use ::objc2_metal::MTLBuffer as _;
        match &self.argmax {
            // SAFETY: the forward that wrote them is done, and the slot is this one's until it
            // drops; it holds a token a row.
            Some(slot) => unsafe {
                std::slice::from_raw_parts(slot.out.contents().as_ptr().cast::<u32>(), self.rows)
            },
            None => &[],
        }
    }
}

/// A buffer an encoder hook was handed, kept past the hook.
fn retained(
    buffer: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTLBuffer>,
) -> scratchy_target_metal::mtl4_dispatch::Buffer {
    // SAFETY: `buffer` is a live MTLBuffer; retaining it adds a reference.
    unsafe {
        ::objc2::rc::Retained::retain(
            buffer as *const _
                as *mut ::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTLBuffer>,
        )
    }
    .expect("retain a live buffer")
}

/// What a [`BehindLayout`] takes of its worker's models, the same every step: how the target's
/// and its head's forwards read their rope, and the target's sliding KV groups (gemma4 SWA).
#[derive(Clone, Copy, Debug, Default)]
struct BehindShape {
    target_rope: RopeRead,
    head_rope: RopeRead,
    sliding: usize,
}

/// How a model's forward reads its rope, read once off the model ([`Self::of`]): at its
/// positions, or — an MRoPE model's — a cos/sin row a token, filled off its rotary table in place
/// of the position.
#[derive(Clone, Copy, Debug, Default)]
enum RopeRead {
    #[default]
    AtPositions,
    Rows(&'static scratchy_target_metal::interpreter::metal::MropeTable),
}

impl RopeRead {
    fn of(model: Option<&dyn scratchy_target_metal::MetalWeights>) -> Self {
        match model.and_then(|m| m.metal_rope_rows(&[0])) {
            Some(rows) => Self::Rows(rows.table),
            None => Self::AtPositions,
        }
    }

    /// A position's rope row in bytes: none for a forward reading positions.
    fn row_bytes(self) -> usize {
        match self {
            Self::AtPositions => 0,
            // `[rot_dim]` 2-byte elements ([`scratchy_target_metal::interpreter::metal::RopeRows`]).
            Self::Rows(table) => table.rot_dim.get() as usize * 2,
        }
    }

    /// A position's rope row in words.
    fn row_words(self) -> usize {
        self.row_bytes() / 4
    }
}

/// What a step behind a speculative one in flight stages, table by table — the lengths
/// [`MetalWorker::behind_selections`] builds its tables at and
/// [`MetalWorker::deferred_staging`] bounds a deferred step by. A table holds a variant per
/// kept count `0..=k` of the step before it, each its `k + 1` rows', except a rope rows table:
/// one row a position of the window `k` before the first row through the last, a variant
/// reading `k + 1` rows from its own.
#[derive(Clone, Copy)]
struct BehindLayout {
    /// The step before's drafts.
    k: usize,
    /// How the target's and its head's forwards read their rope.
    target_rope: RopeRead,
    head_rope: RopeRead,
    /// The target's sliding KV groups (gemma4 SWA), a slot table each.
    sliding: usize,
    /// A kept count's next-pass entries of the head's chain, `[position, slot, used]` each;
    /// `None` without a chain.
    next: Option<usize>,
}

impl BehindLayout {
    /// The selections copying an earlier command buffer's output: the target token, its drafts,
    /// and the head's.
    const DEVICE: usize = 3;

    /// The kept counts `0..=k`, a table's variants.
    fn variants(&self) -> usize {
        self.k + 1
    }

    /// The step's rows: its token's and its drafts'.
    fn rows(&self) -> usize {
        self.k + 1
    }

    /// The positions a rope rows table holds a row of.
    fn window(&self) -> usize {
        2 * self.k + 1
    }

    /// A rope or positions table's variant, by how its forward reads its rope: its stride and
    /// length.
    fn rope(&self, rope: RopeRead) -> (usize, usize) {
        match rope {
            RopeRead::AtPositions => (self.rows(), self.rows()),
            RopeRead::Rows(_) => (rope.row_words(), self.rows() * rope.row_words()),
        }
    }

    /// A rope or positions table's words, by how its forward reads its rope.
    fn rope_words(&self, rope: RopeRead) -> usize {
        match rope {
            RopeRead::AtPositions => self.variants() * self.rows(),
            RopeRead::Rows(_) => self.window() * rope.row_words(),
        }
    }

    /// A variant of the chain's next-pass tables, in words.
    fn next_words(&self) -> usize {
        3 * self.next.unwrap_or(0)
    }

    /// A variant of the chain's next-pass rope rows, in words.
    fn next_rope_words(&self) -> usize {
        self.head_rope.row_words() * self.next.unwrap_or(0)
    }

    /// Each table's words: the target's slots, used length, rope rows or positions,
    /// Gated-DeltaNet start (a step has it or not), each sliding group's slots; then the head's
    /// chain: its pass 1 slots, used length, rope rows or positions, and the next-pass tables and
    /// their rope rows.
    fn tables(&self) -> impl Iterator<Item = usize> {
        let (v, rows) = (self.variants(), self.rows());
        let chain = self.next.map(|_| {
            [
                v * rows,
                v,
                self.rope_words(self.head_rope),
                v * self.next_words(),
                v * self.next_rope_words(),
            ]
        });
        [v * rows, v, self.rope_words(self.target_rope), v]
            .into_iter()
            .chain(std::iter::repeat_n(v * rows, self.sliding))
            .chain(chain.into_iter().flatten())
    }

    /// Each sampled row's uniforms ([`MetalWorker::behind_uniforms`]): one a kept count.
    fn uniforms(&self) -> impl Iterator<Item = usize> {
        std::iter::repeat_n(self.variants(), self.rows())
    }
}

/// Where an MTP head's chain ([`Chain`](::scratchy_serving_engine::spec_decode::Chain)) keeps
/// what it reads and writes, in one pinned buffer: the host's tables, then the device's.
#[derive(Clone)]
struct ChainLayout {
    /// Drafting sequences.
    n: usize,
    /// The head's most drafts each: a sequence's room in the next-pass tables and the drafts.
    k: usize,
    /// Head passes: the drafts each gets.
    passes: usize,
    hidden_bytes: usize,
    /// How the head's forward reads its rope: an MRoPE head's rotary cos/sin row a token.
    rope: RopeRead,
    /// Pass 1's rows its argmax runs: its first token row through its last.
    window: std::ops::Range<u32>,
    /// Byte offsets: `[seqs, drafted, next, consts, picked, accepted, ids, positions, slots,
    /// used, hidden, drafts, rope, next_rope, one_positions, one_slots, one_used, one_rope]`.
    at: [usize; 18],
    bytes: usize,
}

impl ChainLayout {
    const SEQS: usize = 0;
    const DRAFTED: usize = 1;
    const NEXT: usize = 2;
    /// Per argmax `batch`, then per chain pass its depth, then pass 1's window start.
    const CONSTS: usize = 3;
    const PICKED: usize = 4;
    const ACCEPTED: usize = 5;
    const IDS: usize = 6;
    const POSITIONS: usize = 7;
    const SLOTS: usize = 8;
    const USED: usize = 9;
    const HIDDEN: usize = 10;
    const DRAFTS: usize = 11;
    /// After each pass, per drafting sequence and accepted count, the next pass's rope row.
    const ROPE: usize = 12;
    const NEXT_ROPE: usize = 13;
    /// Behind a speculative step in flight: pass 1's positions, slots, used KV lengths and rope
    /// rows, picked on the device by that step's outcome ([`behind_selections`]).
    const ONE_POSITIONS: usize = 14;
    const ONE_SLOTS: usize = 15;
    const ONE_USED: usize = 16;
    const ONE_ROPE: usize = 17;
    /// The whole inputs a chain pass copies from the device: its ids, positions (or rope rows),
    /// slots, used lengths and hidden rows — the length of the array it builds them in. With
    /// [`Self::ONE_INPUTS`], what bounds its onto staging ([`OntoPlays::Chained`]).
    ///
    /// [`OntoPlays::Chained`]: scratchy_target_metal::interpreter::metal::OntoPlays::Chained
    const CHAIN_INPUTS: usize = 5;
    /// The whole inputs pass 1 copies from the device behind a speculative step in flight besides
    /// its tokens and hidden row runs: its positions (or rope rows), slots and used KV lengths —
    /// the length of the array it builds them in.
    const ONE_INPUTS: usize = 3;

    fn of(
        drafting: Option<&::scratchy_serving_engine::spec_decode::Drafting>,
        hidden: usize,
        rope: RopeRead,
    ) -> Self {
        let rope_bytes = rope.row_bytes();
        let token_rows = drafting.map_or(&[][..], |d| &d.one.token_rows);
        let rows = token_rows.iter().map(|&(row, _)| row);
        let window = rows.clone().min().unwrap_or(0)..rows.max().map_or(0, |r| r + 1);
        let (n, drafted, k, passes) = match drafting.map(|d| &d.chain) {
            Some(c) => (c.num_seqs(), c.drafted.len(), c.drafts(), c.passes()),
            None => (0, 0, 0, 0),
        };
        let hidden_bytes = hidden * 2;
        let (rows, seqs) =
            drafting.map_or((0, 0), |d| (d.one.positions.len(), d.one.seqused_k.len()));
        let u32s = |count: usize| count * size_of::<u32>();
        let sizes = [
            u32s(3 * n),
            u32s(drafted),
            u32s(passes * n * (k + 1) * 3),
            u32s(2 * passes + 1),
            u32s((window.len()).max(n)),
            u32s(n),
            u32s(n),
            u32s(n),
            u32s(n),
            u32s(n),
            n * hidden_bytes,
            u32s(n * k),
            passes * n * (k + 1) * rope_bytes,
            n * rope_bytes,
            u32s(rows),
            u32s(rows),
            u32s(seqs),
            rows * rope_bytes,
        ];
        let mut at = [0; 18];
        let mut bytes = 0;
        for (at, size) in at.iter_mut().zip(sizes) {
            *at = bytes;
            bytes = (bytes + size).next_multiple_of(256);
        }
        Self {
            n,
            k,
            passes,
            hidden_bytes,
            rope,
            window,
            at,
            bytes,
        }
    }

    /// The host's tables: the chain's sequences, drafted tokens and next-pass tables — with an
    /// MRoPE head's rope rows at each next pass's positions — and the constants each dispatch
    /// reads.
    fn write(
        &self,
        chain: &::scratchy_serving_engine::spec_decode::Chain,
        buffer: &scratchy_target_metal::mtl4_dispatch::Buffer,
    ) {
        let put_bytes = |at: usize, bytes: &[u8]| {
            // SAFETY: the buffer holds `self.bytes`, every section sized for what it holds; no
            // command buffer reads it: the last that did was waited for.
            unsafe {
                let dst = buffer.contents().as_ptr().cast::<u8>().add(at);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        };
        let put = |section: usize, words: &[u32]| {
            let bytes = words
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect::<Vec<u8>>();
            put_bytes(self.at[section], &bytes);
        };
        put(Self::SEQS, chain.seqs.as_flattened());
        put(Self::DRAFTED, &chain.drafted);
        put(Self::NEXT, &chain.next.concat());
        if let RopeRead::Rows(rotary) = self.rope {
            let rope_bytes = self.rope.row_bytes();
            let table = self.n * (self.k + 1) * rope_bytes;
            for (d, next) in chain.next.iter().enumerate() {
                let at = self.at[Self::ROPE] + d * table;
                for (j, entry) in next.chunks(3).enumerate() {
                    // SAFETY: as `put_bytes`'s: the rope section holds `table` bytes a pass, a row
                    // of `rope_bytes` an entry.
                    let row = unsafe {
                        let dst = buffer.contents().as_ptr().cast::<u8>();
                        std::slice::from_raw_parts_mut(dst.add(at + j * rope_bytes), rope_bytes)
                    };
                    rope_row(rotary, entry[0], row);
                }
            }
        }
        let batches = std::iter::once(self.window.len() as u32)
            .chain((1..self.passes).map(|_| self.n as u32));
        let depths = 1..=self.passes as u32;
        let consts: Vec<u32> = batches.chain(depths).chain([self.window.start]).collect();
        put(Self::CONSTS, &consts);
    }

    fn address(
        &self,
        buffer: &scratchy_target_metal::mtl4_dispatch::Buffer,
        section: usize,
    ) -> u64 {
        buffer.gpuAddress() + self.at[section] as u64
    }

    /// Bytes `section`'s first `len` hold, as a pass's device input to the head of `into`.
    fn input(
        &self,
        buffer: &scratchy_target_metal::mtl4_dispatch::Buffer,
        section: usize,
        len: usize,
        into: scratchy_target_metal::interpreter::metal::DeviceInputInto,
    ) -> DeviceInput {
        DeviceInput::head(buffer, self.at[section], len, into)
    }
}

/// The worker's draft, fixed when it loads ([`MetalWorker::load_draft_model_metal`]): its weights
/// as their role has them ([`scratchy_target_metal::Loaded`]) — which is how it drafts — with the
/// device its forwards run on. Every draft path matches on it; none asks the weights again whether
/// they are a head.
enum DraftState {
    /// An MTP head or block drafter, whose forwards are only played onto its target's command
    /// buffer: they follow the target's on it, on the target's queue, in the arena the target's
    /// pool shares ([`HeadDevice`]). Its argmax runs on the GPU, on that command buffer.
    Head {
        model: scratchy_target_metal::OntoModel,
        device: HeadDevice,
    },
    /// A draft model of its own, on its own queue beside the target (the lockstep prefill overlaps
    /// the target's verify). Its arena is its own, priced by the target's budget
    /// ([`MetalWorker::metal_bucket_costs`]) at its ladder ([`DraftModelLadder`]), its logits held
    /// at every row: its verify seed is an argmax the host runs over them. Boxed: the lockstep
    /// thread is lent it while the target's verify holds the worker.
    Model {
        model: scratchy_target_metal::RingModel,
        device: Box<GpuDevice>,
    },
}

impl DraftState {
    /// `model` beside the target, which runs on `target`, as its role has it: a head when its
    /// forwards are only played onto its target's command buffer, a model of its own on a queue of
    /// its own otherwise, at the target's bucket cap as it stands (the budget stores the one it
    /// picks, [`Self::cap_at`]).
    fn new(
        model: Box<dyn scratchy_target_metal::MetalWeights>,
        target: &GpuDevice,
    ) -> ExecutorResult<Self> {
        let fail = |what: String| ExecutorError::WorkerInit(format!("draft: {what}"));
        Ok(match scratchy_target_metal::Loaded::of(model) {
            scratchy_target_metal::Loaded::Onto(model) => Self::Head {
                model,
                device: HeadDevice::of(target),
            },
            scratchy_target_metal::Loaded::Ring(model) => {
                let ladder = DraftModelLadder::of(&*model, target.metal_bucket_max_m)
                    .map_err(|e| fail(e.to_string()))?;
                let queue = (target.device.newCommandQueue()).ok_or_else(|| {
                    fail("newCommandQueue for the draft model returned nil".into())
                })?;
                info!("ScratchyWorker(metal): allocated dedicated draft MTLCommandQueue");
                let device = Box::new(GpuDevice {
                    device: target.device.clone(),
                    queue,
                    allocator: target.allocator.clone(),
                    metal_bucket_max_m: ladder.max_m,
                    kv_addressing: target.kv_addressing,
                    max_decode_rows: ladder.decode_rows,
                    host: None,
                    chain: None,
                    terminal_reads: TerminalReads::Host,
                    // Its steps are all waited for.
                    deferred_staging: Default::default(),
                    // Its forwards commit command buffers of their own.
                    onto_plays: Default::default(),
                });
                Self::Model { model, device }
            }
        })
    }

    /// The draft's weights, whichever way it drafts.
    fn model(&self) -> &dyn scratchy_target_metal::MetalWeights {
        match self {
            Self::Head { model, .. } => &**model,
            Self::Model { model, .. } => &**model,
        }
    }

    /// Store the target's prefill bucket cap, `target_m`, on the draft's device: a head's is the
    /// target's; a draft model's, its bucket that holds the target's rows ([`DraftModelLadder`]).
    fn cap_at(&mut self, target_m: u32) -> ExecutorResult<()> {
        match self {
            Self::Head { device, .. } => device.0.metal_bucket_max_m = Some(target_m),
            Self::Model { model, device } => {
                device.metal_bucket_max_m = (DraftModelLadder::of(&**model, Some(target_m)))
                    .map_err(|e| ExecutorError::WorkerInit(format!("draft: {e}")))?
                    .max_m;
            }
        }
        Ok(())
    }
}

/// An MTP head's or block drafter's device: its target's device, queue, bucket cap and decode
/// rows. Its pool is built in the arena its target's pool shares with it, which exists once the
/// target's first forward has built that pool — so the device is reached for a forward only with
/// that arena in hand ([`Self::in_arena`]), from the target forward the head's follows
/// ([`FollowupOutputs::hosted`](scratchy_target_metal::model::FollowupOutputs::hosted)): a head's
/// pool is never built in an arena of its own, which the budget never priced.
struct HeadDevice(GpuDevice);

impl HeadDevice {
    fn of(target: &GpuDevice) -> Self {
        Self(GpuDevice {
            device: target.device.clone(),
            queue: target.queue.clone(),
            allocator: target.allocator.clone(),
            metal_bucket_max_m: target.metal_bucket_max_m,
            kv_addressing: target.kv_addressing,
            max_decode_rows: target.max_decode_rows,
            host: None,
            chain: None,
            terminal_reads: TerminalReads::Gpu,
            // Its forwards follow its target's on that one's command buffer, never deferred.
            deferred_staging: Default::default(),
            // Set once its drafter is known (`onto_plays`).
            onto_plays: Default::default(),
        })
    }

    /// The device, its pool in `hosted`: the arena of the target's pool, whose forward the head's
    /// follows. The head's pool is built in it once; every later forward follows that pool.
    fn in_arena(
        &mut self,
        hosted: &Arc<scratchy_target_metal::interpreter::metal::HostArena>,
    ) -> &mut GpuDevice {
        self.0.host.get_or_insert_with(|| Arc::clone(hosted));
        &mut self.0
    }
}

/// The ladder a draft model's own pool runs: its arena is its own, so its prefill bucket is the
/// smallest of its buckets that holds the target's rows — its lockstep prefill runs them — or its
/// largest when none does, and its logits are held at every row (it bounds no decode rows). The
/// one rule the target's budget prices it by ([`MetalWorker::metal_bucket_costs`],
/// [`MetalWorker::metal_rung_scratch`]) and its device ([`DraftState::Model`]) is built and capped at.
#[derive(Clone, Copy)]
struct DraftModelLadder {
    /// The prefill bucket cap (`GpuDevice::metal_bucket_max_m`); `None`: every bucket.
    max_m: Option<u32>,
    /// The decode rows its partials and logits are held for (`GpuDevice::max_decode_rows`).
    decode_rows: Option<scratchy_target_metal::tape::ids::DecodeRows>,
}

impl DraftModelLadder {
    /// `draft`'s ladder beside a target whose ladder is capped at `target_m` rows (`None`: the
    /// target keeps every bucket, and so does the draft).
    fn of(
        draft: &dyn scratchy_target_metal::MetalWeights,
        target_m: Option<u32>,
    ) -> ExecutorResult<Self> {
        let rungs = scratchy_target_metal::interpreter::metal::MetalRungs::of(draft.metal_rungs())
            .map_err(|e| ExecutorError::WorkerInit(format!("draft model's ladder: {e}")))?;
        let buckets = rungs.bucket_ms();
        let max_m = target_m.and_then(|target_m| {
            (buckets.iter().find(|&&m| m >= target_m))
                .or(buckets.last())
                .copied()
        });
        Ok(Self {
            max_m,
            decode_rows: None,
        })
    }
}

/// The rest of `target`'s lm_head past the vocabulary prefix its multi-token-prediction head
/// drafts over (`kernels`, the head's bake): lent into the head's `weights` whole — the very
/// tensors the target binds, same mmap, same zero-copy upload — checked against the bake, and
/// bound where the target binds them, its codes read the way the target's binding stores them.
fn vocab_suffix_draft(
    gpu_device: &GpuDevice,
    target: &dyn scratchy_target_metal::MetalWeights,
    refs: &scratchy_target_metal::weights::TensorRefs,
    weights: &mut GpuWeights,
    kernels: &scratchy_target_metal::off_tape::SuffixKernels<
        scratchy_target_metal::off_tape::Binary,
    >,
) -> Result<scratchy_target_metal::vocab_suffix::SuffixDraft, String> {
    use scratchy_target_metal::off_tape::OffTapePipeline;
    use scratchy_target_metal::vocab_suffix::{LmHead, LmHeadPart, SuffixDraft};
    type Placed = GpuTensor<scratchy_target_metal::MetalHome>;
    const LENT: &str = "draft_vocab_suffix";
    let suffix = kernels.suffix;
    let from = (target.lent_weight_prefix(scratchy_forward_compiler::LentWeight::LmHead))
        .ok_or("the target has no lm_head")?;
    (weights.lend(refs, &target.metal_lent_codes(), from, LENT, None))
        .map_err(|e| format!("lending its lm_head: {e}"))?;
    let take = |weights: &mut GpuWeights, part: &str| {
        let name = format!("{LENT}.{part}");
        (weights.take_keep_dtype(&name)).map_err(|e| format!("`{name}`: {e}"))
    };
    let (codes, scales, biases) = (
        take(weights, "weight")?,
        take(weights, "scales")?,
        take(weights, "biases")?,
    );
    // The lm_head the target loaded is the one the head's expansion baked its kernels for: its
    // rows, its codes' width and its scales' and biases' dtype and group.
    let rows = (suffix.prefix + suffix.rows) as usize;
    let (code_bytes, scale_bytes) = suffix.row_bytes();
    let scale = suffix.scale.as_dtype();
    let fits = |t: &Placed, row_bytes: usize| {
        t.shape().first().map(|&r| r as usize) == Some(rows) && t.size_bytes() == rows * row_bytes
    };
    let baked = fits(&codes, code_bytes)
        && [&scales, &biases]
            .iter()
            .all(|t| t.dtype() == scale && fits(t, scale_bytes));
    if !baked {
        let shape = |t: &Placed| (t.shape().to_vec(), t.dtype(), t.size_bytes());
        return Err(format!(
            "the target's lm_head (codes {:?}, scales {:?}, biases {:?}) is not the one the head \
             baked ({suffix:?})",
            shape(&codes),
            shape(&scales),
            shape(&biases)
        ));
    }
    let allocator = &gpu_device.allocator;
    // The head's codes, the target's lm_head as its load stored them, read the way the device
    // stores them — the head family's as-stored vote, the same one the target's tapes baked
    // (`MetalStepTape::as_stored_sources`).
    let codes_read = allocator.codes_layout(suffix.bits);
    let part = |t: Placed| {
        let (buffer, offset) = t.home().binding();
        LmHeadPart { buffer, offset }
    };
    let lm_head = LmHead {
        codes: part(codes),
        scales: part(scales),
        biases: part(biases),
    };
    let device: &scratchy_target_metal::mtl4_dispatch::Device = &gpu_device.device;
    let fail = |e| format!("{e:?}");
    let qmv = (kernels.qmv.get(codes_read).iter())
        .map(|k| OffTapePipeline::new(device, k).map_err(fail))
        .collect::<Result<Vec<_>, String>>()?;
    let residency = allocator.residency();
    let logits = residency.pin(scratchy_target_metal::mtl4_dispatch::shared_zeroed(
        device,
        (suffix.verify_rows * suffix.rows) as usize * size_of::<u16>(),
    ));
    residency.commit();
    SuffixDraft::new(
        device,
        suffix,
        lm_head,
        qmv,
        OffTapePipeline::new(device, &kernels.argmax).map_err(fail)?,
        logits,
    )
}

/// What the target's forward left an MTP head's passes: the tokens it picked (one `u32` a sampled
/// row), its final hidden states, the arena of the pool it ran in, which the head's pool shares
/// ([`HeadDevice::in_arena`]), and the ring slot of its command buffer.
#[derive(Clone, Copy)]
struct TargetLeft<'t> {
    tokens: &'t scratchy_target_metal::mtl4_dispatch::Buffer,
    hidden: &'t scratchy_target_metal::mtl4_dispatch::Buffer,
    hosted: &'t Arc<scratchy_target_metal::interpreter::metal::HostArena>,
    /// The ring slot the target's command buffer is committed through, which the head's forwards
    /// played onto it stage by.
    slot: scratchy_target_metal::model::RingSlot,
}

/// Where the last forward a model encoded onto another's command buffer leaves its outputs
/// ([`Onto::outputs`]): its final hidden states' and logits' device addresses, and the logits'
/// row width.
#[derive(Clone, Copy)]
struct OntoLeft {
    hidden: u64,
    logits: u64,
    vocab: u32,
}

impl OntoLeft {
    /// What `onto`'s last forward left.
    fn of(onto: &Onto<'_>) -> Self {
        use ::objc2_metal::MTLBuffer as _;
        let o = onto.outputs();
        Self {
            hidden: o.hidden.gpuAddress(),
            logits: o.logits.gpuAddress(),
            vocab: o.vocab.get(),
        }
    }
}

/// An MTP head's passes over a step ([`HeadPasses`](::scratchy_serving_engine::spec_decode::HeadPasses)),
/// encoded in its target's command buffer after the target's forward and argmax: pass 1, then each
/// chained pass behind the device's pick of its inputs.
struct HeadPassesEncoder<'a> {
    /// The rows each pass samples where its request names none: the worker's, lent for the step.
    sampled: &'a mut ::scratchy_serving_engine::spec_decode::SampledRows,
    /// A pass 1's device inputs, refilled a pass at a time: the worker's, lent for the step.
    inputs: &'a mut Vec<DeviceInput>,
    passes: &'a ::scratchy_serving_engine::spec_decode::HeadPasses,
    model: &'a scratchy_target_metal::OntoModel,
    kv_cache: &'a KvCachePool,
    /// The step's sliding KV groups' tables, when the head reads its target's KV.
    sliding: StepTables,
    argmax_kernels: &'a mut scratchy_target_metal::argmax::ArgmaxKernels,
    /// The rest of the vocabulary, for a step whose reply lies past the head's draft prefix.
    suffix: Option<&'a mut scratchy_target_metal::vocab_suffix::SuffixDraft>,
    chain_kernel: Option<&'a mut scratchy_target_metal::mtp_chain::MtpChainKernel>,
    /// The buffer the chain's [`ChainLayout`] lays out; `None` without a chain.
    buffer: Option<Arc<ChainBuffer>>,
    layout: ChainLayout,
    /// The head's device ([`HeadDevice`]), lent for the step: reached for a forward in the arena
    /// of the target's pool, which its forward hands the passes.
    device: &'a mut HeadDevice,
    /// The step is behind a speculative one in flight: pass 1 reads its positions, slots and used
    /// KV lengths from the chain buffer, where the device picked them.
    behind: bool,
    /// The passes' forwards on their worker, from the first's: its pool holds the worker until this
    /// drops — once they are encoded, on every path out of the step, an error's too: they stage by
    /// the ring slot of the command buffer they are played onto ([`Onto`]).
    onto: Option<Onto<'a>>,
}

impl<'a> HeadPassesEncoder<'a> {
    /// Encode the passes onto `enc` after the target's forward, from what it left them
    /// ([`TargetLeft`]).
    fn encode(
        &mut self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        left: TargetLeft<'_>,
    ) -> Result<(), String> {
        use scratchy_target_metal::interpreter::metal::DeviceInputInto as Into;
        let tokens = left.tokens;
        let passes = self.passes;
        // Pass 1 over the rows no draft reads, for their KV alone; then over the rows a draft can
        // read, whole — on the same worker, after the KV the first wrote.
        let runs = [
            (passes.prime.as_ref()).map(|prime| (prime, Reads::CacheWrites)),
            (passes.drafting.as_ref()).map(|d| (&d.one, Reads::Outputs)),
        ];
        for (pass, reads) in runs.into_iter().flatten() {
            self.encode_pass(enc, pass, reads, left)?;
        }
        let Some(onto) = self.onto.as_mut() else {
            return Err("MTP head passes with no row".into());
        };
        let (Some(drafting), Some(buffer)) = (&passes.drafting, self.buffer.clone()) else {
            return Ok(());
        };
        let chain = &drafting.chain;
        let row_bytes = self.layout.hidden_bytes;
        let buffer = &buffer.0;
        let kernel =
            (self.chain_kernel.as_deref_mut()).ok_or("an MTP head without its chain kernel")?;
        let layout = &self.layout;
        let mut creq = chain.request();
        let (ctables, cslots) = self.sliding.rows(chain.steps(), creq.num_tokens);
        let (ctable_refs, cslot_refs) = (refs(&ctables), refs(&cslots));
        creq.sliding_block_tables = &ctable_refs;
        creq.sliding_slot_mappings = &cslot_refs;
        let n = layout.n;
        // An MRoPE head reads its rope rows in place of positions, which index them.
        let position = match layout.rope {
            RopeRead::AtPositions => {
                layout.input(buffer, ChainLayout::POSITIONS, n * 4, Into::Positions)
            }
            rope => layout.input(
                buffer,
                ChainLayout::NEXT_ROPE,
                n * rope.row_bytes(),
                Into::RopeRows,
            ),
        };
        let inputs: [DeviceInput; ChainLayout::CHAIN_INPUTS] = [
            layout.input(buffer, ChainLayout::IDS, n * 4, Into::InputIds),
            position,
            layout.input(buffer, ChainLayout::SLOTS, n * 4, Into::SlotMapping),
            layout.input(buffer, ChainLayout::USED, n * 4, Into::SeqUsedK),
            layout.input(
                buffer,
                ChainLayout::HIDDEN,
                n * row_bytes,
                Into::TargetHidden,
            ),
        ];
        for depth in 1..=layout.passes {
            if depth > 1 {
                let rows = (creq.sampled_into(self.sampled)).map_err(|e| e.to_string())?;
                let ctx = head_ctx(self.kv_cache, &creq, &inputs, Reads::Outputs, rows);
                // SAFETY: as pass 1's.
                unsafe { onto.then(&ctx, NumTokens::from(n as u32), enc) }
                    .map_err(|e| format!("Onto::then: {e}"))?;
            }
            let left = OntoLeft::of(onto);
            // The pass's argmax: pass 1's over its window of rows, a later one's over its rows.
            let first = if depth == 1 { layout.window.start } else { 0 };
            let logits = left.logits + u64::from(first) * u64::from(left.vocab) * 2;
            let batch = if depth == 1 { layout.window.len() } else { n };
            let consts = |i: usize| layout.address(buffer, ChainLayout::CONSTS) + (i * 4) as u64;
            let picked = layout.address(buffer, ChainLayout::PICKED);
            match self.suffix.as_deref_mut().filter(|_| drafting.wide) {
                // The reply lies past the prefix: draft over the whole vocabulary.
                Some(suffix) => {
                    let hidden = left.hidden + (first as usize * row_bytes) as u64;
                    let pick = scratchy_target_metal::vocab_suffix::PassPick {
                        hidden,
                        prefix_logits: logits,
                        picked,
                        batch_const: consts(depth - 1),
                        batch,
                    };
                    suffix.encode(enc, pick)?;
                }
                None => {
                    scratchy_target_metal::argmax::encode_argmax_into_mtl4(
                        &mut *self.argmax_kernels,
                        enc,
                        &[logits, picked, consts(depth - 1)],
                        batch as u32,
                    )
                    .map_err(|e| format!("encode head argmax: {e:?}"))?;
                }
            }
            let at = |section| layout.address(buffer, section);
            let table = (depth - 1) * n * (layout.k + 1);
            let next = at(ChainLayout::NEXT) + (table * 3 * 4) as u64;
            let rope = at(ChainLayout::ROPE) + (table * layout.rope.row_bytes()) as u64;
            let bindings = [
                picked,
                left.hidden,
                tokens.gpuAddress(),
                at(ChainLayout::DRAFTED),
                at(ChainLayout::SEQS),
                at(ChainLayout::ACCEPTED),
                next,
                at(ChainLayout::IDS),
                at(ChainLayout::POSITIONS),
                at(ChainLayout::SLOTS),
                at(ChainLayout::USED),
                at(ChainLayout::HIDDEN),
                at(ChainLayout::DRAFTS),
                consts(layout.passes + depth - 1),
                consts(2 * layout.passes),
                rope,
                at(ChainLayout::NEXT_ROPE),
            ];
            let n = n as u32;
            scratchy_target_metal::mtp_chain::encode_mtp_chain_into_mtl4(
                &mut *kernel,
                enc,
                &bindings,
                n,
            );
        }
        Ok(())
    }

    /// A pass-1 forward over `pass`'s rows onto `enc`, reading the target's tokens and final hidden
    /// states where `pass` names them: the head's first (no `onto` yet), or after the ones before
    /// it on their worker. A drafting pass behind a speculative step in flight reads its positions,
    /// slots and used KV lengths from the chain buffer, where the device picked them.
    fn encode_pass(
        &mut self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        pass: &::scratchy_serving_engine::spec_decode::PassOne,
        reads: Reads,
        left: TargetLeft<'_>,
    ) -> Result<(), String> {
        use scratchy_target_metal::interpreter::metal::DeviceInputInto as Into;
        let TargetLeft {
            tokens,
            hidden,
            hosted,
            slot,
        } = left;
        let row_bytes = self.layout.hidden_bytes;
        let device_inputs = &mut *self.inputs;
        device_inputs.clear();
        // The target's token at a sampled row: `tokens` holds one a sampled row, in order.
        device_inputs.extend((pass.token_rows.iter()).map(|&(row, sampled)| {
            DeviceInput::token(tokens, sampled as usize * size_of::<u32>(), row as usize)
        }));
        device_inputs.extend((pass.hidden_rows.iter()).map(|&(row, step_row, rows)| {
            let (row, step_row, rows) = (row as usize, step_row as usize, rows as usize);
            DeviceInput::hidden_rows(hidden, step_row, row, rows, row_bytes)
        }));
        let behind = self.behind && reads == Reads::Outputs;
        let picked = (self.buffer.as_ref()).filter(|_| behind).map(
            |b| -> [DeviceInput; ChainLayout::ONE_INPUTS] {
                let (l, rows, seqs) = (&self.layout, pass.positions.len(), pass.seqused_k.len());
                let position = match l.rope {
                    RopeRead::AtPositions => {
                        l.input(&b.0, ChainLayout::ONE_POSITIONS, rows * 4, Into::Positions)
                    }
                    rope => l.input(
                        &b.0,
                        ChainLayout::ONE_ROPE,
                        rows * rope.row_bytes(),
                        Into::RopeRows,
                    ),
                };
                [
                    position,
                    l.input(&b.0, ChainLayout::ONE_SLOTS, rows * 4, Into::SlotMapping),
                    l.input(&b.0, ChainLayout::ONE_USED, seqs * 4, Into::SeqUsedK),
                ]
            },
        );
        device_inputs.extend(picked.into_iter().flatten());
        let mut req = pass.request();
        let (tables, slots) = self.sliding.rows(&pass.steps, req.num_tokens);
        let (table_refs, slot_refs) = (refs(&tables), refs(&slots));
        req.sliding_block_tables = &table_refs;
        req.sliding_slot_mappings = &slot_refs;
        let rows = (req.sampled_into(self.sampled)).map_err(|e| e.to_string())?;
        let ctx = head_ctx(self.kv_cache, &req, device_inputs, reads, rows);
        let n = req.num_tokens;
        if let Some(onto) = self.onto.as_mut() {
            // SAFETY: as the first's.
            return unsafe { onto.then(&ctx, NumTokens::from(n as u32), enc) }
                .map_err(|e| format!("Onto::then: {e}"));
        }
        // The head's pool is built at its first forward, in the arena of the target's pool, whose
        // forward this rides.
        let device = self.device.in_arena(hosted);
        // SAFETY: every view points at the passes' vectors, alive for the call; the forward is
        // encoded onto `enc`, which the target's command buffer outlives.
        self.onto = Some(
            unsafe {
                self.model.forwards().metal_forward_onto(
                    &ctx,
                    scratchy_target_metal::ForwardDeviceHandle::new(device),
                    NumTokens::from(n as u32),
                    enc,
                    slot,
                )
            }
            .map_err(|e| e.to_string())?,
        );
        Ok(())
    }

    /// The drafts the passes picked, `k` a drafting sequence, into `out`, once the command buffer
    /// they ran in is done.
    fn drafts_into(&self, out: &mut Vec<u32>) {
        let Some(buffer) = &self.buffer else {
            return;
        };
        let buffer = &buffer.0;
        let (at, len) = (
            self.layout.at[ChainLayout::DRAFTS],
            self.layout.n * self.layout.k,
        );
        // SAFETY: the drafts section holds `n * k` words, and the command buffer that wrote them
        // is done.
        unsafe {
            let words = buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(at)
                .cast::<u32>();
            out.extend_from_slice(std::slice::from_raw_parts(words, len));
        }
    }
}

/// Whose forward [`MetalWorker::forward_argmax_then`] runs: the target's, with what follows it on
/// its command buffer ([`Then`]), or the draft model's, which nothing follows — so a head's passes
/// and the draft forward never want the worker's one draft device at once.
#[derive(Clone, Copy)]
enum Forward<'a> {
    Target(Option<Then<'a>>),
    Draft,
}

/// What a step runs after its target in its command buffer: an MTP head's passes, or a block
/// drafter's ([`BlockStep`]) — or, of a prompt-scoring tile's lm_head play, its prompt logprobs.
#[derive(Clone, Copy)]
enum Then<'a> {
    Mtp(&'a ::scratchy_serving_engine::spec_decode::HeadPasses),
    Block(&'a BlockStep),
    /// The prompt-scoring tile's lm_head play over `rows` (a prompt's final hidden states, row
    /// after row from the tile's first), scoring `step`'s entries: the forward plays nothing else
    /// of its tape, and its command buffer runs no pass but the prompt logprobs.
    ScorePrompt {
        step: &'a PromptLogprobsStep,
        rows: &'a [u8],
    },
}

/// A block drafter's passes over a step ([`BlockPasses`](::scratchy_serving_engine::spec_decode::BlockPasses)),
/// with what the worker knows of the step's requests: each sequence's ring slot, each lane's
/// verify — its policy and its last block's selection — and its next block's policy.
///
/// A step's is refilled in the room the steps before it grew ([`StepScratch`]).
struct BlockStep {
    passes: ::scratchy_serving_engine::spec_decode::BlockPasses,
    /// The rebuild's forwards, each at most the drafter's widest affordable bucket, with the ring
    /// slot of each sequence it runs, in its order.
    rebuilds: Vec<(
        ::scratchy_serving_engine::spec_decode::block::Rebuild,
        Vec<u32>,
    )>,
    /// The windows the rebuild reads, each given back from its snapshot first.
    restores: Vec<WindowSnapshot>,
    /// The snapshots the step saves, each taking its sequence's window as the step finds it.
    saves: Vec<WindowSnapshot>,
    /// Each commit's ring slot of each sequence it runs, in its order.
    commit_slots: Vec<Vec<u32>>,
    /// Each commit's snapshots whose window its rows complete: copied after it.
    saved_after: Vec<Vec<WindowSave>>,
    /// The ring slot of each lane of the block.
    block_slots: Vec<u32>,
    /// Each lane's verify of the block it drafted last: its policy. That block's candidates and
    /// their probabilities are its ring slot's cycle's, on the device ([`Dflash2::cycles`]).
    verify: Vec<scratchy_target_metal::dflash2::VerifyLane>,
    /// Each lane's policy for its next block's selection.
    lane_params: Vec<scratchy_target_metal::dflash2::DraftLaneParams>,
}

impl BlockStep {
    /// No passes yet, no room.
    fn empty() -> Self {
        Self {
            passes: ::scratchy_serving_engine::spec_decode::BlockPasses::default(),
            rebuilds: Vec::new(),
            restores: Vec::new(),
            saves: Vec::new(),
            commit_slots: Vec::new(),
            saved_after: Vec::new(),
            block_slots: Vec::new(),
            verify: Vec::new(),
            lane_params: Vec::new(),
        }
    }
}

/// A ring slot a request (Splash's `DFlashDraftRing` a lane): taken at its first step, given back
/// when it finishes. A slot's ring holds what its last request committed; a request reads only
/// the positions it committed itself.
struct RingSlots {
    by_request: HashMap<RequestId, u32>,
    free: Vec<u32>,
}

impl RingSlots {
    fn new(slots: u32) -> Self {
        Self {
            by_request: HashMap::new(),
            free: (0..slots).rev().collect(),
        }
    }

    fn of(&mut self, request: RequestId) -> Result<u32, String> {
        if let Some(&slot) = self.by_request.get(&request) {
            return Ok(slot);
        }
        let slot = (self.free.pop()).ok_or("every DFlash2 ring slot is taken")?;
        self.by_request.insert(request, slot);
        Ok(slot)
    }

    fn release(&mut self, request: RequestId) {
        if let Some(slot) = self.by_request.remove(&request) {
            self.free.push(slot);
        }
    }
}

/// Splash's DFlash2 drafter as the worker runs it: its planner, its acceptance, its target's
/// policy over a cycle's sampled verify rows, its rings and a slot of them a request, and each
/// request's cycle in flight.
struct Dflash2 {
    drafter: ::scratchy_serving_engine::spec_decode::BlockDrafter,
    accept: scratchy_target_metal::dflash2::DraftAcceptKernel,
    /// The device copies of each cycle's blocks into and out of their ring slots.
    copies: scratchy_target_metal::dflash2::CycleCopyKernel,
    sampling: scratchy_target_metal::dflash2::TargetSamplingKernels,
    rings: scratchy_target_metal::dflash2::DraftRingPool,
    slots: RingSlots,
    /// Each ring slot's cycle's request, `None` when it holds none: a lane's cycle between the
    /// step that drafts its block and the one that verifies it (Splash's one command a cycle, split
    /// across two steps here). The block's candidates and their probabilities, what a sampled
    /// lane's acceptance and correction read, stay on the device: kept in the slot's section of
    /// the cycle buffer by the step that drafts them ([`CycleLayout::keep`]), copied to the lane
    /// verifying them by the next ([`CycleLayout::verified`]).
    ///
    /// [`CycleLayout::keep`]: scratchy_target_metal::dflash2::CycleLayout::keep
    /// [`CycleLayout::verified`]: scratchy_target_metal::dflash2::CycleLayout::verified
    cycles: Vec<Option<RequestId>>,
    /// A captured row's bytes: the target's hidden state at each layer the drafter reads.
    captured_row_bytes: usize,
    /// Every cycle's buffer, laid out by `cycle_layout` at the worker's most lanes when the drafter
    /// loads: its sections at one address for every step.
    cycle_buffer: scratchy_target_metal::residency::Pinned,
    cycle_layout: scratchy_target_metal::dflash2::CycleLayout,
    /// What a cycle costs by the rows it verifies, which its verify budget prices rows by.
    cost: scratchy_target_metal::dflash2::VerifyLine,
    /// A ring slot's context window.
    window: scratchy_target_metal::dflash2::WindowLayout,
    /// Each request's admission: where its prefill resumed and the positions it snapshots
    /// ([`SequenceContext`](::scratchy_serving_engine::spec_decode::block::SequenceContext)).
    contexts: HashMap<RequestId, (u32, Vec<u32>)>,
    /// The prefix-cache snapshots' context windows; `None` without snapshots.
    snapshot_windows: Option<SnapshotWindows>,
}

/// The context windows of the prefix cache's state snapshots: the GDN state stores' last, a window
/// a slot from the first snapshot slot's (`from`); `saved`: whether a slot's last save took its
/// window, which a restore rebuilds rings from only then.
struct SnapshotWindows {
    buffer: scratchy_target_metal::mtl4_dispatch::Buffer,
    from: usize,
    saved: Vec<bool>,
}

/// A snapshot's context window and the ring slot of the sequence it is taken from or given back
/// to this step (its block in [`SnapshotWindows`]' store).
#[derive(Clone, Copy)]
struct WindowSnapshot {
    ring_slot: u32,
    block: usize,
}

/// A snapshot's window, completed after a commit: its sequence's positions `[from, to)`.
#[derive(Clone, Copy)]
struct WindowSave {
    snapshot: WindowSnapshot,
    from: u32,
    to: u32,
}

impl Dflash2 {
    /// The whole inputs a cycle's commit copies from the device besides its hidden row runs: its
    /// retained counts — the length of the array it builds them in.
    const COMMIT_INPUTS: usize = 1;
    /// The whole inputs its block draft copies from the device: its tokens and positions — the
    /// length of the array it builds them in. With [`Self::COMMIT_INPUTS`], what bounds its onto
    /// staging ([`OntoPlays::Block`]); a rebuild copies none.
    ///
    /// [`OntoPlays::Block`]: scratchy_target_metal::interpreter::metal::OntoPlays::Block
    const BLOCK_INPUTS: usize = 2;

    /// The seed request `req_id`'s kernels draw its uniforms from (`dflash2::draft_uniform`): the
    /// request's own (Splash's `SamplingConfig::seed`), or one of its id when it sets none.
    fn seed(
        req_id: RequestId,
        params: Option<&scratchy_core_common::SamplingParams>,
    ) -> scratchy_target_metal::dflash2::DraftSeed {
        let unseeded = || u64::from(scratchy_core_common::fnv_seed(req_id, 0));
        let seed = params.and_then(|p| p.seed).unwrap_or_else(unseeded);
        scratchy_target_metal::dflash2::DraftSeed::of(seed)
    }

    /// What `req_id` holds of the worker's: its ring slot and its cycle.
    fn release(&mut self, req_id: RequestId) {
        if let Some(&slot) = self.slots.by_request.get(&req_id) {
            self.cycles[slot as usize] = None;
        }
        self.slots.release(req_id);
        self.contexts.remove(&req_id);
    }
}

/// A block drafter's passes over a step ([`BlockStep`]), encoded in its target's command buffer
/// after the target's forward and sampler: the target's policy over its sampled verify rows, the
/// acceptance, the commit, then the block draft.
struct BlockPassesEncoder<'a> {
    step: &'a BlockStep,
    /// The rows each forward samples where its request names none: the worker's, lent for the
    /// step.
    sampled: &'a mut ::scratchy_serving_engine::spec_decode::SampledRows,
    /// A commit's device inputs, refilled a commit at a time: the worker's, lent for the step.
    inputs: &'a mut Vec<DeviceInput>,
    model: &'a scratchy_target_metal::OntoModel,
    /// The target's KV cache: the drafter's forwards read none (its rings are its KV).
    kv_cache: &'a KvCachePool,
    dflash2: &'a mut Dflash2,
    /// The drafter's device ([`HeadDevice`]), lent for the step: reached for a forward in the
    /// arena of the target's pool, which its forward hands the passes.
    device: &'a mut HeadDevice,
    /// The drafter's forwards on their worker, from the step's first ([`HeadPassesEncoder::onto`]).
    onto: Option<Onto<'a>>,
    /// The step's cycle lanes, once its inputs are written into the cycle buffer: none for a step
    /// without a block.
    lanes: Option<scratchy_target_metal::dflash2::Lanes>,
}

impl<'a> BlockPassesEncoder<'a> {
    fn layout(&self) -> scratchy_target_metal::dflash2::CycleLayout {
        self.dflash2.cycle_layout
    }

    fn buffer(&self) -> &scratchy_target_metal::mtl4_dispatch::Buffer {
        &self.dflash2.cycle_buffer
    }

    /// Encode the passes onto `enc` after the target's forward, which picked its tokens into
    /// `tokens` (one `u32` a sampled row) from its `outputs`' logits and captured its rows.
    fn encode(
        &mut self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        tokens: &scratchy_target_metal::mtl4_dispatch::Buffer,
        outputs: scratchy_target_metal::model::FollowupOutputs<'_>,
    ) -> Result<(), String> {
        use ::objc2_metal::MTLBuffer as _;
        use scratchy_target_metal::interpreter::metal::DraftInputs;
        let step = self.step;
        let captured = (outputs.captured).ok_or("a DFlash2 drafter's target captured no rows")?;
        let captured = retained(captured);
        let buffer = self.buffer().clone();
        let block = step.passes.block();
        let layout = self.layout();
        let base = buffer.gpuAddress();
        // 1. The target's policy over the sampled lanes' verify rows, then the acceptance: their
        // inputs written by the host first, which mints the step's lanes, and each verifying lane's
        // candidates and their probabilities copied from its ring slot's cycle.
        self.lanes = block.map(|block| {
            let inputs = scratchy_target_metal::dflash2::CycleInputs {
                verify: &step.verify,
                drafted: &block.drafted,
            };
            // SAFETY: the buffer is the one laid out by `layout`, and no command buffer reads it
            // (the step before this one is done).
            unsafe { layout.write(&buffer, inputs) }
        });
        if let Some(lanes) = self.lanes {
            let verifying = (step.verify.iter().zip(&step.block_slots).enumerate())
                .filter(|(_, (l, _))| l.drafts > 0)
                .map(|(lane, (_, &slot))| (lane, slot));
            // SAFETY: as the write's.
            let verified = unsafe { layout.verified(&buffer, verifying) };
            (self.dflash2.copies).encode(enc, &buffer, verified);
            if (step.verify.iter()).any(|l| l.sampling != 0 && l.drafts > 0) {
                let logits = outputs.logits.gpuAddress();
                let bindings = layout.sampling(base, logits, tokens.gpuAddress());
                (self.dflash2.sampling).encode(enc, &bindings, lanes);
            }
            let accept = layout.accept(base, tokens.gpuAddress());
            (self.dflash2.accept).encode(enc, &accept, lanes);
        }
        // 2. The rings a restore gives back: each window from its snapshot, then the rings rebuilt
        // from it (Splash `addDraftRebuild`, Runtime.cpp:1556-1564, ahead of the command's rows).
        let window = self.dflash2.window;
        let rings = self.dflash2.rings.windows().buffer();
        let snapshots = (self.dflash2.snapshot_windows.as_ref()).map(|w| &*w.buffer);
        let copies = |taken: &[WindowSnapshot], to_ring: bool| -> Result<Vec<_>, String> {
            let snapshots = snapshots.ok_or("a DFlash2 snapshot without snapshot windows")?;
            Ok((taken.iter())
                .map(|t| {
                    let (ring_at, snapshot_at) = (
                        t.ring_slot as usize * window.bytes(),
                        t.block * window.bytes(),
                    );
                    let (from, from_at, to, to_at) = match to_ring {
                        true => (snapshots, snapshot_at, &**rings, ring_at),
                        false => (&**rings, ring_at, snapshots, snapshot_at),
                    };
                    scratchy_target_metal::dflash2::WindowCopy {
                        from,
                        from_at,
                        to,
                        to_at,
                        len: window.bytes(),
                    }
                })
                .collect())
        };
        if !step.restores.is_empty() {
            scratchy_target_metal::dflash2::encode_window_copies(
                enc,
                &copies(&step.restores, true)?,
            );
        }
        for (rebuild, slots) in &step.rebuilds {
            let req = rebuild.request();
            let draft = DraftInputs {
                ring_slots: slots,
                lane_params: &[],
                cycle: false,
            };
            let rows = (req.sampled_into(self.sampled)).map_err(|e| e.to_string())?;
            let ctx = head_ctx(self.kv_cache, &req, &[], Reads::Rebuild, rows)
                .with_draft(&self.dflash2.rings, draft);
            // SAFETY: every view points at the step's vectors, alive for the call; the forward is
            // encoded onto `enc`, which the target's command buffer outlives.
            unsafe {
                Self::play(
                    (self.model, &mut *self.device),
                    &mut self.onto,
                    &ctx,
                    NumTokens::from(req.num_tokens as u32),
                    enc,
                    &outputs,
                )
            }?;
        }
        // 3. The snapshots the step saves take their sequences' windows as the step finds them.
        if !step.saves.is_empty() {
            scratchy_target_metal::dflash2::encode_window_copies(enc, &copies(&step.saves, false)?);
        }
        // 4. The commits over the step's rows: the target's captured rows, and a cycle's retained
        // counts. After each, the snapshots whose window its rows complete take those rows.
        let row_bytes = self.dflash2.captured_row_bytes;
        for ((commit, slots), saved) in (step.passes.commits().iter())
            .zip(&step.commit_slots)
            .zip(&step.saved_after)
        {
            if !commit.steps.is_empty() {
                let inputs = &mut *self.inputs;
                inputs.clear();
                inputs.extend((commit.hidden_rows.iter()).map(|&(row, step_row, n)| {
                    let (row, step_row, n) = (row as usize, step_row as usize, n as usize);
                    DeviceInput::hidden_rows(&captured, step_row, row, n, row_bytes)
                }));
                if commit.cycle {
                    let lanes = self.lanes.ok_or("a cycle's commit without its block")?;
                    let retained: [DeviceInput; Dflash2::COMMIT_INPUTS] =
                        [layout.retained_input(&buffer, lanes)];
                    inputs.extend(retained);
                }
                let req = commit.request();
                let draft = DraftInputs {
                    ring_slots: slots,
                    lane_params: &[],
                    cycle: commit.cycle,
                };
                let rows = (req.sampled_into(self.sampled)).map_err(|e| e.to_string())?;
                let ctx = head_ctx(self.kv_cache, &req, inputs, Reads::CacheWrites, rows)
                    .with_draft(&self.dflash2.rings, draft);
                // SAFETY: as the rebuild's.
                unsafe {
                    Self::play(
                        (self.model, &mut *self.device),
                        &mut self.onto,
                        &ctx,
                        NumTokens::from(req.num_tokens as u32),
                        enc,
                        &outputs,
                    )
                }?;
            }
            let snapshots = snapshots.ok_or("a DFlash2 snapshot without snapshot windows");
            let rows: Vec<_> = (saved.iter())
                .flat_map(|s| {
                    let (ring_at, snapshot_at) = (
                        s.snapshot.ring_slot as usize * window.bytes(),
                        s.snapshot.block * window.bytes(),
                    );
                    (window.runs(s.from, s.to).into_iter())
                        .map(move |(at, len)| (ring_at + at, snapshot_at + at, len))
                })
                .collect();
            if !rows.is_empty() {
                let snapshots = snapshots?;
                let copies: Vec<_> = (rows.iter())
                    .map(
                        |&(from_at, to_at, len)| scratchy_target_metal::dflash2::WindowCopy {
                            from: rings,
                            from_at,
                            to: snapshots,
                            to_at,
                            len,
                        },
                    )
                    .collect();
                scratchy_target_metal::dflash2::encode_window_copies(enc, &copies);
            }
        }
        // 5. The block draft over each lane's next block, its tokens and positions the device's;
        // then each lane's selection kept in its ring slot's cycle for the step that verifies it.
        if let (Some(block), Some(lanes)) = (block.filter(|b| b.drafts), self.lanes) {
            let inputs: [DeviceInput; Dflash2::BLOCK_INPUTS] = layout.block_inputs(&buffer, lanes);
            let req = block.request();
            let draft = DraftInputs {
                ring_slots: &step.block_slots,
                lane_params: &step.lane_params,
                cycle: false,
            };
            let rows = (req.sampled_into(self.sampled)).map_err(|e| e.to_string())?;
            let ctx = head_ctx(self.kv_cache, &req, &inputs, Reads::Result, rows)
                .with_draft(&self.dflash2.rings, draft);
            // SAFETY: as the rebuild's.
            unsafe {
                Self::play(
                    (self.model, &mut *self.device),
                    &mut self.onto,
                    &ctx,
                    NumTokens::from(req.num_tokens as u32),
                    enc,
                    &outputs,
                )
            }?;
            let selection = (self.onto.as_ref())
                .and_then(|o| o.outputs().draft_selection)
                .ok_or("a DFlash2 block draft selected nothing")?;
            let blocks = (step.block_slots.iter().enumerate()).map(|(lane, &slot)| (lane, slot));
            // SAFETY: as the write's: this step's command buffer, which reads it, is not committed.
            let kept = unsafe { layout.keep(&buffer, &selection, blocks) };
            (self.dflash2.copies).encode(enc, &buffer, kept);
        }
        match self.onto {
            Some(_) => Ok(()),
            None => Err("a DFlash2 step that plays no drafter forward".into()),
        }
    }

    /// Encode a drafter forward of `num_tokens` rows by `ctx` onto `enc`, the command buffer of
    /// the target's forward that left `target`: the step's first builds the drafter's pool in its
    /// target's arena; the rest follow it on the same worker.
    ///
    /// # Safety
    /// Same as [`scratchy_target_metal::OntoForwards::metal_forward_onto`].
    unsafe fn play(
        (model, device): (&'a scratchy_target_metal::OntoModel, &mut HeadDevice),
        onto: &mut Option<Onto<'a>>,
        ctx: &scratchy_target_metal::OntoCtx<'_>,
        num_tokens: NumTokens,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        target: &scratchy_target_metal::model::FollowupOutputs<'_>,
    ) -> Result<(), String> {
        if let Some(onto) = onto {
            // SAFETY: the caller's.
            return unsafe { onto.then(ctx, num_tokens, enc) }
                .map_err(|e| format!("Onto::then: {e}"));
        }
        // The drafter's pool is built at its first forward, in the arena of the target's pool,
        // whose forward this rides; its forwards stage by that forward's ring slot.
        let device = device.in_arena(target.hosted);
        // SAFETY: the caller's.
        *onto = Some(
            unsafe {
                model.forwards().metal_forward_onto(
                    ctx,
                    scratchy_target_metal::ForwardDeviceHandle::new(device),
                    num_tokens,
                    enc,
                    target.slot,
                )
            }
            .map_err(|e| e.to_string())?,
        );
        Ok(())
    }

    /// Each lane's retained rows and accepted drafts, into `out`, once the command buffer is done.
    fn verified_into(&self, out: &mut Vec<(u32, u32)>) {
        let (Some(lanes), buffer) = (self.lanes, self.buffer()) else {
            return;
        };
        // SAFETY: the command buffer that wrote them is done (the caller's).
        unsafe { self.layout().verified_into(buffer, lanes, out) }
    }

    /// The block draft's selection the host reads ([`BlockSelection`]), once the command buffer it
    /// ran in is done. Its candidates and their probabilities stay on the device
    /// ([`Dflash2::cycles`]).
    fn selection(
        &self,
        left: scratchy_target_metal::model::OntoOutputs<'_>,
    ) -> Option<BlockSelection> {
        let block = (self.step.passes.block()).filter(|b| b.drafts)?;
        let left = left.draft_selection?;
        let selection = BlockSelection {
            tokens: retained(left.tokens),
            verify_rows: retained(left.verify_rows),
            proposals: block.lanes.len() * self.dflash2.drafter.budget.drafts,
            lanes: block.lanes.len(),
        };
        if tracing::enabled!(tracing::Level::DEBUG) {
            // SAFETY: the drafter's outputs hold its bucket's lanes' selection, and the command
            // buffer that wrote them is done.
            let confidence = unsafe { BlockSelection::read(left.confidence, selection.proposals) };
            let confidence = confidence
                .iter()
                .map(|&c| f32::from_bits(c))
                .collect::<Vec<f32>>();
            tracing::debug!("DFlash2 confidence {confidence:?}");
        }
        Some(selection)
    }
}

/// A block draft's selection the host reads, where the drafter left it — each lane's proposals
/// (`budget drafts` a lane) and the rows of its block its next verify checks — read in place,
/// never copied out: the drafter's outputs, written by the step's command buffer, which is done,
/// and written again only by a later step's, which a step's [`HeadOutcome`] (cleared at its
/// start) never outlives.
struct BlockSelection {
    tokens: scratchy_target_metal::mtl4_dispatch::Buffer,
    verify_rows: scratchy_target_metal::mtl4_dispatch::Buffer,
    proposals: usize,
    lanes: usize,
}

impl BlockSelection {
    /// `len` words at the front of `buffer`.
    ///
    /// # Safety
    /// `buffer` holds `len` words, written by a command buffer that is done, and none writes it
    /// while the slice lives.
    unsafe fn read(
        buffer: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTLBuffer>,
        len: usize,
    ) -> &[u32] {
        use ::objc2_metal::MTLBuffer as _;
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u32>(), len) }
    }

    /// Each lane's proposals, `budget drafts` a lane.
    fn tokens(&self) -> &[u32] {
        // SAFETY: the drafter's outputs hold its lanes' proposals, written by the step's command
        // buffer, which is done; no later step's runs while this step's outcome is read.
        unsafe { Self::read(&self.tokens, self.proposals) }
    }

    /// The rows of each lane's block its next verify checks.
    fn verify_rows(&self) -> &[u32] {
        // SAFETY: as `Self::tokens`'.
        unsafe { Self::read(&self.verify_rows, self.lanes) }
    }
}

/// The rotary cos/sin rows `table` holds at `positions`, one a position, as their recipe.
fn rope_rows<'p>(
    table: &'static scratchy_target_metal::interpreter::metal::MropeTable,
    positions: &'p [u32],
) -> scratchy_target_metal::interpreter::metal::RopeRows<'p> {
    use scratchy_target_metal::interpreter::metal::{Positions, RopeRows};
    RopeRows {
        positions: Positions::Flat(positions),
        table,
    }
}

/// Write `table`'s rotary cos/sin row at `position` — an MRoPE model's, which reads it in place of
/// its position — over `out`, the row's bytes.
fn rope_row(
    table: &'static scratchy_target_metal::interpreter::metal::MropeTable,
    position: u32,
    out: &mut [u8],
) {
    rope_rows(table, std::slice::from_ref(&position)).fill(out);
}

/// A step behind a speculative one's table, per kept count `a` (`0..=k`), in order: a variant of
/// `row` words, what `f` writes of the rows `d = k - a` positions earlier.
fn kept_variants(
    k: usize,
    row: usize,
    f: &dyn Fn(u32, &mut [u32]),
) -> impl FnOnce(&mut [u32]) + '_ {
    move |words: &mut [u32]| {
        if row == 0 {
            return;
        }
        for (a, variant) in words.chunks_exact_mut(row).enumerate() {
            f((k - a) as u32, variant);
        }
    }
}

/// `table`'s rope rows of `row` words, one a position from `from` on, filling the table.
fn rope_window(
    table: &'static scratchy_target_metal::interpreter::metal::MropeTable,
    from: u32,
    row: usize,
) -> impl FnOnce(&mut [u32]) {
    move |words: &mut [u32]| {
        for (j, w) in words.chunks_exact_mut(row).enumerate() {
            rope_row(table, from + j as u32, words_as_bytes_mut(w));
        }
    }
}

/// `words`' bytes, written in place.
fn words_as_bytes_mut(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: `u32` has no padding and every byte pattern is one; the slice covers exactly the
    // words' bytes, borrowed mutably for as long.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), size_of_val(words)) }
}

/// The passes a step runs after its target, as encoded in its command buffer.
enum HeadEncoder<'a> {
    Mtp(Box<HeadPassesEncoder<'a>>),
    Block(BlockPassesEncoder<'a>),
}

/// What a step's passes after its target leave for the host: an MTP head's drafts, or a block
/// drafter's selection and each lane's retained rows and accepted drafts. A step's
/// ([`StepScratch`]) is cleared and refilled in place, its room grown to the widest step's.
#[derive(Default)]
struct HeadOutcome {
    drafts: Vec<u32>,
    selection: Option<BlockSelection>,
    verified: Vec<(u32, u32)>,
}

impl HeadOutcome {
    /// None yet, the room kept.
    fn clear(&mut self) {
        self.drafts.clear();
        self.selection = None;
        self.verified.clear();
    }
}

impl<'a> HeadEncoder<'a> {
    fn encode(
        &mut self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        tokens: &scratchy_target_metal::mtl4_dispatch::Buffer,
        outputs: scratchy_target_metal::model::FollowupOutputs<'_>,
    ) -> Result<(), String> {
        match self {
            Self::Mtp(h) => {
                let hidden = retained(outputs.hidden);
                let left = TargetLeft {
                    tokens,
                    hidden: &hidden,
                    hosted: outputs.hosted,
                    slot: outputs.slot,
                };
                h.encode(enc, left)
            }
            Self::Block(b) => b.encode(enc, tokens, outputs),
        }
    }

    /// What the passes left, into `out` (cleared), once the command buffer they ran in is done:
    /// an MTP head's drafts from its chain buffer, a block drafter's from its last forward's
    /// outputs and its cycle buffer.
    fn outcome_into(&self, out: &mut HeadOutcome) {
        out.clear();
        match self {
            Self::Mtp(h) => h.drafts_into(&mut out.drafts),
            Self::Block(b) => {
                out.selection = (b.onto.as_ref()).and_then(|onto| b.selection(onto.outputs()));
                b.verified_into(&mut out.verified);
            }
        }
    }
}

/// An MTP head forward's context over `req` on its KV cache, its `device_inputs` landing over the
/// host's.
/// A step's block ids by KV group: the full group's at its (page-unified) block size, and each
/// sliding group's (gemma4 SWA) at the sliding one.
#[derive(Clone, Copy)]
struct StepBlocks<'a> {
    full: &'a scratchy_core_common::RaggedRows<usize>,
    full_block_size: usize,
    sliding: &'a [scratchy_core_common::RaggedRows<usize>],
    sliding_block_size: usize,
}

/// A step's sliding KV groups' block tables (gemma4 SWA), for a head that reads its target's KV:
/// per group, `seqs` rows of `stride` entries.
#[derive(Default)]
struct StepTables {
    groups: Vec<Vec<u32>>,
    stride: usize,
}

impl StepTables {
    fn of(req: &::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'_>) -> Self {
        Self {
            groups: req
                .sliding_block_tables
                .iter()
                .map(|t| t.to_vec())
                .collect(),
            stride: req.block_table_stride,
        }
    }

    /// Each group's table rows of the step's sequences `steps`, and a slot mapping of `tokens`
    /// sentinels per group: the head writes no KV.
    fn rows(&self, steps: &[usize], tokens: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let stride = self.stride;
        let tables = (self.groups.iter())
            .map(|g| {
                (steps.iter())
                    .flat_map(|&i| g[i * stride..][..stride].to_vec())
                    .collect()
            })
            .collect();
        let slots = self.groups.iter().map(|_| vec![u32::MAX; tokens]).collect();
        (tables, slots)
    }
}

/// Borrowed slices of `v`'s vectors.
fn refs(v: &[Vec<u32>]) -> Vec<&[u32]> {
    v.iter().map(Vec::as_slice).collect()
}

/// A pass's forward of `req`, sampling `sampled_rows` ([`scratchy_serving_engine::spec_decode::ForwardArgmaxRequest::sampled_into`]).
fn head_ctx<'c>(
    kv_cache: &'c KvCachePool,
    req: &'c ::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest<'c>,
    device_inputs: &'c [DeviceInput],
    reads: scratchy_target_metal::ForwardReads,
    sampled_rows: &'c [u32],
) -> scratchy_target_metal::OntoCtx<'c> {
    // The request's host slices, one position a token.
    scratchy_target_metal::OntoCtx::new(
        scratchy_target_metal::StepTokens {
            num_tokens: NumTokens(req.num_tokens as u32),
            input_ids: req.input_ids,
            positions: scratchy_target_metal::Positions::Flat(req.positions),
            cu_seqlens_q: req.cu_seqlens_q,
            kv: scratchy_target_metal::KvSlots {
                slot_mapping: req.slot_mapping,
                seqused_k: req.seqused_k,
                block_table: req.block_table,
                // A head reading its target's KV reads each layer's group's table (gemma4 SWA).
                sliding_slot_mappings: req.sliding_slot_mappings,
                sliding_block_tables: req.sliding_block_tables,
            },
        },
        (req.max_seqlen_q, req.max_seqlen_k),
        kv_cache,
        sampled_rows,
        device_inputs,
        reads,
    )
}

/// A step's logprobs entries ([`scratchy_target_metal::logprobs`]): the emitting rows of each
/// request that asks for logprobs, in request order, each with its request's index.
struct LogprobsStep {
    entries: Vec<(usize, u32)>,
    layout: scratchy_target_metal::logprobs::LogprobsLayout,
}

/// The step's logprobs pass (`step`'s entries' rows written into `buffer`, grown to hold them);
/// `None` when no request of the step asks for logprobs.
fn logprobs_pass<'k>(
    step: Option<&LogprobsStep>,
    kernels: Option<&'k mut scratchy_target_metal::logprobs::LogprobsKernels>,
    buffer: &mut Option<scratchy_target_metal::residency::Pinned>,
    device: &scratchy_target_metal::mtl4_dispatch::Device,
    residency: &scratchy_target_metal::residency::MetalResidencySet,
) -> Option<LogprobsPass<'k>> {
    let step = step?;
    let kernels = kernels?;
    let row_bytes = kernels.row_bytes();
    if reserve_pinned(buffer, device, residency, step.layout.total as usize) {
        residency.commit();
    }
    let buffer = (**buffer.as_ref()?).clone();
    let rows: Vec<u32> = step.entries.iter().map(|&(_, row)| row).collect();
    step.layout.write_rows(&buffer, &rows);
    Some(LogprobsPass {
        kernels,
        buffer,
        layout: step.layout,
        rows,
        row_bytes,
        raw: None,
    })
}

/// A prompt-scoring tile's prompt logprobs entries: each scored logits row with its request's
/// index, the prompt position it predicts, and that position's prompt token, which the row is
/// scored at.
struct PromptLogprobsStep {
    entries: Vec<PromptEntry>,
    layout: scratchy_target_metal::logprobs::LogprobsLayout,
}

/// One prompt row a step scores: step row `step_row` of request `req` predicts prompt token
/// `token`, at prompt position `position` (at least 1).
#[derive(Clone, Copy, Debug)]
struct PromptRow {
    req: usize,
    step_row: u32,
    position: usize,
    token: u32,
}

/// One prompt row a prompt-scoring tile scores: its logits row `row` (the tile's) of request
/// `req` predicts prompt token `token`, at prompt position `position` (at least 1).
#[derive(Clone, Copy, Debug)]
struct PromptEntry {
    req: usize,
    row: u32,
    position: usize,
    token: u32,
}

impl PromptLogprobsStep {
    /// Where the token table sits in the buffer: past the layout, a token a logits row through the
    /// highest scored one (the kernel reads `tokens[row]`).
    fn tokens_offset(&self) -> u64 {
        self.layout.total.next_multiple_of(16)
    }

    fn total(&self) -> u64 {
        let rows = self
            .entries
            .iter()
            .map(|e| u64::from(e.row) + 1)
            .max()
            .unwrap_or(0);
        self.tokens_offset() + rows * 4
    }
}

/// The step's prompt logprobs pass: `step`'s rows and, at each, the prompt token it is scored at,
/// written into `buffer` (grown to hold them), and the token table's address. `None` when the step
/// scores no prompt rows.
fn prompt_logprobs_pass<'k>(
    step: Option<&PromptLogprobsStep>,
    kernels: Option<&'k mut scratchy_target_metal::logprobs::LogprobsKernels>,
    buffer: &mut Option<scratchy_target_metal::residency::Pinned>,
    device: &scratchy_target_metal::mtl4_dispatch::Device,
    residency: &scratchy_target_metal::residency::MetalResidencySet,
) -> Option<(LogprobsPass<'k>, u64)> {
    use ::objc2_metal::MTLBuffer as _;
    let step = step?;
    let kernels = kernels?;
    let row_bytes = kernels.row_bytes();
    if reserve_pinned(buffer, device, residency, step.total() as usize) {
        residency.commit();
    }
    let buffer = (**buffer.as_ref()?).clone();
    let rows: Vec<u32> = step.entries.iter().map(|e| e.row).collect();
    step.layout.write_rows(&buffer, &rows);
    // SAFETY: the buffer is host-visible and holds `total` bytes (reserved above), and no command
    // buffer reads it while the host writes (the step's is encoded after).
    unsafe {
        let table = buffer
            .contents()
            .as_ptr()
            .cast::<u8>()
            .add(step.tokens_offset() as usize)
            .cast::<u32>();
        for e in &step.entries {
            table.add(e.row as usize).write(e.token);
        }
    }
    let tokens = buffer.gpuAddress() + step.tokens_offset();
    let pass = LogprobsPass {
        kernels,
        buffer,
        layout: step.layout,
        rows,
        row_bytes,
        raw: None,
    };
    Some((pass, tokens))
}

/// The logprobs pass of a target's command buffer: scores its entries once the step's tokens are
/// final, after the sampler.
struct LogprobsPass<'k> {
    /// The worker's `LogprobsKernels`, lent for the forward.
    kernels: &'k mut scratchy_target_metal::logprobs::LogprobsKernels,
    buffer: scratchy_target_metal::mtl4_dispatch::Buffer,
    layout: scratchy_target_metal::logprobs::LogprobsLayout,
    /// The logits rows it scores, and their width.
    rows: Vec<u32>,
    row_bytes: u64,
    /// Where its rows' raw logits are set aside, on a step whose grammar mask overwrites the
    /// logits; `None` scores the logits themselves.
    raw: Option<scratchy_target_metal::mtl4_dispatch::Buffer>,
}

impl LogprobsPass<'_> {
    /// This pass scoring its rows' raw logits, set aside in `raw` (grown to hold them).
    fn with_raw(
        mut self,
        raw: &mut Option<scratchy_target_metal::residency::Pinned>,
        device: &scratchy_target_metal::mtl4_dispatch::Device,
        residency: &scratchy_target_metal::residency::MetalResidencySet,
    ) -> Self {
        let rows = self.rows.iter().max().map_or(0, |&r| u64::from(r) + 1);
        if reserve_pinned(raw, device, residency, (rows * self.row_bytes) as usize) {
            residency.commit();
        }
        self.raw = raw.as_ref().map(|r| (**r).clone());
        self
    }

    /// Set its rows' raw logits aside from `logits` (with a place to set them aside), before
    /// anything overwrites them.
    fn set_aside(
        &self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        logits: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTLBuffer>,
    ) {
        if let Some(raw) = &self.raw {
            scratchy_target_metal::logprobs::encode_raw_copies(
                enc,
                logits,
                raw,
                &self.rows,
                self.row_bytes,
            );
        }
    }

    /// Encode the scoring of the logits rows at `logits` and the tokens at `tokens` (one a row).
    fn encode(
        &mut self,
        enc: &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        logits: u64,
        tokens: u64,
    ) {
        use ::objc2_metal::MTLBuffer as _;
        let base = self.buffer.gpuAddress();
        let logits = self.raw.as_ref().map_or(logits, |raw| raw.gpuAddress());
        let addresses = self.layout.addresses(base, logits, tokens);
        let entries = self.layout.entries;
        scratchy_target_metal::logprobs::encode(self.kernels, enc, &addresses, entries);
    }
}

/// Guarantee the one-time aligned-sidecar build survives process exit
/// Releases the wired GPU residency if the guarded scope unwinds due to a panic.
///
/// A worker-thread panic (e.g. a GPU command-buffer error the generated forward
/// `.expect()`s — `ExecutionFailed(MTLCommandBufferStatus(5))`) unwinds under
/// `panic = "unwind"` WITHOUT raising a signal, so it bypasses ec877a03's
/// graceful teardown (SIGTERM → `worker.shutdown()`). The process is then left
/// holding `requestResidency`-pinned GPU pages (a zombie server) that orphan on
/// the eventual `kill -9`. Dropping this guard while the worker frame unwinds
/// runs the SAME idempotent `MetalResidencySet::shutdown()` the graceful path
/// uses, so the wired memory is released deterministically instead. On a normal
/// return `thread::panicking()` is false, so it's a no-op.
struct ResidencyPanicGuard {
    /// The allocator's residency set and its weights' set; `None` before the device is built.
    sets: Option<[scratchy_target_metal::residency::MetalResidencySet; 2]>,
}

impl Drop for ResidencyPanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            for set in self.sets.iter().flatten() {
                set.shutdown();
            }
        }
    }
}

/// One step's greedy argmax: its output, a token per row, and the row count it reads.
struct ArgmaxSlot {
    out: scratchy_target_metal::residency::Pinned,
    consts: scratchy_target_metal::residency::Pinned,
}

// SAFETY: as for `MetalWorker`, the markers objc2's buffers lack. The host reads `out` only once the
// step that writes it is done (`InFlight::wait`), and writes `consts` only while no step reads it.
unsafe impl Send for ArgmaxSlot {}
unsafe impl Sync for ArgmaxSlot {}

/// One of `slots` nothing else holds, with room for `rows` tokens — grown, or added, if none has.
fn free_argmax_slot(
    slots: &mut Vec<Arc<ArgmaxSlot>>,
    device: &scratchy_target_metal::mtl4_dispatch::Device,
    residency: &scratchy_target_metal::residency::MetalResidencySet,
    rows: usize,
) -> Arc<ArgmaxSlot> {
    let bytes = rows.max(1) * size_of::<u32>();
    let free = slots.iter().position(|s| Arc::strong_count(s) == 1);
    if let Some(i) = free.filter(|&i| slots[i].out.length() >= bytes) {
        return Arc::clone(&slots[i]);
    }
    let pin = |bytes| {
        residency.pin(scratchy_target_metal::mtl4_dispatch::shared_zeroed(
            device, bytes,
        ))
    };
    let slot = Arc::new(ArgmaxSlot {
        out: pin(bytes),
        consts: pin(size_of::<u32>()),
    });
    match free {
        Some(i) => slots[i] = Arc::clone(&slot),
        None => slots.push(Arc::clone(&slot)),
    }
    residency.commit();
    slot
}

/// The snapshots a step reads back from disk, put into their slots once its forward is committed
/// ([`MetalWorker::begin_fills`]).
#[derive(Default)]
struct Fills {
    moves: Vec<Fill>,
    /// The steps in flight as the step began, which may still read a slot a fill rewrites.
    ahead: Vec<Arc<InFlight>>,
}

/// One snapshot a step reads back from disk slot `disk` into slot `slot`, as prefix `key`'s.
struct Fill {
    slot: usize,
    disk: usize,
    key: u64,
    /// Its read under way on a thread of its own, or why it could not start; `None` for a step
    /// that runs no tokens, which reads it on the worker's thread.
    behind: Option<Result<crate::snapshot_disk::Reading, String>>,
}

/// ⭐ A STEP COMMITTED WITHOUT WAITING FOR IT: the tokens its rows sampled are on the device until it
/// is read — by the worker ([`MetalWorker::resolve_oldest`]) and by the engine resolving its output
/// ([`StepReadback`]). The room of one of the worker's ring ([`StepScratch::readbacks`]), its rows
/// taken once and rewritten a step; every holder holds it armed with its step ([`ArmedRead`],
/// `Armed`), which the ring lets go when it re-arms the readback.
struct StepRead {
    /// `(request, argmax row)` of each row a plain step samples a token at ([`ReadKind::Plain`]).
    rows: Bounded<(RequestId, usize)>,
}

/// What a [`StepRead`] reads, while it is held: its step's command buffer, the argmax it wrote,
/// and how its tokens lie there.
struct ArmedRead {
    done: Arc<InFlight>,
    argmax: Arc<ArgmaxSlot>,
    kind: ReadKind,
}

/// How a read step's tokens lie in its argmax.
enum ReadKind {
    /// One at each of its read's rows. `lead`: the step it is behind, a speculative one, when it
    /// has no chain of its own — waited on before its tokens are read ([`MetalWorker::lead_of`]).
    Plain { lead: Option<Arc<InFlight>> },
    /// A speculative step's: the drafts it keeps and the target's next ([`SpecFlight`]), its lead
    /// its own.
    Spec(SpecFlight),
}

impl StepRead {
    /// Room for a row of each of `seqs` sequences.
    fn with_room(seqs: Bound) -> Self {
        Self {
            rows: Bounded::new(seqs),
        }
    }
}

impl ArmedRead {
    /// A plain step's argmax, whole, once its command buffer is done — and its `lead`'s, whose
    /// words its first row was read from on the device.
    fn sampled(&self, lead: Option<&InFlight>) -> Result<&[u32], ForwardError> {
        if let Some(lead) = lead {
            lead.wait()?;
        }
        self.done.wait()?;
        Ok(argmax_words(&self.argmax))
    }
}

impl ::scratchy_serving_engine::executor::StepReadback for StepRead {
    type Step = ArmedRead;
    fn read_into(
        &self,
        armed: &ArmedRead,
        rows: &mut ::scratchy_serving_engine::executor::StepTokens,
        drafts: &mut ::scratchy_serving_engine::executor::DraftRows,
    ) -> Result<(), ::scratchy_serving_engine::executor::StepReadFailed> {
        use ::scratchy_serving_engine::executor::StepReadFailed;
        match &armed.kind {
            ReadKind::Spec(spec) => {
                let (tokens, d) = (spec.read(&armed.done, &armed.argmax))
                    .map_err(|e| StepReadFailed::new(e.to_string()))?;
                rows.rows_mut()[0].extend_from_slice(tokens);
                drafts.put(spec.req_id, d);
            }
            ReadKind::Plain { lead } => {
                let words = (armed.sampled(lead.as_deref())).map_err(StepReadFailed::new)?;
                let tokens = self.rows.iter().map(|&(_, row)| words[row]);
                ::scratchy_serving_engine::executor::push_one_per_row(rows, tokens);
            }
        }
        Ok(())
    }
}

/// The words of `argmax`'s buffer, read in place.
fn argmax_words(argmax: &ArgmaxSlot) -> &[u32] {
    // SAFETY: the buffer is shared storage of `length()` bytes; the caller reads it once the step
    // that wrote it is done.
    unsafe {
        std::slice::from_raw_parts(
            argmax.out.contents().as_ptr().cast::<u32>(),
            argmax.out.length() / size_of::<u32>(),
        )
    }
}

/// A speculative step committed without waiting ([`SpecPipeline`]): its one request's rows, from
/// `first`, and its chain — the drafts its head made, how many of its own it kept.
#[derive(Clone)]
struct SpecFlight {
    req_id: RequestId,
    first: usize,
    rows: usize,
    k: usize,
    chain: Arc<ChainBuffer>,
    accepted_at: usize,
    drafts_at: usize,
    /// The step this one is behind ([`SpecTail`]), whose chain its rows were selected by.
    lead: Option<Arc<InFlight>>,
}

impl SpecFlight {
    /// Once its command buffer is done: its tokens (the target's at its rows up to the last kept
    /// draft's, and the next), and the drafts its head made.
    fn read<'a>(
        &'a self,
        done: &InFlight,
        argmax: &'a ArgmaxSlot,
    ) -> Result<(&'a [u32], &'a [u32]), SpecReadError> {
        // A step behind another selected its rows on the device by that one's chain: if that
        // one failed, so does this one, its rows picked by words the failed step never wrote.
        if let Some(lead) = &self.lead {
            lead.wait()?;
        }
        done.wait()?;
        let chain: &'a ChainBuffer = &self.chain;
        let words = |at: usize, len: usize| -> &'a [u32] {
            // SAFETY: `at..at + 4 len` lies in the chain's sections, which the done command buffer
            // wrote.
            unsafe {
                let base = chain
                    .0
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<u32>();
                std::slice::from_raw_parts(base, len)
            }
        };
        // The count of drafts kept is the GPU's own word, and sizes an unchecked host read of the
        // argmax buffer, which holds this step's `rows`: the read through `first + kept + 1` must
        // stay within them (the bound the chain kernel keeps, and `resolve_oldest`'s draft count).
        let kept = words(self.accepted_at, 1)[0] as usize;
        if self.first + kept + 1 > self.rows {
            return Err(SpecReadError::KeptPastRows {
                kept,
                rows: self.rows,
            });
        }
        let out = &argmax_words(argmax)[..self.first + kept + 1];
        Ok((&out[self.first..], words(self.drafts_at, self.k)))
    }
}

/// Why a speculative step's tokens could not be read: its command buffer failed, or its chain says
/// it kept more drafts than the step has rows for, a word no chain pass that ran writes.
enum SpecReadError {
    Forward(ForwardError),
    KeptPastRows { kept: usize, rows: usize },
}

impl From<ForwardError> for SpecReadError {
    fn from(e: ForwardError) -> Self {
        Self::Forward(e)
    }
}

impl std::fmt::Display for SpecReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Forward(e) => write!(f, "{e}"),
            Self::KeptPastRows { kept, rows } => {
                write!(
                    f,
                    "a speculative step's chain kept {kept} drafts of its {rows} rows"
                )
            }
        }
    }
}

/// What a step behind a speculative one in flight reads from it on the device: its target's token
/// a row (`argmax`), the drafts its head made and how many of its own it kept (`chain`).
struct SpecTail {
    req_id: RequestId,
    first: usize,
    argmax: Arc<ArgmaxSlot>,
    chain: Arc<ChainBuffer>,
    accepted_at: usize,
    drafts_at: usize,
    /// Its command buffer, which a step behind it waits on before it reads its own.
    done: Arc<InFlight>,
}

/// A step's [`ChainLayout`] buffer.
struct ChainBuffer(scratchy_target_metal::residency::Pinned);

// SAFETY: as for `ArgmaxSlot`: the host writes a chain buffer only while no step holds it, and reads
// it only once the step that wrote it is done.
unsafe impl Send for ChainBuffer {}
unsafe impl Sync for ChainBuffer {}

/// A chain buffer of at least `bytes` no step holds: one of `slots`, or a new one replacing a free
/// smaller one (or added).
fn free_chain_buffer(
    slots: &mut Vec<Arc<ChainBuffer>>,
    device: &scratchy_target_metal::mtl4_dispatch::Device,
    residency: &scratchy_target_metal::residency::MetalResidencySet,
    bytes: usize,
) -> Arc<ChainBuffer> {
    use ::objc2_metal::MTLBuffer;
    let free = slots.iter().position(|s| Arc::strong_count(s) == 1);
    if let Some(i) = free.filter(|&i| slots[i].0.length() >= bytes) {
        return Arc::clone(&slots[i]);
    }
    let buffer = Arc::new(ChainBuffer(residency.pin(
        scratchy_target_metal::mtl4_dispatch::shared_zeroed(device, bytes.max(1)),
    )));
    match free {
        Some(i) => slots[i] = Arc::clone(&buffer),
        None => slots.push(Arc::clone(&buffer)),
    }
    residency.commit();
    buffer
}

/// Grow `slot` to a pinned, zeroed buffer of at least `bytes`, replacing (and
/// so unpinning) a smaller one. Returns whether it allocated, i.e. whether
/// `residency` needs a commit before the next command buffer.
fn reserve_pinned(
    slot: &mut Option<scratchy_target_metal::residency::Pinned>,
    device: &scratchy_target_metal::mtl4_dispatch::Device,
    residency: &scratchy_target_metal::residency::MetalResidencySet,
    bytes: usize,
) -> bool {
    use ::objc2_metal::MTLBuffer;
    if slot.as_ref().is_some_and(|p| p.length() >= bytes) {
        return false;
    }
    let buffer = scratchy_target_metal::mtl4_dispatch::shared_zeroed(device, bytes);
    *slot = Some(residency.pin(buffer));
    true
}

impl Worker for MetalWorker {
    /// Kept for the grammar factory, which is built the first time a grammar request appears; one
    /// built before is dropped, to be built again over this. A build without `guided-decoding`
    /// samples no grammar.
    fn set_grammar_vocab(
        &mut self,
        vocab: Option<&scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    ) {
        #[cfg(feature = "guided-decoding")]
        {
            self.grammar_vocab = vocab.cloned();
            self.grammar_factory = None;
        }
        #[cfg(not(feature = "guided-decoding"))]
        let _ = vocab;
    }

    fn init_device(&mut self) -> ExecutorResult<()> {
        let device = scratchy_target_metal::detect_device()
            .ok_or_else(|| ExecutorError::WorkerInit("no Metal device available".to_string()))?;
        self.metal_device = Some(std::sync::Arc::new(device));
        info!("ScratchyWorker(metal): Metal device initialized");
        Ok(())
    }

    fn prefill_bucket_max_m(&self) -> Option<u32> {
        // Set by `determine_available_memory` from the target-reactive bucket
        // selection; the engine clamps `max_num_batched_tokens` to it.
        self.metal_prefill_bucket_max_m
    }

    fn snapshot_budget(&self) -> Option<SnapshotBudget> {
        (self.gdn_state.is_some() && self.gdn_snapshot_cap > 0).then(|| SnapshotBudget {
            max_slots: self.gdn_snapshot_cap,
            disk_slots: (self.gdn_snapshot_disk.as_ref()).map_or(0, |d| d.slots()),
        })
    }

    fn sequence_state(&self) -> SequenceState {
        match self.model.as_ref().and_then(|m| m.recurrent_state()) {
            Some(_) => SequenceState::KvAndRecurrent,
            None => SequenceState::Kv,
        }
    }

    fn scores_prompts(&self) -> bool {
        // A prompt's rows are scored a tile at a time by the lm_head play of the prompt-scoring
        // bucket (`PROMPT_SCORING_ROWS`) over its prefill's final hidden states, with the logprobs
        // kernels: the bucket is one the model compiles, and one the device keeps.
        use scratchy_target_metal::interpreter::metal::{MetalRungs, PROMPT_SCORING_ROWS};
        let (Some(model), Some(dev)) = (self.model.as_deref(), self.gpu_device.as_ref()) else {
            return false;
        };
        self.logprobs_kernels.is_some()
            && dev
                .metal_bucket_max_m
                .is_none_or(|m| m >= PROMPT_SCORING_ROWS)
            && MetalRungs::of(model.metal_rungs())
                .is_ok_and(|r| r.bucket_ms().contains(&PROMPT_SCORING_ROWS))
    }

    fn max_num_seqs_override(&self) -> Option<usize> {
        // The width this worker resolved (caller's ask, or the memory-
        // affordable default) and built every pool at. Reported so the
        // scheduler admits exactly this many — one process, one number —
        // including when the flag was UNSET and the worker answered it
        // itself. `None` before `load_model`.
        self.resolved_max_num_seqs
    }

    fn align_max_num_seqs(&mut self, width: usize) {
        // DOWNWARD only, and only when the flag was unset: ranks each clamp
        // on their own `currentAllocatedSize`, so the engine hands back the
        // narrowest width and every rank builds its pools/arenas at it. An
        // explicit ask is identical on every rank and never re-clamped.
        if self.config.max_num_seqs.is_none()
            && let Some(r) = self.resolved_max_num_seqs.as_mut()
            && *r > width
        {
            info!(
                "ScratchyWorker(metal): aligning max_num_seqs {} → {width} (narrowest rank)",
                *r
            );
            *r = width;
        }
    }

    fn kv_block_bytes(&self, block: scratchy_core_common::KvBlockTokens) -> Option<usize> {
        // This worker's pool states its own block, from the model's compiled KV row, codec and
        // layout — the same cost the draft split in `determine_available_memory` divides by.
        Some(target_block_bytes(self.model.as_deref()?, block))
    }

    fn kv_layer_geometry(&self) -> Option<Vec<scratchy_core_config::LayerKvGeometry>> {
        self.model.as_deref()?.kv_layer_geometry()
    }

    fn load_model(&mut self) -> ExecutorResult<()> {
        let _t_total = std::time::Instant::now();
        let t_resolve = std::time::Instant::now();
        let model_dir = resolve_model_path(&self.config.model_path, &self.config.hub)?;
        info!(
            "ScratchyWorker(metal): resolved model dir in {:?} ({})",
            t_resolve.elapsed(),
            model_dir.display()
        );

        let t_cfg = std::time::Instant::now();
        let hf_config = HfModelConfig::from_dir(&model_dir)
            .map_err(|e| ExecutorError::WorkerInit(format!("config parse failed: {e}")))?;
        let arch = hf_config.architectures.first().cloned().unwrap_or_default();
        info!(
            "ScratchyWorker(metal): parsed hf_config in {:?} (arch = {arch})",
            t_cfg.elapsed()
        );

        // Build the metal `GpuDevice` (device + queue + allocator). The
        // allocator goes inside `GpuWeights` (consumed by `from_dir`) and
        // a parallel `Arc<MetalAllocator>` rides on `GpuDevice` for
        // dummy-tensor allocation during profiling. Both wrap the same
        // underlying `metal::Device` (cheap ObjC retain).
        let metal_dev = self
            .metal_device
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerInit("metal device not initialized".into()))?;
        let device_arc = std::sync::Arc::new(metal_dev.device.clone());
        // Single allocator shared between `GpuWeights` (loader-side
        // bump arena) and `GpuDevice.allocator` (worker-side: the
        // residency set and the codes' stores). `MetalAllocator::clone`
        // shares the underlying arena vec via `Arc<Mutex<…>>`, so a
        // weight allocated through the GpuWeights clone lives in the
        // GpuDevice clone's `MTLBuffer`s.
        let allocator = MetalAllocator::new((*device_arc).clone());
        let mut gpu_device =
            GpuDevice::new(device_arc.clone(), std::sync::Arc::new(allocator.clone()));
        // A decode step brings a row a sequence (a verify step its drafts too) of at most the batch
        // the resolver below picks, which never exceeds the requested width or the base one.
        gpu_device.max_decode_rows = Some(decode_rows(
            self.config.verify_seqs,
            (self.config.max_num_seqs)
                .unwrap_or(scratchy_serving_engine::gpu_budget::BASE_MAX_NUM_SEQS),
        ));
        let t_from_dir = std::time::Instant::now();
        let mut weights = GpuWeights::from_dir(&model_dir, allocator)
            .map_err(|e| ExecutorError::WorkerInit(format!("weight load failed: {e}")))?;
        info!(
            "ScratchyWorker(metal): GpuWeights::from_dir in {:?} ({} tensors)",
            t_from_dir.elapsed(),
            weights.len()
        );
        // A configured draft may be a multi-token-prediction head, lent the target's embedding and
        // lm_head (and its own tensors, when the target's checkpoint carries them): snapshot the
        // refs before the target's load consumes them.
        self.target_tensor_refs = self.config.draft.is_some().then(|| weights.tensor_refs());
        // The draft's weight files (its checkpoint, or the target's sidecar) map into the target's
        // weights set — it must share that set, or attention reads race the Apple pager — and so
        // before that set's residency declare below starts: a commit to the set waits for a
        // declare in flight (gemma-4-26b's assistant waited out the target's ~230 ms on a base
        // M5), where this way the one declare covers both.
        let draft = (self.config.draft.is_some())
            .then(|| self.draft_store(&arch, &hf_config, (*gpu_device.allocator).clone()))
            .transpose()?;

        // Make the weights resident while the rest of the load runs: the first forward's command
        // buffer otherwise does it before its first dispatch can start. One command buffer here,
        // which leaves the engine init's own command buffers room; the first forward then
        // finishes the job a region at a time in parallel (`execute_model`).
        let weights_set = weights.metal_allocator().weights_residency().clone();
        let resident_device = (*device_arc).clone();
        self.weights_resident.extend(
            std::thread::Builder::new()
                .name("weights-resident".into())
                .spawn(move || {
                    scratchy_target_metal::mtl4_dispatch::make_resident(
                        &resident_device,
                        &weights_set,
                    )
                })
                .ok(),
        );
        self.regions_resident_pending = true;

        // Build HF fingerprint.
        // `max_position_embeddings` is intentionally omitted (see
        // `HfFingerprint`'s doc-comment).
        let hf_fp = scratchy_forward_compiler::HfFingerprint {
            rope_scaling_type: hf_config
                .extra
                .get("rope_scaling")
                .and_then(|rs| rs.get("rope_type").or_else(|| rs.get("type")))
                .and_then(|v| v.as_str()),
            rope_scaling_hash: hf_config
                .extra
                .get("rope_scaling")
                .map(scratchy_forward_compiler::hash_json_value),
            rope_theta: hf_config.rope_theta,
        };

        let max_model_len = self
            .config
            .max_model_len
            .or(hf_config.max_position_embeddings())
            .unwrap_or(4096);

        // The load stream is `()` (`LoadStream`); the per-canonical
        // `Weights::load` body ignores the stream parameter (uploads go
        // through the allocator inside `GpuWeights`).
        let t_try_load = std::time::Instant::now();
        let model = scratchy_target_metal::try_load(
            &mut weights,
            (),
            arch.as_str(),
            1, // tp_world_size — metal is tp=1 only
            0, // tp_rank
            max_model_len,
            hf_fp,
        )
        .map_err(|e| ExecutorError::WorkerInit(format!("scratchy-forward-compiler load: {e}")))?;
        // "No compiled variant matches this checkpoint" is a different problem
        // from "this backend has no such arch", and pointed at a different fix
        // (build scope vs a missing backend) — see `ArchLoad`. #202 was the
        // second reported as the first.
        let model = match model {
            scratchy_forward_compiler::ArchLoad::Loaded(m) => m,
            scratchy_forward_compiler::ArchLoad::NoVariantMatched => {
                return Err(ExecutorError::NoVariantMatched(arch.clone()));
            }
            scratchy_forward_compiler::ArchLoad::ArchNotCompiled => {
                return Err(ExecutorError::ArchNotSupported(arch.clone()));
            }
        };
        // The model a worker serves commits its own command buffers: a head's forwards are only
        // played onto its target's, beside which alone it loads ([`DraftState::Head`]).
        let model = match scratchy_target_metal::Loaded::of(model) {
            scratchy_target_metal::Loaded::Ring(model) => model,
            scratchy_target_metal::Loaded::Onto(_) => {
                return Err(ExecutorError::WorkerInit(format!(
                    "{arch} is a head: its forwards are only played onto its target's command \
                     buffers, beside which alone it loads"
                )));
            }
        };

        info!(
            "ScratchyWorker(metal): try_load in {:?} ({} via scratchy-forward-compiler, {})",
            t_try_load.elapsed(),
            arch,
            model.arch_name()
        );

        // Resolve `max_num_seqs` NOW — after the model's GDN config is
        // answerable and weights are resident, before every consumer of the
        // width (sampler arena below, GDN state pool in `initialize_cache`,
        // spec-decode chain bounds).
        // Probe for a sibling `MultimodalForward` (vision tower) — same
        // arch filter as the text `try_load` above. Returns `Ok(None)`
        // for text-only arches and MM arches whose checkpoint has no
        // `visual.*` tensors. Consumed at forward time when the batch
        // carries `mm_data`.
        #[cfg(feature = "vision")]
        let mm = scratchy_forward_compiler::try_load_mm(
            &mut weights,
            (),
            arch.as_str(),
            1, // tp_world_size — metal is tp=1 only
            0, // tp_rank
            max_model_len,
            hf_fp,
        )
        .map_err(|e| {
            ExecutorError::WorkerInit(format!("scratchy-forward-compiler MM load: {e}"))
        })?;
        #[cfg(feature = "vision")]
        if mm.is_some() {
            info!(
                "ScratchyWorker(metal): loaded {} vision encoder via scratchy-forward-compiler",
                arch
            );
        }

        // Resolve `max_num_seqs` NOW — AFTER the vision-tower probe above
        // (its weights are then resident and counted in
        // `currentAllocatedSize`, so a VL model cannot eat into the KV
        // floor the resolver reserves) and BEFORE every consumer of the
        // width (sampler arena below, GDN state pool in
        // `initialize_cache`, spec-decode chain bounds). The target and the
        // `gpu_device` it needs for rung picking are still locals here
        // (fields assigned at the end of load_model) — pass them in.
        self.resolve_max_num_seqs(
            model.as_ref(),
            &arch,
            &gpu_device,
            draft.as_ref().map(|(_, _, c)| c),
        )?;
        gpu_device.max_decode_rows = Some(decode_rows(
            self.config.verify_seqs,
            self.max_num_seqs_resolved(),
        ));

        {
            use std::sync::atomic::Ordering;
            let s = weights.metal_allocator().load_stats();
            let zc = s.zero_copy_calls.load(Ordering::Relaxed);
            let zb = s.zero_copy_bytes.load(Ordering::Relaxed);
            let zcr = s.zero_copy_relaxed_calls.load(Ordering::Relaxed);
            let zbr = s.zero_copy_relaxed_bytes.load(Ordering::Relaxed);
            let mc = s.memcpy_calls.load(Ordering::Relaxed);
            let mb = s.memcpy_bytes.load(Ordering::Relaxed);
            let small = s.memcpy_small_calls.load(Ordering::Relaxed);
            let med = s.memcpy_med_calls.load(Ordering::Relaxed);
            let large = s.memcpy_large_calls.load(Ordering::Relaxed);
            let unaligned = s.memcpy_unaligned.load(Ordering::Relaxed);
            let outside = s.memcpy_outside_mmap.load(Ordering::Relaxed);
            info!(
                "ScratchyWorker(metal): load routing — zero-copy {zc} calls / {:.1} MiB \
                 (of which {} calls / {:.1} MiB took the dtype-relaxed gate) | \
                 memcpy {mc} calls / {:.1} MiB ({} small <1MiB, {} med 1-16MiB, {} large ≥16MiB; \
                 fallback reason: {} unaligned, {} outside-mmap)",
                zb as f64 / (1 << 20) as f64,
                zcr,
                zbr as f64 / (1 << 20) as f64,
                mb as f64 / (1 << 20) as f64,
                small,
                med,
                large,
                unaligned,
                outside,
            );
            let hist: Vec<u64> = s
                .alignment_hist
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .collect();
            info!(
                "ScratchyWorker(metal): tensor-offset alignment histogram \
                 (#trailing-zeros → count): {:?}",
                hist
            );
        }

        // Compile + cache the greedy-sampling pipeline once. Argmax fires
        // outside the per-bucket ICB, so it owns its own pipeline cache
        // here on the worker rather than living in the per-canonical
        // `MetalWorkerPool`.
        let t_argmax = std::time::Instant::now();
        let off_tape = scratchy_target_metal::off_tape::OffTapeKernels::of(model.metal_off_tape())
            .map_err(|e| ExecutorError::WorkerInit(format!("off-tape kernels: {e}")))?;
        let argmax =
            scratchy_target_metal::argmax::ArgmaxKernels::new(&gpu_device.device, off_tape)
                .map_err(|e| ExecutorError::WorkerInit(format!("argmax kernel compile: {e:?}")))?;
        info!(
            "ScratchyWorker(metal): ArgmaxKernels::new in {:?}",
            t_argmax.elapsed()
        );
        let logprobs =
            scratchy_target_metal::logprobs::LogprobsKernels::new(&gpu_device.device, off_tape)
                .map_err(|e| ExecutorError::WorkerInit(format!("logprobs kernel: {e:?}")))?;

        // On-GPU token sampler (temperature / top-k / top-p / min-p +
        // repetition/frequency/presence penalties). Built once here so the
        // first non-greedy decode step doesn't pay MSL-compile latency. Only
        // engaged when a request is non-greedy; greedy decode keeps the fused
        // argmax fast-path.
        let t_sampler = std::time::Instant::now();
        let sampler = scratchy_target_metal::sampling::SamplerKernels::new(
            &gpu_device.device,
            off_tape.vocab,
            off_tape.sampler(),
        )
        .map_err(|e| ExecutorError::WorkerInit(format!("sampler kernel compile: {e:?}")))?;
        info!(
            "ScratchyWorker(metal): SamplerKernels::new in {:?}",
            t_sampler.elapsed()
        );

        // The sampler's persistent arena: every buffer + argument table,
        // sized by the compile-time facts of this config (vocab, resolved
        // max_num_seqs rows, max_model_len history bound) and pinned into the
        // allocator's residency set so every forward command buffer sees it
        // resident. Per-step sampler work is then a pure host memcpy
        // (`prepare_step`).
        let t_arena = std::time::Instant::now();
        // A step samples its every row: a decode step's, a verify step's drafts too.
        let sampler_arena = scratchy_target_metal::sampling::SamplerArena::new(
            &gpu_device.device,
            gpu_device.allocator.residency(),
            decode_rows(self.config.verify_seqs, self.max_num_seqs_resolved()).0,
            &sampler,
            max_model_len.max(1) as u32,
        );
        info!(
            "ScratchyWorker(metal): sampler arena in {:?}",
            t_arena.elapsed()
        );

        // Phase 6 chain-advance pipeline. Tiny kernel — one-time build
        // alongside argmax so the K-step chain driver never falls into
        // pipeline-compile latency on the first call.
        let t_chain = std::time::Instant::now();
        let chain_advance = scratchy_target_metal::chain_advance::ChainAdvanceKernel::new(
            &gpu_device.device,
            off_tape,
        )
        .map_err(|e| ExecutorError::WorkerInit(format!("chain_advance kernel compile: {e:?}")))?;
        info!(
            "ScratchyWorker(metal): ChainAdvanceKernel::new in {:?}",
            t_chain.elapsed()
        );

        // Grammar-mask pipeline for constrained / guided decoding. Built
        // once here (negligible cost, no llguidance dependency) so the
        // first masked decode step never pays pipeline-compile latency.
        // The parser factory (llguidance, over the serving tokenizer) is built
        // lazily on the first grammar request — see `ensure_grammar_factory`.
        #[cfg(feature = "guided-decoding")]
        {
            let t_gm = std::time::Instant::now();
            let grammar_mask = scratchy_target_metal::grammar_mask::GrammarMaskKernels::new(
                &gpu_device.device,
                &off_tape.grammar_mask,
            )
            .map_err(|e| {
                ExecutorError::WorkerInit(format!("grammar_mask kernel compile: {e:?}"))
            })?;
            info!(
                "ScratchyWorker(metal): GrammarMaskKernels::new in {:?}",
                t_gm.elapsed()
            );
            self.grammar_mask_kernels = Some(grammar_mask);
        }
        self.drafts = off_tape.drafts;

        self.gpu_device = Some(gpu_device);
        self.model = Some(model);
        // A recurrent model's KV is allocated whole at startup, even when prefix caching is off
        // (pool empty) — mapping while serving is what this backend never does for them. The
        // recurrent-state fact, not the snapshot count; the model's, so read once, here.
        self.kv_backing = match self.recurrent_slot_bytes(None) {
            Some(_) => scratchy_core_common::KvBacking::Allocated,
            None => scratchy_core_common::KvBacking::OnFirstUse,
        };
        #[cfg(feature = "vision")]
        {
            self.mm = mm;
        }
        self.argmax_kernels = Some(argmax);
        self.logprobs_kernels = Some(logprobs);
        self.sampler_kernels = Some(sampler);
        self.sampler_arena = Some(sampler_arena);
        self.chain_advance_kernel = Some(chain_advance);
        self.pooling_strategy = scratchy_core_model::embedding::resolve_pooling_strategy(
            &self.config.pooling_strategy,
            &model_dir,
        );
        self.model_dir = Some(model_dir);
        self.hf_config = Some(hf_config);
        self.resolved_architecture = Some(arch);

        // Load the speculative
        // draft model onto the same gpu_device (shared allocator +
        // residency set + command queue). KV pool for the draft is
        // allocated separately in `initialize_cache`.
        if let Some(draft) = draft {
            self.load_draft_model_metal(draft)?;
        }
        // What its models fix of a step behind a speculative one, then the most one deferred step
        // stages, which the target's pool sizes its ring slot regions by when it is built.
        self.behind_shape = self.read_behind_shape();
        let deferred = self.deferred_staging();
        if let Some(dev) = self.gpu_device.as_mut() {
            dev.deferred_staging = deferred;
        }
        // How its head plays onto it, which the head's pool sizes its staging regions by.
        let plays = self.onto_plays();
        if let Some(DraftState::Head { device: head, .. }) = self.draft.as_mut() {
            head.0.onto_plays = plays;
        }

        Ok(())
    }

    fn initialize_cache(
        &mut self,
        num_gpu_blocks: usize,
        _num_cpu_blocks: usize,
    ) -> ExecutorResult<()> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerInit("model not loaded".into()))?;
        let device = self
            .gpu_device
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerInit("gpu_device not initialized".into()))?;

        if self.config.kv_cache_dtype == "fp8_e4m3" || self.config.kv_cache_dtype == "fp8" {
            return Err(ExecutorError::WorkerInit(
                "FP8 KV cache not supported on metal — use F16".into(),
            ));
        }
        // The KV codec was fixed when the model was built (`KV_CODEC`, from the model's
        // geometry). A `--kv-cache-dtype` naming one asserts it rather than choosing it.
        let kv_codec = model.kv_codec();
        match (self.config.kv_cache_dtype.as_str(), kv_codec) {
            ("auto", _)
            | ("fp16", scratchy_target_metal::MetalKvCodec::Dense)
            | ("int8", scratchy_target_metal::MetalKvCodec::Int8) => {}
            (asked, built) => {
                return Err(ExecutorError::WorkerInit(format!(
                    "--kv-cache-dtype {asked}: this binary stores the model's KV cache as \
                     {built}, fixed when it was built by the model's geometry"
                )));
            }
        }
        info!("ScratchyWorker(metal): KV cache codec: {kv_codec} (built in)");

        // Metal KV cache is f16; the per-canonical `forward` reads block
        // pointers via `KvCachePool::k_layer_mem` / `v_layer_mem` (added
        // in 3.E forward half) and binds them into the per-bucket
        // `RuntimeBindings.kv_cache_k/v` Buffer slots.
        let mtl_device = device.device.clone();
        // Mirror the model's resolved dtype so the KvCachePool's
        // tensor labels match what the kernel reads. bf16 weights →
        // bf16 cache; f16 weights → f16 cache. Byte size is the same
        // (2 bytes/elt) so this is purely a metadata fix; the
        // attention kernel binds the right `_bf16_specialized` /
        // `_f16_specialized` variant via `model.metal_dtype()`.
        let cache_dtype = match model.metal_dtype() {
            scratchy_target_metal::interpreter::metal::MetalDtype::Bf16 => GpuDType::BF16,
            scratchy_target_metal::interpreter::metal::MetalDtype::F16 => GpuDType::F16,
        };

        // Per-sequence block-table width for this pool: the model's KV cap rung for the
        // max_model_len-derived capacity, capped at `num_gpu_blocks` (the blocks actually
        // allocated). Stored on the pool; the host block-table stride (execute_model) reads it
        // back, and the pool's tapes are baked for it.
        let (pool_block_cap, _) =
            self.metal_rung(model.as_ref(), self.kv_block_cap(num_gpu_blocks), device)?;
        info!(
            "ScratchyWorker(metal): KV block-table capacity (max_blocks_per_seq) = {pool_block_cap} \
             (max_model_len-derived, pool {num_gpu_blocks} blocks × {} tokens/block)",
            self.config.block_size.get(),
        );

        // Hand newly-created KV cache buffers to the SHARED residency
        // set the allocator already owns (the same set covers the
        // weight arenas, every per-worker arena, and now KV). This is
        // the layout MLX uses — one `MTLResidencySet` per device queue,
        // not one per buffer category. Two residency sets per queue
        // (the previous layout) produced non-deterministic decode
        // output on Llama-3.2 even though every kernel passed its
        // golden in isolation.
        //
        // KvCachePool buffers are StorageModePrivate (~7.8 GiB total
        // for Llama-3.2-3B at 28 layers × 2 K/V × ~140 MiB), which
        // is exactly the working-set Apple's lazy paging tracker
        // drops out of residency under pressure. Without pinning,
        // attention reads race against the pager.
        let residency = device.allocator.residency().clone();

        let t_pool = std::time::Instant::now();
        // Reactive (chunked) KV pool: one placement-sparse MTLBuffer per
        // `(tensor, K/V)` spanning the pool's capacity, whose pages are mapped in
        // only as the pool grows (`sparse_kv.rs`): physical memory follows the
        // blocks in use, and the readers still address blocks directly off one
        // base (`attention.metal`'s `ATTN_BLOCKS_PER_CHUNK==0` fast path).
        let kv_mapper = scratchy_target_metal::sparse_kv::KvMapper::new(&mtl_device)
            .map_err(|e| ExecutorError::WorkerInit(format!("KvMapper: {e}")))?;
        let blocks_per_chunk = scratchy_target_metal::interpreter::metal::BLOCKS_PER_CHUNK as usize;
        let num_layers_for_pool = model.num_hidden_layers() as usize;
        let num_chunks_total = num_gpu_blocks.div_ceil(blocks_per_chunk);
        let block = store_block(model.as_ref(), self.config.block_size.get());
        // An arch whose layers state their geometry (`kv_layer_geometry`: sliding-window classes,
        // a latent attention's rows): each layer's K and V rows; each layer's buffers and pool
        // chunks size to their own.
        let per_layer_block_elems: Option<Vec<scratchy_target_metal::kv_cache::BlockElems>> =
            model.kv_layer_geometry().map(|v| {
                let tokens = self.config.block_size.get();
                v.iter()
                    .map(|l| scratchy_target_metal::kv_cache::BlockElems {
                        k: l.k_elems() * tokens,
                        v: l.v_elems() * tokens,
                    })
                    .collect()
            });
        let elem_bytes = cache_dtype.size_bytes();
        let chunk_bytes = |elems: usize| blocks_per_chunk * elems * elem_bytes;

        let hybrid_layout = hybrid_kv_layout(model.as_ref(), self.config.block_size, elem_bytes);
        // One physical tensor per group POSITION (gemma4: group_size=5) on the
        // hybrid path, per KV layer on a recurrent hybrid, per layer otherwise.
        let (num_tensors_for_pool, layer_to_tensor) =
            kv_pool_tensors(model.as_ref(), hybrid_layout.as_ref());
        // The full group's page-unified block size (Gemma4: 32) — the worker
        // encodes the full slot_mapping with this. `config.block_size` (uniform).
        self.kv_full_block_size = hybrid_layout
            .as_ref()
            .map(|l| l.full_block_size())
            .unwrap_or(self.config.block_size.get());
        self.kv_is_hybrid = hybrid_layout.is_some();
        // The batch keeps one table per group the scheduler's hybrid layout allocates, each in
        // blocks of its group's own size.
        if let Some(layout) = &hybrid_layout {
            let groups = layout.engine_groups();
            if let Some(((_, _, full), sliding)) = groups.split_first() {
                self.input_batch =
                    InputBatch::hybrid(*full, sliding.iter().map(|&(_, _, block)| block));
            }
        }

        // Slot s ↔ tensor s/2 (K at s%2==0, V at s%2==1) — must match the
        // pool's alloc order T0K, T0V, T1K, … (slot = c % n_slots). All
        // tensors are page-unified (same bytes) on the hybrid path, so
        // every tensor uses `block`; a uniform pool stating its layers'
        // geometry (a latent attention's) sizes each tensor from it, each store its own row.
        let slot_block_bytes = |slot: usize| {
            let b = match (&hybrid_layout, &per_layer_block_elems) {
                (None, Some(v)) => v[slot / 2],
                _ => block,
            };
            elem_bytes
                * match slot % 2 {
                    0 => b.k,
                    _ => b.v,
                }
        };
        // int8: the fp16 pool is never read (every layer's attention reads its int8 store and the
        // one-layer scratch) and never grown, so it reserves ONE chunk, not num_chunks_total: the
        // int8 stores are the canonical cache.
        let max_chunks = if kv_codec.is_int8() {
            1
        } else {
            num_chunks_total
        };
        let layout: Vec<(usize, bool)> = (0..num_tensors_for_pool * 2)
            .map(|slot| (slot_block_bytes(slot), false))
            .collect();
        let capacity = (max_chunks * blocks_per_chunk).min(num_gpu_blocks);
        // A recurrent model's KV pool is mapped whole at startup and never remapped while
        // serving — whether or not prefix caching gave it a snapshot pool; every other model's
        // keeps its one-chunk seed and grows — doubling, never unmapping — as the pool reaches
        // its blocks. An int8 model's canonical cache is its stores, built at its first forward
        // (a warmup): the registry's watermark set here is how far they map whole when they
        // register.
        let shares = self.recurrent_slot_bytes(None).is_some();
        if shares && kv_codec.is_int8() {
            let registry = device.allocator.sparse_kv.lock();
            (registry
                .expect("sparse KV registry")
                .reach(num_gpu_blocks, &kv_mapper))
            .map_err(|e| ExecutorError::WorkerInit(format!("int8 KV: {e}")))?;
        }
        let kv_stores = scratchy_target_metal::sparse_kv::SparseStores::new(
            &mtl_device,
            &residency,
            capacity,
            blocks_per_chunk,
            &layout,
        )
        .and_then(|mut s| {
            let through = match shares {
                true => capacity,
                false => blocks_per_chunk.min(capacity),
            };
            s.grow_to(through, &kv_mapper).map(|_| s)
        })
        .map_err(|e| ExecutorError::WorkerInit(format!("KV stores: {e}")))?;
        info!(
            "ScratchyWorker(metal): KV layers — {} tensors × K/V, up to {} chunks of {} K and {} V \
             bytes each, {}",
            layout.len() / 2,
            num_chunks_total,
            chunk_bytes(block.k),
            chunk_bytes(block.v),
            match shares {
                true => "mapped whole at startup",
                false => "mapped as the pool grows",
            },
        );

        let pool = unsafe {
            // Closure-shared call counter — selects which layer buffer this
            // `alloc_chunk` call belongs to via `counter % (2*num_layers)`.
            // Works for both init (`initial_chunks=1` → exactly `2*num_layers`
            // calls, one per slot) and grow (each grow step issues
            // `2*num_layers` calls in slot order, repeated per added chunk).
            let alloc_chunk_counter = std::cell::Cell::new(0usize);
            let n_slots = num_tensors_for_pool * 2;
            KvCachePool::new_chunked(
                num_layers_for_pool,
                num_gpu_blocks,
                self.config.block_size.get(),
                block,
                pool_block_cap,
                // Hybrid: all tensors page-unified → uniform `block` (None falls back to it,
                // which equals the unified size for gemma4). Uniform path unchanged.
                if hybrid_layout.is_some() {
                    None
                } else {
                    per_layer_block_elems.clone()
                },
                // Layer → physical tensor: vLLM's group-shared position, or a
                // recurrent hybrid's KV layer.
                layer_to_tensor,
                cache_dtype,
                blocks_per_chunk,
                // Reactive: 1 chunk up front; the rest grow on demand via
                // `grow_metal_kv_to_cover` (called from execute_model each
                // step before the forward).
                1,
                |bytes| {
                    let c = alloc_chunk_counter.get();
                    alloc_chunk_counter.set(c + 1);
                    let slot = c % n_slots;
                    let chunk = kv_stores.chunk(slot, c / n_slots * blocks_per_chunk, bytes);
                    chunk.map_err(|e| anyhow::anyhow!("KV chunk slot={slot}: {e}"))
                },
                // Chunk-address table: `StorageModeShared` so the CPU can
                // write the chunk gpuAddresses (`fill_chunk_tables` below).
                // Tiny — 8 bytes/chunk — so a regular allocation is fine.
                |bytes| Ok(MetalMem::new_pinned(&mtl_device, &residency, bytes)),
            )
        }
        .map_err(|e| ExecutorError::WorkerInit(format!("KvCachePool: {e}")))?;
        // Attach the vLLM KV-group layout (per-layer → group) so the runtime
        // bindings resolve each layer to its group's block_table / slot_mapping.
        let mut pool = pool;
        if let Some(layout) = hybrid_layout.as_ref() {
            pool.set_kv_group_layout(layout.num_groups(), layout.layer_to_group_u32());
            info!(
                "ScratchyWorker(metal): hybrid KV — {} layers / {} physical tensors / {} groups \
                 (full block_size {})",
                num_layers_for_pool,
                num_tensors_for_pool,
                layout.num_groups(),
                self.kv_full_block_size,
            );
        }
        self.target_kv_stores = Some(kv_stores);
        self.kv_mapper = Some(kv_mapper);
        // Commit the residency set NOW (before reading gpuAddresses):
        // the chunk buffers are referenced only by raw address from the
        // tables, so they must be resident, and we read each chunk's
        // gpuAddress *after* commit to be sure the VA is finalized.
        // (The pool's lazy commit at first forward re-commits + attaches
        // — idempotent.)
        residency.commit();
        // Populate each per-layer chunk-address table with its chunks'
        // GPU virtual addresses. `m.gpu_address()` handles BOTH the
        // dense path (returns buffer.gpuAddress()) AND the sparse path
        // (returns sparse_base + metal_offset).
        pool.fill_chunk_tables(|m| m.gpu_address());
        info!(
            "ScratchyWorker(metal): init_cache phases — KvCachePool::new_chunked({} blocks/chunk) {:?} (residency.commit deferred to first forward)",
            blocks_per_chunk,
            t_pool.elapsed(),
        );
        // Attach the shared residency set to the device's queue so
        // every cmdbuf sees both arenas + KV-cache as wired. The
        // pool's lazy attach in `forward()` will commit the queued
        // KV inserts and attach the set on the first forward — moves
        // ~125ms of residency.commit() out of the init path. Attach
        // is idempotent per (queue, set) so the lazy path is safe
        // even if some other call has already attached.

        info!(
            "ScratchyWorker(metal): KV cache initialized: {} layers × {} blocks × {} tokens",
            model.num_hidden_layers(),
            num_gpu_blocks,
            self.config.block_size.get(),
        );
        self.kv_cache = Some(pool);

        // Gated-DeltaNet (Qwen3.5 / Qwen3-Next) recurrent-state pool —
        // the non-paged sibling of the KV cache. Only hybrid arches
        // report a `recurrent_state` (macro-emitted from the unrolled
        // IR's per-layer GDN dispatch); every other arch leaves
        // `self.gdn_state` / `self.gdn_slot_allocator` `None`. One
        // recurrent-state slot per concurrently-resident sequence
        // (`max_num_seqs`), matching the scheduler's `max_num_running_reqs`
        // so the slot allocator never exhausts — and past them, the prefix
        // cache's snapshot slots (`determine_available_memory`).
        if let Some(gdn_cfg) = model.recurrent_state() {
            let live = self.max_num_seqs_resolved();
            let num_layers = model.num_hidden_layers() as usize;
            let lanes = self.gdn_lanes(&gdn_cfg);
            let dims = gdn_cfg.state_dims();
            let t_gdn = std::time::Instant::now();
            // Conv f32, ssm at the worker's declared dtype, placement-sparse like the KV pool:
            // one store per linear layer's conv and ssm buffer, a block per slot, pinned in
            // the KV pool's set so the lazy pager can't drop it mid-scan. Every slot — live and
            // snapshot — is mapped once, here at startup, and never remapped while serving. A
            // forward run without a step's records (the warmups) reads zeroed ones, a plain step
            // on slot 0. The forwards bind these buffers whole and never read them from the
            // host, so Private storage serves. Nothing reads a slot before writing it — a live
            // slot's first step starts from zero (`GdnSlotAllocator`), a snapshot is saved before
            // it is restored — so a mapped one is not zeroed. A model that drafts keeps its draft
            // lanes apart, in plain buffers: as many as the sequences that draft at once, and
            // every lane in use while they do.
            let (conv_slot, ssm_slot) =
                dims.slot_bytes(scratchy_target_metal::gdn_state::GDN_SSM_STATE_DTYPE);
            // A DFlash2 drafter's snapshots keep its context window: one more store, past the GDN
            // state's, a window a slot. Nothing reads a snapshot's before a save writes it.
            let window_bytes = match self.gdn_snapshot_cap {
                0 => 0,
                _ => self.snapshot_window_bytes(None),
            };
            let layout: Vec<(usize, bool)> = (0..gdn_cfg.num_linear_layers())
                .flat_map(|_| [(conv_slot, false), (ssm_slot, false)])
                .chain((window_bytes > 0).then_some((window_bytes, false)))
                .collect();
            let mapper = self.kv_mapper.clone().ok_or_else(|| {
                ExecutorError::WorkerInit("GDN state pool before the KvMapper".into())
            })?;
            // The live slots and the snapshot slots are ONE grown range, mapped once here and
            // never remapped while serving.
            let snapshots_from = live;
            let num_slots = snapshots_from + self.gdn_snapshot_cap;
            let stores = scratchy_target_metal::sparse_kv::SparseStores::new(
                &mtl_device,
                &residency,
                num_slots,
                1,
                &layout,
            )
            .and_then(|mut s| s.grow_to(num_slots, &mapper).map(|_| s))
            .map_err(|e| ExecutorError::WorkerInit(format!("GDN state stores: {e}")))?;
            let next = std::cell::Cell::new(0usize);
            let gdn_pool = unsafe {
                GdnStatePool::new(
                    num_layers,
                    &gdn_cfg.linear_layers,
                    num_slots,
                    lanes,
                    dims,
                    scratchy_target_metal::gdn_state::GDN_SSM_STATE_DTYPE,
                    // `new` takes each linear layer's conv then ssm slot buffer, in `layout`'s
                    // order, then — with lanes — its conv and ssm lane buffers.
                    |bytes| {
                        let per_layer = if lanes.is_some() { 4 } else { 2 };
                        let call = next.replace(next.get() + 1);
                        let (layer, which) = (call / per_layer, call % per_layer);
                        Ok(match which {
                            0 | 1 => MetalMem::from_buffer_with_offset(
                                stores.buffer(2 * layer + which),
                                0,
                                bytes,
                            ),
                            _ => MetalMem::new_pinned(&mtl_device, &residency, bytes),
                        })
                    },
                )
            }
            .map_err(|e| ExecutorError::WorkerInit(format!("GdnStatePool: {e}")))?;
            info!(
                "ScratchyWorker(metal): GDN state pool — {} linear / {} layers × {} live + {} \
                 snapshot slots in {:?}",
                gdn_cfg.num_linear_layers(),
                num_layers,
                live,
                self.gdn_snapshot_cap,
                t_gdn.elapsed(),
            );
            if let Some(d) = self.dflash2.as_mut().filter(|_| window_bytes > 0) {
                d.snapshot_windows = Some(SnapshotWindows {
                    buffer: stores.buffer(2 * gdn_cfg.num_linear_layers()),
                    from: snapshots_from,
                    saved: vec![false; self.gdn_snapshot_cap],
                });
            }
            // A snapshot a slot is taken from goes to disk, where a hit reads it back.
            let slot_bytes: usize = layout.iter().map(|&(bytes, _)| bytes).sum();
            self.gdn_snapshot_disk = (self.gdn_snapshot_cap > 0)
                .then(|| crate::snapshot_disk::SnapshotDisk::new(slot_bytes))
                .flatten();
            if let Some(disk) = &self.gdn_snapshot_disk {
                info!(
                    "ScratchyWorker(metal): up to {} state snapshots × {:.1} MiB on disk beside \
                     the {} slots, written as a slot is taken from one and read back on a hit",
                    disk.slots(),
                    slot_bytes as f64 / 1_048_576.0,
                    self.gdn_snapshot_cap,
                );
            }
            self.gdn_state = Some(gdn_pool);
            self.gdn_state_stores = Some(stores);
            self.gdn_snapshots_from = snapshots_from;
            self.gdn_snapshot_keys = vec![None; self.gdn_snapshot_cap];
            self.gdn_slot_allocator = Some(GdnSlotAllocator::new(live, lanes));
        }

        // Allocate the draft model's
        // KV pool alongside the target's, sized to fit inside the same
        // shared `recommendedMaxWorkingSetSize` budget.
        if self.draft.is_some() {
            self.initialize_draft_cache_metal(num_gpu_blocks)?;
        }
        // The target's pool, built at its first forward, holds its MTP head's arena: the head's
        // forwards follow the target's on its command buffer, and run in it. A fact of the target
        // model, not of the device the vision tower's pool is built on too.
        if let (Some(guest), Some(target)) = (self.metal_head_guest()?, self.model.as_deref()) {
            (target.metal_host(Box::new(guest)))
                .map_err(|e| ExecutorError::WorkerInit(format!("MTP head: {e}")))?;
        }

        // Every step's host vectors, their room taken here once: the most rows a step brings (the
        // engine clamps its batched tokens to the largest prefill bucket's), the most sequences,
        // and the KV pool's block-table row.
        let tokens = Bound::new(
            (self.config.max_num_batched_tokens)
                .max(self.metal_prefill_bucket_max_m.map_or(0, |m| m as usize)),
        );
        let seqs = Bound::new(self.max_num_seqs_resolved());
        let stride = (self.kv_cache.as_ref()).map_or(1, |p| p.max_blocks_per_seq.max(1));
        self.step_scratch = Some(Box::new(StepScratch::with_room(tokens, seqs, stride, 0)));
        self.gdn_records = GdnRecords::with_room(seqs);
        self.gdn_rows = Bounded::new(seqs);
        self.gdn_saved = Bounded::new(Bound::new(2 * seqs.get()));
        // A head's or drafter's forward samples a row a sequence, and has no more sequences than
        // rows.
        self.head_sampled =
            ::scratchy_serving_engine::spec_decode::SampledRows::with_room(tokens, tokens);
        self.forward_sampled =
            ::scratchy_serving_engine::spec_decode::SampledRows::with_room(tokens, tokens);
        // A commit's inputs: a captured row run a sequence, and the cycle's retained counts.
        self.head_inputs = Vec::with_capacity(seqs.get() + 1);
        Ok(())
    }

    fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
        // Apple unified memory: `recommendedMaxWorkingSetSize` is Apple's
        // own recommended budget for resident MTLBuffers (typically ~75%
        // of physical RAM on M-series, accounting for OS reservations).
        // `currentAllocatedSize` covers everything Metal has allocated
        // for this process so far — model weights live there
        // post-`load_model`.
        //
        // Peak activation: the metal pool's per-worker arena is sized
        // for the elementwise-max across every bucket spec it keeps
        // (`for_buckets` does the max), its logits for the most rows a
        // step samples (`metal_bucket_costs`). For metal we currently
        // run at most `max_workers = 1`, so peak == arena_peak. Runtime bindings
        // (input_ids/positions/etc.) and the per-step staging buffers
        // we allocate inside `execute_model` are <10 MiB and dwarfed
        // by the arena; we add a 64 MiB pad as a conservative bound.
        let metal_device = self
            .metal_device
            .as_ref()
            .ok_or_else(|| ExecutorError::WorkerInit("metal device not initialized".into()))?;
        // `recommendedMaxWorkingSetSize` (~75% of physical RAM) OVERSTATES
        // what a single command buffer can actually keep resident: on a
        // 32 GiB M-series it reports 25 GiB, but the GPU faults
        // `kIOGPUCommandBufferCallbackErrorOutOfMemory` when the prefill CB
        // references more than ~`maxBufferLength` (18.72 GiB) of wired
        // memory — the real wireable ceiling. (mlx-lm runs gemma-3-31b-4bit
        // here peaking at 17.55 GiB and succeeds; scratchy budgeting to
        // 22.5 GiB = 25·0.9 OOMs.) Cap the budget at `maxBufferLength` so
        // arena + KV are sized from the headroom under the WIREABLE limit,
        // not the inflated working-set figure. We apply `gpu_memory_utilization`
        // only to the working-set term and then floor at `maxBufferLength`:
        // applying util to maxBufferLength too would push the budget below
        // the weight footprint on this box and falsely trip the OOM guard.
        let working_set = metal_device.device.recommendedMaxWorkingSetSize() as usize;
        // Budget = recommended working set × `gpu_memory_utilization` — the
        // same utilization-governed sizing every other backend uses.
        //
        // We used to additionally floor this at `maxBufferLength − 1.2 GiB`
        // (~17.5 GiB on a 32 GiB M-series) on the theory that one command
        // buffer cannot keep more than ~`maxBufferLength` of memory wired. That
        // was over-conservative: a single command buffer can reference a wired
        // set spread across MANY buffers far past `maxBufferLength` (a probe
        // densely streamed 24 GiB in one CB on an M5 with no OOM) — the binding
        // limit is TOTAL device residency, not the single-buffer length. The
        // floor was starving KV: gemma-4-26b got only 5,712 tokens (1.3 GiB)
        // when `working_set·util` leaves room for ~22k. Dropping it takes
        // gemma-4-26b to 21,984 tokens with no OOM on a 32 GiB M5.
        // `gpu_memory_utilization` (default 0.9) is the headroom knob — lower it
        // for a model that trips `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
        let utilization_budget = (working_set as f64 * self.config.gpu_memory_utilization) as usize;
        let mut total = utilization_budget;
        // Reserve room for the Gated-DeltaNet recurrent-state pool. It is
        // built in `initialize_cache` (which runs AFTER this), so it is
        // NOT yet in `currentAllocatedSize`; fold it into the non-KV
        // overhead here so the engine doesn't hand back KV blocks that
        // leave no room for it. Persistent f32 state, one slot per
        // resident seq and the draft lanes — sized identically to the pool
        // built later. Zero for non-hybrid arches.
        let gdn_reserve = self
            .model
            .as_ref()
            .and_then(|m| m.recurrent_state())
            .map(|cfg| {
                GdnStatePool::<scratchy_target_metal::PoolMem>::reserve_bytes(
                    cfg.num_linear_layers(),
                    self.max_num_seqs_resolved(),
                    self.gdn_lanes(&cfg),
                    cfg.state_dims(),
                    scratchy_target_metal::gdn_state::GDN_SSM_STATE_DTYPE,
                )
            })
            .unwrap_or(0);
        let weights_and_overhead = metal_device
            .device
            .currentAllocatedSize()
            .saturating_add(gdn_reserve);
        // ── The KV floor, as a fixed point with the ladder ────────────────
        // A model whose resident set fits Apple's recommended working set
        // but not `util × working_set` (a 48 GiB checkpoint on a 64 GiB box
        // at the 0.9 default) is KV-starved, not an OOM risk: the
        // utilization default is a HEADROOM REQUEST, not a ceiling on
        // weights. Floor the budget at resident + the shared KV floor —
        // the engine then clamps context to what's left instead of
        // refusing a model the device can hold — and cap it at the working
        // set itself, so a model too big for Apple's own recommendation
        // still trips the guard below unchanged.
        //
        // The floor must run BEFORE the ladder selection under it, not
        // after: the selector prunes the bucket ladder against the budget
        // it is handed, so flooring late left a model that only fits past
        // `util × working_set` collapsing its prefill ladder to the m=1
        // fallback (m=1 prefill steps cost ~15× a decode step — TTFT
        // linear in prompt length on a device with GiB of headroom).
        // But the floor needs the peak-activation estimate, and the
        // estimate internally runs the same selector — resolve the two to
        // a fixed point: each pass floors the budget with the estimate the
        // current budget selects, then re-estimates under the floored
        // budget. Both are monotone in the budget and the result is capped
        // at the working set, so the sequence rises to its fixed point in
        // a few passes — and the FIRST pass breaks out unchanged whenever
        // the floor does not bind (the normal case: `util × working_set`
        // already covers resident + KV floor), costing exactly the one
        // estimate this function always ran.
        // The fixed point prices the KV cap rung a sequence can reach at max_model_len — the
        // largest, so the floor it settles on covers every rung below.
        let full_cap = self.kv_block_cap(usize::MAX);
        // Every selection prices the bucket past the resident set the KV split subtracts.
        let budget = |total| MetalBudget {
            total,
            resident: weights_and_overhead,
        };
        let mut peak_activation_estimate =
            self.metal_peak_activation_estimate(None, None, Some(budget(total)), full_cap)?;
        for _ in 0..8 {
            let floored = utilization_budget
                .max(
                    weights_and_overhead
                        .saturating_add(peak_activation_estimate)
                        .saturating_add(scratchy_serving_engine::gpu_budget::KV_FLOOR_BYTES),
                )
                .min(working_set);
            if floored <= total {
                break;
            }
            total = floored;
            peak_activation_estimate =
                self.metal_peak_activation_estimate(None, None, Some(budget(total)), full_cap)?;
        }
        // ── Target-reactive prefill-bucket selection ─────────────────────
        // The forward macro now compiles a full bucket ladder for every arch
        // (no per-model `workloads` cap). Pick the largest bucket THIS device
        // can afford ([`Self::metal_select_bucket`]): its activations — arena
        // and rung scratch — may use up to METAL_ARENA_FRACTION of the
        // headroom left after weights + GDN reserve + pads, and KV gets the
        // rest. The chosen cap is stashed on the GpuDevice the forward path
        // uses, so the lazy `MetalWorkerPool::for_buckets` prunes the ladder to
        // match — the same binary runs 512 on a 32 GiB box and 4096 on a
        // 192 GiB one, with nothing Apple-specific about the policy. `total`
        // is ALREADY the final budget (working_set·util, KV-floored by the
        // fixed point above), so it is used as is: re-applying `utilization`
        // would shrink the budget twice.
        let selection = match (self.model.as_deref(), self.gpu_device.as_ref()) {
            (Some(target), Some(dev)) => {
                self.metal_select_bucket(target, dev, total as u64, weights_and_overhead as u64)?
            }
            _ => None,
        };
        if let Some((sel, price)) = selection {
            tracing::info!(
                "ScratchyWorker(metal): target-reactive prefill bucket = {} \
                 (arena {:.1} MiB + rung scratch {:.1} MiB + step inputs {:.1} MiB at the \
                 longest context, KV ~{:.1} MiB; pruned to fit {:.2} GiB budget)",
                sel.max_bucket_m,
                price.arena as f64 / 1_048_576.0,
                price.scratch as f64 / 1_048_576.0,
                price.inputs as f64 / 1_048_576.0,
                sel.kv_bytes as f64 / 1_048_576.0,
                total as f64 / 1_073_741_824.0,
            );
            // Stash the cap on the metal `gpu_device` (the GpuDevice every
            // metal forward path runs through), and the draft's at the ladder it was priced at.
            // Whichever forward triggers the one-shot lazy pool init reads it and prunes the
            // ladder.
            if let Some(dev) = self.gpu_device.as_mut() {
                dev.metal_bucket_max_m = Some(sel.max_bucket_m);
            }
            if let Some(draft) = self.draft.as_mut() {
                draft.cap_at(sel.max_bucket_m)?;
            }
            self.metal_prefill_bucket_max_m = Some(sel.max_bucket_m);
        }
        // Without a loaded model and device there is no ladder to price: a 512 MiB placeholder.
        let arena_peak = match selection {
            Some((_, price)) => price.arena as usize,
            None => 512 * 1024 * 1024,
        };
        // The selected bucket's price already counts the draft's arena. Without one, take the
        // placeholder for the draft too.
        let arena_peak_pair = match (selection.is_some(), self.draft.is_some()) {
            (false, true) => arena_peak.saturating_mul(2),
            _ => arena_peak,
        };
        // A uniform int8 pool still reserves one fp16 chunk per layer
        // (`initialize_cache`, `initialize_draft_cache_metal`), whatever its block count. A head
        // reading its target's KV builds no pool.
        let draft_pool = (self.draft_model()).filter(|_| self.draft_keeps_kv());
        let int8_seed = [self.model.as_deref(), draft_pool]
            .into_iter()
            .flatten()
            .filter(|m| int8_kv(*m))
            .map(|m| {
                scratchy_target_metal::interpreter::metal::BLOCKS_PER_CHUNK as usize
                    * kv_per_block_bytes(m, self.config.block_size.get())
            })
            .sum::<usize>();
        // `total` already folds in `gpu_memory_utilization` (and the KV floor's fixed point
        // above), so pass util=1.0 here — applying it again would shrink the KV budget a second
        // time below the headroom the bucket selector just split.
        let kv_left = |peak: usize| {
            compute_available_kv_bytes(total, weights_and_overhead, peak, 1.0)
                .saturating_sub(int8_seed)
        };
        // ONE record of the peak-activation estimate (`metal_peak_activation_estimate`), at the
        // most blocks a sequence can reach: max_model_len, and no more blocks than the pool holds —
        // those the KV budget buys beside every pool's scratch at its smallest rung (a larger
        // rung's scratch only shrinks it), a block of each pool apiece. A hybrid pool, which the
        // engine sizes by its own layout, takes the max_model_len bound.
        let bs = self.config.block_size;
        let reach = match self.model.as_deref() {
            Some(target) if hybrid_kv_layout(target, bs, METAL_KV_ELEM_BYTES).is_none() => {
                let draft = self.draft_model();
                let draft_pb = (draft.filter(|_| self.draft_keeps_kv()))
                    .map_or(0, |d| draft_block_bytes(d, bs.get(), self.draft_scratch()));
                let pair = target_block_bytes(target, bs) + draft_pb;
                kv_left(self.metal_peak_activation_estimate(None, None, Some(budget(total)), 1)?)
                    / pair.max(1)
            }
            _ => usize::MAX,
        };
        let reach_cap = self.kv_block_cap(reach);
        let peak_activation_estimate =
            self.metal_peak_activation_estimate(None, None, Some(budget(total)), reach_cap)?;
        let rung_scratch = match (self.model.as_deref(), self.gpu_device.as_ref()) {
            (Some(target), Some(dev)) => {
                self.metal_rung_scratch(target, dev, dev.metal_bucket_max_m, reach_cap)?
            }
            _ => 0,
        };
        let available = kv_left(peak_activation_estimate);
        // ⭐ THE STATE BUDGET'S ONE SPLIT, made here, once: live state is metered by `gdn_reserve`
        // above (one slot per sequence the width resolved, folded into `weights_and_overhead`
        // because the pool is built after this runs), and the snapshot pool is carved out of what
        // is left by the ONE law (`gpu_budget::snapshot_pool_slots`, the same statement the width
        // resolver priced the default against), mapped whole at startup, never remapped while
        // serving; everything else is KV.
        let available = match self.snapshot_pool_facts(None, None) {
            None => {
                self.gdn_snapshot_cap = 0;
                available
            }
            Some(p) => {
                // The live slots are metered exactly once, by `gdn_reserve` above: the pool's
                // bytes are already out of `available`. What is left buys the SNAPSHOT pool
                // through the ONE law, and the KV pool takes the rest.
                let pool = snapshot_pool_slots(&p, available);
                self.gdn_snapshot_cap = pool;
                info!(
                    "ScratchyWorker(metal): state budget — {} live + {} snapshot slots × \
                     {:.1} MiB mapped at startup, {:.2} GiB left for KV",
                    self.max_num_seqs_resolved(),
                    pool,
                    p.slot_bytes as f64 / 1_048_576.0,
                    (available - pool * p.slot_bytes) as f64 / 1_073_741_824.0,
                );
                available - pool * p.slot_bytes
            }
        };
        // Per-pair split: when a draft model is loaded, every target KV
        // block has a 1:1 mirror in the draft pool, so the engine should
        // think it has only `target / (target + draft)` of the budget.
        // After the engine divides by the target's per-block bytes
        // (`kv_block_bytes`, or its dense row) to land on num_gpu_blocks,
        // the same count of draft blocks fits inside the remaining
        // `draft / (target + draft)` slice.
        let (available_reported, draft_reservation) = if let Some(draft) = self.draft_model() {
            let target = self.model.as_ref().expect("model loaded before draft");
            let bs = self.config.block_size;
            let t_pb = target_block_bytes(target.as_ref(), bs);
            let d_pb = match self.draft_keeps_kv() {
                false => 0,
                true => draft_block_bytes(draft, bs.get(), self.draft_scratch()),
            };
            let denom = t_pb.saturating_add(d_pb).max(1);
            // available * t_pb / (t_pb + d_pb), in u128 to dodge overflow.
            let scaled = (available as u128 * t_pb as u128 / denom as u128) as usize;
            (scaled, available.saturating_sub(scaled))
        } else {
            (available, 0)
        };
        info!(
            "ScratchyWorker(metal): total={:.1} GiB, weights+overhead={:.1} GiB, \
             arena_peak={:.1} MiB (pair={:.1} MiB), rung_scratch={:.1} MiB, int8_seed={:.1} MiB, kv_budget={:.1} GiB \
             (target_share={:.1} GiB, draft_reserve={:.1} GiB)",
            total as f64 / 1_073_741_824.0,
            weights_and_overhead as f64 / 1_073_741_824.0,
            arena_peak as f64 / 1_048_576.0,
            arena_peak_pair as f64 / 1_048_576.0,
            rung_scratch as f64 / 1_048_576.0,
            int8_seed as f64 / 1_048_576.0,
            available as f64 / 1_073_741_824.0,
            available_reported as f64 / 1_073_741_824.0,
            draft_reservation as f64 / 1_073_741_824.0,
        );
        // GUARD: if what's ALREADY allocated
        // exceeds the device budget, no KV clamp can save this process —
        // command buffers will OOM at execution and (before the commit-
        // feedback guard) produced silent all-zero forwards. Qwen3.5-MoE
        // -35B hit this on macOS 26.5.1: weights+overhead=34.9 GiB >
        // total=25 GiB and the engine limped into garbage. Refuse loudly
        // with the allocation breakdown so the excess is attributable.
        if weights_and_overhead.saturating_add(peak_activation_estimate) > total {
            let (regions, arena_cap, arena_used) = self
                .gpu_device
                .as_ref()
                .map(|g| g.allocator.allocation_breakdown())
                .unwrap_or((0, 0, 0));
            // Split the arena figure by pool. Summed, it reads as "the
            // loader copied this much" — on mixtral it said 23.63 GiB
            // while the loader's routing counters said 10 MiB of
            // memcpy, because most of it is the ACTIVATION arena.
            let (scratch_cap, scratch_used, weight_cap, weight_used) = self
                .gpu_device
                .as_ref()
                .map(|g| g.allocator.arena_breakdown_by_pool())
                .unwrap_or((0, 0, 0, 0));
            // When the GDN recurrent-state reservation is what tips the
            // budget (it scales linearly with --max-num-seqs; 61 MiB/slot
            // on Qwen3.5-35B), compute the slot count that WOULD fit and
            // put the exact flag in the error. Qwen3.5-MoE-35B on a
            // 32 GiB box: 256 default slots = 15.7 GiB reserve = the
            // entire macOS 26.5.1 "!!!!" incident; 8 slots = 0.5 GiB and
            // the model runs with 2.5 GiB of KV.
            let flag_hint = if gdn_reserve > 0 {
                // The pool is sized by the RESOLVED width (the caller's ask,
                // or the memory-affordable default an unset flag resolved
                // to). An unset flag was clamped at load by the SAME
                // resolver arithmetic this hint uses (shared
                // `KV_FLOOR_BYTES`, shared terms); if a trip here disagrees
                // anyway, speak about "the default", not a flag nobody
                // passed. (self.config keeps the REQUEST, so it knows.)
                let slots = self.max_num_seqs_resolved();
                let per_slot = gdn_reserve / slots;
                let base = weights_and_overhead
                    .saturating_sub(gdn_reserve)
                    .saturating_add(peak_activation_estimate);
                // The SAME KV floor the load-time resolver subtracts — one
                // home (`gpu_budget::KV_FLOOR_BYTES`), never re-derived.
                let headroom = total
                    .saturating_sub(base)
                    .saturating_sub(scratchy_serving_engine::gpu_budget::KV_FLOOR_BYTES);
                let affordable = (headroom / per_slot.max(1)).max(1);
                if affordable < slots {
                    let sized_by = match self.config.max_num_seqs {
                        Some(_) => format!("--max-num-seqs={slots}"),
                        None => format!("the default max_num_seqs={slots}"),
                    };
                    format!(
                        " The GDN state pool ({:.2} GiB) is sized by \
                         {sized_by}; pass --max-num-seqs {} (or fewer) \
                         to fit this model on this device.",
                        gdn_reserve as f64 / 1_073_741_824.0,
                        affordable.min(64),
                    )
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            return Err(ExecutorError::WorkerInit(format!(
                "model does not fit: allocated weights+overhead \
                 ({:.1} GiB) + activation estimate ({:.1} MiB) exceed the \
                 device working-set budget ({:.1} GiB). Breakdown: mmap \
                 shard buffers {:.2} GiB, arenas {:.2} GiB capacity \
                 ({:.2} GiB used) = scratch {:.2}/{:.2} GiB + weight-memcpy \
                 {:.2}/{:.2} GiB (used/cap), gdn_reserve {:.2} GiB.{flag_hint}",
                weights_and_overhead as f64 / 1_073_741_824.0,
                peak_activation_estimate as f64 / 1_048_576.0,
                total as f64 / 1_073_741_824.0,
                regions as f64 / 1_073_741_824.0,
                arena_cap as f64 / 1_073_741_824.0,
                arena_used as f64 / 1_073_741_824.0,
                scratch_used as f64 / 1_073_741_824.0,
                scratch_cap as f64 / 1_073_741_824.0,
                weight_used as f64 / 1_073_741_824.0,
                weight_cap as f64 / 1_073_741_824.0,
                gdn_reserve as f64 / 1_073_741_824.0,
            )));
        }
        Ok(available_reported)
    }

    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut ModelRunnerOutput,
    ) -> ExecutorResult<()> {
        // The step's host vectors, lent to it and handed back on every path out of it.
        let mut scratch =
            (self.step_scratch.take()).expect("the cache is built before a step runs");
        let mut step = |scratch: &mut StepScratch| -> ExecutorResult<()> {
            // The engine is ready and the GPU has nothing to run but this forward, which needs the
            // weights resident: finish making them so, a region at a time, in parallel.
            if std::mem::take(&mut self.regions_resident_pending)
                && let Some(allocator) = self.gpu_device.as_ref().map(|d| d.allocator.clone())
            {
                self.weights_resident.extend(
                    std::thread::Builder::new()
                        .name("weights-regions-resident".into())
                        .spawn(move || allocator.make_regions_resident())
                        .ok(),
                );
            }
            // Release wired GPU residency if the forward panics: a worker-thread
            // panic raises no signal under `panic = "unwind"`, so it bypasses the
            // graceful teardown and would otherwise leave the process pinning the
            // wired KV/weight/scratch pages (see `ResidencyPanicGuard`). Capture the
            // same sets `shutdown()` releases; no-op on normal return.
            let _residency_panic_guard = ResidencyPanicGuard {
                sets: self.gpu_device.as_ref().map(|dev| {
                    [
                        dev.allocator.residency().clone(),
                        dev.allocator.weights_residency().clone(),
                    ]
                }),
            };

            // ── 1. Lifecycle: drop finished requests ──────────────────
            for &req_id in &scheduler_output.finished_req_ids {
                self.prompt_logprobs_acc.remove(&req_id);
                self.annotation_buffers.remove(&req_id);
                self.reused_block_buffers.remove(&req_id);
                self.kv_cached_through.remove(&req_id);
                self.mm_data_buffers.remove(&req_id);
                self.sampling_params_map.remove(&req_id);
                self.seeded_rngs.remove(&req_id);
                #[cfg(feature = "guided-decoding")]
                self.grammar_states.remove(&req_id);
                // Recycle the request's GDN recurrent-state slot (hybrid
                // arches only). The slot's state is now stale; the next
                // request to claim it is flagged fresh so it zero-inits
                // rather than continuing from a finished sequence's state.
                if let Some(alloc) = self.gdn_slot_allocator.as_mut() {
                    alloc.release(req_id);
                }
                // Its DFlash2 ring slot, which the next request to take it overwrites from its first
                // position on.
                if let Some(d) = self.dflash2.as_mut() {
                    d.release(req_id);
                }
            }
            // A preempted request resumes by recomputing from the scheduler's cursor, so its recurrent
            // state must restart from zero like a new request's.
            if let (Some(alloc), Some(preempted)) = (
                self.gdn_slot_allocator.as_mut(),
                &scheduler_output.preempted_req_ids,
            ) {
                for &req_id in preempted {
                    alloc.release(req_id);
                    self.kv_cached_through.remove(&req_id);
                }
            }
            // So does its drafter's: it gives back its ring slot and its cycle in flight (the scheduler
            // dropped its drafts). Its re-admission plans its replay, whose commits, from the snapshot
            // it resumes at, rebuild the rings it had. Held instead, a ring slot a preempted request
            // waits on is one a full batch's next request finds taken.
            if let (Some(d), Some(preempted)) =
                (self.dflash2.as_mut(), &scheduler_output.preempted_req_ids)
            {
                for &req_id in preempted {
                    d.release(req_id);
                }
            }
            self.input_batch.update_states(scheduler_output);
            // A recompute over cached KV, from the request's (re)admission on.
            for op in &scheduler_output.recurrent_state.cached_kv {
                (self.kv_cached_through).insert(op.req_id, op.through as usize);
            }

            // ── 2. Lifecycle: the per-request state beside the batch ──
            for new_req in &scheduler_output.scheduled_new_reqs {
                let num_tokens = scheduler_output
                    .num_scheduled_tokens
                    .get(&new_req.req_id)
                    .copied()
                    .unwrap_or(0);
                if num_tokens == 0 {
                    continue;
                }
                if let Some(ref params) = new_req.sampling_params {
                    self.sampling_params_map
                        .insert(new_req.req_id, params.clone());
                    // Seeded sampling: a request with an explicit RNG seed gets a
                    // per-request StdRng so its `uniform_random` draws are
                    // reproducible across steps (unseeded requests derive the
                    // uniform deterministically from a req_id+step hash in the
                    // sample block).
                    if let Some(seed) = params.seed {
                        use rand::SeedableRng;
                        self.seeded_rngs
                            .insert(new_req.req_id, rand::rngs::StdRng::seed_from_u64(seed));
                    }
                    // Constrained / guided decoding: build this request's grammar
                    // FSM up front so the very first sampled token is masked. The
                    // parser factory is built lazily on first use. On any failure
                    // the request is left unconstrained (logged) rather than failed.
                    #[cfg(feature = "guided-decoding")]
                    if let Some(ref grammar) = params.guided_grammar {
                        self.ensure_grammar_factory();
                        if let Some(ref factory) = self.grammar_factory {
                            match scratchy_serving_engine::grammar::GrammarGuide::for_request(
                                grammar,
                                params.think_first,
                                factory,
                            ) {
                                Ok(guide) => {
                                    self.grammar_states.insert(new_req.req_id, guide);
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "guided-decoding: build grammar for req {}: {e}; \
                                         decoding unconstrained",
                                        new_req.req_id
                                    );
                                }
                            }
                        }
                    }
                }
                // Stash multimodal pixel data (first scheduling only) so the
                // vision tower runs on this request's first prefill step.
                if let Some(ref mm) = new_req.mm_data {
                    self.mm_data_buffers.insert(new_req.req_id, mm.clone());
                }
                // Spans (rope-on-read): stash the per-block relocatable
                // annotations so execute_model can OR bit 31 into the
                // block_table / slot_mapping for span blocks. Only when the
                // loaded model's kernels mask bit 31 (W::ROPE_ON_READ) — else
                // a stray bit 31 would corrupt the physical block id.
                if self.rope_on_read_active() {
                    if let Some(ref ann) = new_req.block_annotations {
                        // Spans rope-on-read + int8 compose: dequant runs first
                        // (codes → K_unrotated), THEN rope-on-read rotates to the reuse
                        // position. Rotating the dequantized K (vs quantizing the
                        // rotated K) only adds quant noise of the same magnitude
                        // int8 already accepts — and on a REUSE there is no
                        // rotate-on-write twin being recomputed, so there is nothing to
                        // "diverge" from; the reused block IS the source of truth.
                        // (Coherence validated end-to-end.) The earlier structural
                        // refusal here was over-conservative.
                        self.annotation_buffers.insert(new_req.req_id, ann.clone());
                    }
                    // Phase 2: reused-hit blocks whose KV the worker should NOT
                    // rewrite (the shared cached block already holds valid K).
                    if let Some(ref reused) = new_req.reused_block_idxs {
                        self.reused_block_buffers
                            .insert(new_req.req_id, reused.iter().copied().collect());
                    }
                }
            }

            // ── 3. Steps still on the device ──────────────────────────
            // Opened before anything below can fail: a step that fails leaves its requests open, so a
            // step the engine queued behind it fails here instead of building on tokens never produced.
            self.input_batch
                .open_step(scheduler_output)
                .map_err(|e| ExecutorError::WorkerExecution(e.to_string()))?;
            // A step that reads the newest one's tokens on the device leaves that
            // one in flight; any other step — and an idle batch, whose KV may
            // shrink — needs every token on the host first.
            let deferrable = self.deferrable(scheduler_output);
            while self.in_flight.len() > usize::from(deferrable) {
                self.resolve_oldest()?;
            }

            // The snapshots leaving for disk this step go first, out of slots the step releases or
            // rewrites, then those coming back, into their slots (`SnapshotDiskOps`), read while the
            // step runs.
            let disk = &scheduler_output.recurrent_state.disk;
            self.spill_snapshots(disk.spills.iter().map(|m| (m.slot, m.disk, m.key)))?;
            let fills = self.begin_fills(
                disk.fills.iter().map(|f| (f.slot, f.disk, f.key)),
                scheduler_output.total_num_scheduled_tokens > 0,
            )?;
            // Nothing scheduled — an idle batch, or every live request skipped, preempted or finished
            // this step: nothing runs.
            if scheduler_output.total_num_scheduled_tokens == 0 {
                out.lay([]);
                self.finish_fills(fills, out);
                return Ok(());
            }

            // ── 4. Prepare flat batch inputs ─────────────────────────
            // Built from the schedule: exactly the scheduled requests, each its
            // scheduled chunk (a verify row is `[last_token, draft_0..K-1]`), so
            // `num_tokens` IS `total_num_scheduled_tokens` — within the budget the
            // engine sized to the largest resident bucket.
            let prepared = (self.input_batch).prepare_inputs(scheduler_output, &mut scratch.inputs);
            // A deferred step reads each token still on the device from the step
            // that samples it, the newest one in flight; a step behind a speculative one picks its
            // own by that step's outcome ([`Self::behind_selections`]).
            let behind = scheduler_output.spec_pipeline.behind;
            // Refilled in the room the deferred steps before it left ([`Self::deferral_room`]).
            self.deferral = match deferrable {
                true => {
                    let mut room = self.deferral_room.take().unwrap_or_default();
                    let inputs = &mut room.1;
                    inputs.clear();
                    inputs.extend((prepared.pending.iter()).filter(|_| !behind).map(|input| {
                        let step = (self.in_flight.back())
                            .expect("an in-flight token has its step in flight");
                        let (_, row) = step
                            .room()
                            .rows
                            .iter()
                            .find(|(req_id, _)| *req_id == input.req_id)
                            .expect("an in-flight token is its request's row in the newest step");
                        DeviceInput::token(
                            &step.step().argmax.out,
                            row * size_of::<u32>(),
                            input.flat_index,
                        )
                    }));
                    Some(room)
                }
                false => None,
            };
            assert!(
                deferrable || prepared.pending.is_empty(),
                "a step the host waits for has every token on the host"
            );
            let attn = &prepared.attn_meta;
            let num_tokens = attn.total_tokens;
            let num_reqs = attn.num_reqs;
            let block_size = self.config.block_size;
            // The FULL KV-cache group (group 0) uses the page-unified block size
            // (gemma4: 32) so its slot_mapping matches the kernel's baked
            // GLOBAL_BLOCK_SIZE; equals `block_size` on uniform models. The sliding
            // groups below keep the base `block_size`.
            let full_block_size = if self.kv_full_block_size > 0 {
                self.kv_full_block_size
            } else {
                block_size.get()
            };

            // Reactive KV (2b): grow the chunked pool to back every block
            // this step touches (max over all per-seq block tables) before
            // the forward dereferences the chunk-address table bindlessly.
            // On metal-chunked pools this allocates chunks on demand; no-op
            // on single-buffer pools. Compute the max into a local so no
            // borrow of `attn` is held across the `&mut self` grow call.
            {
                // Cover every block ID the shared pool is addressed with: the
                // sliding groups', and the full group's unless its KV lives in a
                // store of its own (`hybrid_kv_stores`). An ungrown chunk has a
                // stale address-table entry and would fault on the write.
                let max_full_block = attn.block_ids.iter().flatten().copied().max();
                let max_sliding_block = (attn.sliding_groups.iter())
                    .flat_map(|g| g.iter().flatten())
                    .copied()
                    .max();
                let max_block = match self.hybrid_kv_stores() {
                    scratchy_core_common::HybridKvStores::Shared => {
                        max_sliding_block.max(max_full_block)
                    }
                    scratchy_core_common::HybridKvStores::GlobalApart => max_sliding_block,
                };
                self.grow_metal_kv_to_cover(max_block.unwrap_or(0), max_full_block.unwrap_or(0))?;
            }

            // slot_mapping[t] = block_ids[abs_pos / bs] * bs + (abs_pos % bs)
            // u32 under metal — the macro-emitted forward reads this as
            // `&[u32]`. Rope kernel checks `slot_mapping[i] != u32::MAX`.
            let StepScratch {
                // Lent to `prepared` above.
                inputs: _,
                slot_mapping,
                sliding: sliding_scratch,
                block_table: block_table_u32,
                cu_seqlens: cu_seqlens_u32,
                seqused_k: seqused_k_u32,
                scores_prompt,
                sampled: sampled_rows,
                draft_sampled,
                was_spec_decode,
                prompt_lens,
                history_lens,
                head_outcome,
                block_step: block_scratch,
                dflash_saves,
                dflash_contexts,
                readbacks,
            } = scratch;
            slot_mapping.begin();
            // Spans (rope-on-read): only set bit 31 when the loaded model's
            // kernels mask it (W::ROPE_ON_READ). False for non-spans models →
            // `ann` stays None → byte-identical slot_mapping.
            let span_ror = self.rope_on_read_active();
            for i in 0..num_reqs {
                let tokens_before = attn.tokens_before[i];
                let q_len = attn.q_lens[i];
                let block_ids = &attn.block_ids[i];
                let ann = if span_ror {
                    self.annotation_buffers.get(&attn.req_ids[i])
                } else {
                    None
                };
                // Phase 2: reused cache-hit blocks whose KV must NOT be rewritten.
                let reused = if span_ror {
                    self.reused_block_buffers.get(&attn.req_ids[i])
                } else {
                    None
                };
                let cached_through = self.kv_cached_through.get(&attn.req_ids[i]);
                let cached_through = cached_through.copied().unwrap_or(0);
                for t in 0..q_len {
                    let abs_pos = tokens_before + t;
                    let block_idx = abs_pos / full_block_size;
                    let offset = abs_pos % full_block_size;
                    if block_idx >= block_ids.len() {
                        slot_mapping.skip();
                        continue;
                    }
                    // A recurrent request resumed short of its KV hit runs these positions for its
                    // state alone: the cached block keeps the KV every request sharing it reads.
                    if abs_pos < cached_through {
                        slot_mapping.skip();
                        continue;
                    }
                    // Phase 2: a reused cache-hit block already holds valid
                    // (position-independent) K from the request that computed it —
                    // skip rewriting its KV (u32::MAX = the kernels' write-skip
                    // sentinel). Attention still READS it via block_table (bit 31).
                    if reused.is_some_and(|r| r.contains(&block_idx)) {
                        slot_mapping.skip();
                        continue;
                    }
                    let slot = block_ids[block_idx] * full_block_size + offset;
                    // ⚠️ SPANS BIT-31 CONTRACT (authoritative definition).
                    // Bit 31 of a slot_mapping / block_table entry = "this block is
                    // stored UNROTATED" (rope_append skips K-rotation; attention
                    // re-ropes on read). EVERY Metal kernel that consumes these
                    // tables AS AN INDEX must strip bit 31 (`& 0x7FFFFFFFu`, like
                    // attention's ATTN_BT_MASK) BEFORE dividing/indexing — an
                    // unmasked read indexes ~2^31 elements OOB and silently corrupts
                    // the KV cache, but ONLY when spans are active, so it slips
                    // normal testing (this exact bug hit the int8 + fused-QKV
                    // V kernels). Consumers: attention.metal, rope.metal,
                    // fused_qkv_rope_cache, fused_affine_qkv_rope_cache,
                    // kv_int8.h. Enforced by
                    // backends/metal/crates/metal/tests/kv_index_bit31_mask_test.rs.
                    let unrotated = ann.is_some_and(|a| {
                        a.get(&block_idx)
                            .is_some_and(scratchy_core_common::BlockKind::is_relocatable)
                    });
                    slot_mapping.write(slot, unrotated);
                }
            }
            let slot_mapping_u32: &[u32] = slot_mapping.slots();

            // block_table padded to [num_reqs, max_blocks_per_seq] u32.
            //
            // Row stride MUST match the scratchy-target-metal kernel's
            // `ATTN_PAGED_MAX_BLOCKS_PER_SEQ` function constant (slot 5,
            // baked from `W::MAX_BLOCKS_PER_SEQ` — default 128 in
            // `instr.rs::CanonicalParams`). The kernel reads
            // `block_table + seq_idx * MAX_BLOCKS_PER_SEQ`; if the host
            // writes with a smaller `runtime_max_blocks` stride, every
            // `seq_idx > 0` reads from the wrong row offset and pulls
            // garbage K/V. Symptom: concurrent / batched-decode
            // requests other than seq_idx=0 produce incoherent output;
            // single-seq runs are unaffected because only row 0 is read.
            //
            // The stride is the RUNTIME per-sequence block capacity the KV pool was
            // built with (`KvCachePool::max_blocks_per_seq` =
            // `min(ceil(max_model_len/block_size), num_blocks).max(1)`), NOT the
            // compile-time `W::MAX_BLOCKS_PER_SEQ` (default 128 ≈ 2k tokens, which
            // silently truncated long context). Reading the pool field directly
            // GUARANTEES this equals the kernel function constant: the macro bakes
            // slot 5 from `ctx.kv_cache.max_blocks_per_seq`, which is this same pool,
            // so host stride == kernel stride by construction. Fall back to the
            // formula only if the pool isn't up yet (never, at execute time).
            let kernel_block_table_stride: usize = self
                .kv_cache
                .as_ref()
                .map(|p| p.max_blocks_per_seq)
                .unwrap_or_else(|| self.kv_block_cap(usize::MAX));
            let runtime_max_blocks = attn.block_ids.iter().map(|b| b.len()).max().unwrap_or(0);
            // Every row is exactly the stride the forward cuts the table at (the pool's KV cap
            // rung, this pool's `max_blocks_per_seq`), and holds every block a forward reads: the
            // scheduler computes no position past `max_model_len - 1`, and the stride covers
            // `max_model_len` or every block of the pool. A request's own row may hold more — the
            // slots it allocates for drafts past the window, within its `TokenBound` — which the
            // drafters' slots read whole (`StepRows::block_ids`) and no attention reads: a table row
            // is a request's row cut at the stride, for every KV group alike (`table_len`).
            let max_blocks_eff = kernel_block_table_stride.max(1);
            let table_len = |blocks: &[usize]| blocks.len().min(max_blocks_eff);
            block_table_u32.refill(std::iter::repeat_n(0, num_reqs * max_blocks_eff));
            if runtime_max_blocks > 0 {
                for (i, blocks) in attn.block_ids.iter().enumerate() {
                    // Spans: relocatable logical blocks get bit 31 so attention
                    // re-ropes them on read (the kernel masks it for addressing).
                    let ann = if span_ror {
                        self.annotation_buffers.get(&attn.req_ids[i])
                    } else {
                        None
                    };
                    for (j, &bid) in blocks[..table_len(blocks)].iter().enumerate() {
                        let mut entry = bid as u32;
                        if ann.is_some_and(|a| {
                            a.get(&j)
                                .is_some_and(scratchy_core_common::BlockKind::is_relocatable)
                        }) {
                            entry |= scratchy_target_metal::UNROTATED_BLOCK_BIT;
                        }
                        block_table_u32[i * max_blocks_eff + j] = entry;
                    }
                }
            }
            let table_room = block_table_u32.bound();
            let block_table_u32: &[u32] = block_table_u32;

            // Per-block span labels for block-diagonal span attention: label each
            // block by its Relocatable span (the span's first block + 1; 0 = the
            // shared prefix / query). Zero-padded to the block_table stride so the
            // kernel indexes it identically to block_table. Only populated when the
            // request carries spans; otherwise the kernel's span bound is inert
            // (full causal, byte-identical).
            let span_ids_u32: Option<Vec<u32>> = if span_ror && num_reqs == 1 {
                self.annotation_buffers
                    .get(&attn.req_ids[0])
                    .and_then(|ann| {
                        // Per-TOKEN labels: the kernel indexes span_ids by RAW
                        // token position, so a span may begin/end mid-block — no
                        // alignment. Length = the GLOBAL (group-0) token capacity
                        // (num_global_blocks * full_block_size). `block_ids[0]` is
                        // the global block table, whose blocks are GLOBAL_BLOCK_SIZE
                        // tokens — 32 on gemma-4, 16 on uniform. Using the base
                        // `block_size` (16) HALVED the label vector on gemma, so
                        // upper-half query positions read the zero tail → span
                        // isolation silently lost. The kernel reads only up to
                        // kv_len, so the padded tail stays untouched.
                        let num_tokens = attn.block_ids[0].len() * full_block_size;
                        let labels =
                            scratchy_core_common::request::span_ids_per_token(ann, num_tokens);
                        labels.iter().any(|&l| l != 0).then_some(labels)
                    })
            } else {
                None
            };

            // Sliding KV-cache GROUPS (gemma4 SWA): per sliding group, build the
            // per-token slot_mapping + per-logical-block block table from
            // `attn.sliding_groups[s]`, encoded with the SLIDING block size
            // (`block_size`; the full group above uses the page-unified size).
            // Same `max_blocks_eff` stride. Empty on non-SWA models — a sliding
            // layer then resolves to group 0 (the full table) via `layer_to_group`,
            // exactly the pre-SWA behavior (no mirror buffer needed).
            // A group's scratch is built at the first step that names it, with the full group's
            // room, and kept.
            while sliding_scratch.len() < attn.sliding_groups.len() {
                sliding_scratch.push((
                    StepSlotMapping::with_room(slot_mapping.slots.bound()),
                    Bounded::new(table_room),
                ));
            }
            for (sliding, (sm, bt)) in attn.sliding_groups.iter().zip(sliding_scratch.iter_mut()) {
                sm.begin();
                // `i` indexes tokens_before / q_lens / sliding in lockstep.
                #[allow(clippy::needless_range_loop)]
                for i in 0..num_reqs {
                    let tokens_before = attn.tokens_before[i];
                    let q_len = attn.q_lens[i];
                    let block_ids = &sliding[i];
                    for t in 0..q_len {
                        let abs_pos = tokens_before + t;
                        let block_idx = abs_pos / block_size.get();
                        let offset = abs_pos % block_size.get();
                        if block_idx < block_ids.len() {
                            sm.write(block_ids[block_idx] * block_size.get() + offset, false);
                        } else {
                            sm.skip();
                        }
                    }
                }
                bt.refill(std::iter::repeat_n(0, num_reqs * max_blocks_eff));
                for (i, blocks) in sliding.iter().enumerate() {
                    for (j, &bid) in blocks[..table_len(blocks)].iter().enumerate() {
                        bt[i * max_blocks_eff + j] = bid as u32;
                    }
                }
            }
            // Borrowed views for the per-group ForwardArgmaxRequest fields (none on a model
            // without sliding groups, which allocates nothing).
            let sliding_groups = &sliding_scratch[..attn.sliding_groups.len()];
            let sliding_slot_mapping_refs: Vec<&[u32]> =
                sliding_groups.iter().map(|(sm, _)| sm.slots()).collect();
            let sliding_block_table_refs: Vec<&[u32]> =
                sliding_groups.iter().map(|(_, bt)| bt.as_slice()).collect();

            cu_seqlens_u32.clear();
            seqused_k_u32.clear();
            for &v in &attn.query_start_loc {
                cu_seqlens_u32.push(v as u32);
            }
            for &v in &attn.seq_lens {
                seqused_k_u32.push(v as u32);
            }
            let (cu_seqlens_u32, seqused_k_u32): (&[u32], &[u32]) = (cu_seqlens_u32, seqused_k_u32);

            let max_seqlen_q = attn.q_lens.iter().copied().max().unwrap_or(0);
            let max_seqlen_k = attn.seq_lens.iter().copied().max().unwrap_or(0);
            // A request scoring its prompt (`prompt_logprobs`) whose chunk is in its prompt: the
            // forward hands back its rows' final hidden states, which the prompt-scoring tile scores
            // after the step (`score_prompt_rows`).
            scores_prompt.clear();
            for i in 0..num_reqs {
                let req_id = attn.req_ids[i];
                let start = attn.seq_lens[i] - attn.q_lens[i];
                scores_prompt.push(
                    (self.sampling_params_map.get(&req_id))
                        .is_some_and(|p| p.prompt_logprobs.is_some())
                        && start < self.input_batch.prompt_len(req_id),
                );
            }
            let scores_prompt: &[bool] = scores_prompt;
            // The rows the step samples: every row of a request verifying drafts, any other's last.
            // The forward's logits, its argmax and every row read off them are theirs, in order.
            (sampled_rows.refill(&cu_seqlens_u32[..=num_reqs], |i| {
                prepared.req_inputs[i].has_drafts()
            }))
            .map_err(|e| ExecutorError::WorkerExecution(e.to_string()))?;
            let sampled_rows: &::scratchy_serving_engine::spec_decode::SampledRows = sampled_rows;
            // The step's requests and their rows, the schedule's own (the requests move into the
            // step's output at its end).
            let req_ids_in_order: &[RequestId] = &attn.req_ids;
            let q_lens: &[usize] = &attn.q_lens;

            // ── Constrained / guided decoding: gather this step's grammar
            // allow-masks ───────────────────────────────────────────────────
            // For every request with an active grammar FSM that will sample a
            // real token this step, build a dense vocab bitset of each sampled
            // row's allowed tokens and record the logits row to mask. A verify's
            // rows take the allow-sets along its drafts (`verify_masks`, Splash's
            // per-row constraint masks), any other request's one row its current
            // set. The mask is dispatched before argmax and every sampler, the
            // block drafter's target policy and acceptance among them (it
            // `.take()`s `grammar_pending`), and the FSM is advanced with the
            // committed tokens after readback. Skipped (no overhead) when no
            // request is constrained.
            #[cfg(feature = "guided-decoding")]
            {
                self.grammar_pending = None;
                if !self.grammar_states.is_empty() {
                    let vocab = self.model.as_deref().map(|m| m.vocab_size()).unwrap_or(0) as u32;
                    if vocab > 0 {
                        let mut rows: Vec<u32> = Vec::new();
                        let mut allow_bits: Vec<u32> = Vec::new();
                        for (i, req_id) in req_ids_in_order.iter().enumerate() {
                            // Still-prefilling chunk → no token sampled this step.
                            if !prepared.req_inputs[i].emits_token {
                                continue;
                            }
                            let Some(guide) = self.grammar_states.get_mut(req_id) else {
                                continue;
                            };
                            let masks =
                                guide.verify_masks(prepared.drafts(&prepared.req_inputs[i]));
                            for (row, allowed) in sampled_rows.of_seq(i).zip(masks) {
                                // `None` => no mask applies (terminated, or thinking); leave the row
                                // unmasked.
                                let Some(allowed) = allowed else {
                                    continue;
                                };
                                rows.push(row as u32);
                                scratchy_target_metal::grammar_mask::push_allow_bitset_row(
                                    &mut allow_bits,
                                    &allowed,
                                    vocab,
                                );
                            }
                        }
                        if !rows.is_empty() {
                            self.grammar_pending = Some(GrammarMaskHost { rows, allow_bits });
                        }
                    }
                }
            }

            // GDN per-step state records + step codes (hybrid arches only), one per batched
            // sequence in the SAME order as `cu_seqlens_q` / `req_ids_in_order`. The metal
            // `forward_argmax_blocking` uploads these into `ForwardCtx::{recurrent_state_indices,
            // recurrent_is_fresh}`. A request's FIRST forward (including a recycled slot's new owner)
            // starts from zero instead of a finished sequence's stale data (the degeneration
            // guard); a verify step checkpoints its drafts; a prefix-cache hit's scan starts from
            // its snapshot, and a scan passing a save point stores its state there.
            self.gdn_records.settle();
            if self.gdn_slot_allocator.is_some() {
                self.gdn_step(scheduler_output, &prepared)?;
            }

            // ── 5b. Vision encoder for any MM-bearing req at its first
            // prefill step. Output [n_img_tokens, hidden] + per-image patch
            // placeholders are parked in `self.mm_pending`; the upcoming
            // TARGET `forward_argmax_blocking` consumes them into
            // `ForwardCtx::{mm_embeds, embed_patches}` so the baked
            // `Instruction::Embed` splices visual tokens into the residual.
            // Borrows are disjoint fields of `self` (NLL): `mm` (shared),
            // `mm_data_buffers` (shared), `gpu_device` (mut).
            #[cfg(feature = "vision")]
            {
                self.mm_pending = match (self.mm.as_ref(), self.gpu_device.as_mut()) {
                    (Some(mm), Some(dev)) => unsafe {
                        Self::run_mm_vision_forward_metal(
                            mm.as_ref(),
                            &self.mm_data_buffers,
                            &prepared,
                            dev,
                        )
                    },
                    _ => None,
                };
            }
            #[cfg(not(feature = "vision"))]
            {
                self.mm_pending = None;
            }

            // MRoPE (Qwen3.5-VL): when the loaded multimodal arch consumes 3D
            // positions (`mm_metadata().mrope_positions`) AND this batch
            // carries image tokens, build the `[3, n]` (T,H,W) band-split
            // positions. Built BEFORE the `flat_positions` take (the builder
            // reads `prepared.flat_positions.len()`). The metal text decoder
            // consumes these through the per-token cos/sin override
            // (`build_mrope_cos_sin_override` in the macro forward) with
            // identity positions, so image tokens aggregate over the 2D grid
            // instead of collapsing onto a 1D ramp. Text-only / decode steps
            // (no image tokens → `per_req_mm` empty) keep the 1D positions.
            #[cfg(feature = "vision")]
            let mrope_positions_2d: Option<Vec<u32>> = {
                let mrope = self
                    .mm
                    .as_ref()
                    .map(|m| m.mm_metadata().mrope_positions)
                    .unwrap_or(false);
                if mrope {
                    if let Some(mm) = self.mm.as_ref() {
                        let per_req_mm = Self::build_per_req_mm_seq_info_metal(
                            mm.as_ref(),
                            &self.mm_data_buffers,
                            &prepared,
                        );
                        if per_req_mm.is_empty() {
                            None
                        } else {
                            Some(Self::build_mrope_positions_2d(&prepared, &per_req_mm))
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            #[cfg(not(feature = "vision"))]
            let mrope_positions_2d: Option<Vec<u32>> = None;
            let input_ids_u32: &[u32] = &prepared.flat_token_ids;
            // `[3, n]` MRoPE override (image batches) or the 1D per-token
            // positions (everything else). `forward_argmax_blocking` hands the
            // forward this whole slice, whose len (3n vs n) the macro forward
            // disambiguates to drive the cos/sin override.
            let positions_u32: &[u32] = match &mrope_positions_2d {
                Some(p) => p,
                None => &prepared.flat_positions,
            };

            // ── 6. Forward + per-row argmax via SpecDecodeBackend trait ─
            //
            // Phase 5.2a routes the verify forward through
            // `forward_argmax_blocking`. This loses the fused-CB argmax
            // optimization (~0.5 ms / 5% per step) — phase 6 re-introduces
            // it via a dedicated trait primitive. The K-step draft chain
            // below stays inline until phase 5.4 moves it host-side into
            // `DraftModelProposer::propose`.
            // Phase 8: when a draft model is loaded AND we're in lockstep+K
            // mode (extended-batch disabled), kick off the lockstep prefill
            // on the draft model's own queue in a scoped thread, in
            // parallel with target verify on the main queue. Target writes
            // target-KV, lockstep writes draft-KV — separate KV pools, no
            // contention. Saves ~15-20 ms / step on the draft chain
            // critical path.
            prompt_lens.clear();
            history_lens.clear();
            for &r in req_ids_in_order {
                let (prompt, generated) = self.input_batch.history(r);
                prompt_lens.push(prompt.len() as u32);
                history_lens.push((prompt.len() + generated.len()) as u32);
            }
            let (prompt_lens, history_lens): (&[u32], &[u32]) = (prompt_lens, history_lens);
            let step_rows = ::scratchy_serving_engine::spec_decode::StepRows {
                req_ids: req_ids_in_order,
                input_ids: input_ids_u32,
                positions: positions_u32,
                slot_mapping: slot_mapping_u32,
                cu_seqlens_q: cu_seqlens_u32,
                seqused_k: seqused_k_u32,
                block_table: block_table_u32,
                block_table_stride: max_blocks_eff,
                block_ids: &attn.block_ids,
                block_size,
                prompt_lens,
                history_lens,
                sampled: sampled_rows,
            };
            let head_passes = match self.mtp_drafter {
                Some(drafter) if !scheduler_output.draft_req_ids.is_empty() => {
                    let input_batch = &self.input_batch;
                    let history = |r: RequestId| {
                        let (prompt, reply) = input_batch.history(r);
                        ::scratchy_serving_engine::spec_decode::History { prompt, reply }
                    };
                    // A hybrid target keeps a drafting sequence's verify rows in a draft lane, held
                    // from here through the step that replays them.
                    let mut holds_draft_state =
                        |r: RequestId| match self.gdn_slot_allocator.as_mut() {
                            Some(alloc) => alloc.hold_lane(r),
                            None => true,
                        };
                    drafter.passes(
                        &step_rows,
                        &history,
                        &scheduler_output.draft_req_ids,
                        &mut holds_draft_state,
                    )
                }
                _ => None,
            };
            // A block drafter's passes over the step, with each request's ring slot, each lane's verify
            // of the block it drafted last — its policy and that block's selection — and its next
            // block's policy.
            // A request's admission plans the rows its prefill captures into the drafter's rings (Splash
            // `setDraftContextPlan`), whether or not this step drafts.
            if let Some(d) = self.dflash2.as_mut() {
                for op in &scheduler_output.recurrent_state.admissions {
                    (d.contexts).insert(op.req_id, (op.resume, op.save_points.clone()));
                }
            }
            let block_step = match self.dflash2.as_mut() {
                Some(d) if !scheduler_output.draft_req_ids.is_empty() => {
                    use ::scratchy_serving_engine::spec_decode::block::SequenceContext;
                    let ops = &scheduler_output.recurrent_state;
                    let windows = d.snapshot_windows.as_ref();
                    // A snapshot this step restores gives back its window only if its save took one;
                    // one this step saves takes its sequence's window only at a position the
                    // sequence's plan captures a window for.
                    let restored = |r: RequestId| {
                        (ops.restores.iter())
                            .any(|op| op.req_id == r && windows.is_some_and(|w| w.saved[op.slot]))
                    };
                    // A row a sequence, each refilled in the room it grew to.
                    dflash_saves.resize_with(req_ids_in_order.len(), Vec::new);
                    for (r, saves) in req_ids_in_order.iter().zip(dflash_saves.iter_mut()) {
                        let planned = d.contexts.get(r).map_or(&[][..], |(_, p)| &p[..]);
                        saves.clear();
                        saves.extend(
                            (ops.saves.iter())
                                .filter(|op| op.req_id == *r && windows.is_some())
                                .map(|op| op.position)
                                .filter(|p| planned.contains(p)),
                        );
                    }
                    let saves = &dflash_saves[..req_ids_in_order.len()];
                    let mut contexts: Vec<SequenceContext<'_>> =
                        recycled(std::mem::take(dflash_contexts));
                    contexts.extend((req_ids_in_order.iter()).zip(saves).map(|(&r, saves)| {
                        let (resume, save_points) = d
                            .contexts
                            .get(&r)
                            .map_or((0, &[][..]), |(at, p)| (*at, &p[..]));
                        SequenceContext {
                            resume,
                            save_points,
                            restored: restored(r),
                            saves,
                        }
                    }));
                    // The step's, replanned in the room the steps before it grew.
                    let step = block_scratch.get_or_insert_with(BlockStep::empty);
                    let planned = (d.drafter).passes(
                        &step_rows,
                        &scheduler_output.draft_req_ids,
                        &contexts,
                        &mut step.passes,
                    );
                    *dflash_contexts = recycled(contexts);
                    let planned = planned
                        .map_err(|e| ExecutorError::WorkerExecution(format!("DFlash2: {e}")))?;
                    match planned {
                        true => {
                            let passes = &step.passes;
                            let mut slots_of = |steps: &[usize]| {
                                (steps.iter())
                                    .map(|&i| d.slots.of(req_ids_in_order[i]))
                                    .collect::<Result<Vec<u32>, String>>()
                                    .map_err(ExecutorError::WorkerExecution)
                            };
                            let rebuild_steps = (passes.rebuild()).map_or(&[][..], |r| &r.steps);
                            let restoring = slots_of(rebuild_steps)?;
                            // The drafter's device takes its target's prefill cap.
                            let widest = (self.metal_prefill_bucket_max_m)
                                .map_or(usize::MAX, |m| m as usize);
                            let rebuilds = (passes.rebuild().into_iter())
                                .flat_map(|r| r.chunks(widest))
                                .map(|chunk| Ok((slots_of(&chunk.steps)?, chunk)))
                                .map(|r: ExecutorResult<_>| r.map(|(slots, chunk)| (chunk, slots)))
                                .collect::<ExecutorResult<Vec<_>>>()?;
                            // The rest of the step's, refilled in the room the steps before it grew.
                            step.commit_slots
                                .resize_with(passes.commits().len(), Vec::new);
                            for (c, slots) in passes.commits().iter().zip(&mut step.commit_slots) {
                                slots.clear();
                                for &i in &c.steps {
                                    let slot = d.slots.of(req_ids_in_order[i]);
                                    slots.push(slot.map_err(ExecutorError::WorkerExecution)?);
                                }
                            }
                            let lanes = (passes.block()).map_or(&[][..], |b| &b.lanes[..]);
                            step.block_slots.clear();
                            for l in lanes {
                                let slot = d.slots.of(req_ids_in_order[l.step]);
                                step.block_slots
                                    .push(slot.map_err(ExecutorError::WorkerExecution)?);
                            }
                            // The snapshots' windows: a restore's given back before its rebuild, a
                            // save's taken whole before the first commit, then its sequence's rows up
                            // to it after the commit that ends there (Splash `copyWindow` before the
                            // command, its window captures in it: Runtime.cpp:1570-1606, 2701-2709).
                            let snapshot = |req: RequestId, at: Option<u32>, ring_slot: u32| {
                                let from = windows.map_or(0, |w| w.from);
                                let restore = ops.restores.iter().find(|op| op.req_id == req);
                                let save = (ops.saves.iter())
                                    .find(|op| op.req_id == req && Some(op.position) == at);
                                match at {
                                    None => restore,
                                    Some(_) => save,
                                }
                                .map(|op| WindowSnapshot {
                                    ring_slot,
                                    block: from + op.slot,
                                })
                                .ok_or_else(|| {
                                    ExecutorError::WorkerExecution(format!(
                                        "DFlash2: {req} has no snapshot op at {at:?}"
                                    ))
                                })
                            };
                            let restores = (rebuild_steps.iter().zip(&restoring))
                                .map(|(&i, &slot)| snapshot(req_ids_in_order[i], None, slot))
                                .collect::<ExecutorResult<Vec<_>>>()?;
                            let window = d.drafter.window as u32;
                            step.saves.clear();
                            step.saved_after
                                .resize_with(passes.commits().len(), Vec::new);
                            for (commit, after) in
                                passes.commits().iter().zip(&mut step.saved_after)
                            {
                                after.clear();
                                for &(i, at) in &commit.saves {
                                    let req = req_ids_in_order[i];
                                    let ring_slot = (d.slots.of(req))
                                        .map_err(ExecutorError::WorkerExecution)?;
                                    let snapshot = snapshot(req, Some(at), ring_slot)?;
                                    let first =
                                        step_rows.positions[step_rows.cu_seqlens_q[i] as usize];
                                    step.saves.push(snapshot);
                                    after.push(WindowSave {
                                        snapshot,
                                        from: first.max(at.saturating_sub(window)),
                                        to: at,
                                    });
                                }
                            }
                            let rows = d.drafter.budget.drafts as u32 + 1;
                            step.rebuilds = rebuilds;
                            step.restores = restores;
                            step.verify.clear();
                            step.lane_params.clear();
                            for lane in lanes {
                                let req_id = req_ids_in_order[lane.step];
                                let params = self.sampling_params_map.get(&req_id);
                                let generated = self.input_batch.history(req_id).1.len() as u32;
                                let remaining = (params.and_then(|p| p.max_tokens))
                                    .map_or(u32::MAX, |m| m.saturating_sub(generated))
                                    .max(1);
                                let stops = params.map_or(&[][..], |p| &p.stop_token_ids[..]);
                                let stop =
                                    [0, 1].map(|s| stops.get(s).copied().unwrap_or(u32::MAX));
                                let temperature = params.map_or(0.0, |p| p.temperature as f32);
                                let sampling = u32::from(temperature > 0.0);
                                // A lane verifying no draft keeps its sampler's token, the anchor of
                                // its next block.
                                let verify_sampling = u32::from(sampling != 0 && lane.drafts > 0);
                                tracing::debug!(
                                    "DFlash2 {req_id}: verifies {} drafts, temperature {temperature}, \
                                     top-k {:?}, top-p {:?}",
                                    lane.drafts,
                                    params.map(|p| p.top_k),
                                    params.map(|p| p.top_p),
                                );
                                // The cycle this step verifies: drafted by the step before, its
                                // candidates copied on the device from its ring slot's, which then
                                // holds none. A lane verifying no draft reads none.
                                let held = (d.slots.by_request.get(&req_id))
                                    .map(|&slot| &mut d.cycles[slot as usize])
                                    .filter(|c| **c == Some(req_id))
                                    .map(Option::take)
                                    .is_some();
                                if lane.drafts > 0 && !held {
                                    return Err(ExecutorError::WorkerExecution(format!(
                                        "DFlash2: {req_id} verifies a block no step drafted"
                                    )));
                                }
                                let seed = Dflash2::seed(req_id, params);
                                step.verify
                                    .push(scratchy_target_metal::dflash2::VerifyLane {
                                        sampled: lane.sampled,
                                        drafts: lane.drafts,
                                        position: lane.position,
                                        remaining,
                                        stop,
                                        sampling: verify_sampling,
                                        top_k: params.map_or(0, |p| p.top_k.max(0) as u32),
                                        temperature,
                                        top_p: params.map_or(1.0, |p| p.top_p as f32),
                                        min_p: params.map_or(0.0, |p| p.min_p as f32),
                                        exclude_stop: u32::from(
                                            params.is_some_and(|p| p.ignore_eos),
                                        ),
                                        seed,
                                    });
                                step.lane_params.push(
                                    scratchy_target_metal::dflash2::DraftLaneParams {
                                        temperature,
                                        sampling,
                                        maximum: rows,
                                        remaining,
                                        seed,
                                        position: lane.position,
                                        cost: d.cost,
                                    },
                                );
                            }
                            Some(&*step)
                        }
                        false => None,
                    }
                }
                _ => None,
            };
            // Every snapshot this step saves keeps its window only if the step takes it: a slot saved
            // again without one no longer gives back the window an earlier save took.
            if let Some(w) = (self.dflash2.as_mut()).and_then(|d| d.snapshot_windows.as_mut()) {
                let taken = (block_step.as_ref()).map_or(&[][..], |b| &b.saves[..]);
                for op in &scheduler_output.recurrent_state.saves {
                    let block = w.from + op.slot;
                    w.saved[op.slot] = taken.iter().any(|t| t.block == block);
                }
            }
            // The head's chain lays out here, where a step behind a speculative one in flight picks
            // into it, with the rest of what depends on that step's outcome.
            self.pending_chain = match &head_passes {
                Some(passes) => self.lay_out_chain(passes, behind)?,
                None => None,
            };
            if behind {
                // Built into the step's deferral, which lends its room for the call.
                let mut deferral = (self.deferral.take()).ok_or_else(|| {
                    ExecutorError::WorkerExecution("a step behind another is not deferred".into())
                })?;
                let built = self.behind_selections(
                    positions_u32,
                    seqused_k_u32,
                    StepBlocks {
                        full: &attn.block_ids,
                        full_block_size,
                        sliding: &attn.sliding_groups,
                        sliding_block_size: block_size.get(),
                    },
                    head_passes.as_ref(),
                    req_ids_in_order,
                    &mut deferral.0.selections,
                );
                self.deferral = Some(deferral);
                built?;
            }
            // What the step's passes after its target leave, refilled by its forward.
            head_outcome.clear();
            // A draft model of its own ([`DraftState::Model`]) with its KV pool runs its lockstep prefill
            // on its own queue beside the target's verify, lent to the lockstep thread by address
            // (below): its entry points (the fat pointer to `dyn RingForwards` as two `usize`, so the
            // closure stays `Send` — `*const dyn T` is `[data, vtable]` on the supported targets) and
            // its device. Both live in their own boxes, which nothing but the lockstep thread touches
            // while the target's verify holds `self`. A multi-token-prediction head drafts from this
            // step's rows: its pass 1 runs in the step's command buffer, after the target — it has no
            // lockstep prefill to overlap.
            let phase8_parallel_lockstep: Option<([usize; 2], usize, usize)> =
                match (&mut self.draft, &self.draft_kv_cache) {
                    (Some(DraftState::Model { model, device }), Some(_)) => {
                        let vocab = model.vocab_size() as usize;
                        let fat: *const dyn scratchy_target_metal::RingForwards = model.forwards();
                        // SAFETY: a fat pointer's two words, read back as one in the thread.
                        let model = unsafe {
                            std::mem::transmute::<
                                *const dyn scratchy_target_metal::RingForwards,
                                [usize; 2],
                            >(fat)
                        };
                        Some((model, (&mut **device as *mut GpuDevice) as usize, vocab))
                    }
                    _ => None,
                };
            let mut async_lockstep_done = false;
            // Phase-9 results from the lockstep thread (populated when
            // enabled + eligible; empty otherwise).
            let mut spec9_seeds_final: Vec<u32> = Vec::new();
            let mut spec9_drafts_final: Vec<Vec<u32>> = Vec::new();
            // ── Fused on-GPU sampler prep (peak path) ────────────────────────
            // Compute this step's non-greedy sampling rows BEFORE the forward —
            // every input (sample position, still-prefilling gate, spec check,
            // greedy check) is known pre-forward — and prepare + pin the sampler so
            // it can be encoded onto the forward's OWN command buffer (in
            // `forward_argmax_blocking`'s followup, after argmax) instead of a second
            // command buffer + host wait. Greedy-only / spec / still-prefilling steps
            // prepare nothing → the argmax fast path stands unchanged.
            self.pending_sampler = None;
            // A block drafter's sampled verify lanes draw their rows by Splash's target policy
            // (`dflash2_target_sampling`, after this sampler in the step's command buffer, as Splash's
            // cycle samples them once): this sampler's draws there would be overwritten.
            // A scan of the block's lanes, a sequence's verify among them at most once.
            let target_sampled = |i: usize| {
                (block_step.as_ref()).is_some_and(|s| {
                    (s.passes.block()).is_some_and(|b| {
                        (b.lanes.iter().zip(&s.verify)).any(|(l, v)| v.sampling != 0 && l.step == i)
                    })
                })
            };
            let mut fused_sample_jobs: Vec<(usize, u32)> = Vec::new();
            for (i, req_id) in req_ids_in_order.iter().enumerate() {
                let req_slice = &prepared.req_inputs[i];
                // A still-prefilling chunk emits no token.
                if !req_slice.emits_token || target_sampled(i) {
                    continue;
                }
                let greedy = self
                    .sampling_params_map
                    .get(req_id)
                    .is_none_or(SamplingParams::is_greedy);
                if greedy {
                    continue;
                }
                // A sampled request's verify step samples every row from the target, and the
                // rejection below keeps its drafts while the sampled tokens equal them: rejection
                // sampling of one-token (greedy) drafts, whose tokens are the target's distribution.
                match !req_slice.has_drafts() {
                    true => fused_sample_jobs.push((i, sampled_rows.last_of(i) as u32)),
                    false => {
                        let rows = sampled_rows.of_seq(i);
                        fused_sample_jobs.extend(rows.map(|row| (i, row as u32)));
                    }
                }
            }
            if !fused_sample_jobs.is_empty() && self.sampler_kernels.is_some() {
                match self.prepare_gpu_sampler(&fused_sample_jobs, req_ids_in_order) {
                    Ok(ps) => self.pending_sampler = Some(ps),
                    Err(e) => {
                        tracing::warn!("fused sampler prep failed ({e}); using argmax fallback")
                    }
                }
                if behind && self.pending_sampler.is_some() {
                    let mut deferral = (self.deferral.take()).ok_or_else(|| {
                        ExecutorError::WorkerExecution(
                            "a step behind another is not deferred".into(),
                        )
                    })?;
                    let built = self.behind_uniforms(
                        &fused_sample_jobs,
                        req_ids_in_order,
                        &mut deferral.0.selections,
                    );
                    self.deferral = Some(deferral);
                    built?;
                }
            }
            // The rows whose tokens this step scores for logprobs: a request's sampled row, or each of
            // its verify rows (it keeps the ones it emits).
            let logprobs_entries: Vec<(usize, u32)> = (req_ids_in_order.iter().enumerate())
                .filter(|&(i, req_id)| {
                    prepared.req_inputs[i].emits_token
                        && (self.sampling_params_map.get(req_id))
                            .is_some_and(|p| p.logprobs.is_some())
                })
                .flat_map(|(i, _)| match !prepared.req_inputs[i].has_drafts() {
                    true => vec![(i, sampled_rows.last_of(i) as u32)],
                    false => (sampled_rows.of_seq(i))
                        .map(|row| (i, row as u32))
                        .collect(),
                })
                .collect();
            self.logprobs_step = (!logprobs_entries.is_empty()).then(|| LogprobsStep {
                layout: scratchy_target_metal::logprobs::LogprobsLayout::of(logprobs_entries.len()),
                entries: logprobs_entries,
            });
            // The prompt rows this step scores: row `j` of a scoring request's chunk (step row
            // `cu_seqlens_q[i] + j`) sits at prompt position `start + j` and predicts the token after
            // it — every row whose next token is still prompt (the last prompt row's is the first
            // generated one, `logprobs`' to score). The forward hands their final hidden states back.
            let mut prompt_rows: Vec<PromptRow> = Vec::new();
            for i in (0..num_reqs).filter(|&i| scores_prompt[i]) {
                let req_id = attn.req_ids[i];
                let start = attn.seq_lens[i] - attn.q_lens[i];
                let prompt_len = self.input_batch.prompt_len(req_id);
                if start == 0 {
                    self.prompt_logprobs_acc.remove(&req_id);
                }
                for j in 0..attn.q_lens[i] {
                    let position = start + j + 1;
                    if position >= prompt_len {
                        break;
                    }
                    let token = self.input_batch.token_at(req_id, position).ok_or_else(|| {
                        ExecutorError::WorkerExecution(format!(
                            "prompt logprobs of {req_id}: no prompt token at {position}"
                        ))
                    })?;
                    prompt_rows.push(PromptRow {
                        req: i,
                        step_row: cu_seqlens_u32[i] + j as u32,
                        position,
                        token,
                    });
                }
            }
            let prompt_hidden_rows: Vec<u32> = prompt_rows.iter().map(|r| r.step_row).collect();
            let mut prompt_hidden: Vec<u8> = Vec::new();
            let forwarded: Forwarded = {
                use ::scratchy_serving_engine::spec_decode::{ForwardArgmaxRequest, KvPoolHandle};
                let req = ForwardArgmaxRequest {
                    input_ids: input_ids_u32,
                    positions: positions_u32,
                    slot_mapping: slot_mapping_u32,
                    cu_seqlens_q: cu_seqlens_u32,
                    seqused_k: seqused_k_u32,
                    span_ids: span_ids_u32.as_deref(),
                    block_table: block_table_u32,
                    sliding_slot_mappings: &sliding_slot_mapping_refs,
                    sliding_block_tables: &sliding_block_table_refs,
                    block_table_stride: max_blocks_eff,
                    max_seqlen_q,
                    max_seqlen_k,
                    num_tokens,
                    sampled_rows: Some(sampled_rows.rows()),
                    target_hidden: None,
                };
                // Phase 9: the worker-side speculative K-step chain (runs
                // in the lockstep thread, overlapped with target verify).
                // Off until baseline bench validates the projected ~13%
                // TPOT win.
                let phase9_speculative_chain = false;

                // Spec-9 eligibility, single-req case only for now.
                // Derive K from q_lens[0] (= drafts + 1 bonus when the
                // req was spec-decoded last step; = 1 otherwise). Skip
                // first-step / multi-req / chunked-prefill cases — they
                // fall through to the regular chain in the proposer.
                let spec9_single_req_eligible: bool = phase9_speculative_chain
                    && num_reqs == 1
                    && prepared.req_inputs.first().is_some_and(|r| r.has_drafts())
                    && q_lens.first().copied().unwrap_or(0) >= 2;
                let spec9_k: usize = if spec9_single_req_eligible {
                    q_lens[0] - 1
                } else {
                    0
                };
                let spec9_tokens_before: usize = if spec9_single_req_eligible {
                    attn.tokens_before[0]
                } else {
                    0
                };
                let spec9_block_ids: Vec<u32> = if spec9_single_req_eligible {
                    attn.block_ids[0].iter().map(|&b| b as u32).collect()
                } else {
                    Vec::new()
                };
                let spec9_block_size: usize = self.config.block_size.get();

                if let Some((dm_pair, draft_device_addr, draft_vocab)) = phase8_parallel_lockstep {
                    // Snapshot of inputs the lockstep thread needs.
                    // Raw-pointer borrow of the draft model, its device and draft_kv_cache is
                    // sound here: all are accessed ONLY by the lockstep
                    // thread (target verify uses self.model + self.kv_cache + self.gpu_device,
                    // disjoint fields) and the thread can't outlive the
                    // scope (scoped threads are joined before scope exit).
                    let dkv_addr: usize = (self.draft_kv_cache.as_ref().expect("checked above")
                        as *const KvCachePool) as usize;
                    // Spec-9: the draft's argmax + chain_advance kernels, lent to the thread by
                    // address so the speculative chain can call `metal_chain_dispatch` from inside
                    // it (no `&self` access while target verify is in flight). Exclusively: the
                    // target's verify binds its own kernels' tables, never the draft model's (a
                    // head's are the draft's, and a worker drafts with a head or a model, not both).
                    let spec9_argmax_addr: usize =
                        self.draft_argmax_kernels.as_mut().map_or(0, |k| {
                            k as *mut scratchy_target_metal::argmax::ArgmaxKernels as usize
                        });
                    let spec9_chain_addr: usize =
                        self.draft_chain_advance_kernel.as_mut().map_or(0, |k| {
                            k as *mut scratchy_target_metal::chain_advance::ChainAdvanceKernel
                                as usize
                        });
                    // Snapshot host slices the lockstep thread reads.
                    let lock_input_ids = input_ids_u32;
                    let lock_positions = positions_u32;
                    let lock_slot_mapping = slot_mapping_u32;
                    let lock_cu_seqlens = cu_seqlens_u32;
                    let lock_seqused_k = seqused_k_u32;
                    let lock_block_table = block_table_u32;
                    let lock_block_table_stride = max_blocks_eff;
                    let lock_max_q = max_seqlen_q;
                    let lock_max_k = max_seqlen_k;
                    let lock_num_tokens = num_tokens;
                    let lock_num_reqs = num_reqs;
                    // Each sequence's last row: the rows the draft samples.
                    (draft_sampled.refill_last_rows(lock_cu_seqlens))
                        .map_err(|e| ExecutorError::WorkerExecution(e.to_string()))?;
                    let lock_sampled_rows = draft_sampled.rows();

                    // Stage-1 spec9 hypothesis probe: capture draft's
                    // last-row-per-req argmax inside the scoped lockstep
                    // thread so we can compare to target's actual bonus
                    // after the join. Pure measurement — no behavioral
                    // change yet. Spec-9 captures (moved into thread closure).
                    let spec9_eligible_thread = spec9_single_req_eligible;
                    let spec9_k_thread = spec9_k;
                    let spec9_tokens_before_thread = spec9_tokens_before;
                    let spec9_block_ids_thread = spec9_block_ids.clone();
                    let spec9_block_size_thread = spec9_block_size;
                    let spec9_block_table_stride_thread = lock_block_table_stride;
                    let lockstep = std::thread::scope(|s| -> ExecutorResult<_> {
                        let lockstep_handle =
                            s.spawn(move || -> Result<(Vec<u32>, Vec<Vec<u32>>), String> {
                            // Reassemble fat pointer from (data, vtable)
                            // pair, then immutable-borrow.
                            let dm_fat_reassembled: *const dyn scratchy_target_metal::RingForwards =
                                unsafe {
                                    std::mem::transmute::<
                                        [usize; 2],
                                        *const dyn scratchy_target_metal::RingForwards,
                                    >(dm_pair)
                                };
                            let dm = unsafe { &*dm_fat_reassembled };
                            // The draft model's own device, on its own queue ([`DraftState::Model`]).
                            let lockstep_device: &mut GpuDevice =
                                unsafe { &mut *(draft_device_addr as *mut GpuDevice) };
                            let dkv: &KvCachePool =
                                unsafe { &*(dkv_addr as *const KvCachePool) };
                            // The host slices it reads, one position a token.
                            let ctx = scratchy_target_metal::ForwardCtx {
                                step: scratchy_target_metal::StepInputs::Tokens(scratchy_target_metal::StepTokens {
                                    num_tokens: NumTokens(lock_num_tokens as u32),
                                    input_ids: lock_input_ids,
                                    positions: scratchy_target_metal::Positions::Flat(lock_positions),
                                    cu_seqlens_q: lock_cu_seqlens,
                                    kv: scratchy_target_metal::KvSlots {
                                            slot_mapping: lock_slot_mapping,
                                            seqused_k: lock_seqused_k,
                                            block_table: lock_block_table,
                                            // Spec-9 chain is single-group (no sliding groups).
                                            sliding_slot_mappings: &[],
                                            sliding_block_tables: &[],
                                    },
                                }),
                                span_ids: None,
                                max_seqlen_q: lock_max_q,
                                max_seqlen_k: lock_max_k,
                                kv_cache: dkv,
                                // Text-only forward — no vision splice / encoder inputs.
                                mm_embeds: None,
                                embed_patches: &[],
                                vision_rope_cos: None,
                                vision_rope_sin: None,
                                vision_rope_freqs: None,
                                pixels: None,
                                pos_embeds: None,
                                target_hidden: None,
                                hidden_out: None,
                                vision_cu_seqlens_window: None,
                                vision_max_seqlen_full: None,
                                vision_max_seqlen_window: None,
                                vision_window_index: None,
                                vision_reverse_indices: None,
                                vision_position_ids: None,
                                recurrent_state: None,
                                recurrent_state_indices: None,
                                recurrent_is_fresh: None,
                                draft_ring: None,
                                draft: None,
                                sampled_rows: lock_sampled_rows,
                                device_inputs: &[],
                                deferred: None,
                                reads: Reads::Outputs,
                                backbone_rows: None,
                            };
                            // A GPU failure fails the step, as the target's forward does, rather than
                            // panicking this thread and, through its join, the executor's.
                            let logits = unsafe {
                                dm.forward_with_metal_followup(
                                    scratchy_target_metal::ForwardCtxHandle::new(&ctx),
                                    scratchy_target_metal::ForwardDeviceHandle::new(&mut *lockstep_device),
                                    NumTokens::from(lock_num_tokens as u32),
                                    None,
                                )
                            }
                            .map_err(|e| e.0)?;

                            // Phase-9: argmax of the last verify position
                            // per req IS draft's prediction of what target
                            // will sample as the step's bonus token.
                            // Computed when the speculative chain is
                            // enabled. Bf16 only (matches `metal_dtype()`
                            // for our test models).
                            let need_spec_seed = spec9_eligible_thread;
                            let spec_seeds: Vec<u32> = if need_spec_seed {
                                let logits_ptr = logits.host_ptr().cast_const();
                                let vocab = draft_vocab;
                                let mut out = Vec::with_capacity(lock_num_reqs);
                                // The draft samples each sequence's last row: its logits row `i`.
                                for i in 0..lock_num_reqs {
                                    let row_off = i * vocab * 2;
                                    let row = unsafe {
                                        std::slice::from_raw_parts(
                                            logits_ptr.add(row_off) as *const u16,
                                            vocab,
                                        )
                                    };
                                    let mut best_idx: u32 = 0;
                                    let mut best_val: f32 = f32::NEG_INFINITY;
                                    for (j, &bits) in row.iter().enumerate() {
                                        let v = f32::from_bits((bits as u32) << 16);
                                        if v > best_val {
                                            best_val = v;
                                            best_idx = j as u32;
                                        }
                                    }
                                    out.push(best_idx);
                                }
                                out
                            } else {
                                Vec::new()
                            };

                            // Phase-9 speculative chain (single-req case):
                            // dispatch the K-step chain on the draft model's queue using
                            // spec_seeds[0] as the iter-0 input_ids. Runs
                            // serially after lockstep on the draft model's queue, but
                            // in parallel with target verify on main_queue.
                            // If target's sampled bonus matches spec_seed
                            // AND target accepted all K drafts, the proposer
                            // returns these drafts directly and the chain
                            // is hidden behind target verify. Otherwise,
                            // proposer falls back to running the chain
                            // with the corrected seed (re-overwrites
                            // draft KV at the now-correct positions —
                            // see `project-spec-decode-phase6-handoff`).
                            let spec_drafts: Vec<Vec<u32>> = if spec9_eligible_thread
                                && !spec_seeds.is_empty()
                            {
                                // SAFETY: lent to this thread alone for the scope (above).
                                let argmax_kernels_ref: &mut scratchy_target_metal::argmax::ArgmaxKernels = unsafe {
                                    &mut *(spec9_argmax_addr
                                        as *mut scratchy_target_metal::argmax::ArgmaxKernels)
                                };
                                let chain_kernel_ref: &mut scratchy_target_metal::chain_advance::ChainAdvanceKernel = unsafe {
                                    &mut *(spec9_chain_addr
                                        as *mut scratchy_target_metal::chain_advance::ChainAdvanceKernel)
                                };
                                // Single-req inputs assuming "all K drafts
                                // accepted + bonus": position after bonus =
                                // tokens_before + (q_lens-1) + 1 + 1 ...
                                // Actually simpler — the K-step chain's
                                // iter-0 position is `tokens_before + q_lens`
                                // (= the slot after the bonus that target
                                // will sample). For was_spec_decode this
                                // ASSUMES all K drafts accepted (the
                                // "all-hit" speculative case the proposer
                                // validates).
                                let chain_pos = spec9_tokens_before_thread
                                    + spec9_k_thread + 1;
                                let block_idx = chain_pos / spec9_block_size_thread;
                                let offset = chain_pos % spec9_block_size_thread;
                                let mut spec_slot = StepSlotMapping::with_room(Bound::new(1));
                                match spec9_block_ids_thread.get(block_idx) {
                                    Some(&block) => spec_slot.write(
                                        block as usize * spec9_block_size_thread + offset,
                                        false,
                                    ),
                                    None => spec_slot.skip(),
                                }
                                let spec_input_ids: Vec<u32> = vec![spec_seeds[0]];
                                let spec_positions: Vec<u32> = vec![chain_pos as u32];
                                let spec_slot = spec_slot.slots();
                                let spec_cu: Vec<u32> = vec![0, 1];
                                let spec_su: Vec<u32> = vec![(chain_pos + 1) as u32];
                                let spec_req =
                                    ::scratchy_serving_engine::spec_decode::ForwardArgmaxRequest {
                                        input_ids: &spec_input_ids,
                                        positions: &spec_positions,
                                        slot_mapping: spec_slot,
                                        cu_seqlens_q: &spec_cu,
                                        seqused_k: &spec_su,
                                        span_ids: None,
                                        block_table: lock_block_table,
                                        // Spec-9 chain is single-group (no SWA groups).
                                        sliding_slot_mappings: &[],
                                        sliding_block_tables: &[],
                                        block_table_stride:
                                            spec9_block_table_stride_thread,
                                        max_seqlen_q: 1,
                                        max_seqlen_k: chain_pos + 1,
                                        num_tokens: 1,
                                        sampled_rows: None,
                                        target_hidden: None,
                                    };
                                metal_chain_dispatch(
                                    dm,
                                    dkv,
                                    &mut *lockstep_device,
                                    (argmax_kernels_ref, chain_kernel_ref),
                                    &spec_req,
                                    spec9_k_thread,
                                    &mut ::scratchy_serving_engine::spec_decode::SampledRows::with_room(
                                        Bound::new(1),
                                        Bound::new(1),
                                    ),
                                )
                                .unwrap_or_else(|_e| Vec::new())
                            } else {
                                Vec::new()
                            };

                            Ok((spec_seeds, spec_drafts))
                        });

                        let r = self
                            .forward_argmax_then(
                                Forward::Target(None),
                                KvPoolHandle::TARGET,
                                &req,
                                &prompt_hidden_rows,
                                head_outcome,
                            )
                            .map(|mut out| {
                                prompt_hidden = std::mem::take(&mut out.hidden);
                                out
                            })
                            .map_err(|e| {
                                ExecutorError::WorkerExecution(format!("spec verify forward: {e}"))
                            });
                        // join propagates any panic the lockstep thread
                        // raised; treat as worker execution failure. Each side's error keeps its
                        // own label, and the target's fails the step rather than reading as an
                        // empty argmax (the scope joins the draft thread on the way out).
                        let (spec_seeds, spec_drafts) = (lockstep_handle.join())
                            .expect("lockstep thread panicked")
                            .map_err(|e| {
                                ExecutorError::WorkerExecution(format!("draft forward: {e}"))
                            })?;
                        let target = r?;
                        let target_argmax = target.tokens();
                        if !spec_seeds.is_empty() && !target_argmax.is_empty() {
                            // Probe: compare draft's predicted bonus
                            // vs target's actual bonus (per req).
                            // Each request's last sampled row is its last verify row.
                            let seeds = spec_seeds.iter().take(lock_num_reqs).enumerate();
                            for (i, &spec_seed) in seeds {
                                let target_bonus_idx = sampled_rows.last_of(i);
                                if target_bonus_idx < target_argmax.len() {
                                    let target_bonus = target_argmax[target_bonus_idx];
                                    eprintln!(
                                        "[spec9-probe] req={} spec_seed={} \
                                         target_bonus={} match={}",
                                        i,
                                        spec_seed,
                                        target_bonus,
                                        spec_seed == target_bonus,
                                    );
                                }
                            }
                        }
                        Ok((target, spec_seeds, spec_drafts))
                    });
                    let (v, spec9_seeds_out, spec9_drafts_out): (
                        Forwarded,
                        Vec<u32>,
                        Vec<Vec<u32>>,
                    ) = lockstep?;
                    async_lockstep_done = true;
                    spec9_seeds_final = spec9_seeds_out;
                    spec9_drafts_final = spec9_drafts_out;
                    v
                } else {
                    let then = match (&head_passes, &block_step) {
                        (Some(passes), _) => Some(Then::Mtp(passes)),
                        (None, Some(step)) => Some(Then::Block(step)),
                        (None, None) => None,
                    };
                    let mut out = self
                        .forward_argmax_then(
                            Forward::Target(then),
                            KvPoolHandle::TARGET,
                            &req,
                            &prompt_hidden_rows,
                            head_outcome,
                        )
                        .map_err(|e| {
                            ExecutorError::WorkerExecution(format!("spec verify forward: {e}"))
                        })?;
                    prompt_hidden = std::mem::take(&mut out.hidden);
                    out
                }
            };
            // A deferred step: its tokens stay on the device until the engine, and
            // the next step but one, wait for them.
            if let Some((done, argmax)) = self.committed.take() {
                self.sampler_logits = None;
                if let Some(committed_chain) = self.committed_chain.take() {
                    self.commit_speculative(
                        (done, argmax),
                        committed_chain,
                        req_ids_in_order,
                        q_lens,
                        readbacks,
                        out,
                    )?;
                    self.finish_fills(fills, out);
                    return Ok(());
                }
                let emits = |i: &usize| prepared.req_inputs[*i].emits_token;
                for (i, &req_id) in req_ids_in_order.iter().enumerate() {
                    match emits(&i) {
                        true => self.input_batch.commit_in_flight(req_id, q_lens[i]),
                        false => self.input_batch.commit_step(req_id, &[], q_lens[i], false),
                    }
                }
                let lead = self.lead_of(behind, req_ids_in_order)?;
                let read = readbacks.open(|read| {
                    read.rows.clear();
                    for i in (0..num_reqs).filter(emits) {
                        read.rows
                            .push((req_ids_in_order[i], sampled_rows.last_of(i)));
                    }
                    ArmedRead {
                        done: Arc::new(done),
                        argmax,
                        kind: ReadKind::Plain { lead },
                    }
                });
                self.in_flight.push_back(read.clone());
                out.rearm_readback(
                    (0..num_reqs).filter(emits).map(|i| req_ids_in_order[i]),
                    read,
                );
                self.finish_fills(fills, out);
                return Ok(());
            }
            let argmax_slice: &[u32] = forwarded.tokens();
            let total_n = argmax_slice.len() as u32;

            // ── 6.5. Pooling (embedding) requests ───────────────────
            //
            // An encoder layout has no lm_head: the terminal arena slot the
            // forward just wrote IS `[num_tokens, hidden_size]` hidden
            // states (that's what `METAL_VOCAB_SIZE` carries on encoder
            // arches, and what `sampler_logits` captured). Slice out each
            // request's rows and pool them host-side — the vectors are
            // `hidden_size` wide, so the D2H is a few KB and the arithmetic
            // is not worth a kernel.
            //
            // The argmax the forward ran on the way here is meaningless for
            // these rows; the engine discards `sampled_token_ids` for a
            // pooling request and finishes it after this single pass.
            let pooler_output = if self.config.is_pooling {
                let (buf, width) = self.sampler_logits.as_ref().ok_or_else(|| {
                    ExecutorError::WorkerExecution(
                        "pooling: forward captured no terminal buffer".into(),
                    )
                })?;
                let hidden = *width as usize;
                let is_bf16 = matches!(
                    self.model
                        .as_deref()
                        .ok_or_else(|| ExecutorError::WorkerExecution(
                            "pooling: model not loaded".into()
                        ))?
                        .metal_dtype(),
                    scratchy_target_metal::interpreter::metal::MetalDtype::Bf16
                );
                // SAFETY: arena slots are StorageModeShared and the forward
                // is blocking — the GPU is done writing these `num_tokens *
                // hidden` elements before `contents()` is read.
                let raw: &[u16] = unsafe {
                    std::slice::from_raw_parts(
                        buf.contents().as_ptr() as *const u16,
                        num_tokens * hidden,
                    )
                };
                let mut map: std::collections::HashMap<RequestId, EmbeddingData> =
                    std::collections::HashMap::with_capacity(num_reqs);
                for (i, &req_id) in req_ids_in_order.iter().enumerate() {
                    let req_slice = &prepared.req_inputs[i];
                    let rows = req_slice.token_count;
                    if rows == 0 {
                        continue;
                    }
                    let start = req_slice.token_start * hidden;
                    let f32_rows: Vec<f32> = raw[start..start + rows * hidden]
                        .iter()
                        .map(|&b| {
                            if is_bf16 {
                                half::bf16::from_bits(b).to_f32()
                            } else {
                                half::f16::from_bits(b).to_f32()
                            }
                        })
                        .collect();
                    let mut pooled = scratchy_core_model::embedding::pool_rows(
                        &f32_rows,
                        rows,
                        hidden,
                        self.pooling_strategy,
                    );
                    let data = if self.pooling_strategy
                        == scratchy_core_model::embedding::PoolingStrategy::AllTokens
                    {
                        EmbeddingData::Multi(pooled)
                    } else {
                        EmbeddingData::Single(pooled.remove(0))
                    };
                    map.insert(req_id, data);
                }
                Some(map)
            } else {
                None
            };

            // ── 6.6. Per-request rejection sampling (phase 4.6) ──
            //
            // Each request's row of the step's output, and whether it verified drafts, BEFORE the
            // draft phase so the K-step chain can seed from accepted (= argmax under greedy) tokens
            // instead of raw target argmax. A request with no drafts takes the single argmax at its
            // last sample position; one verifying K drafts takes the accepted prefix of its K+1
            // contiguous argmax rows (`greedy_accepted`), read in place.
            out.lay(req_ids_in_order.iter().copied());
            was_spec_decode.clear();
            // A block drafter's lanes are accepted on the device (Splash's `decode_accept_dflash`): each
            // verifying request's retained rows and accepted drafts, its tokens the device's. A scan
            // of the block's lanes, a sequence's among them at most once.
            let device_verified = |i: usize| {
                (block_step.as_ref().and_then(|s| s.passes.block())).and_then(|b| {
                    (b.lanes.iter().zip(&head_outcome.verified))
                        .find(|(lane, _)| lane.drafts > 0 && lane.step == i)
                        .map(|(_, &verified)| verified)
                })
            };
            // Non-greedy rows were computed + prepared (`fused_sample_jobs` /
            // `self.pending_sampler`) BEFORE the forward and sampled ON the forward
            // CB, which copied their tokens over the argmax at their rows.
            for (i, &req_id) in req_ids_in_order.iter().enumerate() {
                let req_slice = &prepared.req_inputs[i];
                let drafts = prepared.drafts(req_slice);
                // Intermediate chunk: the chunk stops short of the end of the
                // request's history (a prefill chunk, or a resume re-prefilling
                // what it had generated — `emits_token` false). Such a chunk
                // writes its K/V into the cache but must NOT emit a sampled token
                // — only a chunk that reaches the end of the history produces
                // output. This matches Python vLLM, which excludes still-
                // prefilling requests from the logits/sample set.
                //
                // Without this gate every non-final chunk emits one spurious
                // token: the greedy argmax at the chunk's last prompt position
                // (e.g. the model's continuation of the boilerplate). The engine
                // (`update_from_output`) appends whatever the worker returns, so
                // that token is prepended before the real first generated token
                // — the "doubled first token" / prompt-echo symptom of chunked
                // prefill. `commit_step` still advances `tokens_in_pool` by the
                // chunk's `q_len` (it keys on `input_token_count`, not the token
                // slice), so an empty emit leaves prefill bookkeeping correct.
                if !req_slice.emits_token {
                    was_spec_decode.push(false);
                    continue;
                }
                let row = &mut out.sampled_mut().rows_mut()[i];
                if drafts.is_empty() {
                    let at = sampled_rows.last_of(i);
                    debug_assert!(at < total_n as usize);
                    // The row's token: its sampled token for a non-greedy request,
                    // the GPU argmax otherwise (or if the fused sampler was skipped).
                    row.push(argmax_slice[at]);
                    was_spec_decode.push(false);
                } else {
                    let rows = sampled_rows.of_seq(i);
                    debug_assert!(rows.end <= total_n as usize);
                    let target_ids = &argmax_slice[rows];
                    let kept = match device_verified(i) {
                        Some((retained, accepted)) => {
                            tracing::debug!(
                                "DFlash2 {req_id}: accepted {accepted} of {} drafts, retained {retained}",
                                drafts.len()
                            );
                            &target_ids[..(retained as usize).clamp(1, target_ids.len())]
                        }
                        None => ::scratchy_serving_engine::spec_decode::greedy_accepted(
                            target_ids, drafts,
                        ),
                    };
                    row.extend_from_slice(kept);
                    let num_accepted_drafts = kept.len() - 1;
                    if let Some(alloc) = self.gdn_slot_allocator.as_mut() {
                        alloc.verified(req_id, num_accepted_drafts, drafts.len());
                    }
                    was_spec_decode.push(true);
                }
            }

            // The captured logits slot is consumed; drop the retained clone so it
            // can't be mistaken for a later step's logits.
            self.sampler_logits = None;

            // ── 6.65. Constrained / guided decoding: advance grammar FSMs ──
            // Feed each grammar request the tokens it just committed, in order —
            // a verify's accepted drafts and its correction, any other request's
            // one token, each from a masked row — so the next step's allow-sets
            // reflect them. `advance` returning false means a token wasn't in the
            // grammar's allow-set — a mask/FSM desync that should never happen,
            // surfaced as a warning.
            #[cfg(feature = "guided-decoding")]
            if !self.grammar_states.is_empty() {
                for (i, req_id) in req_ids_in_order.iter().enumerate() {
                    let Some(guide) = self.grammar_states.get_mut(req_id) else {
                        continue;
                    };
                    for &tok in &out.sampled()[i] {
                        if !guide.advance(tok) {
                            tracing::warn!(
                                "guided-decoding: req {req_id} sampled token {tok} rejected by \
                                 grammar (mask/advance desync); decoding may diverge"
                            );
                        }
                    }
                }
            }

            // ── 7. Commit per-request state ─────────────────────────
            // Appends this step's emitted tokens to the history the next step's
            // chunk and the on-GPU sampler's penalties read; appending AFTER
            // sampling means a step's penalty is based on tokens generated
            // strictly before it (standard vLLM behavior).
            for (i, &req_id) in req_ids_in_order.iter().enumerate() {
                let q_len = q_lens[i];
                self.input_batch
                    .commit_step(req_id, &out.sampled()[i], q_len, was_spec_decode[i]);
            }

            // ── 8. The head's drafts ────────────────────────────────
            // For the requests the engine planned, picked by the head's passes in the step's command
            // buffer, each from its newest row by the tokens just committed; the engine schedules them
            // into the next step. A head's drafts; a draft model's K-step chain runs host-side, its
            // proposer filling `set_spec_token_ids` directly.
            // TODO: the step's tokens wait for these passes, so a prompt's first token waits for the
            // head's prime over every prompt row and its newest row's passes (`spec_decode::mtp`'s
            // module docs).
            match (self.mtp_drafter, head_passes.as_ref()) {
                (Some(drafter), Some(passes)) => {
                    let input_batch = &self.input_batch;
                    let history = |r: RequestId| {
                        let (prompt, reply) = input_batch.history(r);
                        ::scratchy_serving_engine::spec_decode::History { prompt, reply }
                    };
                    let (produced, drafts) = out.sampled_and_drafts();
                    drafts.mark_drafted();
                    if let Some(Drafting { chain, .. }) = passes.drafting.as_ref() {
                        let picked = &head_outcome.drafts;
                        drafter.drafts(chain, picked, &step_rows, produced, &history, drafts);
                    }
                }
                // A block drafter's, its block's proposals for each lane that got a token; each
                // lane's cycle waits for the step that verifies its block.
                _ => {
                    if let (Some(d), Some(step)) = (self.dflash2.as_mut(), block_step.as_ref()) {
                        let (produced, drafts) = out.sampled_and_drafts();
                        drafts.mark_drafted();
                        if let Some(b) = (step.passes.block()).filter(|b| b.drafts) {
                            for l in &b.lanes {
                                let req_id = req_ids_in_order[l.step];
                                // The lane drafted on its ring slot, taken this step at the latest;
                                // its step's command buffer kept the block in the slot's cycle.
                                d.cycles[d.slots.by_request[&req_id] as usize] = Some(req_id);
                            }
                            let selection = head_outcome.selection.as_ref();
                            let picked = selection.map_or(&[][..], BlockSelection::tokens);
                            let rows = selection.map_or(&[][..], BlockSelection::verify_rows);
                            d.drafter
                                .drafts(b, picked, rows, &step_rows, produced, drafts);
                        }
                    }
                }
            }

            // ── 9. Draft seed bundle ──────────────────────────────
            //
            // Pre-5.4 the worker ran the lockstep prefill + K autoregressive
            // draft decode chain inline here against the draft model +
            // `self.draft_kv_cache`. As of phase 5.4 the chain lives in
            // `scratchy_serving_engine::spec_decode::DraftModelProposer::propose_for_step`
            // (host-side) and reaches the same GPU paths via the
            // `SpecDecodeBackend` trait. The worker just pre-packages the
            // owned-data the proposer needs into `draft_seed_inputs`; the
            // engine pulls `executor.spec_decode_backend()` and drives the
            // chain in `finalize_step`. Each arm writes the output in place: a step with no draft
            // model never builds a bundle to move into it.
            if self.mtp_drafter.is_none() && self.draft.is_some() && self.draft_kv_cache.is_some() {
                out.draft_seed_inputs =
                    Some(::scratchy_serving_engine::spec_decode::DraftSeedInputs {
                        input_ids: input_ids_u32.to_vec(),
                        positions: positions_u32.to_vec(),
                        slot_mapping: slot_mapping_u32.to_vec(),
                        cu_seqlens_q: cu_seqlens_u32.to_vec(),
                        seqused_k: seqused_k_u32.to_vec(),
                        block_table: block_table_u32.to_vec(),
                        block_table_stride: max_blocks_eff,
                        max_seqlen_q,
                        max_seqlen_k,
                        num_tokens,
                        req_ids: req_ids_in_order.to_vec(),
                        block_ids: (attn.block_ids.iter())
                            .map(|row| row.iter().map(|&b| b as u32).collect())
                            .collect(),
                        tokens_before: attn.tokens_before.clone(),
                        q_lens: q_lens.to_vec(),
                        was_spec_decode: was_spec_decode.to_vec(),
                        block_size,
                        // Phase 8: when target verify ran in parallel
                        // with lockstep prefill on the draft model's queue (above),
                        // the worker has already waited for both — the
                        // proposer skips its in-proposer lockstep call.
                        async_lockstep_done,
                        speculative_seeds: spec9_seeds_final.clone(),
                        speculative_chain_drafts: spec9_drafts_final.clone(),
                    });
            } else {
                out.draft_seed_inputs = None;
            }

            out.logprobs = self.read_logprobs(req_ids_in_order, out.sampled())?;
            self.score_prompt_rows(
                &prompt_rows,
                &prompt_hidden,
                req_ids_in_order,
                max_blocks_eff,
            )?;
            // A scoring request whose chunk ends its prompt — the step that emits its first token, the
            // one the engine reports — hands over its prompt logprobs whole.
            for i in
                (0..num_reqs).filter(|&i| scores_prompt[i] && prepared.req_inputs[i].emits_token)
            {
                let req_id = req_ids_in_order[i];
                let scored = self.prompt_logprobs_acc.remove(&req_id).unwrap_or_default();
                out.prompt_logprobs_dict.insert(req_id, scored);
            }
            out.pooler_output = pooler_output;
            // ⛔ `kv_extent` STAYS EMPTY AND `kv_pool_reach` `None`, AND THE EMPTINESS IS THE STATEMENT
            // (`ModelRunnerOutput::lay` empties them). `kv_extent` reports a KV span that has run ahead
            // of a request's token count, which happens only where a batched write appends every row
            // of a batch at ONE slot (a collapsed-write paged pool). Here each request is written at
            // its own `slot_mapping` position, so slot == token, the whole computed prefix is
            // cacheable, and the scheduler's own arithmetic is already right — reporting would give it
            // a second source for a number it can derive correctly. Token-addressed KV: the write slot
            // IS the token count, so a new request's own allocation already covers the page it writes.
            //
            // The step's fills, which `finish_fills` reports.
            self.finish_fills(fills, out);
            Ok(())
        };
        let stepped = step(&mut scratch);
        self.step_scratch = Some(scratch);
        stepped
    }

    fn compile_or_warm_up_model(&mut self) -> ExecutorResult<()> {
        // Metal pipelines are JIT-compiled lazily via the MetalWorkerPool's
        // function-constant cache; no eager warmup needed for Step 2.
        Ok(())
    }

    fn shutdown(&mut self) {
        self.is_shutdown = true;
        // A step committed without waiting for it finishes before what it reads
        // is released.
        let steps = self.in_flight.drain(..);
        for step in steps {
            if let Err(e) = step.step().done.wait() {
                tracing::warn!("deferred forward failed at shutdown: {e}");
            }
        }
        // Nor a command buffer making the weights resident: a launch can end before it is done.
        for resident in self.weights_resident.drain(..) {
            let _ = resident.join();
        }
        // Deterministically release the GPU residency set (system-wired
        // memory) BEFORE dropping the device. `requestResidency` wires every
        // weight / KV / scratch allocation; on a hard exit the kernel's
        // reclaim is intermittent and orphans that wired GPU memory. Ending
        // residency on the graceful path (SIGTERM/Ctrl-C → this teardown)
        // makes reclaim deterministic. (kill -9 can't reach here.)
        if let Some(dev) = self.gpu_device.as_ref() {
            dev.allocator.residency().shutdown();
            // Distinct un-wired weights set (default) holds no residency
            // request, but still drop its allocations deterministically
            // before the device goes away. No-op when it aliases the wired
            // set above (WeightResidency::Wired; idempotent via `ended`).
            dev.allocator.weights_residency().shutdown();
        }
        // Drop order matters: KV cache references device buffers; model
        // holds Weights backed by `GpuWeights` whose allocator arenas
        // back every weight tensor. Drop tensors before device.
        self.kv_cache = None; // drops the file-backed store(s) → Drop msyncs their codes
        self.model = None;
        self.argmax_kernels = None;
        self.logprobs_kernels = None;
        self.logprobs_buffer = None;
        self.logprobs_raw = None;
        self.draft_vocab_suffix = None;
        self.argmax_slots.clear();
        #[cfg(feature = "guided-decoding")]
        {
            self.grammar_mask_kernels = None;
            self.grammar_pending = None;
            self.grammar_buf_allow = None;
            self.grammar_buf_rows = None;
            self.grammar_states.clear();
            self.grammar_factory = None;
        }
        self.draft = None;
        self.gpu_device = None;
        self.metal_device = None;
    }

    fn rank(&self) -> usize {
        self.config.tp_rank
    }

    fn local_rank(&self) -> usize {
        self.config.tp_rank
    }

    fn is_driver_worker(&self) -> bool {
        self.config.tp_rank == 0
    }

    fn take_preloaded_tokenizer(&mut self) -> Option<tokenizers::Tokenizer> {
        self.preloaded_tokenizer.take()
    }

    fn architecture(&self) -> Option<String> {
        self.resolved_architecture.clone()
    }

    fn spec_decode_backend(
        &mut self,
    ) -> Option<&mut dyn scratchy_serving_engine::spec_decode::SpecDecodeBackend> {
        Some(self as &mut dyn scratchy_serving_engine::spec_decode::SpecDecodeBackend)
    }

    fn pipelines_speculative_steps(&self) -> bool {
        self.mtp_drafter.is_some() && self.drafts
    }

    /// An int8 KV cache holds every layer in stores of its own, each mapped through the blocks its
    /// group names (`build_int8_provision`): the global group numbers its blocks apart from the
    /// sliding groups — unless a head reading its target's KV is not int8 itself, and so reads the
    /// target's global layer from the shared pool at group 0's blocks (a coded one binds its
    /// target's stores).
    fn hybrid_kv_stores(&self) -> scratchy_core_common::HybridKvStores {
        let coded = |m: &dyn scratchy_target_metal::MetalWeights| m.kv_codec().is_int8();
        let target_coded = self.model.as_deref().is_some_and(coded);
        let head_coded = !self.head_reads_target_kv() || self.draft_model().is_some_and(coded);
        if self.kv_is_hybrid && target_coded && head_coded {
            scratchy_core_common::HybridKvStores::GlobalApart
        } else {
            scratchy_core_common::HybridKvStores::Shared
        }
    }

    /// Every model's KV stores take no memory until a step maps them (`grow_metal_kv_to_cover`),
    /// and stay mapped — a recurrent model's are mapped whole at startup beside its state, every
    /// other's grown as the pool reaches its blocks. A model that grows maps through the highest
    /// block a step names, so the scheduler must hand out blocks already mapped before never-used
    /// ones, or distinct prompts one at a time map the pool far past what they hold.
    fn kv_backing(&self) -> scratchy_core_common::KvBacking {
        // Read off the model when it loaded (`load_model`).
        self.kv_backing
    }

    /// The blocks the shared pool's stores have mapped, and int8's (every store registered for
    /// the global group's blocks): a block ID space is backed as far as every store it addresses.
    fn kv_backed(&self) -> Option<scratchy_core_common::KvBackedBlocks> {
        use scratchy_core_common::{KvBackedBlocks, KvBacking};
        if self.kv_backing() != KvBacking::OnFirstUse {
            return None;
        }
        let pool = (self.target_kv_stores.as_ref())
            .map(|s| s.mapped().load(std::sync::atomic::Ordering::Relaxed))?;
        let coded =
            (self.gpu_device.as_ref()).and_then(|d| d.allocator.sparse_kv.lock().ok()?.backed());
        Some(match self.hybrid_kv_stores() {
            scratchy_core_common::HybridKvStores::Shared => {
                KvBackedBlocks::Shared(coded.map_or(pool, |coded| coded.min(pool)))
            }
            scratchy_core_common::HybridKvStores::GlobalApart => KvBackedBlocks::GlobalApart {
                pool,
                global: coded.unwrap_or(0),
            },
        })
    }
}

// ---------------------------------------------------------------------------
// WorkerFactory registrations — backend-neutral dispatch (see worker_factory.rs)
// ---------------------------------------------------------------------------

/// Metal (Apple Silicon) backend factory.
///
/// scratchy-target-metal is the only Apple-silicon backend. The historical MLX
/// fallback (`vllm-mlx`) was deleted because it silently masked
/// scratchy-target-metal gaps — a checkpoint whose arch × quantization wasn't
/// registered with scratchy-target-metal would silently route to MLX and produce
/// garbage from MLX-side bugs the user attributed to scratchy-target-metal. Now the
/// fallback is a hard error pointing at exactly what to add.
pub struct MetalWorkerFactory;

impl scratchy_serving_worker::worker_factory::WorkerFactory for MetalWorkerFactory {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn create(
        &self,
        worker_config: WorkerCreateConfig,
    ) -> anyhow::Result<scratchy_serving_worker::worker_factory::WorkerCreationResult> {
        use anyhow::Context as _;

        use scratchy_serving_worker::error::ExecutorError;

        let mut worker = MetalWorker::new(worker_config);
        worker
            .init_device()
            .context("failed to initialize Metal device for MetalWorker")?;
        match worker.load_model() {
            Ok(()) => {
                info!("Using scratchy-target-metal backend (Apple Silicon GPU)");
                let hf_config = worker
                    .hf_config()
                    .context("model config not available after scratchy-target-metal load")?
                    .clone();
                let model_dir = worker.model_dir().map(|p| p.to_path_buf());
                let dtype_elem_bytes = worker.resolved_dtype_elem_bytes();
                Ok((Box::new(worker), hf_config, model_dir, dtype_elem_bytes))
            }
            Err(ExecutorError::ArchNotSupported(arch)) => {
                Err(anyhow::anyhow!("Unsupported arch `{arch}`"))
            }
            Err(e) => Err(e).context("failed to load scratchy-target-metal model"),
        }
    }

    fn recommended_working_set_size(&self) -> Option<u64> {
        crate::metal_info::recommended_max_working_set_size()
    }
}

inventory::submit!(
    &MetalWorkerFactory as &dyn scratchy_serving_worker::worker_factory::WorkerFactory
);

#[cfg(test)]
mod tests {
    use super::StepSlotMapping;

    /// A slot two sequences write in one step keeps its first writer; the later
    /// write becomes the skip sentinel. A span (unrotated) write of the same
    /// slot counts as the same slot.
    #[test]
    fn a_slot_written_twice_in_a_step_keeps_its_first_writer() {
        let mut step = StepSlotMapping::with_room(super::Bound::new(9));
        for (slot, unrotated) in [(64, false), (65, false)] {
            step.write(slot, unrotated);
        }
        step.skip();
        for (slot, unrotated) in [(64, false), (65, false), (66, true)] {
            step.write(slot, unrotated);
        }
        step.skip();
        for (slot, unrotated) in [(66, false), (67, false)] {
            step.write(slot, unrotated);
        }
        let (skip, span) = (u32::MAX, scratchy_target_metal::UNROTATED_BLOCK_BIT);
        assert_eq!(
            step.slots(),
            [64, 65, skip, skip, skip, 66 | span, skip, skip, 67]
        );
        // Begun again, the step's first write of a slot is its writer.
        step.begin();
        step.write(64, false);
        assert_eq!(step.slots(), [64]);
    }

    /// A step writing more tokens than its room is a slice-index panic, never a reallocation.
    #[test]
    #[should_panic]
    fn a_write_past_the_room_panics() {
        let mut step = StepSlotMapping::with_room(super::Bound::new(1));
        step.write(1, false);
        step.skip();
    }
}
