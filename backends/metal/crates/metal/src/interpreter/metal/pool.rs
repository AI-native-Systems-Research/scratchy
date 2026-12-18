// SPDX-License-Identifier: Apache-2.0
//! `MetalWorkerPool`: growable, capped, semaphore-bounded checkout/checkin.
//!
//! The pool starts at size 1 and grows on demand up to `max_workers`.
//! Each worker holds a private arena, a private [`RuntimeBindings`],
//! and one baked execution plan per bucket — never shared across workers.
//! `checkout()` blocks if every worker is in use *and* the pool is at
//! cap; otherwise it grows by one and hands the new worker out.
//!
//! `max_workers` is supplied by the caller (typically derived as
//! `floor((device_total - weights - misc) / per_worker_arena)` by
//! the model loader / `#[forward]` macro). Keeping the budget
//! computation outside the pool avoids the pool needing to
//! introspect device or weight memory.
//!
//! Synchronization uses `std::sync::{Mutex, Condvar}` — the host
//! side is sync (one forward per checked-out worker), so async
//! primitives buy nothing.

use std::num::NonZeroUsize;
use std::sync::{Arc, Condvar, Mutex};

use crate::interpreter::metal::__re::{Buffer, Device, MTLBuffer};
use objc2_metal::{
    MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue,
    MTL4ComputeCommandEncoder, MTLDevice,
};

use crate::specialized_pipeline_cache::SpecializedPipelineCache;

use super::bucket::{BakedBuckets, Buckets, bucket};
use super::forward::{
    CommitRecord, Delivered, DeviceInputInto, ForwardError, ForwardInputs, ForwardReads, InFlight,
    TokenStride,
};
use super::lowered::PlayedTape;
use super::pipelines::SpecializedPipelines;
use super::runtime::{
    Covered, DeviceWrites, DraftInputBuffers, Flushed, Input, InputSet, Int8KvBuffers, LiveBlocks,
    OntoSets, Padding, PerSet, Put, RingSets, RuntimeBindings, SetRole, Sink, Staging,
    StagingBound, StepCover,
};
use super::worker::{
    ArenaLayout, ArenaRanks, ArenaRole, ArenaShare, BindSources, GuestArena, HostArena, Hosting,
    MetalWorker, Slot, SourceTable, SparsePlan, TerminalReads, WorkerError,
};
use crate::MetalAllocator;
use crate::forward_ctx::{ForwardCtx, OntoCtx};
use crate::model::{DraftSelection, OntoOutputs};
use crate::select_rows::{DeviceSpan, SelectOp};
use crate::tape::constants::TapeVariant;
use crate::tape::ids::{DecodeRows, MaxBlocksPerSeq, NumTokens};
use crate::tape::lowered::PerScratch;
use crate::tape::lowered::{ClassedTape, KvAddressing};
use objc2::runtime::ProtocolObject;
use scratchy_ir::CanonicalParams;

/// The routed fold band a bucket row carries: which band's step tape its slots, terminal and
/// arena were coloured under ([`crate::op_abi::METAL_FUSIONS`] wide,
/// [`crate::op_abi::METAL_FUSIONS_NARROW`] narrow). One row per bucket per band — a bucket
/// whose bands fold the same step tape (every dense model, and every bucket the routed fold
/// refuses) carries twin rows, whose facts serve every class alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum FoldBand {
    /// The band every chip but the wide-M5 class lowers: the fold's one-row origin.
    Narrow,
    /// The band the wide-M5 class lowers: the fold through the verify-sized rows.
    Wide,
}

impl FoldBand {
    /// The band a device of `class` runs.
    pub fn for_class(class: crate::tape::lowered::GenClass) -> Self {
        match class {
            crate::tape::lowered::GenClass::M5Wide => FoldBand::Wide,
            _ => FoldBand::Narrow,
        }
    }
}

/// One bucket's compile-time data, ready to be lowered + handed to a
/// [`MetalWorkerPool`].
///
/// Emitted by the `#[forward]` macro as one row per
/// solved bucket per canonical model. The macro materializes:
///  - `bucket_m` — the workload point this bucket was specialized for;
///  - `num_arena_slots` — the shared slot colouring's slot count;
///  - `tapes` — the bucket's baked tape rungs, one of which the pool plays.
pub struct MetalBucketSpec {
    pub bucket_m: u32,
    /// The routed fold band this row's slots, terminal and arena were coloured under; the pool
    /// keeps the rows whose band its device's class lowers. See [`FoldBand`].
    pub band: FoldBand,
    pub num_arena_slots: u32,
    /// Index in the colored arena where this bucket's terminal
    /// activation lands (lm_head output for decoder layouts; the
    /// backbone output for encoder layouts). The worker pool's
    /// `forward()` callback reads `worker.arena[terminal_slot]` to
    /// expose logits to the engine.
    pub terminal_slot: u32,
    /// Index in the colored arena of the lm_head's input — the final (post-norm) hidden states,
    /// `[num_tokens, hidden]`. Kept live through the lm_head, so it is readable after the
    /// forward (an MTP head's next input). Equal to `terminal_slot` for encoder layouts.
    pub backbone_slot: u32,
    /// Per-arena-slot byte sizes derived from the FUF tile shapes
    /// at macro-expansion time (post-coloring, with bucket-specific
    /// `num_tokens` baked in), but for the logits in the terminal slot,
    /// which hold the rows a step samples ([`Self::logits_row_bytes`]).
    /// `len() == num_arena_slots`. The pool takes the elementwise max
    /// across every bucket's [`Self::slot_bytes`] to size the single
    /// per-worker arena.
    pub arena_bytes: &'static [u64],
    /// Bytes of one row of the logits the terminal slot holds (0 for an encoder layout, whose
    /// terminal rows are in [`Self::arena_bytes`]).
    pub logits_row_bytes: u64,
    /// The macro-baked tape rungs for this bucket — one per (generation
    /// class × chunked addressing × KV cap). The
    /// pool picks one at load. Empty in cuda-macro builds, where the metal
    /// statics are cfg'd out anyway, and for a canonical the front end refused.
    pub tapes: &'static [crate::tape::lowered::ClassedTape],
    /// Every kernel of a baked library ([`crate::aot::baked_library`]) the model's tapes name,
    /// compiled with its constants: the model's one table, which each of its buckets names.
    pub kernels: &'static [crate::tape::lowered::BakedKernel],
    /// Whether a forward at this bucket may read more than its cache writes. A DFlash2 drafter's
    /// buckets past the one its block draft runs at play its context commit alone (or its rings'
    /// rebuild, which writes a subset of it), and their arenas hold only what the commit writes.
    pub plays_result: bool,
    /// The weight bytes a forward of the bucket reads, fixed and per row
    /// ([`crate::tape::step::WeightBytes`]).
    pub weight_bytes: crate::tape::step::WeightBytes,
}

/// ⭐ THE PROMPT-SCORING TILE: the bucket whose lm_head play scores a prompt's rows for
/// `prompt_logprobs`, this many at a time ([`ForwardReads::LmHead`]). Its terminal slot holds the
/// logits of every one of its rows whatever a step samples ([`MetalBucketSpec::logits_held`]): a
/// compile-time tile, in the arena the memory budget prices.
pub const PROMPT_SCORING_ROWS: u32 = 64;

impl MetalBucketSpec {
    /// The most rows of logits the bucket's terminal slot holds when no step samples more than
    /// `sampled` rows (`None`: every row): `sampled`, or every row on the prompt-scoring tile
    /// ([`PROMPT_SCORING_ROWS`]).
    pub fn logits_held(&self, sampled: Option<DecodeRows>) -> Option<DecodeRows> {
        match self.bucket_m == PROMPT_SCORING_ROWS {
            true => None,
            false => sampled,
        }
    }

    /// Each arena slot's bytes when this bucket runs `tape` and no step samples more than
    /// `sampled` rows (`None`: every row): the terminal slot holds what the tape writes of the
    /// logits ([`LoweredMetalTape::logits_slot_rows`], at [`Self::logits_held`]) beside what else
    /// it holds.
    pub fn slot_bytes(&self, tape: &PlayedTape, sampled: Option<DecodeRows>) -> Vec<u64> {
        let logits =
            self.logits_row_bytes * u64::from(tape.logits_slot_rows(self.logits_held(sampled)));
        let mut bytes = self.arena_bytes.to_vec();
        if let Some(terminal) = bytes.get_mut(self.terminal_slot as usize) {
            *terminal = (*terminal).max(logits);
        }
        bytes
    }
}

impl Clone for MetalBucketSpec {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for MetalBucketSpec {}

/// Errors surfaced by [`MetalWorkerPool::for_buckets`] before the pool
/// reaches its first eager-spawn `WorkerError` path.
///
/// Covers (a) the pipeline cache's library loads —
/// distinct from per-worker `WorkerError::PipelineLookup` because the
/// failure is one-shot and pre-pool; (b) a bucket with no baked rung for
/// the device and KV capacity; (c) any `WorkerError` from the
/// inner [`MetalWorkerPool::new`] call.
#[derive(Debug)]
pub enum PoolBuildError {
    /// A baked or synthesized library failed to load. Message is the
    /// underlying [`MetalStreamError`](crate::stream::MetalStreamError).
    PipelineCacheBuild(String),
    /// Bucket `bucket_m` has no baked rung for this device whose KV cap holds `need` blocks per
    /// sequence (none at all for a canonical the front end refused).
    NoRung {
        bucket_m: u32,
        need: MaxBlocksPerSeq,
    },
    /// The device's name names no chip generation a tape is baked for.
    UnknownDevice(String),
    /// `ScratchyWeights::metal_rungs` handed out something other than [`MetalRungs`].
    NotMetalRungs,
    /// The eager-spawn first worker (or any structural pool prereq)
    /// reported a [`WorkerError`].
    Worker(WorkerError),
    /// Caller-provided `bucket_specs` was empty. The pool always
    /// needs at least one bucket; degenerate models that emit none
    /// would fail at the door ([`bucket`]) anyway, so we fail early.
    NoBuckets,
    /// The device's IO-registry entry has no GPU core count
    /// ([`crate::device::gpu_cores`]), which the fold band's class needs.
    UnknownGpuCores,
    /// A guest of another pool's arena was asked to keep its logits for the host, which reads
    /// none of a guest's slots: they may be its host's sparse buffers.
    GuestReadsLogits,
}

impl std::fmt::Display for PoolBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PipelineCacheBuild(s) => write!(
                f,
                "MetalWorkerPool::for_buckets: pipeline cache build failed: {s}"
            ),
            Self::NoRung { bucket_m, need } => write!(
                f,
                "MetalWorkerPool::for_buckets: bucket M={bucket_m} has no baked tape rung for \
                 this device that holds {} KV blocks per sequence",
                need.get()
            ),
            Self::NotMetalRungs => f.write_str(
                "MetalWorkerPool: the model's `metal_rungs` is not a `MetalRungs` (stale build)",
            ),
            Self::UnknownDevice(name) => write!(
                f,
                "MetalWorkerPool::for_buckets: device `{name}` is no chip generation a tape is \
                 baked for"
            ),
            Self::Worker(e) => write!(f, "MetalWorkerPool::for_buckets: {e}"),
            Self::NoBuckets => write!(f, "MetalWorkerPool::for_buckets: bucket_specs is empty"),
            Self::GuestReadsLogits => f.write_str(
                "MetalWorkerPool::for_buckets: a guest of another pool's arena cannot keep its \
                 logits for the host",
            ),
            Self::UnknownGpuCores => write!(
                f,
                "MetalWorkerPool::for_buckets: the device's IO-registry entry has no gpu-core-count"
            ),
        }
    }
}

impl std::error::Error for PoolBuildError {}

impl From<WorkerError> for PoolBuildError {
    fn from(e: WorkerError) -> Self {
        Self::Worker(e)
    }
}

/// Factory closure invoked once per worker creation to produce a
/// fresh [`RuntimeBindings`] sized for the worker's largest bucket.
///
/// A type-erased `Arc<dyn Fn>` rather than a generic so the pool can
/// stay non-generic over the closure type — there's exactly one runtime
/// layout per (model, max bucket) and the factory captures it once at
/// pool construction.
///
/// The pool shares itself across its spawned worker threads (see the
/// [`MetalWorkerPool`] `Send`/`Sync` impls below), so the factory it
/// holds must be `Send + Sync` too. The macro-emitted closures capture
/// `Vec<Buffer>` — `objc2-metal`'s `Retained<ProtocolObject<dyn MTL*>>`,
/// whose protocol traits don't carry the auto markers — so the wrapper
/// asserts `Send`/`Sync` on the same grounds as the pool: the retained
/// handles' retain/release is thread-safe and the factory is only ever
/// *invoked* single-threaded, from the checkout that owns the device.
pub struct RuntimeFactory<K: SetRole>(Arc<FactoryFn<K>>);

impl<K: SetRole> Clone for RuntimeFactory<K> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// A worker's bindings builder, of a model of role `K`.
type BuildBindings<K> = dyn Fn(&Device, &HostArena) -> RuntimeBindings<K>;

struct FactoryFn<K: SetRole>(Box<BuildBindings<K>>);

// SAFETY: the boxed closure captures only Metal object handles (objc2
// `Retained`, thread-safe retain/release) and POD; identical grounds to
// `MetalWorkerPool`'s own `Send`/`Sync` impls. See `RuntimeFactory` doc.
unsafe impl<K: SetRole> Send for FactoryFn<K> {}
unsafe impl<K: SetRole> Sync for FactoryFn<K> {}

impl<K: SetRole> RuntimeFactory<K> {
    /// Wrap a per-worker `RuntimeBindings` builder.
    pub fn new(f: impl Fn(&Device, &HostArena) -> RuntimeBindings<K> + 'static) -> Self {
        Self(Arc::new(FactoryFn(Box::new(f))))
    }

    /// Build a fresh set of runtime bindings for a worker on `device`, staging through its host's
    /// int8 KV scratch where it has one of the same geometry, and binding its host's KV where
    /// it reads it ([`HostArena`]).
    pub fn build(&self, device: &Device, host: &HostArena) -> RuntimeBindings<K> {
        ((self.0).0)(device, host)
    }
}

/// One unit the pool hands out: a worker plus its private
/// [`RuntimeBindings`].
pub struct PooledWorker<W: CanonicalParams + BakedBuckets> {
    pub worker: MetalWorker<W>,
    pub runtime: RuntimeBindings<W::Sets>,
    /// What forwards played in another pool's command buffer ([`MetalWorkerPool::forward_onto`])
    /// stage their input writes in, for the device to copy into the worker's onto set at the head
    /// of each: one a ring slot of the pool whose command buffers they are played onto, taken by
    /// the forwards played onto that slot's command buffer — which that pool begins only once the
    /// slot's last is done ([`MetalWorkerPool::commit`]), so no command buffer still reads the
    /// region taken. The worker goes back to its pool once its forwards are encoded ([`Onto`]).
    /// No room on a worker whose forwards commit their own ([`RuntimeBindings::onto_staging`]).
    staging: OntoRegions,
    /// The copies of a staged forward's input writes and device inputs, until they are written
    /// into its region ([`Staged`]): one forward's at a time, so their room, taken at the worker's
    /// spawn for the most a step's forwards stage in all ([`RuntimeBindings::onto_staging`]), is
    /// every forward's.
    staged_ops: Vec<SelectOp>,
    /// Its forwards' device writes ([`DeviceWrites`]), one forward's at a time, refilled for each.
    device: DeviceWrites,
}

/// Which step input set a forward reads ([`super::runtime::InputSets`]), of a worker of role `K`:
/// on a pool whose forwards commit their own command buffers ([`RingSets`]), the set of the ring
/// slot its command buffer is committed through — the slot itself — which the host writes in place
/// once that slot's last command buffer is done ([`MetalWorkerPool::commit`]); on one whose
/// forwards are only played onto another pool's ([`OntoSets`]), its one set, which the device
/// writes at the head of each ([`MetalWorkerPool::forward_onto`]). Only a pool of the role makes
/// one, as it writes that set, so it names a set its workers hold: a forward is encoded only
/// against a set its inputs were written into.
pub struct SetIx<K: SetRole>(usize, std::marker::PhantomData<K>);

impl<K: SetRole> Clone for SetIx<K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K: SetRole> Copy for SetIx<K> {}

impl<K: SetRole> std::fmt::Debug for SetIx<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SetIx").field(&self.0).finish()
    }
}

impl<K: SetRole> PartialEq for SetIx<K> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K: SetRole> Eq for SetIx<K> {}

impl<K: SetRole> SetIx<K> {
    /// The set's index among a worker's sets: less than its role's [`SetRole::COUNT`].
    pub(crate) fn get(self) -> usize {
        self.0
    }
}

impl SetIx<RingSets> {
    /// The ring's first slot.
    const FIRST: Self = Self(0, std::marker::PhantomData);

    /// The ring slot after this one.
    fn after(self) -> Self {
        Self((self.0 + 1) % RingSets::COUNT, std::marker::PhantomData)
    }
}

impl SetIx<OntoSets> {
    /// The one set of a pool whose forwards are played onto another's command buffer.
    const ONTO: Self = Self(0, std::marker::PhantomData);
}

/// A shared buffer whose bytes the device copies at the head of a command buffer — a staged
/// forward's input writes, a deferred step's sampler inputs, the tables a step's selections pick
/// from, and the [`SelectOp`]s copying them ([`Staged`]) — taken again only once every command
/// buffer reading it is done ([`Self::take`]). Its room is the most one command buffer stages
/// through it ([`StagingBound`]), taken once, when it is first taken, and has no way to grow: a
/// write past it is a slice-index panic, as any write past a slice's end. What it takes of it is
/// [`Staging`]'s, which the bound counts.
struct Region {
    /// Its room, once taken: `None` before its first take, and for a region of no room.
    buffer: Option<crate::residency::Pinned>,
    bound: StagingBound,
    /// What has been staged since it was last taken.
    staging: Staging,
    /// The argument table its copies' dispatches bind.
    select: crate::select_rows::SelectTable,
}

impl Region {
    /// A region of `bound`'s room, which its first take allocates.
    fn new(device: &ProtocolObject<dyn objc2_metal::MTLDevice>, bound: StagingBound) -> Self {
        Self {
            buffer: None,
            bound,
            staging: Staging::default(),
            select: select_table(device),
        }
    }

    /// Start over: no command buffer reads any of it. The first take allocates its room, resident
    /// in `allocator`'s set.
    fn take(&mut self, allocator: &MetalAllocator) {
        if self.buffer.is_none() && self.bound.bytes() > 0 {
            let buffer =
                crate::mtl4_dispatch::shared_zeroed(allocator.device(), self.bound.bytes());
            let residency = allocator.residency();
            self.buffer = Some(residency.pin(buffer));
            residency.commit();
        }
        self.staging.take();
    }

    /// The `len` bytes at `at`, inside what [`Staging`] gave: past the region's room, a
    /// slice-index panic.
    fn bytes(&mut self, at: usize, len: usize) -> &mut [u8] {
        let room = self.buffer.as_ref().map_or(&mut [][..], |buffer| {
            // SAFETY: shared storage of `length()` bytes, and no command buffer reads bytes past
            // those written before the region was last taken.
            unsafe {
                std::slice::from_raw_parts_mut(
                    buffer.contents().as_ptr().cast::<u8>(),
                    buffer.length(),
                )
            }
        });
        &mut room[at..at + len]
    }

    /// The GPU address of its buffer.
    fn address(&self) -> u64 {
        self.buffer.as_ref().map_or(0, |b| b.gpuAddress())
    }
}

/// A pool's commit ring ([`Mtl4Pool::ring`]): a slot each ring slot.
type CommitRing = PerSet<RingSets, CommitSlot>;

/// A worker's onto regions ([`PooledWorker::staging`]): one a ring slot of the pool whose command
/// buffers its forwards are played onto.
type OntoRegions = PerSet<RingSets, Region>;

/// The bytes a pool's commit ring stages through, priced by the memory budget beside its step input
/// sets before the pool exists: a region a ring slot, each the most one of its deferred steps
/// stages (`deferred`), as the pool holds them.
pub fn ring_staging_bytes(deferred: StagingBound) -> super::runtime::HeldBytes {
    super::runtime::HeldBytes::of((CommitRing::COUNT * deferred.bytes()) as u64)
}

/// The bytes a worker's forwards played onto another's command buffers stage through, priced as
/// [`ring_staging_bytes`]: a region a ring slot of that pool, each the most the forwards it plays
/// onto one command buffer stage (`onto`), as the worker holds them.
pub fn onto_staging_bytes(onto: StagingBound) -> super::runtime::HeldBytes {
    super::runtime::HeldBytes::of((OntoRegions::COUNT * onto.bytes()) as u64)
}

/// What a commit's `write` leaves its `encode` ([`MetalWorkerPool::commit`]): the set the forward
/// reads, what the device writes at the head of its command buffer, and what `encode` reads.
enum Written<'w, T> {
    /// A forward's inputs, written into the set of the ring slot the commit took.
    Step {
        set: SetIx<RingSets>,
        device: &'w DeviceWrites,
        then: &'w T,
    },
    /// Nothing: the forward reads the set an earlier command buffer's forward wrote — a
    /// serialized forward's later segment, the one before waited for — or none.
    Before(SetIx<RingSets>, &'w T),
}

impl<'w, T> Written<'w, T> {
    fn parts(self) -> (SetIx<RingSets>, Option<&'w DeviceWrites>, &'w T) {
        match self {
            Self::Step { set, device, then } => (set, Some(device), then),
            Self::Before(set, then) => (set, None, then),
        }
    }
}

/// A [`Sink`] into a [`Region`]: each write's bytes built in the region, and a [`SelectOp`] copying
/// them (or broadcasting a padding word) to their buffer — or copying what an earlier forward wrote
/// on the device ([`SelectOp::copies`]) — until [`Self::flush`] writes the ops into the region for
/// one `select_rows` dispatch.
struct Staged<'r> {
    region: &'r mut Region,
    ops: &'r mut Vec<SelectOp>,
}

impl Staged<'_> {
    /// The copies staged since the last flush, written into the region: the dispatch that runs
    /// them. `None` if there are none.
    fn flush(&mut self) -> Option<Flushed> {
        let ops = &mut *self.ops;
        let count = ops.len();
        if count == 0 {
            return None;
        }
        let (at, len) = self.region.staging.ops(count);
        let out = self.region.bytes(at, len);
        let out = out.as_chunks_mut::<{ size_of::<SelectOp>() }>().0;
        for (out, op) in out.iter_mut().zip(ops.iter()) {
            *out = op.bytes();
        }
        ops.clear();
        let region = self.region.address();
        Some(Flushed {
            region,
            ops: region + at as u64,
            count,
        })
    }
}

impl Put for Staged<'_> {
    fn put(&mut self, to: Covered<'_>, byte: u8, fill: impl FnOnce(&mut [u8])) {
        let (_, _, len) = to.parts();
        let (from, words) = self.region.staging.put(len);
        let out = self.region.bytes(from, 4 * words);
        out[len..].fill(byte);
        fill(&mut out[..len]);
        self.ops
            .push(SelectOp::copy(from, &DeviceSpan::covered(&to)));
    }
}

impl Sink for Staged<'_> {
    fn pad(&mut self, to: StepCover<'_>, byte: u8) {
        // Whole words: a write's last word is padded with it already ([`Put::put`]), and a device
        // write covers whole rows of words.
        let Some(words) = to.whole_words() else {
            return;
        };
        let at = self.region.staging.pad();
        self.region.bytes(at, 4).fill(byte);
        let dst = DeviceSpan::covered(&Covered::Step(words));
        self.ops.push(SelectOp::fill(at, &dst));
    }
}

/// Rows a forward left on the device, a row each of its bucket's rows: its final hidden states, or
/// the rows a target captures for its DFlash2 drafter. Minted only by [`target_rows`], from the
/// bucket the pool picked: a run of the step's rows ([`scratchy_core_common::StepRun`]) lies in
/// it, as the bucket holds the step.
#[derive(Clone, Copy)]
pub struct RowsOut<'a> {
    buffer: &'a ProtocolObject<dyn MTLBuffer>,
    row_bytes: usize,
}

impl<'a> RowsOut<'a> {
    /// The buffer the rows lie in.
    pub fn buffer(&self) -> &'a ProtocolObject<dyn MTLBuffer> {
        self.buffer
    }

    /// A row's bytes.
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }
}

/// What a target's forward of a bucket leaves a head reading it ([`target_rows`]).
#[derive(Clone, Copy)]
pub struct TargetRows<'a> {
    /// The final (post-norm) hidden states, `[rows, hidden]` (the bucket's backbone slot).
    pub hidden: RowsOut<'a>,
    /// The rows a DFlash2 head's target captured, `[rows, slots · hidden]`; `None` for a model
    /// that captures none.
    pub captured: Option<RowsOut<'a>>,
}

/// The rows `worker`'s forward of `bucket` left: its final hidden states in its arena, and the rows
/// it captured for a DFlash2 drafter in `runtime` — each a row of the bucket's rows.
pub fn target_rows<'w, W: CanonicalParams + BakedBuckets, K: SetRole>(
    worker: &'w MetalWorker<W>,
    runtime: &'w RuntimeBindings<K>,
    bucket: &W::Bucket,
) -> TargetRows<'w> {
    let spec = bucket.row();
    let hidden = RowsOut {
        buffer: &worker.arena[spec.backbone_slot as usize],
        row_bytes: W::FACTS.hidden().get() * 2,
    };
    let captured = (W::CAPTURED_ROW_BYTES > 0).then(|| RowsOut {
        buffer: &runtime.draft_capture,
        row_bytes: W::CAPTURED_ROW_BYTES,
    });
    TargetRows { hidden, captured }
}

/// A set written by the host in place: one no command buffer reads (a ring slot's, once that
/// slot's last command buffer is done). Only [`MetalWorkerPool::commit`] makes one.
struct InPlace(());

impl Put for InPlace {
    fn put(&mut self, to: Covered<'_>, _byte: u8, fill: impl FnOnce(&mut [u8])) {
        let (to, at, len) = to.parts();
        // SAFETY: `at + len` bytes inside a shared step input buffer (`Covered`: laid out inside
        // it), which no command buffer reads (`InPlace`).
        fill(unsafe {
            let to = to.contents().as_ptr().cast::<u8>().add(at);
            std::slice::from_raw_parts_mut(to, len)
        });
    }
}

impl Sink for InPlace {
    fn pad(&mut self, to: StepCover<'_>, byte: u8) {
        let (to, range) = to.parts();
        // SAFETY: as `put`; the range is inside the buffer (`StepCover`).
        unsafe {
            let at = to.contents().as_ptr().cast::<u8>().add(range.start);
            std::ptr::write_bytes(at, byte, range.len());
        }
    }
}

/// A region's [`SelectTable`](crate::select_rows::SelectTable), built with it.
fn select_table(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
) -> crate::select_rows::SelectTable {
    crate::mtl4_dispatch::StepTable::new(device).expect("select_rows argument table")
}

/// RAII guard returned by [`MetalWorkerPool::checkout`]. Returns the
/// underlying [`PooledWorker`] to the pool on drop.
pub struct WorkerGuard<'pool, W: CanonicalParams + BakedBuckets> {
    pool: &'pool MetalWorkerPool<W>,
    inner: Option<Spawned<W>>,
}

/// A worker at the address [`MetalWorkerPool::spawn_worker`] made it at, for as long as the pool
/// holds it: a checkout, a checkin and a forward onto another's command buffer move this pointer,
/// never the worker's bytes.
struct Spawned<W: CanonicalParams + BakedBuckets>(Box<PooledWorker<W>>);

impl<W: CanonicalParams + BakedBuckets> std::ops::Deref for Spawned<W> {
    type Target = PooledWorker<W>;
    fn deref(&self) -> &PooledWorker<W> {
        &self.0
    }
}

impl<W: CanonicalParams + BakedBuckets> std::ops::DerefMut for Spawned<W> {
    fn deref_mut(&mut self) -> &mut PooledWorker<W> {
        &mut self.0
    }
}

impl<W: CanonicalParams + BakedBuckets> std::ops::Deref for WorkerGuard<'_, W> {
    type Target = PooledWorker<W>;
    fn deref(&self) -> &PooledWorker<W> {
        self.inner.as_ref().expect("guard inner already taken")
    }
}

impl<W: CanonicalParams + BakedBuckets> std::ops::DerefMut for WorkerGuard<'_, W> {
    fn deref_mut(&mut self) -> &mut PooledWorker<W> {
        self.inner.as_mut().expect("guard inner already taken")
    }
}

impl<W: CanonicalParams + BakedBuckets> Drop for WorkerGuard<'_, W> {
    fn drop(&mut self) {
        if let Some(pooled) = self.inner.take() {
            self.pool.checkin(pooled);
        }
    }
}

/// Growable, capped worker pool. Generic over the model's
/// [`CanonicalParams`] — one pool per loaded model variant.
///
/// The pool stays parameterized over `W` for the per-bucket
/// `LoweredMetalTape` (workers bake dispatchs from these), but it
/// does *not* hold a back-reference to the loaded `Weights`: it
/// binds the tapes' model sources once at construction
/// ([`SourceTable`]) and keeps only their buffers, so it can be
/// stored as a field on the `Weights` struct without an `Arc`-cycle.
pub struct MetalWorkerPool<W: CanonicalParams + BakedBuckets> {
    device: Arc<Device>,
    /// Allocator that owns the `MTLBuffer` arenas the loaded
    /// `GpuTensor`s are placed in (each holds its buffer and offset,
    /// its [`crate::MetalHome`]).
    ///
    /// The allocator also owns the shared `MetalResidencySet` that
    /// pins every weight / arena / KV-cache buffer as resident across
    /// cmdbufs (so large Llama-3.2-class working sets don't race
    /// against Apple's lazy paging and produce non-deterministic
    /// decode output). The pool reads the set off the allocator and
    /// (a) hands it to spawned workers so per-worker arena buffers
    /// also get pinned, and (b) attaches it to the dispatch queue on
    /// the first `forward()`.
    allocator: Arc<MetalAllocator>,
    pipelines: Arc<SpecializedPipelines>,
    bucket_tapes: Arc<[PlayedTape]>,
    /// Each tape's bucket row, index for index: the slots a forward's outputs are read from
    /// ([`Self::bucket_spec`]).
    bucket_specs: Arc<[&'static MetalBucketSpec]>,
    /// The KV cap rung the tapes are baked for: the row stride each step's block tables are laid
    /// out at.
    block_table_stride: MaxBlocksPerSeq,
    /// Every model tensor the tapes bind, bound once before [`Self::new`].
    sources: SourceTable,
    arena_layout: Arc<ArenaLayout>,
    /// What its workers map as their buckets reach it rather than allocate in full; `None`
    /// allocates every activation in full.
    sparse_plan: Option<SparsePlan>,
    runtime_factory: RuntimeFactory<W::Sets>,
    max_workers: NonZeroUsize,
    /// The most rows a decode or verify step brings: a worker's MoE scratch holds the decode split's
    /// partials for at most these ([`LoweredMetalTape::scratch_bytes`]).
    decode_rows: Option<DecodeRows>,
    /// Tracks whether the allocator's residency set has been committed
    /// yet. Committed lazily on the first `forward()` (after the
    /// `register_mmap` / arena / KV-cache inserts are queued); the pool's
    /// MTL4 queue holds it for every command buffer ([`Mtl4Pool::queue`]).
    /// Gated by an atomic so the one-time commit isn't repeated across
    /// thousands of forwards.
    residency_attached: std::sync::atomic::AtomicBool,
    /// Phase A.3 MTL4 surface. Lazily initialized on the first forward.
    /// Panics on init if MTL4 is unavailable — MTL4 is a hard assertion
    /// on the host (macOS 15+ / Apple Family 7+), not an opt-in gate
    /// (the metal backend is MTL4-only; MTL3 was removed).
    mtl4: Mutex<Option<Mtl4Pool>>,
    inner: Mutex<PoolInner<W>>,
    cv: Condvar,
    /// What the first worker shares with the pool's guest ([`Self::hosted`]).
    hosting: Arc<HostArena>,
    /// What the pool is to the arena it runs in ([`Self::role`]).
    role: ArenaRole,
    /// The kernel copying what a command buffer's head writes from a region ([`Staged`]).
    select: crate::off_tape::OffTapePipeline<{ crate::kernel_bindings::SELECT_ROWS }>,
    /// The most one of its deferred steps stages: each ring slot region's room.
    deferred: StagingBound,
}

/// Pool-owned MTL4 surface, built once ([`MetalWorkerPool::ensure_mtl4`]): its queue, holding the
/// allocator's residency sets for every command buffer committed to it, and its ring of commit
/// slots. The shared event is monotonically signaled after each commit.
struct Mtl4Pool {
    queue: crate::residency::ResidentQueue,
    /// The commit slots, taken in turn: one is begun again only once its last command buffer is
    /// done, so a forward is encoded while the ones before it run — the one in flight, the one
    /// queued, and this one. Slot `k`'s forwards read their worker's step input set `k`.
    ring: CommitRing,
    /// The ring slot the next command buffer takes.
    next: SetIx<RingSets>,
    shared_event: crate::interpreter::metal::__re::SharedEvent,
    signal_counter: u64,
}

/// One of [`Mtl4Pool::ring`]'s slots: what a commit uses, built once with the ring — its command
/// allocator, the one command buffer it begins again each time, the feedback handler that says how
/// each of its command buffers went into its [`CommitRecord`], and the region the device copies a
/// step's sampler inputs and picks its selections from. A commit makes only its options
/// ([`commit_options`]).
///
/// On the Rust heap a warm commit through a slot allocates nothing (the pool's test
/// `a_warm_commit_allocates_nothing`). Below that, the Apple driver allocates through libmalloc,
/// which no Rust allocator sees, eight times a command buffer — the floor scratchy cannot lower,
/// measured by the out-of-tree census (`alloc-tools` README), not asserted here, as a macOS update
/// may move it:
/// - the commit, 5: `-[_MTL4CommitFeedback initWithQueue:commitOptions:…]` (the object and its
///   handlers' `NSArrayM`) under `-[_MTL4CommandQueue preCommit:count:options:]`;
///   `-[IOGPUMetal4CommandQueue _commit:count:commitFeedback:]`; `_Block_copy` under
///   `-[IOGPUMetal4CommandQueue commitFillArgs:…]`; a `_dispatch_continuation_alloc_from_heap`
///   under `-[AGXG17GFamilyCommandQueue_mtlnext noMergeCommit:…]`. The feedback handler stays:
///   it is how a command buffer's failure and its GPU span are reported;
/// - the signal, 2: `_Block_copy` and `_dispatch_continuation_alloc_from_heap` under
///   `-[IOGPUMetal4CommandQueue signalEvent:value:]` (a continuation from the heap: libdispatch
///   returns one to the cache of the thread that ran it, Metal's). It stays: an MTL4 queue does not
///   order its command buffers, and the slots' reuse waits on the value it signals;
/// - the encoder, 1: `_objc_rootAllocWithZone` under
///   `-[AGXG17GFamilyCommandBuffer_mtlnext computeCommandEncoder]`, a pass's encoder, which the
///   API never reuses.
struct CommitSlot {
    allocator: crate::interpreter::metal::__re::Mtl4Allocator,
    command_buffer: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTL4CommandBuffer>>,
    /// Its feedback handler, which delivers into `record`.
    handler: FeedbackHandler,
    /// The commit options of its last command buffer, held until that one's word arrived.
    options: Option<objc2::rc::Retained<objc2_metal::MTL4CommitOptions>>,
    record: std::sync::Arc<CommitRecord>,
    /// What the device copies at the head of its command buffer ([`Staged`]).
    region: Region,
    /// The copies staged into `region`, until they are written into it.
    ops: Vec<SelectOp>,
    /// The shared-event value its last command buffer signals.
    signal: u64,
}

impl CommitSlot {
    /// A slot whose region holds the most one deferred step stages (`deferred`).
    fn new(device: &ProtocolObject<dyn objc2_metal::MTLDevice>, deferred: StagingBound) -> Self {
        let record = CommitRecord::new();
        Self {
            allocator: device
                .newCommandAllocator()
                .expect("device.newCommandAllocator() returned nil"),
            command_buffer: device
                .newCommandBuffer()
                .expect("newCommandBuffer returned nil"),
            handler: feedback_handler(std::sync::Arc::clone(&record)),
            options: None,
            record,
            region: Region::new(device, deferred),
            ops: Vec::with_capacity(deferred.ops()),
            signal: 0,
        }
    }
}

/// A command buffer [`MetalWorkerPool::commit`] committed, and how long encoding and committing it
/// took.
struct Committed {
    in_flight: InFlight,
    encode: std::time::Duration,
    commit: std::time::Duration,
}

/// Where one [`MetalWorkerPool::submit`] spent its time, printed by the `metal-trace` feature.
struct Submitted {
    encode: std::time::Duration,
    commit: std::time::Duration,
    wait: std::time::Duration,
}

impl std::fmt::Display for Submitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            encode,
            commit,
            wait,
        } = self;
        write!(f, "encode={encode:?} commit={commit:?} wait={wait:?}")
    }
}

// `Retained<ProtocolObject<dyn MTL*>>` from objc2 isn't auto-Send/Sync
// because the protocol traits don't carry the markers; metal-rs bolted
// them on with `unsafe impl Send` on its own newtypes. The MTL retain/
// release / lifecycle ops are documented thread-safe and the worker
// pool spawns workers across threads, so we re-add the markers on the
// pool itself (and downstream worker types).
unsafe impl<W: CanonicalParams + BakedBuckets + Send + Sync> Send for MetalWorkerPool<W> {}
unsafe impl<W: CanonicalParams + BakedBuckets + Send + Sync> Sync for MetalWorkerPool<W> {}

struct PoolInner<W: CanonicalParams + BakedBuckets> {
    /// Workers ready to be handed out, last in first out — pool callers don't care about
    /// ordering. Its room is `max_workers`, taken when the pool is built ([`Shelf`]).
    available: Shelf<Spawned<W>>,
    /// Total workers ever created. `in_use = total_created - available.len()`.
    /// Capped at `max_workers`.
    total_created: usize,
}

/// A stack of room taken once, which no push grows: a push past its room is a slice-index panic,
/// as any write past a slice's end. A pool's waiting workers ([`PoolInner::available`]): it
/// spawns at most its room's, so a checkin never allocates.
struct Shelf<T> {
    slots: Box<[Option<T>]>,
    len: usize,
}

impl<T> Shelf<T> {
    /// Empty, with room for `room`.
    fn with_room(room: usize) -> Self {
        Self {
            slots: (0..room).map(|_| None).collect(),
            len: 0,
        }
    }

    fn push(&mut self, value: T) {
        self.slots[self.len] = Some(value);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<T> {
        self.len = self.len.checked_sub(1)?;
        self.slots[self.len].take()
    }

    fn len(&self) -> usize {
        self.len
    }
}

/// Probe MTL4 availability once at pool construction. Logs the
/// result at info level so cold-start traces show whether the
/// upcoming Phase A side-by-side path is reachable on this host.
///
/// `newMTL4CommandQueue()` returns `Some` iff the host runs macOS 15+
/// on Apple Family 7+ silicon. The queue is dropped immediately — this
/// is a one-shot capability probe; the production queue is built lazily
/// by `ensure_mtl4` on first use.
fn probe_mtl4_availability(device: &Device) {
    let available = device.newMTL4CommandQueue().is_some();
    tracing::info!(target: "scratchy-target-metal", available, "mtl4 capability probe");
}

/// A model's baked tape rungs: what a caller picks the rung its pool runs on from
/// ([`pick_rung`]) — before the pool exists (the KV pool's block-table width, the memory budget)
/// as the pool itself does.
#[derive(Clone, Copy)]
pub struct MetalRungs {
    pub buckets: &'static [MetalBucketSpec],
    /// Its arena slots by size, as a guest and as a host ([`ArenaRanks`]).
    pub ranks: ArenaRanks,
    /// The door ([`bucket_row`](super::bucket::bucket_row)) at the model's bucket enum: the row a
    /// request runs, of the rows it is handed.
    pub door:
        fn(&[&'static MetalBucketSpec], u32) -> Result<&'static MetalBucketSpec, ForwardError>,
}

/// The rung a pool runs on: its KV cap, which is the row width of every step's block tables, and
/// the tape each kept bucket runs.
pub struct PickedRung<'a> {
    /// The class of the device the pool runs on, whose tapes it picked.
    pub gen_class: crate::tape::lowered::GenClass,
    pub cap: MaxBlocksPerSeq,
    pub tapes: Vec<(&'a MetalBucketSpec, &'a ClassedTape)>,
    /// The model's arena ranks, which it shares an arena with another model's by.
    pub ranks: ArenaRanks,
}

impl PickedRung<'_> {
    /// The values the picked tapes' variant-bound constants take.
    pub fn variant(&self) -> TapeVariant {
        TapeVariant { cap: self.cap }
    }
}

impl PickedRung<'_> {
    /// The bytes of each scratch buffer a worker allocates for these tapes: the largest any tape
    /// needs of its kind, the decode split's partials for at most `decode_rows` rows.
    pub fn scratch_sizes(&self, decode_rows: Option<DecodeRows>) -> PerScratch<u64> {
        let tapes = || (self.tapes.iter()).map(|(_, rung)| rung.tape.scratch_bytes(decode_rows));
        PerScratch::from_fn(|kind| tapes().map(|s| u64::from(s[kind])).max().unwrap_or(0))
    }

    /// The bytes of the scratch buffers a worker allocates for these tapes.
    pub fn scratch_bytes(&self, decode_rows: Option<DecodeRows>) -> u64 {
        self.scratch_sizes(decode_rows).iter().map(|(_, b)| b).sum()
    }

    /// The worker's arena: sized for the largest activation across every bucket, AND for the
    /// largest colored slot count across buckets. Slot counts can differ per bucket: a bucket
    /// whose solver picked a fusion that needs extra scratch — e.g. the synth pre-attn /
    /// mlp-pre-down kernels, which write the updated residual to a distinct `residual_out` slot
    /// instead of in place to avoid a cross-threadgroup race — carries more colored slots than a
    /// bucket that didn't. A bucket's tape only ever references slots in `0..its own
    /// num_arena_slots`, so an arena sized to the max serves every bucket; smaller buckets simply
    /// leave the tail slots resident and idle. Each bucket's [`MetalBucketSpec::slot_bytes`] — its
    /// logits for at most `sampled` rows a step — is elementwise-maxed over whatever slots each
    /// spec defines.
    pub fn arena_layout(&self, sampled: Option<DecodeRows>) -> ArenaLayout {
        let num_slots = (self.tapes.iter())
            .map(|(s, _)| s.num_arena_slots as usize)
            .max()
            .unwrap_or(0);
        let mut arena_layout: ArenaLayout = vec![0u64; num_slots];
        for bytes in self.bucket_arena(sampled) {
            for (slot, bytes) in bytes.into_iter().enumerate() {
                if bytes > arena_layout[slot] {
                    arena_layout[slot] = bytes;
                }
            }
        }
        arena_layout
    }

    /// Each picked bucket's arena slots' bytes ([`MetalBucketSpec::slot_bytes`]), in bucket order:
    /// its logits for at most `sampled` rows a step.
    pub fn bucket_arena(&self, sampled: Option<DecodeRows>) -> Vec<Vec<u64>> {
        (self.tapes.iter())
            .map(|(spec, rung)| spec.slot_bytes(&rung.tape, sampled))
            .collect()
    }

    /// The slots the host reads by pointer, which stay allocated in full and shared: each kept
    /// bucket's final hidden states, and its logits where the host reads those
    /// ([`TerminalReads`]). A guest's ([`ArenaShare::In`]): none — the slots it takes are its
    /// host's, which may be sparse.
    pub fn host_slots(&self, share: &ArenaShare, terminal: TerminalReads) -> Vec<u32> {
        if share.role() == ArenaRole::Guest {
            return Vec::new();
        }
        (self.tapes.iter())
            .flat_map(|(spec, _)| {
                let logits = (terminal == TerminalReads::Host).then_some(spec.terminal_slot);
                [Some(spec.backbone_slot), logits]
            })
            .flatten()
            .collect()
    }

    /// What this rung needs of its host's arena as a guest: each slot's bytes rank by rank, its
    /// logits and the decode split's partials for at most `decode_rows` rows, its scratch by kind.
    pub fn guest(&self, decode_rows: Option<DecodeRows>) -> GuestArena {
        let layout = self.arena_layout(decode_rows);
        let slots = self.ranks.guest_slots(layout.len());
        GuestArena {
            arena: slots.iter().map(|(_, &Slot(slot))| layout[slot]).collect(),
            scratch: self.scratch_sizes(decode_rows),
        }
    }

    /// The bytes this rung's arena, its logits for at most `decode_rows` rows, grows by to hold
    /// `guest`'s ([`Hosting`]): what its pool allocates for the guest, which the memory budget
    /// prices.
    pub fn hosting_arena_bytes(&self, decode_rows: Option<DecodeRows>, guest: &GuestArena) -> u64 {
        let own = self.arena_layout(decode_rows);
        let hosted = Hosting::of(&own, &self.ranks, guest).layout;
        hosted.iter().sum::<u64>() - own.iter().sum::<u64>()
    }

    /// The bytes this rung's scratch grows by to hold `guest`'s, kind by kind
    /// ([`Hosting::scratch`]), the decode split's partials for at most `decode_rows` rows.
    pub fn hosting_scratch_bytes(
        &self,
        decode_rows: Option<DecodeRows>,
        guest: &GuestArena,
    ) -> u64 {
        let own = self.scratch_sizes(decode_rows);
        let sum = |s: PerScratch<u64>| s.iter().map(|(_, b)| b).sum::<u64>();
        sum(Hosting::scratch(own, guest)) - sum(own)
    }
}

/// Pick the macro-baked rung a pool on `device` runs: the device's generation class, the
/// workload's `addressing`, and the smallest KV cap rung that holds
/// `block_cap` blocks per sequence. Selection only; every fact of each tape was baked at macro
/// expansion.
///
/// The buckets are those up to `max_bucket_m`, the cap the worker derived from the memory budget
/// (at least the smallest, so decode and minimal prefill still run on a memory-starved device),
/// less any whose tape cannot exist at the rung (its scratch outgrows the 32-bit offsets its
/// kernels bind: no such rung was baked). Longer prompts chunk to the largest kept bucket via
/// the door ([`bucket`]).
pub fn pick_rung(
    device: &ProtocolObject<dyn MTLDevice>,
    rungs: &MetalRungs,
    max_bucket_m: Option<u32>,
    block_cap: usize,
    addressing: KvAddressing,
) -> Result<PickedRung<'static>, PoolBuildError> {
    let MetalRungs {
        buckets: bucket_specs,
        ranks,
        door: _,
    } = *rungs;
    // The bucket rows whose band this device lowers — one per bucket, the other band's row
    // dropped here — kept to those the memory budget affords, at least the smallest.
    let band_specs = |band: FoldBand| {
        bucket_specs
            .iter()
            .filter(|s| s.band == band)
            .collect::<Vec<_>>()
    };
    let gen_class = device_class(device)?;
    let band = FoldBand::for_class(gen_class);
    let band_buckets = band_specs(band);
    let smallest = band_buckets
        .iter()
        .min_by_key(|s| s.bucket_m)
        .ok_or(PoolBuildError::NoBuckets)?;
    let affords = |s: &&MetalBucketSpec| max_bucket_m.is_none_or(|cap| s.bucket_m <= cap);
    let mut buckets: Vec<&MetalBucketSpec> = band_buckets.iter().copied().filter(affords).collect();
    if buckets.is_empty() {
        buckets.push(smallest);
    }
    let need = MaxBlocksPerSeq(u32::try_from(block_cap).unwrap_or(u32::MAX));
    let serves = |t: &&ClassedTape| t.gen_class == gen_class && t.addressing == addressing;
    let no_rung = |s: &MetalBucketSpec| PoolBuildError::NoRung {
        bucket_m: s.bucket_m,
        need,
    };
    // A bucket that baked no tape for the device is a canonical the front end refused.
    if let Some(s) = buckets.iter().find(|s| !s.tapes.iter().any(|t| serves(&t))) {
        return Err(no_rung(s));
    }
    let caps = buckets.iter().flat_map(|s| s.tapes.iter().filter(serves));
    let cap =
        (caps.map(|t| t.cap).filter(|&c| c >= need).min()).ok_or_else(|| no_rung(buckets[0]))?;
    let tapes: Vec<_> = (buckets.iter())
        .filter_map(|s| Some((*s, s.tapes.iter().filter(serves).find(|t| t.cap == cap)?)))
        .collect();
    tracing::info!(
        target: "scratchy-target-metal",
        gen_class = ?gen_class,
        kv_cap_rung = cap.get(),
        buckets = tapes.len(),
        "baked tape rung"
    );
    Ok(PickedRung {
        gen_class,
        cap,
        tapes,
        ranks,
    })
}

/// The class of `device` a pool runs its tapes on, and its load stores its codes for: its chip
/// generation, and the routed fold's band — a Max-scale M5 (enough GPU cores) takes the wide band,
/// every other chip the narrow one. Selection only; both bands are baked at expansion.
pub fn device_class(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<crate::tape::lowered::GenClass, PoolBuildError> {
    let profile = crate::device::known_profile(device)
        .ok_or_else(|| PoolBuildError::UnknownDevice(device.name().to_string()))?;
    let gpu_cores = crate::device::gpu_cores(device).ok_or(PoolBuildError::UnknownGpuCores)?;
    Ok(crate::tape::lowered::GenClass::for_device(
        profile.generation,
        gpu_cores,
    ))
}

/// Make the pool built into `pool` hold `guest`'s arena too (`ScratchyWeights::metal_host`, typed
/// there as `Any`: the trait cannot name this crate): set once, into `slot`, before the pool is
/// built. A pool already built was sized without the guest, and refuses it at load rather than at
/// the guest's first forward.
pub fn host_guest<W: CanonicalParams + BakedBuckets>(
    pool: &std::sync::OnceLock<MetalWorkerPool<W>>,
    slot: &std::sync::OnceLock<GuestArena>,
    guest: Box<dyn std::any::Any>,
) -> Result<(), String> {
    let guest = guest
        .downcast::<GuestArena>()
        .map_err(|_| "metal_host: the guest is not a GuestArena (stale build)".to_string())?;
    if pool.get().is_some() {
        return Err("metal_host: the pool is built, sized without its guest".into());
    }
    slot.set(*guest)
        .map_err(|_| "metal_host: the pool already holds a guest".into())
}

impl MetalRungs {
    /// The rungs `ScratchyWeights::metal_rungs` hands out (typed there as `Any`: the trait cannot
    /// name this crate).
    pub fn of(
        baked: &'static (dyn std::any::Any + Send + Sync),
    ) -> Result<&'static Self, PoolBuildError> {
        baked.downcast_ref().ok_or(PoolBuildError::NotMetalRungs)
    }

    /// The row of the bucket a request of `num_tokens` runs among every row of this model, either
    /// band's ([`Self::door`]).
    pub fn bucket_row(&self, num_tokens: u32) -> Result<&'static MetalBucketSpec, ForwardError> {
        let rows: Vec<&'static MetalBucketSpec> = self.buckets.iter().collect();
        (self.door)(&rows, num_tokens)
    }

    /// [`pick_rung`] over this model's buckets.
    pub fn pick(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        max_bucket_m: Option<u32>,
        block_cap: usize,
        addressing: KvAddressing,
    ) -> Result<PickedRung<'static>, PoolBuildError> {
        pick_rung(device, self, max_bucket_m, block_cap, addressing)
    }

    /// The model's bucket sizes, ascending, each once: its table holds a row per bucket per fold
    /// band ([`FoldBand`]), of which a device runs one.
    pub fn bucket_ms(&self) -> Vec<u32> {
        let mut ms: Vec<u32> = self.buckets.iter().map(|s| s.bucket_m).collect();
        ms.sort_unstable();
        ms.dedup();
        ms
    }
}

impl<W: CanonicalParams + BakedBuckets> MetalWorkerPool<W> {
    /// Build the pool and eagerly create the first worker.
    ///
    /// Eager creation surfaces allocation/recording/pipeline-lookup
    /// failures at construction time and warms the first-forward
    /// path (no creation cost on the first checkout). The first worker's arena is shared with
    /// another model's as `share` says, by this model's `ranks` ([`ArenaShare`]); any later
    /// worker's is its own.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<Device>,
        // Every model tensor the tapes bind ([`BindSources`]).
        sources: SourceTable,
        allocator: Arc<MetalAllocator>,
        pipelines: Arc<SpecializedPipelines>,
        // Each bucket's row and the tape it runs, in bucket order: a forward's output slots are
        // read off the row of the tape it ran ([`Self::bucket_spec`]).
        buckets: &[(&'static MetalBucketSpec, PlayedTape)],
        block_table_stride: MaxBlocksPerSeq,
        arena_layout: ArenaLayout,
        runtime_factory: RuntimeFactory<W::Sets>,
        max_workers: NonZeroUsize,
        decode_rows: Option<DecodeRows>,
        share: ArenaShare,
        ranks: ArenaRanks,
        sparse_plan: Option<SparsePlan>,
        // The model's kernel copying a command buffer's head writes ([`Staged`]).
        select: crate::off_tape::OffTapePipeline<{ crate::kernel_bindings::SELECT_ROWS }>,
        // The most one of its deferred steps stages: each ring slot region's room.
        deferred: StagingBound,
    ) -> Result<Self, WorkerError> {
        let bucket_tapes: Arc<[PlayedTape]> = buckets.iter().map(|&(_, tape)| tape).collect();
        let bucket_specs: Arc<[&'static MetalBucketSpec]> =
            buckets.iter().map(|&(spec, _)| spec).collect();

        // The shared `MetalResidencySet` lives on the allocator now —
        // arena buffers are pinned automatically as `push_arena_locked`
        // runs (in `MetalAllocator`), so the pool no longer manages
        // residency creation or arena-hook wiring. Per-worker arena
        // buffers (allocated outside the allocator, in `MetalWorker::new`)
        // still need explicit insertion; that happens in `spawn_worker`
        // below by reading `allocator.residency()`.

        // MTL4 probe. Side-effect-free: tries `device.newMTL4CommandQueue()`, logs
        // availability, drops the queue. Result is recomputed cheaply
        // when the side-by-side path (A.2/A.3) consults `self.mtl4` — kept
        // out of the pool struct until the hot path actually uses it.
        probe_mtl4_availability(&device);

        let mut pool = Self {
            device,
            allocator,
            pipelines,
            bucket_tapes,
            bucket_specs,
            block_table_stride,
            sources,
            arena_layout: Arc::new(arena_layout),
            sparse_plan,
            runtime_factory,
            max_workers,
            decode_rows,
            residency_attached: std::sync::atomic::AtomicBool::new(false),
            mtl4: Mutex::new(None),
            inner: Mutex::new(PoolInner {
                available: Shelf::with_room(max_workers.get()),
                total_created: 0,
            }),
            cv: Condvar::new(),
            hosting: Arc::default(),
            role: share.role(),
            select,
            deferred,
        };
        let first = pool.spawn_worker(&share, &ranks)?;
        pool.hosting = Arc::new(HostArena {
            kv_scratch: first.runtime.int8.as_ref().map(|t| t.scratch.clone()),
            int8: first.runtime.int8.clone(),
            ..first.worker.hosted()
        });
        {
            let mut inner = pool.inner.lock().unwrap();
            inner.total_created = 1;
            inner.available.push(first);
        }
        Ok(pool)
    }

    /// Build the pool from a flat `&[MetalBucketSpec]` plus the
    /// loaded model + its allocator + arena layout + runtime factory.
    ///
    /// This is the runtime-side prerequisite the `#[forward]` macro's
    /// emitted resident pool (`resident_metal_pool`) calls into, with the model's RoPE
    /// tables (`Weights::rope_tables`). The macro materializes
    /// the static slices that back the `bucket_specs` and threads the
    /// loaded `Weights` + the `MetalAllocator` that owns its
    /// `MTLBuffer` arenas; the caller is responsible for the device,
    /// the arena byte-layout, the runtime factory, and the worker
    /// cap (typically derived from
    /// `floor((device_total - weights - misc) / per_worker_arena)`).
    pub fn for_buckets(
        device: Arc<Device>,
        weights: &W,
        // The model's RoPE tables, built for the positions this pool's KV cache reaches: the
        // tapes bind them with its weights.
        rope: &W::RopeTables,
        allocator: Arc<MetalAllocator>,
        // The model's buckets and arena ranks, one model's both.
        rungs: &MetalRungs,
        runtime_factory: RuntimeFactory<W::Sets>,
        max_workers: NonZeroUsize,
        max_bucket_m: Option<u32>,
        // Runtime per-sequence block-table capacity
        // (`KvCachePool::max_blocks_per_seq`), a KV cap rung itself (see
        // [`pick_rung`]): every step's block tables are rows of this width.
        block_cap: usize,
        addressing: KvAddressing,
        // The most rows a decode or verify step brings (`GpuDevice::max_decode_rows`).
        decode_rows: Option<DecodeRows>,
        // How its arena is shared with that of a model whose forwards never overlap its own
        // ([`ArenaShare`]).
        share: ArenaShare,
        // Whether the host reads the logits by pointer, so the terminal slots stay shared. A
        // guest's host reads none of its slots.
        terminal: TerminalReads,
        // The model's kernel copying a command buffer's head writes ([`Staged`]).
        select: &crate::off_tape::Baked<crate::kernel_bindings::SelectRows>,
        // The most one of its deferred steps stages ([`StagingBound`]): none for a pool whose
        // steps are all waited for.
        deferred: StagingBound,
    ) -> Result<Self, PoolBuildError>
    where
        W: BindSources,
    {
        if share.role() == ArenaRole::Guest && terminal == TerminalReads::Host {
            return Err(PoolBuildError::GuestReadsLogits);
        }
        let rung = pick_rung(&device, rungs, max_bucket_m, block_cap, addressing)?;
        let variant = rung.variant();
        let arena_layout = rung.arena_layout(decode_rows);
        let bucket_arena = rung.bucket_arena(decode_rows);
        let host_slots = rung.host_slots(&share, terminal);
        let ranks = rung.ranks;
        let sources = weights.bind_sources(rope);
        let picked = rung.tapes;

        let cache = SpecializedPipelineCache::new((*device).clone(), &[])
            .map_err(|e| PoolBuildError::PipelineCacheBuild(format!("{e:?}")))?;
        let mut tables: Vec<&[crate::tape::lowered::BakedKernel]> = Vec::new();
        for (spec, _) in &picked {
            if !tables.iter().any(|t| std::ptr::eq(*t, spec.kernels)) {
                tables.push(spec.kernels);
                cache.register_baked(spec.kernels);
            }
        }
        let buckets: Vec<_> = picked
            .iter()
            .map(|&(spec, rung)| (spec, rung.tape))
            .collect();
        let pipelines = Arc::new(SpecializedPipelines::new(Arc::new(cache), variant));
        let select = crate::off_tape::OffTapePipeline::new(&device, select)
            .map_err(|e| PoolBuildError::PipelineCacheBuild(format!("select_rows: {e:?}")))?;
        let sparse_plan = SparsePlan {
            bucket_arena,
            host_slots,
        };

        Self::new(
            device,
            sources,
            allocator,
            pipelines,
            &buckets,
            variant.cap,
            arena_layout,
            runtime_factory,
            max_workers,
            decode_rows,
            share,
            ranks,
            Some(sparse_plan),
            select,
            deferred,
        )
        .map_err(PoolBuildError::Worker)
    }

    pub fn max_workers(&self) -> usize {
        self.max_workers.get()
    }

    /// The Metal device the pool's workers were allocated on. Callers
    /// use it to spin up a `CommandQueue` for [`Self::forward`] (the
    /// pool intentionally doesn't own the queue — the engine may
    /// share one across multiple pools / streams).
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Total workers currently allocated by the pool (whether or
    /// not they're checked out). Monotonically grows up to
    /// `max_workers`.
    pub fn current_size(&self) -> usize {
        self.inner.lock().unwrap().total_created
    }

    /// Number of workers currently sitting in the available queue.
    /// Test-facing — production callers don't need this.
    pub fn available(&self) -> usize {
        self.inner.lock().unwrap().available.len()
    }

    /// Block until a worker is available, then return a RAII guard.
    ///
    /// Three paths:
    /// 1. A worker is already idle → pop and return.
    /// 2. The pool is below cap → reserve a slot, drop the lock,
    ///    spawn (allocates GPU memory + records dispatchs), return.
    /// 3. The pool is at cap and all workers are busy → wait on the
    ///    condvar until a peer thread checks one back in.
    ///
    /// Spawn failures release the reserved slot and are propagated.
    pub fn checkout(&self) -> Result<WorkerGuard<'_, W>, WorkerError> {
        self.take_worker().map(|pooled| WorkerGuard {
            pool: self,
            inner: Some(pooled),
        })
    }

    /// [`Self::checkout`]'s worker, out of the pool until it is checked in.
    fn take_worker(&self) -> Result<Spawned<W>, WorkerError> {
        let mut inner = self.inner.lock().unwrap();
        loop {
            if let Some(pooled) = inner.available.pop() {
                return Ok(pooled);
            }
            if inner.total_created < self.max_workers.get() {
                inner.total_created += 1;
                drop(inner);
                match self.spawn_worker(&ArenaShare::Own, &ArenaRanks::NONE) {
                    Ok(pooled) => return Ok(pooled),
                    Err(e) => {
                        let mut inner = self.inner.lock().unwrap();
                        inner.total_created -= 1;
                        // A peer might be waiting on capacity that we
                        // just released by failing to spawn. Notify so
                        // they can re-check (they'll either find a
                        // freed worker or hit the same spawn path).
                        self.cv.notify_one();
                        return Err(e);
                    }
                }
            }
            inner = self.cv.wait(inner).unwrap();
        }
    }

    /// Non-blocking checkout. Returns `None` when every worker is
    /// busy *and* the pool is at cap.
    ///
    /// Spawn failures inside `try_checkout` produce `Some(Err(...))`
    /// so callers can distinguish "pool is full" (`None`) from
    /// "GPU allocation failed" (`Some(Err)`).
    pub fn try_checkout(&self) -> Option<Result<WorkerGuard<'_, W>, WorkerError>> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(pooled) = inner.available.pop() {
            return Some(Ok(WorkerGuard {
                pool: self,
                inner: Some(pooled),
            }));
        }
        if inner.total_created < self.max_workers.get() {
            inner.total_created += 1;
            drop(inner);
            match self.spawn_worker(&ArenaShare::Own, &ArenaRanks::NONE) {
                Ok(pooled) => Some(Ok(WorkerGuard {
                    pool: self,
                    inner: Some(pooled),
                })),
                Err(e) => {
                    let mut inner = self.inner.lock().unwrap();
                    inner.total_created -= 1;
                    self.cv.notify_one();
                    Some(Err(e))
                }
            }
        } else {
            None
        }
    }

    /// The KV cap rung this pool's tapes read its block tables at, which cuts a step's token
    /// inputs to their shape ([`TokenStride::tokens`]): their tables' stride is always the one the
    /// forward that writes them reads.
    pub fn stride(&self) -> TokenStride {
        TokenStride::of_pool(self.block_table_stride)
    }

    /// The bucket a request of `inputs` runs ([`bucket`]: the door), whose logits its bucket's
    /// buffer must hold ([`LoweredMetalTape::logits_overflow`]): a step writing more would write
    /// past it.
    pub fn bucket_for(&self, inputs: &ForwardInputs<'_>) -> Result<W::Bucket, ForwardError>
    where
        W: BakedBuckets,
    {
        let bucket: W::Bucket = bucket(&self.bucket_specs, inputs.num_tokens().get())?;
        let spec = bucket.row();
        // A rebuild plays the window's load and the ring writers after it: every tile of it is one
        // the context commit's arena holds.
        let commit_only = matches!(
            inputs.reads,
            ForwardReads::CacheWrites | ForwardReads::Rebuild
        );
        if !spec.plays_result && !commit_only {
            return Err(ForwardError::CacheWritesOnly {
                num_tokens: inputs.num_tokens().get(),
                bucket_m: spec.bucket_m,
                reads: inputs.reads,
            });
        }
        let sampled = inputs.sampled_row_count();
        let tape = &self.bucket_tapes[bucket.picked().index()];
        match tape.logits_overflow(spec.logits_held(self.decode_rows), sampled) {
            Some(overflow) => Err(ForwardError::TooManySampledRows { sampled, overflow }),
            None => Ok(bucket),
        }
    }

    /// Lazily build the pool's MTL4 surface (queue + allocator +
    /// shared event). Panics if MTL4 is unavailable on this host
    /// (requires macOS 15+ on Apple Family 7+).
    fn ensure_mtl4(&self) {
        let mut slot = self.mtl4.lock().expect("mtl4 mutex");
        if slot.is_some() {
            return;
        }
        let queue = self.device.newMTL4CommandQueue().expect(
            "device.newMTL4CommandQueue() returned nil \
             — host does not support MTL4 (requires macOS 15+ on Apple Family 7+)",
        );
        // The pool's set (arenas, KV cache) and the weights' — a distinct un-wired set by default,
        // resident while a command buffer runs and pageable between them, the same object as the
        // pool's under `WeightResidency::Wired` — held by the queue for every command buffer.
        let queue = crate::residency::ResidentQueue::new(
            queue,
            &[
                self.allocator.residency(),
                self.allocator.weights_residency(),
            ],
        );
        let ring = PerSet::new(|_| CommitSlot::new(&self.device, self.deferred));
        let shared_event = self
            .device
            .newSharedEvent()
            .expect("device.newSharedEvent() returned nil");
        *slot = Some(Mtl4Pool {
            queue,
            ring,
            next: SetIx::FIRST,
            shared_event,
            signal_counter: 0,
        });
    }
}

/// The entry points of a pool whose forwards commit command buffers of their own ([`RingSets`]):
/// only its forwards are committed through its ring and read a ring slot's set.
impl<W: CanonicalParams + BakedBuckets<Sets = RingSets>> MetalWorkerPool<W> {
    /// MTL4 forward dispatch + optional encoder-tail hook.
    ///
    /// When `tail = Some(f)`, after the worker has encoded the bucket's
    /// dispatches and BEFORE the encoder is ended, the pool calls
    /// `f(&encoder)` so the caller can append additional dispatches
    /// (e.g. argmax) onto the same compute encoder. Forward + tail
    /// share one CB, one commit, and one host wait — no separate
    /// queue or shared event needed. A `deferred` forward is not waited for:
    /// its command buffer is recorded on the [`Deferral`].
    fn run_bucket_mtl4_with_tail<F>(
        &self,
        pooled: &mut PooledWorker<W>,
        bucket: &W::Bucket,
        inputs: &ForwardInputs<'_>,
        tail: Option<F>,
    ) -> Result<(), ForwardError>
    where
        F: FnOnce(
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
            &MetalWorker<W>,
            &RuntimeBindings<RingSets>,
            &W::Bucket,
            SetIx<RingSets>,
        ) -> Result<(), ForwardError>,
    {
        self.ensure_mtl4();
        let (num_seqs, sampled_rows) = (inputs.num_seqs() as u32, inputs.sampled_row_count());
        let deferred = inputs.deferred;
        // gemma3-mm SigLIP vision tower: the projector tail
        // (`AvgPool2d -> soft_emb_norm -> mm_input_projection`) hits an
        // in-command-buffer write→read coherence failure at the
        // 4096-patch scale — the projector gemm reads the soft-emb-norm
        // output as all-zero (→ silent all-zero vision embeds → garbled
        // text) unless a CB boundary (commit + host-wait) separates the
        // writer from the reader. No in-CB barrier fixes it (None,
        // Device, or forced-on-every-dispatch all fail); only the CB
        // boundary does. So run the WHOLE vision bucket as serialized
        // single-dispatch segments (each its own CB + host-wait), the
        // proven-correct execution from the dump replay. This is a
        // once-per-image prefill path (vision towers have no argmax
        // tail), so the per-segment host-wait overhead (~0.5 ms ×
        // dispatches) is immaterial against the multi-second tower.
        // The AvgPool2d-tape auto-trigger runs the segment at K=1.
        let needs_serialized = pooled.worker.bucket_has_avg_pool_2d(bucket);
        if needs_serialized {
            assert!(
                deferred.is_none(),
                "a serialized forward waits for each of its command buffers"
            );
            assert!(
                tail.is_none(),
                "serialized chunked forward does not support a tail hook \
                 (vision towers have no argmax tail)",
            );
            let k = 1;
            let total = pooled.worker.count_dispatches(bucket);
            // The first segment writes the forward's inputs into the set of its ring slot; every
            // later one, waited for after it, reads that set.
            let (mut set, mut start) = (None, 0usize);
            while start < total {
                let end = (start + k).min(total);
                let range = start..end;
                let taken = &mut *pooled;
                let (read, _) = self.submit(
                    move |ix, staged| match set {
                        Some(set) => Ok(Written::Before(set, &*taken)),
                        None => write_step(taken, ix, staged, inputs),
                    },
                    |enc, read, _, pooled| {
                        (pooled.worker)
                            .run_bucket_mtl4_range(bucket, num_seqs, sampled_rows, enc, read, range)
                            .map_err(ForwardError::Worker)?;
                        Ok(read)
                    },
                )?;
                set = Some(read);
                start = end;
            }
            return Ok(());
        }
        let taken = &mut *pooled;
        let write = move |ix, staged: &mut Staged<'_>| {
            // The worker moves in: a forward's inputs are written once.
            let taken = taken;
            write_step(taken, ix, staged, inputs)
        };
        let encode = |enc: &::objc2::runtime::ProtocolObject<
            dyn ::objc2_metal::MTL4ComputeCommandEncoder,
        >,
                      set,
                      slot,
                      pooled: &PooledWorker<W>| {
            let worker = &pooled.worker;
            worker
                .run_bucket_mtl4(bucket, num_seqs, sampled_rows, inputs.reads, enc, set)
                .map_err(ForwardError::Worker)?;
            // Caller-supplied encoder-tail hook (e.g. argmax dispatch)
            // runs on the SAME MTL4 compute encoder as the forward —
            // forward + tail share one CB, one commit, one host wait — told the ring slot the
            // command buffer is committed through, which what it plays onto it stages by.
            if let Some(t) = tail {
                t(enc, worker, &pooled.runtime, bucket, slot)?;
            }
            Ok(())
        };
        if let Some(deferral) = deferred {
            let ((), committed) = self.commit(write, encode)?;
            deferral.committed(committed.in_flight);
            return Ok(());
        }
        let ((), _took) = self.submit(write, encode)?;
        #[cfg(feature = "metal-trace")]
        {
            let dispatches = pooled.worker.count_dispatches(bucket);
            let (m, num_tokens) = (bucket.row().bucket_m, bucket.tokens());
            eprintln!(
                "[forward bucket_m={m} num_tokens={num_tokens} mtl4 dispatches={dispatches}] {_took}"
            );
        }
        Ok(())
    }

    /// ONE command buffer on the pool's MTL4 queue, returned once the GPU is done with it
    /// ([`wait_drained`]) — completed, or failed with the error the commit feedback reports — so
    /// nothing it reads is still in use when the caller gets control back. See [`Self::commit`].
    ///
    /// [`wait_drained`]: crate::mtl4_dispatch::wait_drained
    fn submit<'w, T: 'w, R>(
        &self,
        write: impl FnOnce(SetIx<RingSets>, &mut Staged<'_>) -> Result<Written<'w, T>, ForwardError>,
        encode: impl FnOnce(
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
            SetIx<RingSets>,
            SetIx<RingSets>,
            &'w T,
        ) -> Result<R, ForwardError>,
    ) -> Result<(R, Submitted), ForwardError> {
        let t_pre = std::time::Instant::now();
        let (encoded, committed) = self.commit(write, encode)?;
        committed.in_flight.wait()?;
        Ok((
            encoded,
            Submitted {
                encode: committed.encode,
                commit: committed.commit,
                wait: t_pre.elapsed() - committed.encode - committed.commit,
            },
        ))
    }

    /// ONE command buffer on the pool's MTL4 queue, committed without waiting for it, through the
    /// next ring slot `k` once that slot's last command buffer is done. `write` writes the forward's
    /// inputs, in place, into step input set `k` — which no command buffer reads now — and stages
    /// what the device writes at the head of the command buffer in the slot's region; `encode`
    /// then records onto its compute encoder, after those device writes, reading the set `write`
    /// names, told slot `k`. If `write` fails, its error returns with nothing begun; if `encode`
    /// fails, its error returns with the command buffer ended and nothing committed. It starts once
    /// every command buffer committed before it is done.
    fn commit<'w, T: 'w, R>(
        &self,
        write: impl FnOnce(SetIx<RingSets>, &mut Staged<'_>) -> Result<Written<'w, T>, ForwardError>,
        encode: impl FnOnce(
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
            SetIx<RingSets>,
            SetIx<RingSets>,
            &'w T,
        ) -> Result<R, ForwardError>,
    ) -> Result<(R, Committed), ForwardError> {
        use objc2_metal::MTLSharedEvent;
        use std::ptr::NonNull;
        let t_pre = std::time::Instant::now();
        let (encoded, t_encoded, in_flight) = {
            let mut slot = self.mtl4.lock().expect("mtl4 mutex");
            let mtl4 = slot.as_mut().expect("ensure_mtl4 succeeded");
            let taken = mtl4.next;
            mtl4.next = taken.after();
            let ring = mtl4.ring.get_mut(taken);
            // Its allocator, command buffer, region and step input set are reused only once its
            // last command buffer is done.
            if mtl4.shared_event.signaledValue() < ring.signal {
                crate::mtl4_dispatch::wait_drained(&mtl4.shared_event, ring.signal);
            }
            // Nor is its command buffer begun again before that one's feedback has arrived (at
            // once in a steady step, whose wait heard it): what arms the slot for the next.
            let record = std::sync::Arc::clone(&ring.record);
            let drained = record.drained();
            // No command buffer reads the slot's region, nor a buffer it replaced, nor the set
            // the slot names: the last one that did is done.
            ring.region.take(&self.allocator);
            let mut staged = Staged {
                region: &mut ring.region,
                ops: &mut ring.ops,
            };
            let (set, device, then) = write(taken, &mut staged)?.parts();
            ring.allocator.reset();
            let cb = &ring.command_buffer;
            cb.beginCommandBufferWithAllocator(&ring.allocator);
            let enc = cb
                .computeCommandEncoder()
                .expect("MTL4 computeCommandEncoder returned nil");
            // The queue's event wait orders this command buffer after the one before it, but
            // doesn't make that one's writes visible: without this barrier a step reading a
            // recurrent state the step before restored from a snapshot reads stale lines, and
            // nemotron's answers run to the token cap (#1116).
            {
                use objc2_metal::{MTL4CommandEncoder as _, MTL4VisibilityOptions, MTLStages};
                let stages = MTLStages::Dispatch | MTLStages::Blit;
                enc.barrierAfterQueueStages_beforeStages_visibilityOptions(
                    stages,
                    stages,
                    MTL4VisibilityOptions::Device,
                );
            }
            if let Some(device) = device {
                encode_device_writes(&enc, &mut ring.region.select, &self.select, device);
            }
            let encoded = encode(&enc, set, taken, then);
            enc.endEncoding();
            cb.endCommandBuffer();
            // Propagate an encode error AFTER the encoder/CB have been ended
            // (so allocator state stays consistent) and BEFORE committing
            // any half-encoded work to the GPU: nothing is armed, and the signal does not move.
            let encoded = encoded?;
            mtl4.signal_counter = mtl4.signal_counter.checked_add(1).expect("event overflow");
            let value = mtl4.signal_counter;
            let ring = mtl4.ring.get_mut(taken);
            ring.signal = value;
            // The slot's feedback handler speaks of this command buffer next.
            drained.arm(value);
            let t_encoded = t_pre.elapsed();
            // MTL4 does not order command buffers on a queue: one still running when this is
            // committed holds it back (KV it appends, the token it samples, the inputs it reads).
            // Committed under the lock, so command buffers reach the queue in signal order.
            let (queue, event) = (&mtl4.queue, &mtl4.shared_event);
            let before = value - 1;
            if event.signaledValue() < before {
                queue.waitForEvent_value(ProtocolObject::from_ref(&**event), before);
            }
            let cb_protocol: &ProtocolObject<dyn ::objc2_metal::MTL4CommandBuffer> =
                &ring.command_buffer;
            let mut cb_array = [NonNull::from(cb_protocol)];
            let options = ring.options.insert(commit_options(&ring.handler));
            unsafe {
                queue.commit_count_options(NonNull::from(&mut cb_array[0]), 1, options);
            }
            // Signal AFTER the cmdbuf so the wait fires only once GPU work
            // is fully drained.
            queue.signalEvent_value(ProtocolObject::from_ref(&**event), value);
            (
                encoded,
                t_encoded,
                InFlight {
                    event: event.clone(),
                    value,
                    record: std::sync::Arc::clone(&ring.record),
                    kernel_time: super::mtl4::kernel_time_cursors(),
                },
            )
        };
        Ok((
            encoded,
            Committed {
                in_flight,
                encode: t_encoded,
                commit: t_pre.elapsed() - t_encoded,
            },
        ))
    }

    /// Phase 6 chain-driver primitive. Opens ONE MTL4 command buffer
    /// on the pool's internal MTL4 queue and invokes `body` with the
    /// checked-out worker, its `RuntimeBindings`, and the live compute
    /// encoder. The body drives N forward dispatches (typically the
    /// K-step draft chain) plus any caller-supplied dispatches
    /// (e.g. `argmax_dual_write`, `chain_advance`) onto the same
    /// encoder.
    ///
    /// The pool owns:
    ///   * worker checkout / checkin (via the `WorkerGuard` drop),
    ///   * iter-0 input upload (via `write_runtime_inputs`),
    ///   * residency (the queue's sets, committed once),
    ///   * MTL4 CB begin/end,
    ///   * commit, signal, host wait,
    ///   * allocator reset.
    ///
    /// One CB ⇒ one commit ⇒ one host wait for the entire chain.
    /// The residency set is committed on the first call (same lazy
    /// pattern as `forward_with_tail`) and held by the pool's MTL4 queue,
    /// which the commit runs on.
    pub fn with_chain_encoder<F, R>(
        &self,
        inputs: &ForwardInputs<'_>,
        body: F,
    ) -> Result<R, ForwardError>
    where
        F: FnOnce(
            &MetalWorker<W>,
            &RuntimeBindings<RingSets>,
            SetIx<RingSets>,
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
        ) -> Result<R, ForwardError>,
    {
        self.ensure_mtl4();
        self.attach_residency();

        let mut guard = self.checkout()?;
        let pooled = &mut *guard;
        // Caller's body encodes the entire chain onto the encoder, reading the set iter 0's inputs
        // were written into.
        let (body_result, _took) = self.submit(
            move |ix, staged| write_step(pooled, ix, staged, inputs),
            |enc, set, _, pooled| body(&pooled.worker, &pooled.runtime, set, enc),
        )?;
        #[cfg(feature = "metal-trace")]
        eprintln!("[chain encoder mtl4] {_took}");
        Ok(body_result)
    }

    /// Run one forward step via MTL4.
    ///
    /// Pipeline:
    ///  1. Pick the bucket from `inputs.num_tokens`.
    ///  2. Check out a worker (eagerly grow the pool if below cap;
    ///     block if at cap).
    ///  3. Validate every present input slice against its runtime
    ///     buffer's capacity; copy bytes into the buffer's `contents()`.
    ///  4. Encode the bucket's MTL4 steps, commit, and wait.
    ///  5. Run `with_output(&worker)` so the caller can read arena
    ///     buffers (e.g. logits) before the worker is checked back in.
    ///  6. Drop the guard — the worker returns to the pool.
    ///
    /// All validation runs before any GPU work is submitted.
    pub fn forward<R>(
        &self,
        inputs: &ForwardInputs<'_>,
        with_output: impl FnOnce(&MetalWorker<W>, &W::Bucket) -> R,
    ) -> Result<R, ForwardError> {
        self.forward_with_tail::<R, fn(
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
            &MetalWorker<W>,
            &RuntimeBindings<RingSets>,
            &W::Bucket,
            SetIx<RingSets>,
        ) -> Result<(), ForwardError>>(inputs, with_output, None)
    }

    /// Same as [`forward`], but takes an optional encoder-tail hook
    /// invoked on the same MTL4 compute encoder as the forward,
    /// AFTER the bucket's dispatches and BEFORE `endEncoding`. Lets
    /// callers append additional dispatches (e.g. argmax sampling)
    /// onto the same CB so the whole step lives in one command
    /// buffer with one commit and one host wait.
    pub fn forward_with_tail<R, F>(
        &self,
        inputs: &ForwardInputs<'_>,
        with_output: impl FnOnce(&MetalWorker<W>, &W::Bucket) -> R,
        tail: Option<F>,
    ) -> Result<R, ForwardError>
    where
        F: FnOnce(
            &::objc2::runtime::ProtocolObject<dyn ::objc2_metal::MTL4ComputeCommandEncoder>,
            &MetalWorker<W>,
            &RuntimeBindings<RingSets>,
            &W::Bucket,
            SetIx<RingSets>,
        ) -> Result<(), ForwardError>,
    {
        let bucket = self.bucket_for(inputs)?;
        self.attach_residency();

        let mut guard = self.checkout()?;
        // An lm_head play's input: the final hidden states it scores, in the bucket's backbone
        // slot (kept allocated in full and shared, as the host reads it by pointer), before any of
        // its commands is encoded.
        if let Some(rows) = inputs.backbone_rows {
            let slot = &guard.worker.arena[bucket.row().backbone_slot as usize];
            let at = crate::sparse_arena::host_ptr(slot);
            if at.is_null() || slot.length() < rows.len() {
                return Err(ForwardError::BackboneRowsUnwritable {
                    bytes: rows.len(),
                    slot_bytes: slot.length(),
                });
            }
            // SAFETY: the slot is host-visible and holds `rows.len()` bytes (checked above), and the
            // worker checked out of the pool is the only one encoding against it.
            unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), at.cast::<u8>(), rows.len()) };
        }

        // All execution goes through the MTL4 path. (The opt-in MTL3
        // dispatch path was removed — it only ever ran the all-dispatch
        // buckets that MTL4 already handles, and its M4-era latency edge
        // no longer applies.) A bucket has no MTL4 plan
        // (`mtl4_steps == None`) only if a kernel exceeds the 31-entry
        // argument-table bind cap.
        assert!(
            guard.worker.bucket_bakings[bucket.picked().index()]
                .mtl4_steps
                .is_some(),
            "bucket of {} rows is not MTL4-eligible (a kernel exceeds the 31-binding \
             argument-table cap)",
            bucket.row().bucket_m,
        );
        self.run_bucket_mtl4_with_tail(&mut guard, &bucket, inputs, tail)?;

        // DIAGNOSTIC: dump non-zero counts for each arena slot. Tells
        // us where in the chain values transition from real to zero.
        #[cfg(feature = "metal-dump-arena")]
        {
            for (slot, buf) in guard.worker.arena.iter().enumerate() {
                let len_bytes = buf.length();
                let ptr = crate::sparse_arena::host_ptr(buf);
                if ptr.is_null() {
                    eprintln!(
                        "[diag-arena] slot={slot:3} bytes={len_bytes} sparse: not host-readable"
                    );
                    continue;
                }
                // SAFETY: a shared buffer's `len_bytes`, and the forward that wrote it is done.
                let row0 = unsafe { std::slice::from_raw_parts(ptr as *const u8, len_bytes) };
                let nonzero_bytes = row0.iter().filter(|&&v| v != 0).count();
                eprintln!(
                    "[diag-arena] slot={:3} bytes={} nonzero_bytes={}/{}",
                    slot, len_bytes, nonzero_bytes, len_bytes,
                );
            }
        }

        // DIAGNOSTIC: dump first/last 4 bf16 values of every arena
        // slot. Used to bisect where forward N's outputs diverge from
        // forward N+1's across runs. Reads bytes directly as bf16.
        #[cfg(feature = "metal-dump-arena-bf16")]
        {
            fn bf16_bits_to_f32(bits: u16) -> f32 {
                f32::from_bits((bits as u32) << 16)
            }
            for (slot, buf) in guard.worker.arena.iter().enumerate() {
                let len_bytes = buf.length();
                let ptr = crate::sparse_arena::host_ptr(buf);
                if len_bytes < 32 || ptr.is_null() {
                    continue;
                }
                // SAFETY: a shared buffer's `len_bytes`, and the forward that wrote it is done.
                let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len_bytes) };
                let head = (0..16)
                    .map(|j| {
                        let off = j * 2;
                        let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                        format!("{:.4}", bf16_bits_to_f32(bits))
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!("[diag-bf16] slot={:3} head=[{}]", slot, head);
            }
        }

        Ok(with_output(&guard.worker, &bucket))
    }
}

/// The entry points of a pool whose forwards are only played onto another pool's command buffer
/// ([`OntoSets`]): only its forwards read its one set, which the device writes at their heads.
impl<W: CanonicalParams + BakedBuckets<Sets = OntoSets>> MetalWorkerPool<W> {
    /// Encode the forward of `ctx` onto `enc` — another pool's command buffer, committed through
    /// its ring slot `slot`, after what is already on it: typically that pool's forward, whose
    /// outputs the context's device inputs read — with its input writes at its head, built by `W`
    /// ([`ForwardsOnto`]); [`Onto::then`] encodes more on the same worker. The worker stays out of
    /// the pool until the returned [`Onto`] drops, which must wait until that command buffer is
    /// done: the command buffer reads and writes the worker's buffers.
    ///
    /// # Safety
    /// `ctx`'s views point at live memory of the shapes it names, as for the model's forward.
    pub unsafe fn forward_onto(
        &self,
        ctx: &OntoCtx<'_>,
        num_tokens: NumTokens,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        slot: SetIx<RingSets>,
    ) -> Result<Onto<'_>, ForwardError>
    where
        W: ForwardsOnto,
    {
        // SAFETY: the caller's.
        unsafe {
            W::with_forward_inputs(self.stride(), ctx.ctx(), num_tokens, |inputs| {
                self.begin_onto(inputs, enc, slot)
            })
        }
    }

    /// [`Self::forward_onto`] of the inputs `W` built.
    fn begin_onto(
        &self,
        inputs: &ForwardInputs<'_>,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        slot: SetIx<RingSets>,
    ) -> Result<Onto<'_>, ForwardError>
    where
        W: ForwardsOnto,
    {
        let bucket = self.bucket_for(inputs)?;
        self.attach_residency();
        let Spawned(mut pooled) = self.take_worker()?;
        // The last command buffer that read the slot's region was one committed through the same
        // ring slot before `enc`'s, which that ring began only once it was done ([`Onto`]).
        pooled.staging.get_mut(slot).take(&self.allocator);
        let mut onto = Onto {
            pool: self,
            worker: std::ptr::NonNull::from(Box::leak(pooled)).cast(),
            slot,
            row: bucket.row(),
        };
        // SAFETY: `onto` holds this pool's worker, just taken.
        unsafe { self.encode_onto(&mut onto, bucket, inputs, enc) }?;
        Ok(onto)
    }

    /// Encode the forward of `inputs`, which runs `bucket`, onto `enc` on `onto`'s worker, after
    /// what is on it, with its input writes at its head.
    ///
    /// # Safety
    /// `onto`'s worker is one this pool's [`Self::forward_onto`] took.
    unsafe fn encode_onto(
        &self,
        onto: &mut Onto<'_>,
        bucket: W::Bucket,
        inputs: &ForwardInputs<'_>,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), ForwardError> {
        use objc2_metal::{MTL4VisibilityOptions, MTLStages};
        assert!(
            inputs.deferred.is_none(),
            "a forward played in another's command buffer is waited for with it"
        );
        // SAFETY: the caller's — `onto` holds a `PooledWorker<W>` of this pool's, out of it.
        let pooled = unsafe { onto.worker.cast::<PooledWorker<W>>().as_mut() };
        assert!(
            !pooled.worker.bucket_has_avg_pool_2d(&bucket),
            "a serialized forward runs in command buffers of its own"
        );
        // Its host writes staged in the slot's region, and copied into the onto set by the device
        // first: the forwards before it on this command buffer read the set too.
        let PooledWorker {
            worker,
            runtime,
            staging,
            staged_ops,
            device,
            ..
        } = pooled;
        let mut staged = Staged {
            region: staging.get_mut(onto.slot),
            ops: staged_ops,
        };
        device.clear();
        let set = SetIx::ONTO;
        write_inputs(worker, runtime, set, &mut staged, inputs)?;
        device.staged = staged.flush();
        // Then, over what the host wrote, what earlier forwards wrote on the device.
        device_copies(runtime, set, inputs, &mut staged);
        device.device = staged.flush();
        // After everything on the encoder so far: it wrote what the device inputs read, and may
        // read this worker's runtime inputs or run in its arena (a guest's).
        let all = MTLStages::Dispatch | MTLStages::Blit;
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
            all,
            all,
            MTL4VisibilityOptions::Device,
        );
        let select = &mut staging.get_mut(onto.slot).select;
        encode_device_writes(enc, select, &self.select, device);
        worker
            .run_bucket_mtl4(
                &bucket,
                inputs.num_seqs() as u32,
                inputs.sampled_row_count(),
                inputs.reads,
                enc,
                set,
            )
            .map_err(ForwardError::Worker)?;
        #[cfg(feature = "metal-trace")]
        {
            let dispatches = worker.count_dispatches(&bucket);
            eprintln!(
                "[forward-onto bucket_m={} num_tokens={} mtl4 dispatches={dispatches}]",
                bucket.row().bucket_m,
                bucket.tokens(),
            );
        }
        onto.row = bucket.row();
        Ok(())
    }
}

impl<W: CanonicalParams + BakedBuckets> MetalWorkerPool<W> {
    /// Lazily commit the allocator's residency sets on the pool's first forward — gated with an
    /// atomic bool so the one-time commit isn't repeated across thousands of forwards. The pool's
    /// MTL4 queue holds the sets for every command buffer committed to it.
    ///
    /// commit() applies any inserts queued by `register_mmap` / arena push /
    /// `gpu_worker::initialize_cache`'s KV-cache wiring (~125ms on Llama-3.2-3B's 4.7 GB KV pool).
    /// Done here rather than in init_cache so it overlaps with the pool build / first-dispatch
    /// encoding instead of blocking the engine init path. The weights set too: when it is a
    /// distinct un-wired set (default), its inserts — including weight-memcpy arenas added at load
    /// — take effect only on commit; without this the un-wired weight buffers are not resident and
    /// the GPU reads garbage. No-op when it aliases the wired set (WeightResidency::Wired).
    fn attach_residency(&self) {
        use std::sync::atomic::Ordering::AcqRel;
        if !self.residency_attached.swap(true, AcqRel) {
            self.allocator.residency().commit();
            self.allocator.weights_residency().commit();
        }
    }

    fn spawn_worker(
        &self,
        share: &ArenaShare,
        ranks: &ArenaRanks,
    ) -> Result<Spawned<W>, WorkerError> {
        let host = match share {
            ArenaShare::In(host) => &**host,
            ArenaShare::Own | ArenaShare::Hosts(_) => &HostArena::default(),
        };
        let runtime = self.runtime_factory.build(&self.device, host);
        let worker = MetalWorker::<W>::new_with_residency(
            self.device.clone(),
            &self.arena_layout,
            &self.bucket_tapes,
            &self.pipelines,
            &self.sources,
            &runtime,
            Some(self.allocator.residency()),
            self.decode_rows,
            share,
            ranks,
            self.sparse_plan.as_ref(),
        )?;
        // The most a step's forwards played onto another's command buffer stage, in the onto set.
        let onto = runtime.onto_staging;
        Ok(Spawned(Box::new(PooledWorker {
            worker,
            runtime,
            staging: PerSet::new(|_| Region::new(&self.device, onto)),
            staged_ops: Vec::with_capacity(onto.ops()),
            device: DeviceWrites::default(),
        })))
    }

    /// What the first worker shares with the pool's guest ([`HostArena`]), out of the pool or not:
    /// the guest builds its pool in it once, and every forward of it follows this pool's — an MTP
    /// head's even on the command buffer of the target forward that holds the worker. Shared, not
    /// copied: the one the pool built.
    pub fn hosted(&self) -> &Arc<HostArena> {
        &self.hosting
    }

    /// What the pool is to the arena it runs in: a guest's host reads none of its slots.
    pub fn role(&self) -> ArenaRole {
        self.role
    }

    fn checkin(&self, pooled: Spawned<W>) {
        let mut inner = self.inner.lock().unwrap();
        inner.available.push(pooled);
        // Wake exactly one waiter — at most one of them can claim
        // this worker, the others stay blocked.
        self.cv.notify_one();
    }
}

/// Encode what the device writes at the head of a forward ([`DeviceWrites`]) onto `enc`, in
/// order — each `select_rows` dispatch over the region `table` binds ([`Staged`]), behind the
/// writes before it — then a barrier before the dispatches that read them.
fn encode_device_writes(
    enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    table: &mut crate::select_rows::SelectTable,
    select: &crate::off_tape::OffTapePipeline<{ crate::kernel_bindings::SELECT_ROWS }>,
    device: &DeviceWrites,
) {
    use objc2_metal::{MTL4VisibilityOptions, MTLStages};
    let mut wrote = false;
    for f in device.dispatches() {
        // Its barrier orders it after the writes before it.
        crate::select_rows::encode_select_rows(select, table, enc, (f.region, f.ops), f.count);
        wrote = true;
    }
    // The forward's dispatches read what they wrote.
    if wrote {
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
            MTLStages::Dispatch,
            MTLStages::Dispatch,
            MTL4VisibilityOptions::Device,
        );
    }
}

/// A table's words as the bytes the staged region holds.
fn bytemuck_words(words: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding; the slice covers exactly its words' bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

/// What a model's forwards encoded onto another pool's command buffer read of the model itself:
/// its pool reaches them through its worker type, so an [`Onto`] — which erases that type — reads
/// them from the pool its worker came from, never from a model its caller names.
pub trait ForwardsOnto {
    /// The width of the logits rows a forward leaves (its lm_head's; an encoder's hidden width).
    const VOCAB: u32;

    /// Run `run` over the forward inputs of `ctx`, its token inputs cut at `stride`.
    ///
    /// # Safety
    /// `ctx`'s views point at live memory of the shapes it names, as for the model's forward.
    unsafe fn with_forward_inputs<R>(
        stride: TokenStride,
        ctx: &ForwardCtx<'_>,
        num_tokens: NumTokens,
        run: impl FnOnce(&ForwardInputs<'_>) -> R,
    ) -> R;
}

/// The worker [`MetalWorkerPool::forward_onto`] took to encode forwards onto another pool's
/// command buffer ([`Self::then`]), out of its pool until this drops — which may be once they are
/// encoded, before that command buffer is done: they stage through the worker's region of the
/// ring slot that command buffer is committed through, which no later checkout takes before a
/// command buffer committed through that slot again — begun only once this one is done.
///
/// Only [`MetalWorkerPool::forward_onto`] makes one, so every `Onto` holds a worker its pool
/// took and gives back exactly once: a forward after it before it was begun, a second hand-back
/// and a forgotten one are none a caller can write. The pool's worker type is erased behind its
/// pool ([`OntoPool`]) — no box: the worker stays at the address its pool spawned it at — and
/// everything of that type a forward reads (its inputs, its logits' width) is the pool's, so an
/// `Onto` needs no model beside it, and none can be the wrong one.
pub struct Onto<'p> {
    /// The pool the worker came from, which alone reads it back as its own type.
    pool: &'p dyn OntoPool,
    /// The worker, a `PooledWorker<W>` of `pool`'s `W`, out of its pool.
    worker: std::ptr::NonNull<()>,
    /// The ring slot the command buffer its forwards are played onto is committed through: the
    /// worker's region their input writes take.
    slot: SetIx<RingSets>,
    /// The bucket row the last forward ran.
    row: &'static MetalBucketSpec,
}

impl Onto<'_> {
    /// Encode the forward of `ctx` on the same worker onto `enc` — the same command buffer's — after
    /// what is on it, the forwards before it among that, with its input writes at its head, built
    /// by its pool's model ([`ForwardsOnto`]).
    ///
    /// # Safety
    /// As [`MetalWorkerPool::forward_onto`].
    pub unsafe fn then(
        &mut self,
        ctx: &OntoCtx<'_>,
        num_tokens: NumTokens,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), ForwardError> {
        let pool = self.pool;
        // SAFETY: `self.worker` is the one `pool` took ([`MetalWorkerPool::forward_onto`]); `ctx`
        // the caller's.
        unsafe { pool.then(self, ctx, num_tokens, enc) }
    }

    /// What the last forward left, in the worker's buffers once the command buffer is done: its
    /// final hidden states and logits (the bucket row's backbone and terminal slots), the logits'
    /// width, and a DFlash2 drafter's selection.
    pub fn outputs(&self) -> OntoOutputs<'_> {
        use crate::dflash2::DraftOutput as O;
        // SAFETY: `self.worker` is the one `self.pool` took, held while `self` is.
        let (arena, runtime) = unsafe { self.pool.parts(self.worker) };
        OntoOutputs {
            hidden: &arena[self.row.backbone_slot as usize],
            logits: &arena[self.row.terminal_slot as usize],
            vocab: crate::tape::ids::LogitsWidth(self.pool.vocab()),
            draft_selection: runtime.draft.as_ref().map(|d| &d.persistent).map(|d| {
                DraftSelection {
                    tokens: d.output(O::Tokens),
                    candidates: d.output(O::Candidates),
                    q_probs: d.output(O::QProbs),
                    confidence: d.output(O::Confidence),
                    verify_rows: d.output(O::VerifyRows),
                }
            }),
        }
    }
}

impl Drop for Onto<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.worker` is the one `self.pool` took, given back once, here.
        unsafe { self.pool.give_back(self.worker) }
    }
}

/// A [`MetalWorkerPool`] as an [`Onto`] reaches it, its worker type erased: each call reads the
/// worker back as the pool's own, and the model facts as its worker type's ([`ForwardsOnto`]).
trait OntoPool {
    /// Encode the forward of `ctx` on `onto`'s worker ([`Onto::then`]).
    ///
    /// # Safety
    /// `onto`'s worker is one this pool's [`MetalWorkerPool::forward_onto`] took; `ctx` as there.
    unsafe fn then(
        &self,
        onto: &mut Onto<'_>,
        ctx: &OntoCtx<'_>,
        num_tokens: NumTokens,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), ForwardError>;

    /// `worker`'s arena and runtime bindings.
    ///
    /// # Safety
    /// `worker` is one this pool's [`MetalWorkerPool::forward_onto`] took; the references live no
    /// longer than it is out of the pool.
    unsafe fn parts(
        &self,
        worker: std::ptr::NonNull<()>,
    ) -> (&[Buffer], &RuntimeBindings<OntoSets>);

    /// The width of the logits rows its forwards leave ([`ForwardsOnto::VOCAB`]).
    fn vocab(&self) -> u32;

    /// `worker` goes back to the pool.
    ///
    /// # Safety
    /// As [`Self::parts`], once a worker.
    unsafe fn give_back(&self, worker: std::ptr::NonNull<()>);
}

impl<W: CanonicalParams + BakedBuckets<Sets = OntoSets> + ForwardsOnto> OntoPool
    for MetalWorkerPool<W>
{
    unsafe fn then(
        &self,
        onto: &mut Onto<'_>,
        ctx: &OntoCtx<'_>,
        num_tokens: NumTokens,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), ForwardError> {
        // SAFETY: the caller's.
        unsafe {
            W::with_forward_inputs(self.stride(), ctx.ctx(), num_tokens, |inputs| {
                let bucket = self.bucket_for(inputs)?;
                self.encode_onto(onto, bucket, inputs, enc)
            })
        }
    }

    unsafe fn parts(
        &self,
        worker: std::ptr::NonNull<()>,
    ) -> (&[Buffer], &RuntimeBindings<OntoSets>) {
        // SAFETY: the caller's — a `PooledWorker<W>` of this pool's, out of it.
        let pooled = unsafe { worker.cast::<PooledWorker<W>>().as_ref() };
        (&pooled.worker.arena, &pooled.runtime)
    }

    fn vocab(&self) -> u32 {
        W::VOCAB
    }

    unsafe fn give_back(&self, worker: std::ptr::NonNull<()>) {
        // SAFETY: the caller's — the box `forward_onto` leaked, reclaimed once.
        let pooled = unsafe { Box::from_raw(worker.cast::<PooledWorker<W>>().as_ptr()) };
        self.checkin(Spawned(pooled));
    }
}

/// A commit feedback handler: what Metal calls with how a command buffer went.
type FeedbackHandler =
    block2::RcBlock<dyn Fn(std::ptr::NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>)>;

/// A commit slot's feedback handler, built once with it ([`CommitSlot::new`]): it delivers how each
/// command buffer committed from the slot went into `record` — its GPU execution error (e.g.
/// kIOGPUCommandBufferCallbackErrorOutOfMemory), or that it had none. Every wait waits for it — a
/// silently-failed command buffer otherwise produces all-zero outputs and degenerate logits (the
/// macOS 26.5.1 Qwen3.5-MoE "!!!!" failure mode).
fn feedback_handler(record: std::sync::Arc<CommitRecord>) -> FeedbackHandler {
    let err_slot = record;
    block2::RcBlock::new(
        move |feedback: std::ptr::NonNull<
            objc2::runtime::ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>,
        >| {
            use objc2_metal::MTL4CommitFeedback as _;
            let fb = unsafe { feedback.as_ref() };
            if let Some(e) = fb.error() {
                let msg = format!("{e}");
                eprintln!("[scratchy-target-metal] GPU COMMIT ERROR: {msg}");
                // Dump the FULL NSError — code/domain/userInfo. MTL
                // folds the faulting-encoder label + GPU fault info
                // into userInfo (MTLCommandBufferEncoderInfoErrorKey),
                // which the bare Display ("...error 1.") drops. This
                // is the only signal that names WHICH dispatch faulted.
                eprintln!(
                    "[scratchy-target-metal] GPU COMMIT ERROR code={} domain={}",
                    e.code(),
                    e.domain(),
                );
                // userInfo carries NSUnderlyingError /
                // NSMultipleUnderlyingErrorsKey whose NESTED NSError
                // userInfo holds the real per-encoder fault reason.
                // Debug prints only pointers; NSObject `description`
                // recurses and renders the whole tree.
                {
                    use objc2::runtime::AnyObject;
                    let ui = e.userInfo();
                    let ui_obj: &AnyObject = &ui;
                    let desc: objc2::rc::Retained<objc2_foundation::NSString> =
                        unsafe { objc2::msg_send![ui_obj, description] };
                    eprintln!("[scratchy-target-metal] GPU COMMIT ERROR userInfo: {desc}");
                }
                err_slot.deliver(Delivered::Err(msg));
            } else {
                let seconds = (fb.GPUEndTime() - fb.GPUStartTime()).max(0.0);
                err_slot.deliver(Delivered::Ok(super::forward::GpuSpan(
                    std::time::Duration::from_secs_f64(seconds),
                )));
            }
        },
    )
}

/// One commit's options, carrying its slot's `handler`. Options are made a commit: an options
/// object reused for a second commit never calls its handler again (macOS 26: the slot's next wait
/// never heard its word), so this one allocation a commit stays. The options retain the handler
/// ("references your commit feedback handler after you add it"), which is built once.
fn commit_options(
    handler: &FeedbackHandler,
) -> objc2::rc::Retained<objc2_metal::MTL4CommitOptions> {
    let options = objc2_metal::MTL4CommitOptions::new();
    // SAFETY: a live handler block of the signature `addFeedbackHandler` calls.
    unsafe { options.addFeedbackHandler(block2::RcBlock::as_ptr(handler) as _) };
    options
}

/// Write a forward's inputs into step input set `set`, which no command buffer reads (a ring
/// slot's, its last command buffer done), in place, and stage what the device writes at the head
/// of its command buffer in `staged` — a deferred step's sampler inputs first, as an earlier
/// command buffer may still be sampling from their buffers; then the bytes earlier forwards wrote
/// on the device; then the inputs that depend on how many drafts the step before kept, picked
/// there ([`crate::select_rows`]) — and set the per-step values its dispatch reads.
fn write_step<'w, W: CanonicalParams + BakedBuckets<Sets = RingSets>>(
    pooled: &'w mut PooledWorker<W>,
    set: SetIx<RingSets>,
    staged: &mut Staged<'_>,
    inputs: &ForwardInputs<'_>,
) -> Result<Written<'w, PooledWorker<W>>, ForwardError> {
    {
        let PooledWorker {
            worker,
            runtime,
            device,
            ..
        } = &mut *pooled;
        device.clear();
        if let Some(params) = inputs.deferred.and_then(|d| d.params.as_ref()) {
            params.write(staged);
            device.staged = staged.flush();
        }
        write_inputs(worker, runtime, set, &mut InPlace(()), inputs)?;
        // Each in a dispatch of its own, behind the one before (a selection may land a uniform
        // over the sampler inputs', or a token over a device input's): the bytes earlier forwards
        // wrote on the device, then the selections.
        device_copies(runtime, set, inputs, staged);
        device.device = staged.flush();
        if let Some(d) = inputs.deferred {
            select(runtime, set, &d.selections, staged);
            device.selected = staged.flush();
        }
    }
    let pooled: &'w PooledWorker<W> = pooled;
    Ok(Written::Step {
        set,
        device: &pooled.device,
        then: pooled,
    })
}

/// The buffer of `set` a device write `into` lands in, or the drafter's retained counts, which only
/// the device writes, in command-buffer order, so one serves every forward.
fn device_input<K: SetRole>(
    runtime: &RuntimeBindings<K>,
    set: SetIx<K>,
    into: DeviceInputInto,
) -> &Buffer {
    let inputs = runtime.sets.get(set);
    match into {
        DeviceInputInto::InputIds => inputs.input_ids.buffer(),
        DeviceInputInto::TargetHidden => inputs.target_hidden.buffer(),
        DeviceInputInto::Positions => inputs.positions.buffer(),
        DeviceInputInto::SlotMapping => inputs.slot_mappings[0].buffer(),
        DeviceInputInto::SlidingSlotMapping(n) => inputs.slot_mappings[1 + usize::from(n)].buffer(),
        DeviceInputInto::SeqUsedK => inputs.seq_used_k.buffer(),
        DeviceInputInto::RopeRows => inputs.mrope_cos_sin.buffer(),
        DeviceInputInto::GdnSteps => inputs.gdn_is_fresh.buffer(),
        DeviceInputInto::DraftRetained => &runtime.drafter().persistent.retained,
    }
}

/// Stage the forward's copies of what earlier forwards wrote on the device, into `set`.
fn device_copies<K: SetRole>(
    runtime: &RuntimeBindings<K>,
    set: SetIx<K>,
    inputs: &ForwardInputs<'_>,
    staged: &mut Staged<'_>,
) {
    for input in inputs.device_inputs {
        let to = device_input(runtime, set, input.into);
        (staged.ops).extend(SelectOp::copies(&input.src, to, input.at));
    }
}

/// Stage a deferred forward's selections: their tables, in one run, then each one's op.
fn select<K: SetRole>(
    runtime: &RuntimeBindings<K>,
    set: SetIx<K>,
    selections: &crate::select_rows::Selections,
    staged: &mut Staged<'_>,
) {
    use crate::select_rows::SelectFrom;
    let words = bytemuck_words(selections.words());
    let tables = match words.is_empty() {
        true => 0,
        false => {
            let at = staged.region.staging.table(words.len());
            staged.region.bytes(at, words.len()).copy_from_slice(words);
            at
        }
    };
    for s in selections.iter() {
        let src_at = match &s.source {
            SelectFrom::Table(table) => tables + table.start * size_of::<u32>(),
            SelectFrom::Device(_) => 0,
        };
        let lands = s.lands(&|into| device_input(runtime, set, into));
        (staged.ops).push(SelectOp::new(src_at, s, lands));
    }
}

/// Write a forward's host inputs into `runtime`'s step input set `set` through `sink`, cover what
/// the device writes of them, and set the per-step values its dispatch reads.
fn write_inputs<W: CanonicalParams + BakedBuckets>(
    worker: &MetalWorker<W>,
    runtime: &mut RuntimeBindings<W::Sets>,
    set: SetIx<W::Sets>,
    sink: &mut impl Sink,
    inputs: &ForwardInputs<'_>,
) -> Result<(), ForwardError> {
    use std::sync::atomic::Ordering::Relaxed;
    let RuntimeBindings {
        sets, int8, draft, ..
    } = runtime;
    // A drafter's cycle inputs in the set.
    let draft = draft.as_mut().map(|d| d.inputs.get_mut(set));
    let set = sets.get_mut(set);
    // The classes' pages: only an attention reads paged KV; a model without one has neither pages
    // nor block tables a reader walks by them.
    let pages = W::FACTS
        .attention()
        .map(|a| (a.base().page().get(), a.global().page().get()));
    let smallest = pages.map_or(1, |(base, global)| base.min(global));
    write_runtime_inputs(set, int8.as_ref(), inputs, smallest, sink)?;
    if let Some(d) = inputs.draft {
        write_draft_inputs(draft, d, sink)?;
    }
    worker
        .draft_cycle
        .store(inputs.draft.is_some_and(|d| d.cycle), Relaxed);
    // No sequence holds more rows than a verify lane.
    let lane = crate::op_abi::METAL_LANE_VERIFY_ROWS;
    worker.lane_rows.store(
        (inputs.cu_seqlens_q().windows(2)).all(|w| w[1].saturating_sub(w[0]) <= lane),
        Relaxed,
    );
    let device_hidden = (inputs.device_inputs.iter())
        .filter(|d| d.into == DeviceInputInto::TargetHidden)
        .map(|d| d.at + d.src.words().bytes())
        .max();
    if let (None, Some(len)) = (inputs.target_hidden, device_hidden) {
        let hidden = &mut set.target_hidden;
        let bytes_available = hidden.buffer().length();
        (hidden.cover(len, sink)).map_err(|bytes_needed| ForwardError::BufferTooSmall {
            kind: "target_hidden",
            bytes_needed,
            bytes_available,
        })?;
    }
    // The paged-attention steps' widths, over the classes' pages. Only an attention's steps read
    // them; a model without one has neither pages nor those steps.
    if let Some((_, global)) = pages {
        worker
            .kv_stage_max_blocks
            .store(live_block_width(inputs, smallest), Relaxed);
        worker
            .unrotated_blocks
            .store(step_has_unrotated_blocks(inputs, global), Relaxed);
    }
    let plain = |c: &u32| scratchy_state_decoder_gdn::pool::GdnStep::decode(*c).is_plain();
    worker.gdn_plain.store(
        inputs
            .gdn_is_fresh
            .is_none_or(|codes| codes.iter().all(plain)),
        Relaxed,
    );
    // A plain sequence over more than one row: a prefill chunk, which the pipelined scan runs.
    let cu = inputs.cu_seqlens_q();
    let rows = |i: usize| {
        (cu.get(i + 1).zip(cu.get(i)))
            .map(|(end, start)| end.saturating_sub(*start))
            .unwrap_or(0)
    };
    worker.gdn_plain_rows.store(
        inputs
            .gdn_is_fresh
            .is_none_or(|codes| (codes.iter().enumerate()).any(|(i, c)| plain(c) && rows(i) > 1)),
        Relaxed,
    );
    Ok(())
}

/// Write `src` at the head of `input` through `sink`, every byte past it its padding.
fn write_input<P: Padding>(
    kind: &'static str,
    input: &mut Input<P>,
    src: &[u8],
    sink: &mut impl Sink,
) -> Result<(), ForwardError> {
    let bytes_available = input.buffer().length();
    (input.write(src, sink)).map_err(|bytes_needed| ForwardError::BufferTooSmall {
        kind,
        bytes_needed,
        bytes_available,
    })
}

/// Write the `len` bytes `fill` makes at the head of `input` through `sink`, every byte past them
/// its padding.
fn write_input_with<P: Padding>(
    kind: &'static str,
    input: &mut Input<P>,
    len: usize,
    sink: &mut impl Sink,
    fill: impl FnOnce(&mut [u8]),
) -> Result<(), ForwardError> {
    let bytes_available = input.buffer().length();
    (input.write_with(len, sink, fill)).map_err(|bytes_needed| ForwardError::BufferTooSmall {
        kind,
        bytes_needed,
        bytes_available,
    })
}

/// A drafter's per-forward inputs into its cycle inputs in a step input set (`buffers`, `None`
/// for a model that is no drafter): each lane's ring slot and policy. A lane past them reads
/// zeros: ring slot 0, a greedy policy.
fn write_draft_inputs(
    buffers: Option<&mut DraftInputBuffers>,
    draft: super::DraftInputs<'_>,
    sink: &mut impl Sink,
) -> Result<(), ForwardError> {
    let buffers = buffers.ok_or(ForwardError::BufferTooSmall {
        kind: "draft inputs to a model that is no drafter",
        bytes_needed: 1,
        bytes_available: 0,
    })?;
    write_input(
        "draft ring slots",
        &mut buffers.ring_slots,
        bytemuck_words(draft.ring_slots),
        sink,
    )?;
    // Each lane's params, `LANE_WORDS` little-endian words, written where they land.
    const LANE_WORDS: usize = crate::dflash2::LANE_PARAM_WORDS;
    let len = draft.lane_params.len() * LANE_WORDS * 4;
    write_input_with(
        "draft lane params",
        &mut buffers.lane_params,
        len,
        sink,
        |out| {
            let lanes = out.as_chunks_mut::<{ LANE_WORDS * 4 }>().0;
            for (p, out) in (draft.lane_params.iter()).zip(lanes) {
                let [seed_lo, seed_hi] = p.seed.words();
                let (fixed, per_row) = (p.cost.fixed.to_bits(), p.cost.per_row.to_bits());
                let words: [u32; LANE_WORDS] = [
                    p.temperature.to_bits(),
                    p.sampling,
                    p.maximum,
                    p.remaining,
                    seed_lo,
                    seed_hi,
                    p.position,
                    fixed,
                    per_row,
                ];
                for (out, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                    *out = word.to_le_bytes();
                }
            }
        },
    )
}

/// Whether some sequence of the step has an unrotated (bit-31, span) block
/// among the blocks it uses, in the full KV group's block table.
fn step_has_unrotated_blocks(inputs: &ForwardInputs<'_>, block_size: u32) -> bool {
    let Some(tokens) = inputs.tokens().filter(|t| !t.block_table().is_empty()) else {
        return false;
    };
    let used = LiveBlocks::new(tokens.seqused_k(), block_size);
    (tokens.block_table().chunks(tokens.stride().get() as usize))
        .enumerate()
        .any(|(i, row)| {
            row[..used.used(i).min(row.len())]
                .iter()
                .any(|b| b & crate::UNROTATED_BLOCK_BIT != 0)
        })
}

/// The grid width, in blocks, of the kernels that walk a sequence's block-table row and exit past
/// its `seq_used_k` (`KvStage`, `RopeOnce*`): the blocks the step's longest sequence spans
/// at `block_size` (the model's smallest), within the row. The row is the KV cap rung's width,
/// which follows the pool (16384 blocks for a large Mac's Gemma 4 pool), not the context; every
/// block past the longest sequence's is one those kernels exit on. 0 without a block table: the
/// dispatch keeps its baked grid.
fn live_block_width(inputs: &ForwardInputs<'_>, block_size: u32) -> u32 {
    let Some(tokens) = inputs.tokens().filter(|t| !t.block_table().is_empty()) else {
        return 0;
    };
    let (stride, used) = (
        tokens.stride().get(),
        LiveBlocks::new(tokens.seqused_k(), block_size),
    );
    let longest = (0..tokens.seqused_k().len()).map(|i| used.used(i)).max();
    longest.map_or(stride, |blocks| (blocks as u32).min(stride))
}

/// Write each present input slice into its step input of `set` through `sink` ([`Input::write`]:
/// only what the last forward wrote past it is re-padded). Validates length first; on overflow
/// returns [`ForwardError::BufferTooSmall`].
fn write_runtime_inputs(
    set: &mut InputSet,
    int8: Option<&Int8KvBuffers>,
    inputs: &ForwardInputs<'_>,
    // The smallest page any KV-cache group's blocks hold, in tokens.
    page: u32,
    sink: &mut impl Sink,
) -> Result<(), ForwardError> {
    // A vision tower has no tokens: its ids and positions are empty, so past nothing, zero.
    let tokens = inputs.tokens();
    let (input_ids, positions) = tokens.map_or((&[][..], &[][..]), |t| {
        (t.input_ids(), t.positions().one_per_token())
    });
    write_input("input_ids", &mut set.input_ids, bytes_of(input_ids), sink)?;
    write_input("positions", &mut set.positions, bytes_of(positions), sink)?;
    // Per-KV-cache-group slot_mappings (vLLM hybrid layout). Padding lanes
    // get sentinel `u32::MAX` so the rope_append kernel early-outs before
    // writing the paged K/V cache. Zero-fill would otherwise route every
    // padding token's K projection into cache slot 0, overwriting the real
    // K of position 0 (each padding token has positions[t]=0 / input_ids[t]=0,
    // so they all write K_proj(token 0) to slot 0, racing with — and winning
    // against — the real position-0 write).
    for (g, s) in tokens.iter().flat_map(|t| t.slot_mappings()).enumerate() {
        write_input("slot_mapping", &mut set.slot_mappings[g], bytes_of(s), sink)?;
    }
    write_input(
        "cu_seqlens_q",
        &mut set.cu_seqlens_q,
        bytes_of(inputs.cu_seqlens_q()),
        sink,
    )?;
    if let Some(t) = tokens {
        write_input(
            "seq_used_k",
            &mut set.seq_used_k,
            bytes_of(t.seqused_k()),
            sink,
        )?;
    }
    // Span labels for block-diagonal attention: past the labels, zero — so a forward without
    // spans leaves it all-zero ⇒ the kernel's span mask is a no-op. The prefill kernel READS
    // span_ids under ATTN_ROR (every rope-on-read pipeline) whether or not the forward has spans:
    // labels left from a prior forward would make a query's q_span mismatch every key →
    // fully-masked rows → NaN/crash. Label 0 = attends-all = mask inert.
    let spans = inputs.span_ids.unwrap_or(&[]);
    write_input("span_ids", &mut set.span_ids, bytes_of(spans), sink)?;
    #[cfg(feature = "metal-trace")]
    {
        if let Some(s) = tokens.map(|t| t.block_table()) {
            eprintln!(
                "[runtime] block_table[0][0..min(8,len)] = {:?} (len={})",
                &s[..s.len().min(8)],
                s.len(),
            );
        }
        eprintln!(
            "[runtime] num_tokens = {} input_ids[0..min(8,len)] = {:?} positions[0..min(8,len)] = {:?}",
            inputs.num_tokens().get(),
            &input_ids[..input_ids.len().min(8)],
            &positions[..positions.len().min(8)],
        );
    }
    // Per-KV-cache-group block tables (group 0 = full, then sliding): one row per sequence, each
    // the KV cap rung's width, the stride the tapes read them at ([`TokenInputs::new`] cut them
    // so, at this pool's) — each row written up to its live blocks ([`LiveBlocks`]).
    if let Some(t) = tokens {
        let (stride, live) = (
            t.stride().get() as usize,
            LiveBlocks::new(t.seqused_k(), page),
        );
        for (g, s) in t.block_tables().enumerate() {
            let table = &mut set.block_tables[g];
            let bytes_available = table.buffer().length();
            (table.write(s, stride, &live, sink)).map_err(|bytes_needed| {
                ForwardError::BufferTooSmall {
                    kind: "block_table",
                    bytes_needed,
                    bytes_available,
                }
            })?;
        }
    }
    // The int8 stores hold every group's blocks, mapped as the pool grows: a block past them is
    // un-wired, and a GPU read of that hangs past the watchdog rather than faulting.
    if let Some(int8) = int8 {
        let mapped = int8.mapped.load(std::sync::atomic::Ordering::Relaxed);
        let named = (tokens.iter().flat_map(|t| t.block_tables()))
            .flat_map(|t| t.iter())
            .map(|&b| b & !crate::UNROTATED_BLOCK_BIT)
            .max();
        if let Some(block) = named.filter(|&b| b as usize >= mapped) {
            return Err(ForwardError::KvNotMapped { block, mapped });
        }
    }
    // The forward's actual num_tokens: the MoE sort counts the step's live pairs from it.
    write_input(
        "num_tokens",
        &mut set.num_tokens_u32,
        bytes_of(&[inputs.num_tokens().get()]),
        sink,
    )?;
    // The rows the forward samples: the lm_head slice gathers them and puts them back, a
    // compaction moves their logits to the front.
    let sampled = inputs.sampled_rows;
    write_input(
        "num_sample_rows",
        &mut set.num_sample_rows_u32,
        bytes_of(&[sampled.len() as u32]),
        sink,
    )?;
    write_input(
        "sampled_rows",
        &mut set.sample_indices,
        bytes_of(sampled),
        sink,
    )?;
    // GDN per-forward indices (hybrid arches only): a `GdnSeqSlots` record
    // (6 i32s) + a u32 step code per batched sequence in cu_seqlens order.
    if let Some(idx) = inputs.gdn_state_indices {
        // i32 and u32 share the 4-byte layout the kernels read as int.
        let as_u32 = unsafe { std::slice::from_raw_parts(idx.as_ptr() as *const u32, idx.len()) };
        write_input(
            "gdn_state_indices",
            &mut set.gdn_state_indices,
            bytes_of(as_u32),
            sink,
        )?;
    }
    if let Some(fresh) = inputs.gdn_is_fresh {
        write_input("gdn_is_fresh", &mut set.gdn_is_fresh, bytes_of(fresh), sink)?;
    }
    // Vision externs (vision-tower arches only). Copied verbatim as
    // bytes — `freqs` is f32, `pixels` is the model dtype (bf16); the
    // runtime buffers are untyped and the kernels reinterpret.
    if let Some(b) = inputs.vision_rope_freqs {
        write_input("vision_rope_freqs", &mut set.vision_rope_freqs, b, sink)?;
    }
    if let Some(b) = inputs.pixels {
        write_input("pixels", &mut set.pixels, b, sink)?;
    }
    if let Some(b) = inputs.pos_embeds {
        write_input("pos_embeds", &mut set.vision_pos_embeds, b, sink)?;
    }
    if let Some(b) = inputs.target_hidden {
        write_input("target_hidden", &mut set.target_hidden, b, sink)?;
    }
    // Qwen2.5-VL windowed-attention externs (i32/u32 bytes, verbatim).
    if let Some(b) = inputs.vision_cu_seqlens_full {
        write_input(
            "vision_cu_seqlens_full",
            &mut set.vision_cu_seqlens_full,
            bytes_of(b),
            sink,
        )?;
    }
    if let Some(b) = inputs.vision_cu_seqlens_window {
        write_input(
            "vision_cu_seqlens_window",
            &mut set.vision_cu_seqlens_window,
            b,
            sink,
        )?;
    }
    if let Some(b) = inputs.vision_window_index {
        write_input("vision_window_index", &mut set.vision_window_index, b, sink)?;
    }
    if let Some(b) = inputs.vision_reverse_indices {
        write_input(
            "vision_reverse_indices",
            &mut set.vision_reverse_indices,
            b,
            sink,
        )?;
    }
    if let Some(b) = inputs.vision_position_ids {
        write_input("vision_position_ids", &mut set.vision_position_ids, b, sink)?;
    }
    // Multimodal splice (MM-bearing batches only). mm_embeds = the
    // projected vision output (bytes); mm_dst_rows = per-row dst (u32).
    if let Some(b) = inputs.mm_embeds {
        write_input("mm_embeds", &mut set.mm_embeds, b, sink)?;
    }
    // Each recipe's bytes, `len` of them, written by `fill` where they land, every byte past
    // them padding.
    if let Some(d) = inputs.mm_dst_rows {
        write_input_with("mm_dst_rows", &mut set.mm_dst_rows, d.len(), sink, |out| {
            d.fill(out)
        })?;
    }
    // MRoPE cos/sin override (MRoPE text decoders only). Bytes in the
    // rope kernel's element dtype; the worker binds it at the cos/sin slot.
    if let Some(r) = inputs.mrope_cos_sin {
        write_input_with(
            "mrope_cos_sin",
            &mut set.mrope_cos_sin,
            r.len(),
            sink,
            |out| r.fill(out),
        )?;
    }
    Ok(())
}

/// `src`'s bytes.
fn bytes_of(src: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding and every byte of it is initialized.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::select_rows::Sectioned;

    /// `words`, a section each, written in a buffer pinned in `residency`: what an earlier forward
    /// left on the device.
    fn laid<const N: usize>(
        device: &Device,
        residency: &crate::residency::MetalResidencySet,
        words: [&[u32]; N],
    ) -> Sectioned<N> {
        let laid = Sectioned::lay(&mut Vec::new(), words.map(size_of_val), device, residency);
        let base = laid.buffer().gpuAddress();
        let host = laid.buffer().contents().as_ptr().cast::<u8>();
        for (words, at) in words.iter().zip(laid.addresses()) {
            // SAFETY: its section, inside the buffer, which no command buffer reads yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    host.add((at - base) as usize),
                    size_of_val(*words),
                );
            }
        }
        laid
    }
    use crate::interpreter::metal::__re::{Buffer, MTLDevice, MTLResourceOptions};
    use crate::interpreter::metal::lowered::{
        Binding, DispatchShape, KernelId, LoweredCommand, LoweredMetalTape, WeightTensor,
    };
    use crate::interpreter::metal::runtime::RING_SLOTS;
    use crate::interpreter::metal::{
        DraftBindings, DraftRuntimeBuffers, DrafterInputs, ForwardRows, InputSetLayout, InputSets,
        InputTables, KvSlots, OntoPlays, Positions, StepTokens,
    };
    use crate::tape::ids::{LayerId, SourceIx};
    use scratchy_layers::RmsNorm;
    use scratchy_tensors::{DType, DeviceAllocator, GpuTensor};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    /// The rows a step of at most 9 one-row sequences samples, its first `n` for `n` rows: every
    /// row, each its sequence's last.
    const EVERY_ROW: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];

    /// No KV slot — the sentinel a token's KV write skips — for each token of a test step.
    const NO_SLOT: [u32; 9] = [u32::MAX; 9];

    /// A test step's rows: `step` cut to its shape at a test pool's stride.
    fn step_rows(step: StepTokens<'_>) -> ForwardRows<'_> {
        ForwardRows::Tokens(TokenStride::of_pool(MaxBlocksPerSeq(128)).tokens(step))
    }

    /// `ids`' tokens at `positions` as one sequence, its keys its own: writing no KV, reading no
    /// block table.
    fn one_sequence<'a>(ids: &'a [u32], positions: &'a [u32]) -> ForwardRows<'a> {
        let kv = KvSlots {
            slot_mapping: &NO_SLOT,
            seqused_k: &bounds_of(ids)[1..],
            block_table: &[],
            sliding_slot_mappings: &[],
            sliding_block_tables: &[],
        };
        step_rows(StepTokens {
            num_tokens: NumTokens(ids.len() as u32),
            input_ids: ids,
            positions: Positions::Flat(positions),
            cu_seqlens_q: bounds_of(ids),
            kv,
        })
    }

    /// The row bounds (`cu_seqlens_q`) of [`one_sequence`] over `ids`.
    fn bounds_of(ids: &[u32]) -> &'static [u32] {
        const BOUNDS: [[u32; 2]; 10] = [
            [0, 0],
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [0, 5],
            [0, 6],
            [0, 7],
            [0, 8],
            [0, 9],
        ];
        &BOUNDS[ids.len()]
    }

    /// The test tapes' variant: `TestWeights`' block capacity.
    const TEST_VARIANT: TapeVariant = TapeVariant {
        cap: MaxBlocksPerSeq(TestWeights::MAX_BLOCKS_PER_SEQ),
    };

    /// Test fixture: holds `CanonicalParams` constants AND the layer
    /// its one model source resolves to. Pool tests only exercise
    /// RmsNorm bindings (the `synthetic_tape` builder below), so only
    /// the rmsnorm layer needs real backing.
    struct TestWeights {
        rmsnorm_layer: RmsNorm<crate::MetalHome>,
    }
    impl CanonicalParams for TestWeights {
        const FACTS: scratchy_ir::model_facts::ModelFacts = crate::tape::facts::llama_like(
            32,
            4,
            64,
            5632,
            2048,
            0.125,
            scratchy_ir::model_facts::ActDtype::Bf16,
        );
    }

    /// The synthetic tapes' one slot, as a model's generated impl binds it: the RmsNorm's weight
    /// at layer 0, every synthetic tape's one block of slots ([`synthetic_tape`]).
    impl BindSources for TestWeights {
        type RopeTables = ();

        /// No packed codes.
        unsafe fn store_codes(&self, _class: crate::tape::lowered::GenClass) {}

        fn bind_sources(&self, (): &()) -> SourceTable {
            let mut table = SourceTable::default();
            table.push(self.rmsnorm_layer.weight);
            table
        }

        /// Lends nothing.
        fn lent_codes(&self) -> Vec<(&'static str, GpuTensor<crate::MetalHome>)> {
            Vec::new()
        }
    }

    /// Build a `TestWeights` + the allocator that owns its RmsNorm
    /// weight's backing MTLBuffer, which the weight is placed in.
    fn build_test_weights(device: &Device) -> (Arc<TestWeights>, Arc<MetalAllocator>) {
        let mut allocator = MetalAllocator::new(device.clone());
        let bytes = vec![0u8; TestWeights::Q_SIZE * 2];
        let placed = unsafe {
            allocator
                .alloc_and_copy_host(bytes.as_ptr(), bytes.len())
                .expect("rmsnorm weight alloc")
        };
        let tensor = unsafe { GpuTensor::placed(placed, &[TestWeights::Q_SIZE], DType::F16) };
        let weights = Arc::new(TestWeights {
            rmsnorm_layer: RmsNorm::new(tensor, 1e-5),
        });
        (weights, Arc::new(allocator))
    }

    fn alloc(device: &Device, bytes: u64) -> Buffer {
        device
            .newBufferWithLength_options(
                bytes.max(1) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .expect("newBuffer")
    }

    /// A ring worker's placeholder bindings: its forwards commit their own, staging nothing onto.
    fn empty_runtime(device: &Device, num_layers: usize) -> RuntimeBindings<RingSets> {
        let none = StagingBound::default();
        RuntimeBindings::placeholder(|bytes| alloc(device, bytes), num_layers, 16, none)
    }

    /// The `select_rows` kernel a model's off-tape kernels bake.
    fn select_baked() -> crate::off_tape::Baked<crate::kernel_bindings::SelectRows> {
        crate::off_tape::Key::<crate::kernel_bindings::SelectRows> {
            symbol: crate::kernel_bindings::sym::SelectRows::SELECT_ROWS,
            constants: Vec::new(),
        }
        .bake()
    }

    /// The most a test pool's deferred step stages: its sampler's writes, then its device
    /// copies, then its selections' tables and device copies, a flush each.
    const TEST_DEFERRED: StagingBound = StagingBound::writes(8, 1 << 12)
        .then(StagingBound::tables(8, 1 << 12))
        .then(StagingBound::selections(8))
        .then(StagingBound::flushes(3));

    /// The pool's `select_rows` pipeline, on the test device.
    fn select_kernel() -> crate::off_tape::OffTapePipeline<{ crate::kernel_bindings::SELECT_ROWS }>
    {
        let device = crate::detect_device().expect("a Metal device");
        crate::off_tape::OffTapePipeline::new(&device.device, &select_baked()).expect("select_rows")
    }

    /// Commit the forward of `inputs` on `pooled`, encoding nothing past what its command buffer's
    /// head writes, and wait for it: the step input set it read.
    fn commit_step(
        pool: &MetalWorkerPool<TestWeights>,
        pooled: &mut PooledWorker<TestWeights>,
        inputs: &ForwardInputs<'_>,
    ) -> SetIx<RingSets> {
        let (set, committed) = (pool.commit(
            move |ix, staged| write_step(pooled, ix, staged, inputs),
            |_, set, _, _| Ok(set),
        ))
        .expect("commits");
        committed.in_flight.wait().expect("runs");
        set
    }

    /// Single-bucket synthetic tape, played: one RmsNorm command, whose weight is slot 0 of its
    /// slots, as every synthetic tape's is. Enough to verify the worker bakes; the kernel itself
    /// isn't fired in 5.D tests (5.E hooks `run_bucket` to a real cmdbuf).
    fn synthetic_tape(bucket_m: u32) -> PlayedTape {
        use crate::tape::lowered::IntoBaked;
        let cmd = LoweredCommand {
            kernel: KernelId::RmsNorm,
            library: "rmsnorm",
            function: "rmsnorm_f16_s_f16_specialized",
            constants: crate::tape::kernel_constants::RmsNormConstants {
                bucket_m: crate::tape::ids::BucketM(bucket_m),
                q_size: crate::tape::ids::QSize(
                    <TestWeights as scratchy_ir::CanonicalParams>::Q_SIZE as u32,
                ),
                rms_norm_eps: crate::tape::ids::RmsNormEps(
                    <TestWeights as scratchy_ir::CanonicalParams>::RMS_NORM_EPS,
                ),
                weight_offset: 0.0,
            }
            .into_baked(),
            dispatch: DispatchShape {
                threadgroups: (bucket_m, 1, 1),
                threads_per_threadgroup: (crate::tape::kernel_constants::NORM_THREADS, 1, 1),
                m_scaling: None,
            },
            bindings: crate::interpreter::metal::lowered::baked(vec![
                Binding::ArenaSlot {
                    slot: 0,
                    binding_index: 0,
                },
                Binding::ArenaSlot {
                    slot: 1,
                    binding_index: 1,
                },
                Binding::Source {
                    ix: SourceIx(0),
                    which: WeightTensor::Weight,
                    layer: LayerId(0),
                    binding_index: 2,
                },
            ]),
        };
        let tape = LoweredMetalTape {
            bucket_m,
            num_arena_slots: 2,
            commands: crate::interpreter::metal::lowered::baked_commands(vec![cmd.into()])
                .expect("commands"),
            splitk_scratch_bytes: 0,
            barrier_before: &[],
            // Straight-line: this fixture is one hand-built body, no rolled layer loop.
            loops: &[],
            moe_scratch_bytes: 0,
            decode_partials: crate::tape::lowered::DecodePartials::default(),
            roped_k_scratch_bytes: 0,
            logits_rows: crate::tape::lowered::LogitsRows::Bucket,
            live: &[],
        };
        let (mut played, slots) = crate::tape::slots::play_tapes(&[tape]);
        assert_eq!(slots.blocks().len(), 1, "the RmsNorm's weight at layer 0");
        played.remove(0)
    }

    /// The prompt-scoring tile's terminal slot holds every one of its rows' logits whatever a step
    /// samples, and so its arena prices them; any other bucket's holds the sampled rows'. With
    /// one sampled row a step, the 64-row bucket's logits are 64 rows, a 512-row bucket's one.
    #[test]
    fn the_scoring_tile_prices_every_rows_logits() {
        use crate::tape::ids::DecodeRows;
        use crate::tape::lowered::{LogitsRows, RowTile};
        let row_bytes = 1000;
        let sized = |bucket_m: u32| {
            let spec = MetalBucketSpec {
                logits_row_bytes: row_bytes,
                ..*test_spec(bucket_m, true)
            };
            let tape = LoweredMetalTape {
                logits_rows: LogitsRows::Sampled { tile: RowTile::Row },
                ..synthetic_tape(bucket_m)
            };
            (
                spec.logits_held(Some(DecodeRows(1))),
                spec.slot_bytes(&tape, Some(DecodeRows(1))),
            )
        };
        let (held, slots) = sized(PROMPT_SCORING_ROWS);
        assert_eq!(held, None, "the tile holds every row");
        assert_eq!(slots[0], u64::from(PROMPT_SCORING_ROWS) * row_bytes);
        let (held, slots) = sized(512);
        assert_eq!(held, Some(DecodeRows(1)));
        assert_eq!(slots[0], TEST_ARENA_BYTES[0].max(row_bytes));
    }

    /// A step's logits fit its bucket's buffer only if every row its tape writes does. A 96-row
    /// bucket tiled by 64 (NAX) whose buffer is sized for 40 sampled rows holds one tile, 64 rows:
    /// a step sampling 64 rows passes that count, but the matmul over every row runs
    /// `⌈2 · 64 / 96⌉ = 2` tiles, the bucket's 96 rows, so it is refused.
    #[test]
    fn a_step_whose_tiles_pass_the_logits_buffer_is_refused() {
        use crate::tape::ids::{DecodeRows, SampledRowCount};
        use crate::tape::lowered::{LogitsOverflow, LogitsRows, RowTile};
        let tape = LoweredMetalTape {
            logits_rows: LogitsRows::Sampled {
                tile: RowTile::Rows64,
            },
            ..synthetic_tape(96)
        };
        let decode_rows = Some(DecodeRows(40));
        assert_eq!(tape.logits_slot_rows(decode_rows), 64);
        let overflow = |n| tape.logits_overflow(decode_rows, SampledRowCount(n));
        assert_eq!(overflow(40), None);
        let (writes, holds) = (96, 64);
        assert_eq!(overflow(64), Some(LogitsOverflow { writes, holds }));
        // A buffer of the bucket's rows holds every row the bucket runs.
        assert_eq!(tape.logits_overflow(None, SampledRowCount(96)), None);
    }

    /// Build a pool with `max_workers = max` for a one-bucket
    /// TinyLlama-shaped synthetic tape. Returns `None` when no
    /// Metal device is present (lets each test silent-skip).
    fn build_pool(max: usize) -> Option<MetalWorkerPool<TestWeights>> {
        build_pool_of(max, 1)
    }

    /// [`build_pool`] whose one bucket holds `bucket_m` rows, its runtime buffers still 16 bytes.
    fn build_pool_of(max: usize, bucket_m: u32) -> Option<MetalWorkerPool<TestWeights>> {
        let device = crate::detect_device().filter(|_| crate::metal4_available())?;
        let device = Arc::new(device.device.clone());

        let tapes: Arc<[_]> = Arc::from(vec![synthetic_tape(bucket_m)]);
        let pipelines = Arc::new(
            crate::aot::tape_pipelines(&device, &tapes, TestWeights::ACT_DTYPE, TEST_VARIANT)
                .expect("pipelines"),
        );

        let (weights, allocator) = build_test_weights(&device);

        let slot_bytes = (u64::from(bucket_m) * TestWeights::Q_SIZE as u64 * 2).max(4096);
        let arena_layout: ArenaLayout = vec![slot_bytes, slot_bytes];
        let runtime_factory: RuntimeFactory<RingSets> =
            RuntimeFactory::new(|d, _| empty_runtime(d, 1));

        let pool = MetalWorkerPool::<TestWeights>::new(
            device,
            weights.bind_sources(&()),
            allocator,
            pipelines,
            &test_buckets(&tapes, |_| true),
            MaxBlocksPerSeq(128),
            arena_layout,
            runtime_factory,
            NonZeroUsize::new(max).expect("a worker"),
            None,
            ArenaShare::Own,
            ArenaRanks::NONE,
            None,
            select_kernel(),
            TEST_DEFERRED,
        )
        .expect("pool builds");
        Some(pool)
    }

    #[test]
    fn pool_starts_with_one_worker() {
        let Some(pool) = build_pool(4) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        assert_eq!(pool.max_workers(), 4);
        assert_eq!(pool.current_size(), 1, "first worker eagerly created");
        assert_eq!(pool.available(), 1);
    }

    #[test]
    fn checkout_returns_eagerly_created_worker_first() {
        let Some(pool) = build_pool(4) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let _g = pool.checkout().expect("checkout 1");
        assert_eq!(pool.current_size(), 1, "first checkout reuses eager worker");
        assert_eq!(pool.available(), 0);
    }

    #[test]
    fn pool_grows_under_demand_up_to_cap() {
        let Some(pool) = build_pool(3) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let g1 = pool.checkout().expect("checkout 1");
        let g2 = pool.checkout().expect("checkout 2");
        let g3 = pool.checkout().expect("checkout 3");
        assert_eq!(pool.current_size(), 3, "grew to cap");
        assert_eq!(pool.available(), 0);
        // try_checkout at cap returns None, not Some(Err).
        assert!(pool.try_checkout().is_none());
        drop(g1);
        drop(g2);
        drop(g3);
        assert_eq!(pool.available(), 3);
        assert_eq!(pool.current_size(), 3, "cap unchanged after checkin");
    }

    #[test]
    fn guard_drop_returns_worker_to_pool() {
        let Some(pool) = build_pool(2) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        {
            let _g = pool.checkout().expect("checkout");
            assert_eq!(pool.available(), 0);
        }
        assert_eq!(pool.available(), 1, "drop returns worker");
        // Subsequent checkout reuses the existing worker rather than
        // growing the pool.
        let _g2 = pool.checkout().expect("checkout 2");
        assert_eq!(pool.current_size(), 1, "no growth on reuse");
    }

    /// Concurrency test: hold the only worker on the main thread,
    /// spawn a second thread that calls `checkout()` (must block),
    /// release the worker, verify the spawned thread unblocks.
    ///
    /// Uses an `AtomicBool` + a small bounded sleep to detect "still
    /// blocked". Sleep is short to keep the test fast; flake risk is
    /// low because the spawned thread only flips the flag *after*
    /// `checkout()` returns.
    #[test]
    fn checkout_blocks_when_at_cap_unblocks_on_checkin() {
        let Some(pool) = build_pool(1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pool = Arc::new(pool);
        let g1 = pool.checkout().expect("checkout 1");
        assert_eq!(pool.available(), 0);

        let pool_c = pool.clone();
        let started = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let started_c = started.clone();
        let completed_c = completed.clone();

        let handle = std::thread::spawn(move || {
            started_c.store(true, Ordering::SeqCst);
            let _g = pool_c.checkout().expect("blocking checkout");
            completed_c.store(true, Ordering::SeqCst);
        });

        // Wait for the spawned thread to enter checkout. SeqCst load
        // is sufficient — `started` is set before the blocking call.
        while !started.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        // Give the spawned thread a chance to enter the wait state.
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !completed.load(Ordering::SeqCst),
            "spawned thread should still be blocked while main holds the only worker"
        );

        drop(g1);
        handle.join().expect("spawned thread completed");
        assert!(
            completed.load(Ordering::SeqCst),
            "spawned thread unblocked once main checked the worker back in"
        );
        // Pool didn't grow — the spawned thread reused the existing one.
        assert_eq!(pool.current_size(), 1);
    }

    /// `try_checkout` returns `None` (not `Some(Err)`) when the pool
    /// is at cap and every worker is busy. Distinguishes "full" from
    /// "GPU OOM".
    #[test]
    fn try_checkout_at_cap_returns_none() {
        let Some(pool) = build_pool(1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let _g = pool.checkout().expect("checkout");
        match pool.try_checkout() {
            None => {}
            Some(Ok(_)) => panic!("try_checkout should not have succeeded at cap"),
            Some(Err(e)) => panic!("try_checkout should be None at cap, got Err({e:?})"),
        }
    }

    /// Two concurrent threads each grow the pool by one and run to
    /// completion. Verifies the spawn-while-locking-released path
    /// doesn't double-allocate or deadlock.
    #[test]
    fn concurrent_growth_to_cap() {
        let Some(pool) = build_pool(2) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pool = Arc::new(pool);
        let pool_a = pool.clone();
        let pool_b = pool.clone();

        let h_a = std::thread::spawn(move || {
            let _g = pool_a.checkout().expect("checkout a");
            std::thread::sleep(Duration::from_millis(10));
        });
        let h_b = std::thread::spawn(move || {
            let _g = pool_b.checkout().expect("checkout b");
            std::thread::sleep(Duration::from_millis(10));
        });

        h_a.join().unwrap();
        h_b.join().unwrap();
        assert!(
            pool.current_size() <= 2,
            "pool must not exceed max_workers (got {})",
            pool.current_size()
        );
        assert_eq!(pool.available(), pool.current_size());
    }

    // ---------------- Phase 5.E: forward() ----------------

    /// Build a pool whose tape carries one bucket per provided
    /// `bucket_m`. Arena slots are sized for the largest bucket so the
    /// runtime buffers / arena handle every entry. The runtime factory
    /// sizes per-token arrays for the largest bucket too — smaller
    /// `num_tokens` values fit trivially.
    fn build_multi_bucket_pool(
        bucket_ms: &[u32],
        max_workers: usize,
    ) -> Option<MetalWorkerPool<TestWeights>> {
        build_pool_playing(bucket_ms, max_workers, |_| true)
    }

    /// [`build_multi_bucket_pool`] whose bucket of `m` rows plays more than its cache writes when
    /// `plays_result(m)` ([`MetalBucketSpec::plays_result`]).
    fn build_pool_playing(
        bucket_ms: &[u32],
        max_workers: usize,
        plays_result: impl Fn(u32) -> bool,
    ) -> Option<MetalWorkerPool<TestWeights>> {
        let device = crate::detect_device().filter(|_| crate::metal4_available())?;
        let device = Arc::new(device.device.clone());
        let (weights, allocator) = build_test_weights(&device);
        let model = (&*weights, allocator);
        Some(build_pool_on(
            device,
            model,
            bucket_ms,
            max_workers,
            plays_result,
            placeholder_runtime(StagingBound::default()),
        ))
    }

    /// Placeholder bindings of a test pool's one layer, each step input `bytes` long, its forwards
    /// played onto another's staging at most `onto`.
    fn placeholder_runtime<K: SetRole>(
        onto: StagingBound,
    ) -> impl Fn(&Device, u64) -> RuntimeBindings<K> + 'static {
        move |d, bytes| RuntimeBindings::placeholder(|n| alloc(d, n), 1, bytes, onto)
    }

    /// [`build_pool_playing`]'s pool on `device`, of `weights` in `allocator`, each worker's
    /// bindings `runtime`'s of its step inputs' bytes.
    fn build_pool_on<W>(
        device: Arc<Device>,
        (weights, allocator): (&W, Arc<MetalAllocator>),
        bucket_ms: &[u32],
        max_workers: usize,
        plays_result: impl Fn(u32) -> bool,
        runtime: impl Fn(&Device, u64) -> RuntimeBindings<W::Sets> + 'static,
    ) -> MetalWorkerPool<W>
    where
        W: CanonicalParams + BakedBuckets<Bucket = TestBucket> + BindSources<RopeTables = ()>,
    {
        let tapes: Arc<[_]> = bucket_ms
            .iter()
            .copied()
            .map(synthetic_tape)
            .collect::<Vec<_>>()
            .into();
        let pipelines = Arc::new(
            crate::aot::tape_pipelines(&device, &tapes, TestWeights::ACT_DTYPE, TEST_VARIANT)
                .expect("pipelines"),
        );
        // Arena slot for the synthetic RmsNorm: M × hidden_size f16 =
        // M × Q_SIZE × 2 bytes. Sized for the worst-case bucket.
        let max_m = bucket_ms.iter().copied().max().unwrap_or(1) as u64;
        let slot_bytes = max_m * (TestWeights::Q_SIZE as u64) * 2;
        let arena_layout: ArenaLayout = vec![slot_bytes, slot_bytes];
        // Per-token runtime arrays sized for max bucket.
        let max_m_bytes = (max_m * 4).max(16);
        let runtime_factory = RuntimeFactory::new(move |d, _| runtime(d, max_m_bytes));
        MetalWorkerPool::<W>::new(
            device,
            weights.bind_sources(&()),
            allocator,
            pipelines,
            &test_buckets(&tapes, plays_result),
            MaxBlocksPerSeq(128),
            arena_layout,
            runtime_factory,
            NonZeroUsize::new(max_workers).expect("a worker"),
            None,
            ArenaShare::Own,
            ArenaRanks::NONE,
            None,
            select_kernel(),
            TEST_DEFERRED,
        )
        .expect("pool builds")
    }

    /// The door picks the smallest kept bucket whose rows hold the request, whatever order the
    /// rows come in, and refuses an empty request and one past every bucket.
    #[test]
    fn the_door_picks_the_smallest_bucket_that_holds_the_request() {
        let at = |ms: &[u32], n: u32| {
            let kept: Vec<_> = ms.iter().map(|&m| test_spec(m, true)).collect();
            bucket::<TestBucket>(&kept, n).map(|b| (b.picked().index(), b.tokens().get()))
        };
        assert_eq!(at(&[1, 8, 32], 1).ok(), Some((0, 1)));
        assert_eq!(at(&[1, 8, 32], 2).ok(), Some((1, 2)));
        assert_eq!(at(&[1, 8, 32], 8).ok(), Some((1, 8)));
        assert_eq!(at(&[1, 8, 32], 9).ok(), Some((2, 9)));
        assert_eq!(at(&[1, 8, 32], 32).ok(), Some((2, 32)));
        assert_eq!(at(&[32, 1, 8], 1).ok(), Some((1, 1)));
        assert_eq!(at(&[32, 1, 8], 8).ok(), Some((2, 8)));
        assert_eq!(at(&[32, 1, 8], 9).ok(), Some((0, 9)));
        assert!(matches!(at(&[1, 8], 0), Err(ForwardError::ZeroTokens)));
        assert!(matches!(
            at(&[1, 8], 9),
            Err(ForwardError::NoBucketFits {
                num_tokens: 9,
                max_bucket: 8,
            })
        ));
    }

    /// Of every bucket whose rows hold the request, the door hands out the one of fewest rows, and
    /// among buckets of equal rows the first of the model's row order (`TestBucket`'s declaration
    /// order) — a minimum over every fitting bucket, first of equals — at every request size,
    /// whatever order its kept rows come in.
    #[test]
    fn the_door_picks_the_first_of_equal_buckets_in_row_order() {
        let wide = |m| {
            &*Box::leak(Box::new(MetalBucketSpec {
                band: FoldBand::Wide,
                ..*test_spec(m, true)
            }))
        };
        let kept = [
            wide(8),
            test_spec(64, true),
            wide(1),
            test_spec(8, true),
            test_spec(1, true),
            test_spec(4, true),
            test_spec(32, true),
        ];
        let declared = [
            (1, FoldBand::Narrow),
            (1, FoldBand::Wide),
            (4, FoldBand::Narrow),
            (8, FoldBand::Narrow),
            (8, FoldBand::Wide),
            (32, FoldBand::Narrow),
            (64, FoldBand::Narrow),
        ];
        for n in 1..=64u32 {
            let fitting = declared.iter().filter(|&&(m, _)| m >= n);
            let first_smallest = fitting.min_by_key(|&&(m, _)| m).copied();
            let got = bucket::<TestBucket>(&kept, n).map(|b| (b.row().bucket_m, b.row().band));
            assert_eq!(got.ok(), first_smallest, "a request of {n} tokens");
        }
    }

    /// A row no bucket type of the model is — a band its rows have no bucket of, an arena not its
    /// type's — is no bucket the door hands out.
    #[test]
    fn the_door_hands_out_only_a_kept_row_of_the_bucket_type() {
        let wide = &*Box::leak(Box::new(MetalBucketSpec {
            band: FoldBand::Wide,
            ..*test_spec(4, true)
        }));
        let other_arena = &*Box::leak(Box::new(MetalBucketSpec {
            arena_bytes: &[1],
            ..*test_spec(8, true)
        }));
        let kept = [test_spec(1, true), wide, other_arena, test_spec(32, true)];
        let b = bucket::<TestBucket>(&kept, 2).map(|b| b.picked().index());
        assert_eq!(b.ok(), Some(3));
    }

    /// A DFlash2 drafter's bucket past its block draft plays its context commit, or its rings'
    /// rebuild from a window (a subset of the commit's tiles), and refuses any other play: its
    /// arena holds the commit's tiles alone. A bucket that plays its result takes every play.
    #[test]
    fn a_commit_only_bucket_plays_its_commit_and_its_rebuild_alone() {
        let Some(pool) = build_pool_playing(&[8, 64], 1, |m| m <= 8) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let rows: Vec<u32> = (0..9).collect();
        let at = |num_tokens: usize, reads: ForwardReads| {
            let inputs = ForwardInputs {
                span_ids: None,
                rows: one_sequence(&rows[..num_tokens], &rows[..num_tokens]),
                sampled_rows: &EVERY_ROW[..1],
                gdn_state_indices: None,
                gdn_is_fresh: None,
                draft: None,
                vision_rope_freqs: None,
                vision_cu_seqlens_full: None,
                vision_cu_seqlens_window: None,
                vision_window_index: None,
                vision_reverse_indices: None,
                vision_position_ids: None,
                pixels: None,
                pos_embeds: None,
                mm_embeds: None,
                mm_dst_rows: None,
                mrope_cos_sin: None,
                target_hidden: None,
                device_inputs: &[],
                deferred: None,
                reads,
                backbone_rows: None,
            };
            pool.bucket_for(&inputs).map(|b| b.picked().index())
        };
        for reads in [ForwardReads::CacheWrites, ForwardReads::Rebuild] {
            assert_eq!(
                at(9, reads).ok(),
                Some(1),
                "{reads:?} at the commit-only bucket"
            );
        }
        for reads in [ForwardReads::Result, ForwardReads::Outputs] {
            assert!(
                matches!(
                    at(9, reads),
                    Err(ForwardError::CacheWritesOnly { bucket_m: 64, .. })
                ),
                "{reads:?} refused at the commit-only bucket"
            );
        }
        for reads in [
            ForwardReads::CacheWrites,
            ForwardReads::Rebuild,
            ForwardReads::Result,
        ] {
            assert_eq!(
                at(8, reads).ok(),
                Some(0),
                "{reads:?} at the bucket that plays all"
            );
        }
    }

    /// The wide class is the M5 generation at Max-scale core counts alone: the class the routed
    /// fold's wide band rides on (`M5_WIDE_MIN_CORES` — measured on a 40-core M5 Max, PR #847,
    /// and lost on a 10-core base M5, its review). Every other chip, and an M5 under the
    /// threshold, lowers the narrow band.
    #[test]
    fn the_wide_class_is_a_max_scale_m5_alone() {
        use crate::tape::ids::GpuCores;
        use crate::tape::lowered::GenClass;
        use crate::tape::targets::AppleSiliconGen as G;
        let class = |generation, cores| GenClass::for_device(generation, GpuCores(cores));
        assert_eq!(class(G::M5, 10), GenClass::M5);
        // The unmeasured 20-core M5 Pro stays narrow until benched.
        assert_eq!(class(G::M5, 20), GenClass::M5);
        assert_eq!(class(G::M5, 40), GenClass::M5Wide);
        assert_eq!(class(G::M4, 40), GenClass::Mid);
        assert_eq!(class(G::M1, 32), GenClass::M1);
        let band = |generation, cores| FoldBand::for_class(class(generation, cores));
        assert_eq!(band(G::M5, 40), FoldBand::Wide);
        assert_eq!(band(G::M5, 10), FoldBand::Narrow);
        assert_eq!(band(G::M2, 10), FoldBand::Narrow);
    }

    /// A step of one query token per sequence, its `used` keys over `table`'s rows.
    fn step_over<'a>(cu: &'a [u32], used: &'a [u32], table: &'a [u32]) -> ForwardInputs<'a> {
        let kv = KvSlots {
            slot_mapping: &NO_SLOT,
            seqused_k: used,
            block_table: table,
            sliding_slot_mappings: &[],
            sliding_block_tables: &[],
        };
        let step = StepTokens {
            num_tokens: NumTokens(2),
            input_ids: &[0, 0],
            positions: Positions::Flat(&[31, 16]),
            cu_seqlens_q: cu,
            kv,
        };
        let stride = MaxBlocksPerSeq((table.len() / used.len()) as u32);
        ForwardInputs {
            span_ids: None,
            rows: ForwardRows::Tokens(TokenStride::of_pool(stride).tokens(step)),
            sampled_rows: &EVERY_ROW[..2],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            device_inputs: &[],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        }
    }

    /// A step has an unrotated block only if some sequence's USED blocks hold
    /// one: a bit-31 entry past a sequence's `seq_used_k` (stale padding in
    /// its row) does not count, and neither does another group's table.
    #[test]
    fn a_step_has_unrotated_blocks_only_among_the_blocks_it_uses() {
        let flagged = |b: u32| b | crate::UNROTATED_BLOCK_BIT;
        let has =
            |table: &[u32]| step_has_unrotated_blocks(&step_over(&[0, 1, 2], &[32, 17], table), 16);
        // Rows of 4 blocks; the first sequence uses 2 blocks, the second 2.
        assert!(!has(&[1, 2, 0, 0, 3, 4, 0, 0]));
        assert!(has(&[1, flagged(2), 0, 0, 3, 4, 0, 0]));
        assert!(has(&[1, 2, 0, 0, 3, flagged(4), 0, 0]));
        assert!(!has(&[1, 2, flagged(9), 0, 3, 4, 0, flagged(9)]));
    }

    /// A block table lands on the device as the host built it — each row's used blocks, the
    /// blocks allotted past them (a chain advances into them), zero past those — though a forward
    /// writes only each row's live blocks: what the forward before wrote past them, in a longer
    /// row or a row past this step's, is zeroed, and a buffer no forward wrote is padded whole.
    #[test]
    fn a_block_table_lands_whole_though_only_its_live_blocks_are_written() {
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let (rows, stride) = (3, 6);
        let bytes = rows * stride * size_of::<u32>();
        let mut table =
            super::super::runtime::BlockTable::new(alloc(&device.device, bytes as u64), rows);
        // SAFETY: shared storage of `bytes` bytes, which no command buffer reads.
        unsafe {
            std::ptr::write_bytes(table.buffer().contents().as_ptr().cast::<u8>(), 0xab, bytes)
        };
        let mut step = |host: &[u32], used: &[u32]| {
            let live = LiveBlocks::new(used, 16);
            (table.write(host, stride, &live, &mut InPlace(()))).expect("the rows fit");
            let mut whole = host.to_vec();
            whole.resize(rows * stride, 0);
            let landed = crate::mtl4_dispatch::read_slice::<u32>(table.buffer(), rows * stride);
            assert_eq!(landed, whole, "rows {host:?} at used {used:?}");
        };
        // The first sequence's 17 tokens span 2 blocks, a third allotted past them; the second's
        // 16 span one.
        step(&[5, 6, 7, 0, 0, 0, 8, 9, 0, 0, 0, 0], &[17, 16]);
        // Three sequences, the first shorter and the second longer than the rows before them.
        step(
            &[8, 0, 0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 7, 0, 0, 0, 0, 0],
            &[3, 40, 1],
        );
        // A sliding row: the null block before its used blocks (an evicted head), none past them.
        step(&[0, 0, 4, 5, 0, 0], &[64]);
        // No sequence: every row the forwards before wrote zeroed.
        step(&[], &[]);
    }

    /// The block-walking grids (`KvStage`, `RopeOnce*`) cover the longest sequence's
    /// blocks, never the row: a large Mac's Gemma 4 pool pads every row to the 16384-block KV cap
    /// rung, and launching all of it charged every prefill step for the pool, not the prompt.
    #[test]
    fn block_walking_grids_cover_the_longest_sequence_not_the_row() {
        let rows = vec![0u32; 2 * 16384];
        let width = |used: &[u32]| live_block_width(&step_over(&[0, 1, 2], used, &rows), 16);
        assert_eq!(width(&[512, 17]), 32, "512 keys span 32 blocks of 16");
        assert_eq!(width(&[17, 513]), 33, "the longest, wherever it sits");
        assert_eq!(width(&[16384 * 16, 1]), 16384, "a full row");
    }

    #[test]
    fn forward_runs_one_decode_step() {
        let Some(pool) = build_multi_bucket_pool(&[1], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let inputs = ForwardInputs {
            span_ids: None,
            rows: one_sequence(&[0u32], &[0u32]),
            sampled_rows: &EVERY_ROW[..1],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            device_inputs: &[],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        // Closure runs *while* the worker is checked out — assertion
        // is that we got it (not on numerical correctness; that's
        // 5.G's job via cpu_golden).
        let saw = pool
            .forward(&inputs, |worker, _bucket_idx| {
                // Worker arena is alive in the closure; reading its
                // contents would inspect the rmsnorm output. We only
                // assert structural facts here.
                assert_eq!(worker.bucket_bakings.len(), 1);
                42u32
            })
            .expect("forward succeeds");
        assert_eq!(saw, 42);
        assert_eq!(pool.available(), 1, "worker returned to pool after forward");
    }

    /// Two failed command buffers in flight each report their own failure, to every wait: the
    /// engine's resolver and the worker both wait on a deferred step, and a wait does not consume
    /// the error a later wait — or another command buffer's — needs. A failure is still reported
    /// once its slot has committed another command buffer, which ran.
    #[test]
    fn every_wait_on_a_failed_command_buffer_reports_it() {
        use objc2_metal::MTLSharedEvent;
        let Some(pool) = build_multi_bucket_pool(&[1], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let event = pool.device.newSharedEvent().expect("shared event");
        event.setSignaledValue(4);
        let in_flight = |record: &Arc<CommitRecord>, value| InFlight {
            event: event.clone(),
            value,
            record: Arc::clone(record),
            kernel_time: Vec::new(),
        };
        let committed = |value, word| {
            let record = CommitRecord::new();
            record.drained().arm(value);
            record.deliver(word);
            record
        };
        let failed = |value| Delivered::Err(format!("command buffer {value} failed"));
        let (first, second) = (committed(1, failed(1)), committed(2, failed(2)));
        let (first, second) = (in_flight(&first, 1), in_flight(&second, 2));
        for step in [&first, &first, &second, &second] {
            assert!(
                matches!(step.wait(), Err(ForwardError::ExecutionFailed(_))),
                "a failed command buffer waited on reports its failure"
            );
        }
        // The first one's slot runs its next command buffer, which runs to the end.
        first.record.drained().arm(4);
        first
            .record
            .deliver(Delivered::Ok(crate::interpreter::metal::GpuSpan::default()));
        let next = in_flight(&first.record, 4);
        assert!(
            matches!(first.wait(), Err(ForwardError::ExecutionFailed(_))),
            "a failed command buffer waited on after its slot ran another reports its failure"
        );
        assert!(next.wait().is_ok(), "the slot's next command buffer ran");
    }

    /// A slot's one feedback handler hears every command buffer committed from it: forwards past
    /// the ring's depth each hear their own word, each slot's command buffer begun again for them.
    /// (A commit's options are its own: an options object committed twice calls its handler for
    /// the first commit only, and this test then never returns.)
    #[test]
    fn a_reused_slot_hears_each_of_its_command_buffers() {
        let Some(pool) = build_multi_bucket_pool(&[1], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        pool.ensure_mtl4();
        for _ in 0..7 {
            let ((), committed) = (pool
                .commit(|ix, _| Ok(Written::Before(ix, &())), |_, _, _, ()| Ok(())))
            .expect("commits");
            committed.in_flight.wait().expect("runs");
        }
        // Each wait returned on its own command buffer's word (a wait returns only once the word
        // on its value arrived), so every slot's handler fired for each of its commits.
        let mtl4 = pool.mtl4.lock().expect("mtl4 mutex");
        assert_eq!(mtl4.as_ref().expect("built").signal_counter, 7);
    }

    /// ⭐ A WARM COMMIT ALLOCATES NOTHING on the Rust heap: once each ring slot has committed its
    /// command buffer, committing one through the next slot and waiting for it — its allocator,
    /// command buffer, feedback handler, record and region all the slot's, built once — takes no
    /// room. What the Apple driver allocates for a commit (libmalloc, unseen here) is
    /// [`CommitSlot`]'s floor, measured out of tree.
    ///
    /// Not a CI lock: CI's macOS runner has no Metal 4 GPU (#636) and runs the test profile, so
    /// there it returns on its debug assertions or on "no device". It gates when run by hand,
    /// with `--release`, on a Mac that has one.
    #[test]
    fn a_warm_commit_allocates_nothing() {
        if cfg!(debug_assertions) {
            eprintln!(
                "skipping: objc2 verifies each message's signature under debug assertions, \
                 allocating: run with --release"
            );
            return;
        }
        let Some(pool) = build_multi_bucket_pool(&[1], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        pool.ensure_mtl4();
        let commit = || {
            let ((), committed) = (pool
                .commit(|ix, _| Ok(Written::Before(ix, &())), |_, _, _, ()| Ok(())))
            .expect("commits");
            committed.in_flight.wait().expect("runs");
        };
        // Every slot once, and one more: each slot's lazily made objects exist.
        for _ in 0..=RING_SLOTS {
            commit();
        }
        let commits: Vec<u64> = (0..2 * RING_SLOTS)
            .map(|_| crate::alloc_count::allocations(commit).1)
            .collect();
        assert!(commits.iter().all(|&n| n == 0), "per commit: {commits:?}");
    }

    /// ⭐ A STEADY STEP ALLOCATES NOTHING on the Rust heap: a deferred forward whose input ids a
    /// device input (the token an earlier command buffer sampled) and a selection (the variant a
    /// device-side selector picks of a host table) write, with two forwards of another pool played
    /// onto its command buffer (`begin_onto`, then `encode_onto` on the same worker) reading their
    /// own device inputs, recycled into the room of the step before it — on every ring slot, once
    /// each has run a step.
    ///
    /// Not a CI lock: CI's macOS runner has no Metal 4 GPU (#636) and runs the test profile, so
    /// there it returns on its debug assertions or on "no device". It gates when run by hand,
    /// with `--release`, on a Mac that has one.
    #[test]
    fn a_steady_step_allocates_nothing() {
        if cfg!(debug_assertions) {
            eprintln!(
                "skipping: objc2 verifies each message's signature under debug assertions, \
                 allocating: run with --release"
            );
            return;
        }
        use crate::interpreter::metal::{Deferral, DeviceInput, DeviceInputInto};
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = Arc::new(device.device.clone());
        let (weights, allocator) = build_test_weights(&device);
        let head = weights.onto();
        let onto = StagingBound::writes(64, 1 << 12).then(StagingBound::pads(64));
        let pool = (&*weights, Arc::clone(&allocator));
        let none = StagingBound::default();
        let pool = build_pool_on(
            device.clone(),
            pool,
            &[4],
            1,
            |_| true,
            placeholder_runtime(none),
        );
        let played = (&head, Arc::clone(&allocator));
        let played = build_pool_on(device, played, &[4], 1, |_| true, placeholder_runtime(onto));
        pool.ensure_mtl4();
        let residency = pool.allocator.residency();
        let sampled = laid(&pool.device, residency, [&[7], &[42]]);
        let picked = laid(&pool.device, residency, [&[2]]);
        // Two positions, two hidden rows, a position and a hidden row.
        let src = laid(
            &pool.device,
            residency,
            [&[10, 11], &[11, 12], &[20], &[21]],
        );
        fn inputs<'a>(
            ids: &'a [u32],
            positions: &'a [u32],
            device_inputs: &'a [DeviceInput],
            deferred: Option<&'a Deferral>,
        ) -> ForwardInputs<'a> {
            ForwardInputs {
                span_ids: None,
                rows: one_sequence(ids, positions),
                sampled_rows: &EVERY_ROW[..ids.len()],
                gdn_state_indices: None,
                gdn_is_fresh: None,
                draft: None,
                vision_rope_freqs: None,
                vision_cu_seqlens_full: None,
                vision_cu_seqlens_window: None,
                vision_window_index: None,
                vision_reverse_indices: None,
                vision_position_ids: None,
                pixels: None,
                pos_embeds: None,
                mm_embeds: None,
                mm_dst_rows: None,
                mrope_cos_sin: None,
                target_hidden: None,
                device_inputs,
                deferred,
                reads: ForwardReads::Outputs,
                backbone_rows: None,
            }
        }
        // The target's: its last token sampled on the device, rows 1 and 2 picked there.
        let sampled = [DeviceInput::token(DeviceSpan::section::<1, 2>(&sampled), 3)];
        // The played forwards': positions and hidden rows the target's command buffer wrote.
        let first = [
            DeviceInput::head(
                DeviceSpan::section::<0, 4>(&src),
                DeviceInputInto::Positions,
            ),
            DeviceInput::head(
                DeviceSpan::section::<1, 4>(&src),
                DeviceInputInto::TargetHidden,
            ),
        ];
        let second = [
            DeviceInput::head(
                DeviceSpan::section::<2, 4>(&src),
                DeviceInputInto::Positions,
            ),
            DeviceInput::head(
                DeviceSpan::section::<3, 4>(&src),
                DeviceInputInto::TargetHidden,
            ),
        ];
        let play = |enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
                    _: &MetalWorker<TestWeights>,
                    _: &RuntimeBindings<RingSets>,
                    _: &TestBucket,
                    slot| {
            let first = inputs(&[1, 2], &[100, 101], &first, None);
            let mut onto = played.begin_onto(&first, enc, slot)?;
            let then = inputs(&[3], &[200], &second, None);
            let bucket = played.bucket_for(&then)?;
            // SAFETY: `onto` holds this pool's worker.
            unsafe { played.encode_onto(&mut onto, bucket, &then, enc) }
        };
        let step = |mut deferral: Deferral| {
            deferral.recycle();
            deferral.selections.table(
                |words| words.copy_from_slice(&[60, 61, 70, 71, 80, 81]),
                crate::select_rows::Pick {
                    stride: 2.into(),
                    len: 2.into(),
                    selector: DeviceSpan::section::<0, 1>(&picked),
                    variants: 3.into(),
                    to: crate::select_rows::SelectInto::Input(DeviceInputInto::InputIds),
                    at: size_of::<u32>().into(),
                },
            );
            {
                let target = inputs(&[5, 0, 0, 0], &[0, 1, 2, 3], &sampled, Some(&deferral));
                (pool.forward_with_tail(&target, |_, _| (), Some(play))).expect("steps");
            }
            (deferral.take_in_flight())
                .expect("a deferred forward is committed")
                .wait()
                .expect("runs");
            deferral
        };
        // A step on every slot, and one more.
        let mut deferral = Deferral::default();
        for _ in 0..=RING_SLOTS {
            deferral = step(deferral);
        }
        let mut steps = Vec::with_capacity(2 * RING_SLOTS);
        for _ in 0..2 * RING_SLOTS {
            let (recycled, n) = crate::alloc_count::allocations(|| step(deferral));
            deferral = recycled;
            steps.push(n);
        }
        assert!(steps.iter().all(|&n| n == 0), "per step: {steps:?}");
    }

    /// A forward's input writes are made on the device, not the host: the staged ones, re-padding
    /// what the forward before wrote, then each device input over its placeholder — a token the
    /// host never had.
    #[test]
    fn recorded_input_writes_land_on_the_device() {
        let Some(pool) = build_multi_bucket_pool(&[4], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        pool.ensure_mtl4();
        let sampled = laid(&pool.device, pool.allocator.residency(), [&[7], &[42]]);
        let mut guard = pool.checkout().expect("a worker");
        let input_ids = |g: &PooledWorker<_>, set| {
            let input_ids = g.runtime.sets.get(set).input_ids.buffer();
            crate::mtl4_dispatch::read_slice::<u32>(input_ids, 4)
        };
        let mut last = None;
        let mut run = |ids: &[u32], device_inputs: &[crate::interpreter::metal::DeviceInput]| {
            let positions: Vec<u32> = (0..ids.len() as u32).collect();
            let deferral = crate::interpreter::metal::Deferral::default();
            let inputs = ForwardInputs {
                span_ids: None,
                rows: one_sequence(ids, &positions),
                sampled_rows: &EVERY_ROW[..ids.len()],
                gdn_state_indices: None,
                gdn_is_fresh: None,
                draft: None,
                vision_rope_freqs: None,
                vision_cu_seqlens_full: None,
                vision_cu_seqlens_window: None,
                vision_window_index: None,
                vision_reverse_indices: None,
                vision_position_ids: None,
                pixels: None,
                pos_embeds: None,
                mm_embeds: None,
                mm_dst_rows: None,
                mrope_cos_sin: None,
                target_hidden: None,
                device_inputs,
                deferred: Some(&deferral),
                reads: ForwardReads::Outputs,
                backbone_rows: None,
            };
            let set = commit_step(&pool, &mut guard, &inputs);
            assert_ne!(
                last.replace(set),
                Some(set),
                "a forward's host writes go to a set the forward before it does not read"
            );
            input_ids(&guard, set)
        };
        let device_input =
            crate::interpreter::metal::DeviceInput::token(DeviceSpan::section::<1, 2>(&sampled), 1);
        assert_eq!(run(&[5, 0, 9], &[device_input]), [5, 42, 9, 0]);
        assert_eq!(run(&[8], &[]), [8, 0, 0, 0]);

        // A selection: the variant a device-side selector names (2) of a host table, over the host's
        // placeholders in the middle of `input_ids`.
        let picked = laid(&pool.device, pool.allocator.residency(), [&[2]]);
        let positions: Vec<u32> = (0..4).collect();
        let mut deferral = crate::interpreter::metal::Deferral::default();
        deferral.selections.table(
            |words| words.copy_from_slice(&[60, 61, 70, 71, 80, 81]),
            crate::select_rows::Pick {
                stride: 2.into(),
                len: 2.into(),
                selector: DeviceSpan::section::<0, 1>(&picked),
                variants: 3.into(),
                to: crate::select_rows::SelectInto::Input(DeviceInputInto::InputIds),
                at: size_of::<u32>().into(),
            },
        );
        let inputs = ForwardInputs {
            span_ids: None,
            rows: one_sequence(&[5, 0, 0, 9], &positions),
            sampled_rows: &EVERY_ROW[..4],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            target_hidden: None,
            device_inputs: &[],
            deferred: Some(&deferral),
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        let set = commit_step(&pool, &mut guard, &inputs);
        assert_eq!(
            input_ids(&guard, set),
            [5, 80, 81, 9],
            "variant 2, picked on the device"
        );
    }

    /// A per-sequence input the host hands over as an empty slice lands the bytes the one zeroed
    /// word a `len.max(1)` shared buffer once carried for it did: the zero padding past an input
    /// covers that word, so a step input borrowed straight from the request writes what an upload
    /// of it wrote.
    #[test]
    fn an_empty_per_sequence_input_lands_as_its_one_zero_word() {
        let Some(pool) = build_multi_bucket_pool(&[4], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        pool.ensure_mtl4();
        let mut guard = pool.checkout().expect("a worker");
        let landed = |g: &PooledWorker<_>, set| {
            let set = g.runtime.sets.get(set);
            (
                crate::mtl4_dispatch::read_slice::<u32>(set.cu_seqlens_q.buffer(), 4),
                crate::mtl4_dispatch::read_slice::<u32>(set.seq_used_k.buffer(), 4),
            )
        };
        // `per_seq` a sequence's used KV lengths, over sequences of no rows.
        let mut run = |per_seq: &[u32]| {
            let kv = KvSlots {
                slot_mapping: &NO_SLOT,
                seqused_k: per_seq,
                block_table: &[],
                sliding_slot_mappings: &[],
                sliding_block_tables: &[],
            };
            let inputs = ForwardInputs {
                span_ids: None,
                rows: step_rows(StepTokens {
                    num_tokens: NumTokens(1),
                    input_ids: &[5],
                    positions: Positions::Flat(&[0]),
                    cu_seqlens_q: &[0; 4][..=per_seq.len()],
                    kv,
                }),
                sampled_rows: &EVERY_ROW[..1],
                gdn_state_indices: None,
                gdn_is_fresh: None,
                draft: None,
                vision_rope_freqs: None,
                vision_cu_seqlens_full: None,
                vision_cu_seqlens_window: None,
                vision_window_index: None,
                vision_reverse_indices: None,
                vision_position_ids: None,
                pixels: None,
                pos_embeds: None,
                mm_embeds: None,
                mm_dst_rows: None,
                mrope_cos_sin: None,
                target_hidden: None,
                device_inputs: &[],
                deferred: None,
                reads: ForwardReads::Outputs,
                backbone_rows: None,
            };
            let set = commit_step(&pool, &mut guard, &inputs);
            landed(&guard, set)
        };
        run(&[7, 8, 9]);
        let uploaded = run(&[0]);
        run(&[7, 8, 9]);
        assert_eq!(
            run(&[]),
            uploaded,
            "an empty slice lands one zero word's bytes"
        );
        assert_eq!(uploaded, (vec![0; 4], vec![0; 4]));
    }

    /// Every buffer a step's input writes reach is in the set its command buffer declares: a copy
    /// or fill into one that is not lands wherever its stale pages map, which on gemma-4-12b at a
    /// long context is a buffer the forward reads (#429).
    #[test]
    fn a_step_writes_only_buffers_its_command_buffer_holds_resident() {
        let Some(pool) = build_multi_bucket_pool(&[4], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        pool.ensure_mtl4();
        let residency = pool.allocator.residency();
        let sampled = laid(&pool.device, residency, [&[42]]);
        let mut guard = pool.checkout().expect("a worker");
        let token =
            crate::interpreter::metal::DeviceInput::token(DeviceSpan::section::<0, 1>(&sampled), 0);
        let kv = KvSlots {
            slot_mapping: &[3],
            seqused_k: &[4],
            block_table: &[],
            sliding_slot_mappings: &[],
            sliding_block_tables: &[],
        };
        let inputs = ForwardInputs {
            span_ids: Some(&[0]),
            rows: step_rows(StepTokens {
                num_tokens: NumTokens(1),
                input_ids: &[5],
                positions: Positions::Flat(&[3]),
                cu_seqlens_q: &[0, 1],
                kv,
            }),
            sampled_rows: &EVERY_ROW[..1],
            gdn_state_indices: None,
            gdn_is_fresh: Some(&[0]),
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            target_hidden: None,
            device_inputs: &[token],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        let set = commit_step(&pool, &mut guard, &inputs);
        // What the host wrote — every buffer of every set, each one a ring slot's forward or a
        // forward played onto another's command buffer writes — and where the device's copies
        // read and land: each op of the step's device dispatch, read back from its ring slot's
        // region.
        let reached: Vec<&Buffer> = guard
            .runtime
            .sets
            .iter()
            .flat_map(|set| set.buffers())
            .collect();
        let flushed = guard
            .device
            .device
            .expect("the step copies its device input");
        // Each op's `src` and `dst`, the kernel's layout's two addresses after its four words.
        let ops: Vec<(u64, u64)> = {
            let mut mtl4 = pool.mtl4.lock().expect("mtl4 mutex");
            let ring = mtl4
                .as_mut()
                .expect("ensure_mtl4 succeeded")
                .ring
                .get_mut(set);
            let at = (flushed.ops - flushed.region) as usize;
            let bytes = ring.region.bytes(at, flushed.count * size_of::<SelectOp>());
            let address = |b: &[u8]| u64::from_ne_bytes(b.try_into().expect("eight bytes"));
            (bytes.as_chunks::<{ size_of::<SelectOp>() }>().0.iter())
                .map(|b| (address(&b[16..24]), address(&b[24..32])))
                .collect()
        };
        let within = |address: u64, b: &ProtocolObject<dyn MTLBuffer>| {
            (b.gpuAddress()..b.gpuAddress() + b.length() as u64).contains(&address)
        };
        // What the step's device inputs read: the buffers their spans hold.
        let sources: Vec<&ProtocolObject<dyn MTLBuffer>> = (inputs.device_inputs.iter())
            .map(|d| d.src.buffer())
            .collect();
        for &(src, dst) in &ops {
            assert!(
                sources.iter().any(|b| within(src, b)),
                "the device input reads the buffer it names"
            );
            assert!(
                reached.iter().any(|b| within(dst, b)),
                "the device input lands in a buffer of a step input set"
            );
        }
        let runtime = guard.runtime.sets.get(set);
        let named = |b: &Buffer| {
            let fields = [
                ("input_ids", &runtime.input_ids),
                ("positions", &runtime.positions),
                ("cu_seqlens_q", &runtime.cu_seqlens_q),
                ("seq_used_k", &runtime.seq_used_k),
                ("span_ids", &runtime.span_ids),
                ("num_sample_rows_u32", &runtime.num_sample_rows_u32),
                ("sample_indices", &runtime.sample_indices),
                ("gdn_is_fresh", &runtime.gdn_is_fresh),
            ];
            (fields.iter())
                .find(|(_, f)| std::ptr::eq(f.buffer(), b))
                .map_or("a buffer", |(n, _)| n)
        };
        for b in reached {
            assert!(
                residency.holds(&**b),
                "the step writes {}, which its command buffer does not hold resident",
                named(b)
            );
        }
        for b in sources {
            assert!(
                residency.holds(b),
                "the step reads a device input its command buffer does not hold resident"
            );
        }
    }

    /// Two forwards played onto one command buffer, on one worker: each reads its own inputs — its
    /// host bytes staged past the first's, its device inputs over the host's placeholders, and
    /// target hidden rows the host gave none of, padded past them.
    #[test]
    fn forwards_onto_one_command_buffer_read_their_own_inputs() {
        use crate::interpreter::metal::{DeviceInput, DeviceInputInto};
        use objc2_metal::{MTL4VisibilityOptions, MTLStages};
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = Arc::new(device.device.clone());
        let (weights, allocator) = build_test_weights(&device);
        // A pool committing its own command buffer, and one whose forwards are played onto it,
        // in one allocator's residency (a head's pool shares its target's).
        let head = weights.onto();
        let none = StagingBound::default();
        let onto = StagingBound::writes(64, 1 << 12).then(StagingBound::pads(64));
        let pool = (&*weights, Arc::clone(&allocator));
        let pool = build_pool_on(
            device.clone(),
            pool,
            &[4],
            1,
            |_| true,
            placeholder_runtime(none),
        );
        let played = (&head, Arc::clone(&allocator));
        let played = build_pool_on(device, played, &[4], 1, |_| true, placeholder_runtime(onto));
        pool.ensure_mtl4();
        let pin = |buffer| pool.allocator.residency().pin(buffer);
        // Two positions, two hidden rows, a position and a hidden row.
        let src = laid(
            &pool.device,
            pool.allocator.residency(),
            [&[10, 11], &[11, 12], &[20], &[21]],
        );
        let seen = pin(crate::mtl4_dispatch::shared_zeroed(&pool.device, 96));
        pool.allocator.residency().commit();
        let inputs = |ids, positions, device_inputs| ForwardInputs {
            span_ids: None,
            rows: one_sequence(ids, positions),
            sampled_rows: &EVERY_ROW[..<[u32]>::len(ids)],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            target_hidden: None,
            device_inputs,
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        let first = [
            DeviceInput::head(
                DeviceSpan::section::<0, 4>(&src),
                DeviceInputInto::Positions,
            ),
            DeviceInput::head(
                DeviceSpan::section::<1, 4>(&src),
                DeviceInputInto::TargetHidden,
            ),
        ];
        let second = [
            DeviceInput::head(
                DeviceSpan::section::<2, 4>(&src),
                DeviceInputInto::Positions,
            ),
            DeviceInput::head(
                DeviceSpan::section::<3, 4>(&src),
                DeviceInputInto::TargetHidden,
            ),
        ];
        // What each forward's tape read: its input ids, positions and target hidden rows.
        let record = |enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
                      runtime: &RuntimeBindings<OntoSets>,
                      at: usize| {
            let all = MTLStages::Dispatch | MTLStages::Blit;
            let device = MTL4VisibilityOptions::Device;
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(all, all, device);
            let set = runtime.sets.get(SetIx::ONTO);
            let from = [
                set.input_ids.buffer(),
                set.positions.buffer(),
                set.target_hidden.buffer(),
            ];
            for (i, from) in from.into_iter().enumerate() {
                // SAFETY: every buffer holds 16 bytes; `seen` holds 96.
                unsafe {
                    enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        from,
                        0,
                        &seen,
                        at + 16 * i,
                        16,
                    );
                }
            }
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(all, all, device);
        };
        let ((), committed) = pool
            .commit(
                |ix, _| Ok(Written::Before(ix, &())),
                |enc, _, slot, ()| {
                    // The inputs a model would build, given to the pool's own steps
                    // (`MetalWorkerPool::forward_onto`, `Onto::then`) as they are.
                    fn runtime<'o>(onto: &'o Onto<'_>) -> &'o RuntimeBindings<OntoSets> {
                        // SAFETY: `onto.worker` is the one `onto.pool` took, held while `onto` is.
                        unsafe { onto.pool.parts(onto.worker) }.1
                    }
                    let first = inputs(&[1, 2], &[100, 101], &first);
                    let mut onto = played.begin_onto(&first, enc, slot)?;
                    record(enc, runtime(&onto), 0);
                    let then = inputs(&[3], &[200], &second);
                    let bucket = played.bucket_for(&then)?;
                    // SAFETY: `onto` holds this pool's worker.
                    unsafe { played.encode_onto(&mut onto, bucket, &then, enc) }?;
                    record(enc, runtime(&onto), 48);
                    Ok(())
                },
            )
            .expect("commits");
        committed.in_flight.wait().expect("runs");
        let seen = crate::mtl4_dispatch::read_slice::<u32>(&seen, 24);
        let read = |forward: usize, input: usize| &seen[12 * forward + 4 * input..][..4];
        assert_eq!(read(0, 0), [1, 2, 0, 0], "the first forward's tokens");
        assert_eq!(
            read(0, 1),
            [10, 11, 0, 0],
            "the first forward's device positions"
        );
        assert_eq!(
            read(0, 2),
            [11, 12, 0, 0],
            "the first forward's device hidden rows"
        );
        assert_eq!(read(1, 0), [3, 0, 0, 0], "the second forward's tokens");
        assert_eq!(
            read(1, 1),
            [20, 0, 0, 0],
            "the second forward's device positions"
        );
        assert_eq!(
            read(1, 2),
            [21, 0, 0, 0],
            "the second forward's row, the first's padded"
        );
    }

    /// The bindings of an onto worker of `layout` over `tables`, a drafter's when `drafter`, its
    /// forwards staging at most `onto`.
    fn onto_runtime(
        d: &Device,
        layout: InputSetLayout,
        tables: InputTables,
        drafter: DrafterInputs,
        onto: StagingBound,
    ) -> RuntimeBindings<OntoSets> {
        let mut alloc = |n| alloc(d, n);
        let mut runtime = RuntimeBindings::placeholder(&mut alloc, 1, 16, onto);
        runtime.sets = InputSets::new(|_| layout.set(tables, &mut alloc));
        runtime.draft = (drafter == DrafterInputs::Held).then(|| DraftBindings {
            persistent: DraftRuntimeBuffers {
                ring_keys: Vec::new(),
                ring_values: Vec::new(),
                windows: alloc(16),
                retained: alloc(16),
                outputs: std::array::from_fn(|_| alloc(16)),
            },
            inputs: PerSet::new(|_| layout.draft_inputs(&mut alloc)),
        });
        runtime
    }

    /// Every schedule of forwards an [`Onto`] plays — an MTP head's chained passes; a block
    /// drafter's rebuild, commits and block draft — at its most, stages no more than its bound
    /// ([`InputSetLayout::onto_staging`]) in its ring slot's region: each play at the rows and
    /// sequences its schedule gives it, each block table row full, then empty, so every input is
    /// written and re-padded, and its device inputs at their most — a token a row, a run of
    /// hidden rows a sequence, and whole inputs.
    #[test]
    fn an_onto_schedule_stages_no_more_than_its_bound() {
        use crate::interpreter::metal::{DeviceInput, DeviceInputInto, DraftInputs};
        const WIDEST: u64 = 32;
        const HIDDEN_ROW: usize = 64;
        const SEQS: u64 = 4;
        const DRAFTS: usize = 3;
        const WINDOW: usize = 8;
        // The whole inputs each play copies from the device: the length of the array it builds.
        const WHOLE: usize = 3;
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = Arc::new(device.device.clone());
        let (weights, allocator) = build_test_weights(&device);
        let head = weights.onto();
        let none = StagingBound::default();
        let target = (&*weights, Arc::clone(&allocator));
        let target = build_pool_on(
            device.clone(),
            target,
            &[4],
            1,
            |_| true,
            placeholder_runtime(none),
        );
        target.ensure_mtl4();
        let tables = InputTables {
            max_m: WIDEST,
            groups: 1,
            rows: SEQS,
            stride: 128,
            span_page: 0,
        };
        let layout = InputSetLayout {
            sets: PerSet::<OntoSets, ()>::COUNT,
            max_m: WIDEST,
            vision_rope_freqs: 0,
            pixels: 0,
            vision_pos_embeds: 0,
            target_hidden: HIDDEN_ROW as u64,
            mm_embeds: 0,
            mm_dst_rows: 0,
            mrope_cos_sin: 0,
            draft_rows: DRAFTS as u64 + 1,
        };
        // What the device inputs copy from, an earlier forward's rows: laid out a step at a time.
        let mut src: Vec<Sectioned<4>> = Vec::new();
        // Each schedule's plays' rows, every play over every sequence: the chained passes' two
        // over the step's rows, then a row a sequence a further draft; the block drafter's rebuild
        // of every sequence's window, its commits cutting the step's rows, and its block draft.
        let chained = [WIDEST, WIDEST].into_iter();
        let chained = chained
            .chain(std::iter::repeat_n(SEQS, DRAFTS - 1))
            .collect();
        let commits = 1 + scratchy_state_decoder_gdn::pool::GDN_SAVES as u64;
        let rebuilt = SEQS * WINDOW as u64;
        let mut block: Vec<u64> = std::iter::repeat_n(WIDEST, rebuilt.div_ceil(WIDEST) as usize)
            .chain([WIDEST - SEQS * (commits - 1)])
            .chain(std::iter::repeat_n(SEQS, commits as usize - 1))
            .collect();
        block.push(SEQS * (DRAFTS as u64 + 1));
        let schedules: [(OntoPlays, Vec<u64>, DrafterInputs); 2] = [
            (
                OntoPlays::Chained {
                    drafts: DRAFTS,
                    whole_inputs: WHOLE,
                },
                chained,
                DrafterInputs::None,
            ),
            (
                OntoPlays::Block {
                    drafts: DRAFTS,
                    window: WINDOW,
                    whole_inputs: WHOLE,
                },
                block,
                DrafterInputs::Held,
            ),
        ];
        for (plays, schedule, drafter) in schedules {
            let bound = layout.onto_staging(tables, drafter, plays);
            let runtime = move |d: &Device, _| onto_runtime(d, layout, tables, drafter, bound);
            let played = (&head, Arc::clone(&allocator));
            let played = build_pool_on(device.clone(), played, &[4, 32], 1, |_| true, runtime);
            let table = vec![0u32; (SEQS * tables.stride) as usize];
            let ring_slots = [0u32; SEQS as usize];
            let lane_params = [crate::dflash2::DraftLaneParams::default(); SEQS as usize];
            let draft = (drafter == DrafterInputs::Held).then_some(DraftInputs {
                ring_slots: &ring_slots,
                lane_params: &lane_params,
                cycle: false,
            });
            let ((), committed) = target
                .commit(
                    |ix, _| Ok(Written::Before(ix, &())),
                    |enc, _, slot, ()| {
                        let mut onto = None;
                        for (i, &rows) in schedule.iter().enumerate() {
                            let n = rows as usize;
                            let ids = vec![0u32; n];
                            let slots = vec![u32::MAX; n];
                            let sampled: Vec<u32> = (0..rows as u32).collect();
                            let cu: Vec<u32> =
                                (0..=SEQS).map(|s| (s * rows / SEQS) as u32).collect();
                            // Every row full, then none: each re-padded the play after.
                            let used = [if i % 2 == 0 { 1 << 30 } else { 1 }; SEQS as usize];
                            let (seqs, per) = (SEQS as usize, n / SEQS as usize);
                            // A token, a sequence's hidden rows, a row each, a sequence each.
                            let words = [1, per * HIDDEN_ROW / 4, n, seqs].map(|w| vec![0; w]);
                            let words = [&words[0][..], &words[1], &words[2], &words[3]];
                            let residency = allocator.residency();
                            src.push(laid(&device, residency, words));
                            let src = src.last().expect("laid");
                            let device_inputs: Vec<DeviceInput> = (0..n)
                                .map(|r| DeviceInput::token(DeviceSpan::section::<0, 4>(src), r))
                                .chain((0..seqs).map(|q| DeviceInput {
                                    src: DeviceSpan::section::<1, 4>(src),
                                    into: DeviceInputInto::TargetHidden,
                                    at: q * per * HIDDEN_ROW,
                                }))
                                .chain::<[DeviceInput; WHOLE]>([
                                    DeviceInput::head(
                                        DeviceSpan::section::<2, 4>(src),
                                        DeviceInputInto::Positions,
                                    ),
                                    DeviceInput::head(
                                        DeviceSpan::section::<2, 4>(src),
                                        DeviceInputInto::SlotMapping,
                                    ),
                                    DeviceInput::head(
                                        DeviceSpan::section::<3, 4>(src),
                                        DeviceInputInto::SeqUsedK,
                                    ),
                                ])
                                .collect();
                            let kv = KvSlots {
                                slot_mapping: &slots,
                                seqused_k: &used,
                                block_table: &table,
                                sliding_slot_mappings: &[],
                                sliding_block_tables: &[],
                            };
                            let inputs = ForwardInputs {
                                span_ids: None,
                                rows: step_rows(StepTokens {
                                    num_tokens: NumTokens(n as u32),
                                    input_ids: &ids,
                                    positions: Positions::Flat(&ids),
                                    cu_seqlens_q: &cu,
                                    kv,
                                }),
                                sampled_rows: &sampled,
                                gdn_state_indices: None,
                                gdn_is_fresh: None,
                                draft,
                                vision_rope_freqs: None,
                                vision_cu_seqlens_full: None,
                                vision_cu_seqlens_window: None,
                                vision_window_index: None,
                                vision_reverse_indices: None,
                                vision_position_ids: None,
                                pixels: None,
                                pos_embeds: None,
                                mm_embeds: None,
                                mm_dst_rows: None,
                                mrope_cos_sin: None,
                                target_hidden: None,
                                device_inputs: &device_inputs,
                                deferred: None,
                                reads: ForwardReads::Outputs,
                                backbone_rows: None,
                            };
                            match &mut onto {
                                None => onto = Some(played.begin_onto(&inputs, enc, slot)?),
                                Some(onto) => {
                                    let bucket = played.bucket_for(&inputs)?;
                                    // SAFETY: `onto` holds this pool's worker.
                                    unsafe { played.encode_onto(onto, bucket, &inputs, enc) }?;
                                }
                            }
                        }
                        let onto = onto.expect("a schedule plays");
                        // SAFETY: `onto` holds a `PooledWorker` of `played`'s, out of it.
                        let pooled = unsafe {
                            (onto.worker.cast::<PooledWorker<OntoTestWeights>>()).as_ref()
                        };
                        let used = pooled.staging.get(slot).staging.used();
                        assert!(
                            used > 0 && used <= bound.bytes(),
                            "{plays:?} staged {used} bytes, its bound {}",
                            bound.bytes(),
                        );
                        Ok(())
                    },
                )
                .expect("commits");
            committed.in_flight.wait().expect("runs");
        }
    }

    #[test]
    fn forward_rejects_zero_tokens() {
        let Some(pool) = build_multi_bucket_pool(&[1], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let inputs = ForwardInputs {
            span_ids: None,
            rows: one_sequence(&[], &[]),
            sampled_rows: &EVERY_ROW[..0],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            device_inputs: &[],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        let err = pool
            .forward(&inputs, |_, _| ())
            .expect_err("zero-token forward rejected");
        assert!(matches!(err, ForwardError::ZeroTokens));
        // Worker was never checked out — pool stays at the eager 1.
        assert_eq!(pool.available(), 1);
    }

    #[test]
    fn forward_rejects_oversized_token_count() {
        let Some(pool) = build_multi_bucket_pool(&[1, 8], 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let big = vec![0u32; 9];
        let inputs = ForwardInputs {
            span_ids: None,
            rows: one_sequence(&big, &big),
            sampled_rows: &EVERY_ROW[..9],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            device_inputs: &[],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        match pool.forward(&inputs, |_, _| ()) {
            Err(ForwardError::NoBucketFits {
                num_tokens: 9,
                max_bucket: 8,
            }) => {}
            other => panic!("expected NoBucketFits {{ 9, 8 }}, got {other:?}"),
        }
        assert_eq!(pool.available(), 1, "no checkout on bucket failure");
    }

    /// `BufferTooSmall` fires when the caller stages more bytes than
    /// the runtime buffer can hold. Crafted by sizing the runtime
    /// `input_ids` buffer to 16 bytes (default in this test setup) under
    /// a bucket of 8 rows, and passing a step of 5 tokens (20 bytes).
    #[test]
    fn forward_rejects_oversized_input_slice() {
        // Single-bucket pool with the *smaller* runtime layout — `build_pool_of`
        // allocates 16-byte runtime buffers whatever its bucket holds,
        // perfect for triggering the overflow path.
        let Some(pool) = build_pool_of(1, 8) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        // 5 × u32 = 20 bytes; runtime input_ids buffer is 16 bytes. The door picks the 8-row
        // bucket for its 5 tokens.
        let too_big = [0u32, 0u32, 0u32, 0u32, 0u32];
        let inputs = ForwardInputs {
            span_ids: None,
            rows: one_sequence(&too_big, &too_big),
            sampled_rows: &EVERY_ROW[..1],
            gdn_state_indices: None,
            gdn_is_fresh: None,
            draft: None,
            vision_rope_freqs: None,
            vision_cu_seqlens_full: None,
            vision_cu_seqlens_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            mm_embeds: None,
            mm_dst_rows: None,
            mrope_cos_sin: None,
            device_inputs: &[],
            deferred: None,
            reads: ForwardReads::Outputs,
            backbone_rows: None,
        };
        let err = pool
            .forward(&inputs, |_, _| ())
            .expect_err("oversized slice rejected");
        match err {
            ForwardError::BufferTooSmall {
                kind: "input_ids",
                bytes_needed: 20,
                bytes_available: 16,
            } => {}
            other => panic!("expected BufferTooSmall on input_ids, got {other:?}"),
        }
        // Checkout happened (validation runs after checkout) — verify
        // the worker came back via guard drop on the early Err return.
        assert_eq!(
            pool.available(),
            1,
            "worker returned to pool after validation failure"
        );
    }

    // ──────────────── Phase 5.F.4: for_buckets() ────────────────

    /// A bucket's two band rows, identical — the twin rows a real model emits when its bands
    /// fold the same step tape, so whichever band the device picks serves it.
    fn twin_rows(spec: &MetalBucketSpec) -> Vec<MetalBucketSpec> {
        vec![
            *spec,
            MetalBucketSpec {
                band: FoldBand::Wide,
                ..*spec
            },
        ]
    }

    /// Baked tape rungs for an empty test bucket — what the macro
    /// would emit for `(empty, empty)` instruction streams: an
    /// empty-command tape per (gen class × chunked) pair at KV cap 128.
    fn test_empty_tapes(
        bucket_m: u32,
        num_arena_slots: u32,
    ) -> &'static [crate::tape::lowered::ClassedTape] {
        use crate::tape::lowered::{ClassedTape, GenClass, PlayedTape, baked};
        let tape: PlayedTape = crate::tape::lowered::LoweredMetalTape {
            bucket_m,
            num_arena_slots,
            commands: crate::tape::lowered::TapeCommands::EMPTY,
            barrier_before: &[],
            // Straight-line: this fixture is one hand-built body, no rolled layer loop.
            loops: &[],
            splitk_scratch_bytes: 0,
            moe_scratch_bytes: 0,
            decode_partials: crate::tape::lowered::DecodePartials::default(),
            roped_k_scratch_bytes: 0,
            logits_rows: crate::tape::lowered::LogitsRows::Bucket,
            live: &[],
        };
        let mut v = Vec::new();
        for gen_class in [GenClass::M1, GenClass::Mid, GenClass::M5, GenClass::M5Wide] {
            for addressing in [KvAddressing::Direct, KvAddressing::Chunked] {
                v.push(ClassedTape {
                    gen_class,
                    addressing,
                    cap: MaxBlocksPerSeq(128),
                    tape,
                });
            }
        }
        baked(v)
    }
    const TEST_ARENA_BYTES: &[u64] = &[4096, 4096];

    /// Each of `tapes` with its bucket row (leaked: a pool's rows are `'static`). A test's forwards
    /// read no output slot, so each row's are slot 0.
    fn test_buckets(
        tapes: &[PlayedTape],
        plays_result: impl Fn(u32) -> bool,
    ) -> Vec<(&'static MetalBucketSpec, PlayedTape)> {
        (tapes.iter())
            .map(|&tape| {
                let spec = MetalBucketSpec {
                    num_arena_slots: tape.num_arena_slots,
                    ..*test_spec(tape.bucket_m, plays_result(tape.bucket_m))
                };
                (&*Box::leak(Box::new(spec)), tape)
            })
            .collect()
    }

    /// A narrow row of `bucket_m` rows, which plays its result when `plays_result` (leaked: a
    /// pool's rows are `'static`).
    fn test_spec(bucket_m: u32, plays_result: bool) -> &'static MetalBucketSpec {
        Box::leak(Box::new(MetalBucketSpec {
            bucket_m,
            band: FoldBand::Narrow,
            num_arena_slots: 2,
            terminal_slot: 0,
            backbone_slot: 0,
            arena_bytes: TEST_ARENA_BYTES,
            logits_row_bytes: 0,
            tapes: &[],
            kernels: &[],
            plays_result,
            weight_bytes: crate::tape::step::WeightBytes::default(),
        }))
    }

    /// The test rows' arena at rows `M`: [`TEST_ARENA_BYTES`].
    struct TestArena<M>(std::marker::PhantomData<M>);

    impl<M> crate::tape::typed::Arena for TestArena<M> {
        type Rows = M;
        const BYTES: &'static [u64] = TEST_ARENA_BYTES;
    }

    use scratchy_tensors::typed::typenum as t;
    crate::baked_buckets! {
        enum TestBucket {
            T1 = (t::U1, Narrow, TestArena<t::U1>),
            T1Wide = (t::U1, Wide, TestArena<t::U1>),
            T4 = (t::U4, Narrow, TestArena<t::U4>),
            T8 = (t::U8, Narrow, TestArena<t::U8>),
            T8Wide = (t::U8, Wide, TestArena<t::U8>),
            T32 = (t::U32, Narrow, TestArena<t::U32>),
            T64 = (t::U64, Narrow, TestArena<t::U64>),
        }
    }

    impl BakedBuckets for TestWeights {
        type Bucket = TestBucket;
        type Sets = RingSets;
        const CAPTURED_ROW_BYTES: usize = 0;
    }

    /// [`TestWeights`] as a model whose forwards are only played onto another's command buffer
    /// (an MTP head's, a block drafter's): one step input set, which [`Onto`] writes.
    struct OntoTestWeights(TestWeights);

    impl TestWeights {
        /// The same weights, as a model whose forwards are played onto another's.
        fn onto(&self) -> OntoTestWeights {
            OntoTestWeights(TestWeights {
                rmsnorm_layer: RmsNorm::new(self.rmsnorm_layer.weight, 1e-5),
            })
        }
    }

    impl CanonicalParams for OntoTestWeights {
        const FACTS: scratchy_ir::model_facts::ModelFacts = TestWeights::FACTS;
    }

    impl BindSources for OntoTestWeights {
        type RopeTables = ();

        unsafe fn store_codes(&self, class: crate::tape::lowered::GenClass) {
            unsafe { self.0.store_codes(class) }
        }

        fn bind_sources(&self, tables: &()) -> SourceTable {
            self.0.bind_sources(tables)
        }

        fn lent_codes(&self) -> Vec<(&'static str, GpuTensor<crate::MetalHome>)> {
            self.0.lent_codes()
        }
    }

    impl BakedBuckets for OntoTestWeights {
        type Bucket = TestBucket;
        type Sets = OntoSets;
        const CAPTURED_ROW_BYTES: usize = 0;
    }

    /// The tests give a pool's forwards their inputs as built ([`MetalWorkerPool::begin_onto`]):
    /// no test builds a model's context.
    impl ForwardsOnto for OntoTestWeights {
        const VOCAB: u32 = TestWeights::Q_SIZE as u32;

        unsafe fn with_forward_inputs<R>(
            _: TokenStride,
            _: &ForwardCtx<'_>,
            _: crate::tape::ids::NumTokens,
            _: impl FnOnce(&ForwardInputs<'_>) -> R,
        ) -> R {
            unreachable!("no pool test builds a model's forward context")
        }
    }

    /// `specs` as one model's rungs, ranked `ranks` (leaked: a pool's rungs are `'static`).
    fn test_rungs(specs: &[MetalBucketSpec], ranks: ArenaRanks) -> &'static MetalRungs {
        Box::leak(Box::new(MetalRungs {
            buckets: Box::leak(specs.to_vec().into_boxed_slice()),
            ranks,
            door: super::super::bucket::bucket_row::<TestBucket>,
        }))
    }

    fn build_via_for_buckets(
        bucket_specs: &[MetalBucketSpec],
        max_workers: usize,
    ) -> Option<Result<MetalWorkerPool<TestWeights>, PoolBuildError>> {
        let device = crate::detect_device().filter(|_| crate::metal4_available())?;
        let device = Arc::new(device.device.clone());
        let (weights, allocator) = build_test_weights(&device);
        let runtime_factory: RuntimeFactory<RingSets> =
            RuntimeFactory::new(|d, _| empty_runtime(d, 1));
        Some(MetalWorkerPool::<TestWeights>::for_buckets(
            device,
            &weights,
            &(),
            allocator,
            test_rungs(bucket_specs, ArenaRanks::NONE),
            runtime_factory,
            NonZeroUsize::new(max_workers).expect("a worker"),
            None,
            128, // block_cap (test default — matches the legacy MAX_BLOCKS_PER_SEQ)
            KvAddressing::Direct,
            None,
            ArenaShare::Own,
            TerminalReads::Gpu,
            &select_baked(),
            TEST_DEFERRED,
        ))
    }

    /// Empty bucket_specs surfaces `PoolBuildError::NoBuckets` —
    /// ahead of any Metal-device interaction so this test runs even
    /// on non-Apple hosts.
    #[test]
    fn for_buckets_rejects_empty_specs() {
        // Note: this path runs without a Metal device because the
        // `NoBuckets` check fires before any device call — no
        // silent-skip needed.
        let device = match crate::detect_device() {
            Some(d) => Arc::new(d.device.clone()),
            None => {
                eprintln!("skipping: no Metal device");
                return;
            }
        };
        let (weights, allocator) = build_test_weights(&device);
        let runtime_factory: RuntimeFactory<RingSets> =
            RuntimeFactory::new(|d, _| empty_runtime(d, 1));
        let res = MetalWorkerPool::<TestWeights>::for_buckets(
            device,
            &weights,
            &(),
            allocator,
            test_rungs(&[], ArenaRanks::NONE),
            runtime_factory,
            NonZeroUsize::MIN,
            None,
            128, // block_cap (unused — NoBuckets fires first)
            KvAddressing::Direct,
            None,
            ArenaShare::Own,
            TerminalReads::Gpu,
            &select_baked(),
            TEST_DEFERRED,
        );
        match res {
            Err(PoolBuildError::NoBuckets) => {}
            Err(other) => panic!("expected NoBuckets, got Err({other})"),
            Ok(_) => panic!("expected NoBuckets, got Ok(_)"),
        }
    }

    /// Single empty bucket builds: lower_pair on `(empty, empty)`
    /// produces an empty-command tape with the right `bucket_m` and
    /// `num_arena_slots`; the worker bakes one no-op dispatch; the pool
    /// stands up a worker eagerly. Verifies the constructor wires
    /// pipeline cache / lowering / pool spawn end-to-end.
    #[test]
    fn for_buckets_builds_pool_for_single_empty_bucket() {
        let spec = MetalBucketSpec {
            bucket_m: 1,
            band: FoldBand::Narrow,
            num_arena_slots: 2,
            terminal_slot: 1,
            backbone_slot: 0,
            arena_bytes: TEST_ARENA_BYTES,
            logits_row_bytes: 0,
            tapes: test_empty_tapes(1, 2),
            kernels: &[],
            plays_result: true,
            weight_bytes: crate::tape::step::WeightBytes::default(),
        };
        let specs = twin_rows(&spec);
        let Some(res) = build_via_for_buckets(&specs, 2) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pool = res.expect("for_buckets constructs pool");
        assert_eq!(pool.max_workers(), 2);
        assert_eq!(pool.current_size(), 1, "first worker eagerly created");
        assert_eq!(pool.available(), 1);
    }

    /// A bucket spec with NO baked tape rungs (what the macro emits
    /// for a canonical the front end refused — dense MoE on metal) must
    /// refuse pool construction with `NoRung`, NOT build a pool
    /// whose forward runs a no-op dispatch and whose tail then panics on
    /// `arena[terminal_slot]` index-OOB. Pins the documented refusal
    /// contract: "the POOL refuses at load".
    #[test]
    fn for_buckets_refuses_bucket_with_no_tape_variants() {
        let spec = MetalBucketSpec {
            bucket_m: 1,
            band: FoldBand::Narrow,
            num_arena_slots: 2,
            terminal_slot: 1,
            backbone_slot: 0,
            arena_bytes: TEST_ARENA_BYTES,
            logits_row_bytes: 0,
            tapes: &[],
            kernels: &[],
            plays_result: true,
            weight_bytes: crate::tape::step::WeightBytes::default(),
        };
        let specs = twin_rows(&spec);
        let Some(res) = build_via_for_buckets(&specs, 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        match res {
            Err(PoolBuildError::NoRung { bucket_m, .. }) => {
                assert_eq!(bucket_m, 1, "refusal names the offending bucket");
            }
            Err(other) => panic!("expected NoRung, got Err({other})"),
            Ok(_) => panic!(
                "expected NoRung, got Ok(_) — a rung-less bucket built a pool; \
                 its forward would no-op and its tail would panic on arena index-OOB"
            ),
        }
    }

    /// Two empty buckets — verifies the door sees both
    /// `bucket_m`s and the constructor preserves spec order via
    /// `Arc<[…]>`.
    #[test]
    fn for_buckets_preserves_bucket_order() {
        let narrow = [
            MetalBucketSpec {
                bucket_m: 1,
                band: FoldBand::Narrow,
                num_arena_slots: 2,
                terminal_slot: 1,
                backbone_slot: 0,
                arena_bytes: TEST_ARENA_BYTES,
                logits_row_bytes: 0,
                tapes: test_empty_tapes(1, 2),
                kernels: &[],
                plays_result: true,
                weight_bytes: crate::tape::step::WeightBytes::default(),
            },
            MetalBucketSpec {
                bucket_m: 8,
                band: FoldBand::Narrow,
                num_arena_slots: 2,
                terminal_slot: 1,
                backbone_slot: 0,
                arena_bytes: TEST_ARENA_BYTES,
                logits_row_bytes: 0,
                tapes: test_empty_tapes(8, 2),
                kernels: &[],
                plays_result: true,
                weight_bytes: crate::tape::step::WeightBytes::default(),
            },
        ];
        let specs = narrow.iter().flat_map(twin_rows).collect::<Vec<_>>();
        let Some(res) = build_via_for_buckets(&specs, 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pool = res.expect("for_buckets constructs pool");
        let at = |n| bucket::<TestBucket>(&pool.bucket_specs, n).map(|b| b.picked().index());
        assert_eq!(at(1).ok(), Some(0));
        assert_eq!(at(8).ok(), Some(1));
        assert!(matches!(at(9), Err(ForwardError::NoBucketFits { .. })));
    }

    /// A pool's bucket row is its own bucket's, in its device's band: the model's table holds a
    /// row per bucket per fold band, so the pool's bucket index is no index into that table (the
    /// bands' rows interleave). Each band's rows here name their own slots, so a row of the other
    /// band, or of another bucket, shows.
    #[test]
    fn a_pools_bucket_row_is_its_own_buckets_in_one_band() {
        let slots = |band| match band {
            FoldBand::Narrow => (1, 0),
            FoldBand::Wide => (0, 1),
        };
        let row = |bucket_m, band| {
            let (terminal_slot, backbone_slot) = slots(band);
            MetalBucketSpec {
                bucket_m,
                band,
                num_arena_slots: 2,
                terminal_slot,
                backbone_slot,
                arena_bytes: TEST_ARENA_BYTES,
                logits_row_bytes: 0,
                tapes: test_empty_tapes(bucket_m, 2),
                kernels: &[],
                plays_result: true,
                weight_bytes: crate::tape::step::WeightBytes::default(),
            }
        };
        let specs = ([1, 8].into_iter())
            .flat_map(|m| [FoldBand::Narrow, FoldBand::Wide].map(|band| row(m, band)))
            .collect::<Vec<_>>();
        let Some(res) = build_via_for_buckets(&specs, 1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let pool = res.expect("for_buckets constructs pool");
        let band = pool.bucket_specs[0].band;
        for bucket_m in [1, 8] {
            let spec = (bucket::<TestBucket>(&pool.bucket_specs, bucket_m).map(|b| b.row()))
                .expect("a kept bucket of the request's rows");
            assert_eq!(spec.bucket_m, bucket_m);
            assert_eq!(spec.band, band);
            assert_eq!((spec.terminal_slot, spec.backbone_slot), slots(band));
        }
    }

    /// A model's bucket sizes name each bucket once, whatever rows its bands add.
    #[test]
    fn bucket_ms_names_each_bucket_once() {
        let spec = |bucket_m| MetalBucketSpec {
            bucket_m,
            band: FoldBand::Narrow,
            num_arena_slots: 2,
            terminal_slot: 1,
            backbone_slot: 0,
            arena_bytes: TEST_ARENA_BYTES,
            logits_row_bytes: 0,
            tapes: &[],
            kernels: &[],
            plays_result: true,
            weight_bytes: crate::tape::step::WeightBytes::default(),
        };
        let specs = [spec(1), spec(8)]
            .iter()
            .flat_map(twin_rows)
            .collect::<Vec<_>>();
        assert_eq!(specs.len(), 4);
        assert_eq!(test_rungs(&specs, ArenaRanks::NONE).bucket_ms(), [1, 8]);
    }

    /// A host pool built to hold its guest allocates what the budget prices for it
    /// (`PickedRung::hosting_arena_bytes`), and a guest pool built in what it shares runs in the
    /// host's buffers rank by rank, never in the host's hidden states; a guest keeps no logits for
    /// the host.
    #[test]
    fn a_guest_pool_runs_in_its_host_pools_arena() {
        use crate::interpreter::metal::__re::MTLBuffer as _;
        let Some(device) = crate::detect_device().filter(|_| crate::metal4_available()) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = Arc::new(device.device.clone());
        const K: u64 = 1024;
        // Whole sparse tiles, so the buffers' lengths are the bytes asked for.
        static HOST_ARENA: [u64; 3] = [256 * K, 64 * K, 128 * K];
        static GUEST_ARENA: [u64; 3] = [64 * K, 128 * K, 512 * K];
        let spec = |arena: &'static [u64], backbone_slot| MetalBucketSpec {
            bucket_m: 1,
            band: FoldBand::Narrow,
            num_arena_slots: 3,
            terminal_slot: 1,
            backbone_slot,
            arena_bytes: arena,
            logits_row_bytes: 0,
            tapes: test_empty_tapes(1, 3),
            kernels: &[],
            plays_result: true,
            weight_bytes: crate::tape::step::WeightBytes::default(),
        };
        let (host, guest) = (
            twin_rows(&spec(&HOST_ARENA, 2)),
            twin_rows(&spec(&GUEST_ARENA, 0)),
        );
        let host = test_rungs(&host, ArenaRanks::new(&[0, 2, 1], &[0, 1], &host));
        let guest = test_rungs(&guest, ArenaRanks::new(&[2, 1, 0], &[2, 1], &guest));
        let pick = |rungs: &MetalRungs| {
            (rungs.pick(&device, None, 128, KvAddressing::Direct)).expect("a test rung")
        };
        let needs = pick(guest).guest(None);
        let priced = pick(host).hosting_arena_bytes(None, &needs);
        let (weights, allocator) = build_test_weights(&device);
        let build = |rungs, share, terminal| {
            let factory = RuntimeFactory::new(|d, _| empty_runtime(d, 1));
            MetalWorkerPool::<TestWeights>::for_buckets(
                device.clone(),
                &weights,
                &(),
                allocator.clone(),
                rungs,
                factory,
                NonZeroUsize::MIN,
                None,
                128,
                KvAddressing::Direct,
                None,
                share,
                terminal,
                &select_baked(),
                TEST_DEFERRED,
            )
        };
        let host_pool = build(host, ArenaShare::Hosts(needs), TerminalReads::Gpu)
            .expect("the host pool builds");
        assert_eq!(host_pool.role(), ArenaRole::Host);
        let host_worker = host_pool.checkout().expect("a host worker");
        let allocated: u64 = (host_worker.worker.arena.iter())
            .map(|b| b.length() as u64)
            .sum();
        assert_eq!(allocated, HOST_ARENA.iter().sum::<u64>() + priced);

        let shared = || ArenaShare::In(Arc::clone(host_pool.hosted()));
        let guest_pool = build(guest, shared(), TerminalReads::Gpu).expect("the guest pool builds");
        assert_eq!(guest_pool.role(), ArenaRole::Guest);
        let guest_worker = guest_pool.checkout().expect("a guest worker");
        let at = |arena: &[Buffer], slot: usize| arena[slot].gpuAddress();
        let (h, g) = (&host_worker.worker.arena, &guest_worker.worker.arena);
        assert_eq!(at(g, 2), at(h, 0), "rank 0");
        assert_eq!(at(g, 1), at(h, 1), "rank 1");
        assert_eq!(at(g, 0), at(h, 3), "rank 2, past the host's hosting slots");
        assert!(
            (0..3).all(|slot| at(g, slot) != at(h, 2)),
            "the host's hidden states"
        );

        let refused = build(guest, shared(), TerminalReads::Host).err();
        assert!(
            matches!(refused, Some(PoolBuildError::GuestReadsLogits)),
            "{refused:?}"
        );
    }
}
