// SPDX-License-Identifier: Apache-2.0
//! The resident SuperDSC executor — the live on-silicon run path, in Rust.
//!
//! The SuperDSC emitter produces a dxp device bundle (one device program per launch group + the
//! placement manifest). This module runs it DIRECTLY on the AIU through [`crate::runtime`]: the
//! program, the packed weights and the paged KV pool are allocated ONCE in [`Executor::prepare`]
//! and live on-card; each step ([`Executor::submit_step`]) DMAs only the (small) activations in
//! and its pick out — weights and KV are NEVER re-uploaded. That residency is the whole perf point.
//!
//! fp16 is the device-native SEN169 (`senfp169`), not IEEE fp16: every 2-byte element converts
//! IEEE→sen on H2D and sen→IEEE on D2H ([`scratchy_target_spyre::sen_convert`]).
//!
//! ⛔ WHAT LIVES WHERE. Nothing here computes a KV address: which request an op touches, how many
//! passes its group takes and what that shifts each segment base by are all [`scratchy_target_spyre::fold_plan`]'s,
//! which owns the page maps and the write cursors. The bundle's own shape is
//! [`scratchy_target_spyre::bundle_code`]'s, byte conversion is [`scratchy_target_spyre::sen_convert`]/[`scratchy_target_spyre::stage_weight`]'s, and the card
//! surface is [`crate::runtime`]'s. This module is the sequencing: what to allocate, what to launch, in what
//! order, with which base.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::{NonZeroU64, NonZeroUsize};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use flex_rs::memory_region::MemoryType;
use flex_rs::stream::RuntimeStreamError;
use tracing::{debug, info};

use crate::cb_plan;
use crate::pinned::{CardPinned, HostLead, HostLeadMut, card_pinned};
use crate::runtime::{
    BatchedCb, ByteOffset, ByteSize, CardStream, CardSurface, ChunkWindow, ClipWindows,
    ControlBlockWire, DevAddr, HwError, PeerLink, PfRuntime, ReadPeek, ReadSignal, RenderedCanvas,
};
use crate::step_stage::{PinnedSlot, Seat, SlotCard, StagedStep, StepPack, StepView};
use scratchy_target_spyre::allocator::HostBytes;
use scratchy_target_spyre::boot_read::WeightFeed;
use scratchy_target_spyre::bundle_code::{
    self as bundle, KernelWeight, KvBank, NUM_SEGMENTS, Placement, SweptCols,
};
use scratchy_target_spyre::fold_plan::{self, OpKv};
use scratchy_target_spyre::host_buf::HostBuf;
use scratchy_target_spyre::sen_convert;
use scratchy_target_spyre::stage_weight::{Element, RetileWalk, stage_weight};

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  Typed quantities. Every number below names WHICH number it is; the executor never takes a bare
//  integer for a thing that has a unit, because the whole bug class this path has produced is one
//  quantity standing in for another (a slot for a position, a page for a row, elements for bytes).
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// A TENSOR-SEGMENT index, proven in range by construction. The segment COUNT is a property of the
/// executor model (the hardware caps a launch at 7 tensor segments; seg7 is the program), so it is a
/// CONST GENERIC — and a `Seg` therefore cannot name a segment the session has no region for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Seg<const N: usize>(usize);

impl<const N: usize> Seg<N> {
    /// A segment named at COMPILE TIME. `I >= N` is a compile error at the const-eval of the call,
    /// not a runtime check — which is what makes the named roles below unfalsifiable.
    pub const fn known<const I: usize>() -> Self {
        assert!(I < N, "segment index out of range for this executor model");
        Seg(I)
    }

    /// A segment named at RUNTIME (a manifest placement, an FFI argument). `None` is a refusal:
    /// the caller has an index this bundle has no region for.
    pub fn checked(i: i64) -> Option<Self> {
        (i >= 0 && (i as usize) < N).then_some(Seg(i as usize))
    }

    /// The index, for array subscripting. Named rather than `.0` so the sites are countable.
    pub const fn get(self) -> usize {
        self.0
    }

    /// Every segment of the model, in order — the positional `tensor_allocs` walk.
    pub fn all() -> impl Iterator<Item = Seg<N>> {
        (0..N).map(Seg)
    }
}

/// This executor's segment type: `SegRole` order, 7 packed tensor segments.
pub type SegIdx = Seg<NUM_SEGMENTS>;

/// INTERMEDIATE (seg0) — activations and the online-softmax state. A row-batched fold pass shifts
/// here to reach its own request's row block.
pub const SEG_INTERMEDIATE: SegIdx = SegIdx::known::<0>();
/// WEIGHT (seg1) — the per-layer resident weights; the rolled body advances by `weight_stride`.
pub const SEG_WEIGHT: SegIdx = SegIdx::known::<1>();
/// KV (seg2) — the resident cache/pool; carries the write slot, the page base and the slab shift.
pub const SEG_KV: SegIdx = SegIdx::known::<2>();
/// MASK (seg3) — the prefix-validity mask, in its own segment precisely so a fold can shift it
/// without disturbing the running softmax state or any other activation.
pub const SEG_MASK: SegIdx = SegIdx::known::<3>();

/// ⭐ A STAGING SLOT'S EXTENT — the logical bytes rounded UP to a whole host page
/// (the bundle's `page_cover`, spelled here): the extent a host-staged slot's device region is
/// born at (the segment and weight-bank allocs in `prepare`). A pre-mapped send moves whole
/// pages, so a region's last window must end on a page: a region born at the raw byte count
/// ends 2 KiB into a page whenever the slot is not page-aligned (gemma-4-12b's 17,035,401,216 B
/// seg1). Born at this extent every window is whole pages, and the bytes the rounding adds — the
/// region's pad past the program-visible bytes — are nobody's to read.
pub(crate) fn staging_extent(bytes: u64) -> u64 {
    scratchy_spyre_bundle::page_cover(bytes.max(128))
}

/// ⭐ ONE SLOT'S HOST SIDE — a real buffer, or the typed statement that the slot's bytes live
/// only on the device.
///
/// A device-only slot (the KV pool, the intermediates) is not "a short shadow": `prepare`
/// fills its region on the device and no forward ever touches its host side. Spelling that
/// as a 128 B `Vec` made a forgotten reader a PANIC (an index past 128) or a silent
/// truncation — this PR shipped one of each before the type existed. As a variant, a reader
/// cannot get bytes out of a device-only slot without saying what to do about it: the
/// read doors materialize through [`Executor::shadow_for_read`], and every other site
/// refuses.
#[derive(Debug)]
enum HostShadow {
    /// A real host buffer, materialized by a read door for the window it reads
    /// ([`Executor::shadow_for_read`], `read_tensor_raw`), or by the spilled tail's copy
    /// ([`Executor::write_seg_prefix`]).
    Host(HostBuf),
    /// No host bytes: the slot's boot content (weights, load consts, pool statics) is staged
    /// into a prepare-local shadow and sent by `prepare`'s boot send ([`send_prefix_and_fill`])
    /// — the staged prefix by the pre-mapped door, the pad by the device's fill — and a step's
    /// binds are sent from the world's [`crate::step_stage::StepStage`]. Every slot is born
    /// this way.
    DeviceOnly,
}

impl Default for HostShadow {
    fn default() -> Self {
        HostShadow::Host(HostBuf::empty())
    }
}

impl HostShadow {
    /// The buffer, or `None` on a device-only slot — the answer every reader must give a
    /// reason for.
    fn host(&self) -> Option<&[u8]> {
        match self {
            HostShadow::Host(v) => Some(v),
            HostShadow::DeviceOnly => None,
        }
    }

    /// The buffer mutably, same law as [`Self::host`].
    fn host_buf_mut(&mut self) -> Option<&mut HostBuf> {
        match self {
            HostShadow::Host(v) => Some(v),
            HostShadow::DeviceOnly => None,
        }
    }
}

/// Whether `i` names a resident segment ([`scratchy_spyre_bundle::RESIDENT_SEGMENTS`]) — the segments a borrower adopts instead of filling. Host-shadow sizing, device sizing and H2D all read this one set, so a segment sized as a placeholder is never H2D'd over the owner's live data.
fn is_resident_seg(i: usize) -> bool {
    scratchy_spyre_bundle::RESIDENT_SEGMENTS
        .iter()
        .any(|r| r.segment() == i)
}

/// Logits column count.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Vocab(pub usize);
/// One resident K/V row width (= kv_heads·head_dim), in fp16 elements.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct KvDim(pub usize);
/// Physical pages in the resident pool.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PoolPages(pub i64);
/// An ABSOLUTE sequence position — how many positions are already resident for this forward.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct SeqPos(pub i64);
/// How many NEW positions one forward appends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NewTokens(pub i64);
/// A layer index within the rolled body loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerIdx(pub i64);

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  Diagnostics — every env-gated instrument the C++ carried, read ONCE (a per-launch getenv is a
//  linear environ scan on the critical path between compute submissions).
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The measurement switches, sampled once per process.
/// WHERE a launch lands: the per-segment byte offsets it shifts by (the launch row's), which
/// weight region fills the positional weight slot, and the request facts the relaunch law reads.
/// Nothing about the step's position: a walk's body shifts by its own trip, and every other group
/// launches where the bake placed it.
#[derive(Clone, Copy)]
pub(crate) struct LaunchWhere {
    pub(crate) byte_off: [u64; NUM_SEGMENTS],
    /// Which weight bank backs the positional weight slot — see `weight_bank_for`.
    pub(crate) weight_bank: usize,
    /// ⭐ Which KV region backs the positional pool slot — the launch row's own layer region,
    /// [`KvBank::BASE`] for the prefix, the suffix and every unrolled bundle.
    pub(crate) kv_bank: KvBank,
    /// ⭐ HOW MANY REQUESTS THIS LAUNCH SERVES, and the pitch their tables sit at — the request half
    /// of `fold_plan`'s relaunch law (a walking bundle's span repeats once per request, its tables
    /// `request · pitch` into the activation segment). ONE request at no pitch is every launch
    /// today; a packed prefill launch is the one that states more, naming its pitch with it.
    pub(crate) requests: fold_plan::Requests,
}

/// One rung launch staged for the rung's single doorbell. `launch_ops_inner` collects these across
/// its whole (op, request, rep) loop and flushes once at the end
/// ([`crate::runtime::Stream::submit_batch`] — the vendor's multi-CB branch). The site context
/// rides alongside the item because the per-op `fault` closure dumps from loop locals
/// (`ta`/`off`/the request and fold rep), which are gone by flush time: a refused flush rebuilds
/// the offending entry's dump from these, and the flex-rs error names the entry index it refused.
struct PendingLaunch {
    item: BatchedCb,
    /// Which op of the rung (`oi`), serving which request, at which fold rep produced this entry.
    op_index: usize,
    request: u32,
    rep: i64,
    /// The per-segment shifts this entry launched with — what `dump_launch_site` prints.
    off: [u64; NUM_SEGMENTS],
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  #603 PR2 2c — the replay player's cached step images
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The immutable half of a cached image — `Arc`'d because TWO handles must
/// share it: the cache keeps one, and every step's submission reads the rows
/// out of it. All plain data, so the image is `Send` for free. The image
/// type is the role's (`C: RenderedCanvas` — the PF's is
/// `Arc<Vec<ControlBlockWire>>`, one canvas per launch row).
struct StepImageData<C: RenderedCanvas = std::sync::Arc<Vec<ControlBlockWire>>> {
    /// The step's image ROWS — one canvas per launch row, in walk order,
    /// each the walk's own staged batch by [`cb_plan::WalkCanvas`]'s
    /// construction. Kept as rows (not concatenated) because concatenation is
    /// the ROLE's submit law ([`CardStream::submit_step_image`]): the PF
    /// merges them into one canvas at submit; a role that cannot concatenate
    /// submits them consecutively.
    rows: Vec<cb_plan::WalkCanvas<C>>,
    /// The step's host fence — the OR over every row's (the walk's per-row
    /// fences collapse into it; see the flush at the end of
    /// `launch_ops_inner`). Stated once here, at derivation, so the player
    /// reads a fact instead of re-deriving the fold.
    barrier: bool,
}

/// One cached step image — the whole forward (prefix + every body row +
/// suffix) as its row canvases, and the host fence the step's single
/// submission carries.
struct StepImage<C: RenderedCanvas = std::sync::Arc<Vec<ControlBlockWire>>> {
    data: std::sync::Arc<StepImageData<C>>,
}

// The `Arc` is the whole clone — the image data is shared, never copied — so
// the impl carries no `C: Clone` bound a derive would have added (the image
// type needs none).
impl<C: RenderedCanvas> Clone for StepImage<C> {
    fn clone(&self) -> Self {
        Self {
            data: std::sync::Arc::clone(&self.data),
        }
    }
}

impl<C: RenderedCanvas> StepImage<C> {
    /// The step's host fence — the OR over the rows' own.
    fn barrier(&self) -> bool {
        self.data.barrier
    }
}

/// What an image is keyed by — WHICH body the ladder picks for this step. Nothing else a launch
/// addresses varies with the step: a walk's body shifts by its own trip, and every other group
/// launches where the bake placed it.
#[derive(Clone, PartialEq, Eq, Hash)]
struct StepImageKey {
    sel: BodySel,
}

/// The image cache WITH its accounting. The counters live on the two arms
/// that fire them — not inlined at the executor's lookup site — because the
/// executor cannot be built without a card, and the accounting is exactly
/// what a cardless test must reach: the cadence line's
/// `% from cached` is `replay_hits` over `replay_steps`, and it read
/// structurally zero from the day the player landed — the hit arm timed the
/// lookup without counting the hit, so a card replaying 256 steps off 4
/// derivations still printed `0.0% from cached`. The cache worked; the
/// counter was the defect. Two methods rather than one lookup-or-derive
/// closure because the derive path needs `&mut self`, which a closure over
/// the cache's own borrow cannot capture.
struct StepImageCache<C: RenderedCanvas = std::sync::Arc<Vec<ControlBlockWire>>> {
    map: std::collections::HashMap<StepImageKey, StepImage<C>>,
}

impl<C: RenderedCanvas> Default for StepImageCache<C> {
    fn default() -> Self {
        Self {
            map: std::collections::HashMap::new(),
        }
    }
}

impl<C: RenderedCanvas> StepImageCache<C> {
    /// ⭐ THE HIT ARM — lookup, timing, AND THE COUNT: `replay_hits` is the
    /// numerator of the cadence line's `% from cached`, and the hit arm never
    /// counted it — no line of code ever incremented it. Timed as the player
    /// always timed a hit — around the get+clone, guard acquisition included.
    fn lookup_cached(&mut self, key: &StepImageKey) -> Option<StepImage<C>> {
        let t0 = Instant::now();
        let hit = self.map.get(key).cloned();
        if hit.is_some() {
            let mut t = timers();
            t.replay_hits += 1;
            t.replay_lookup_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        hit
    }

    /// The MISS arm — count the derivation and what it cost, then keep the
    /// image for every later step on this key. The cost window is the derive
    /// alone (`started` predates it, and the insert sits outside both the
    /// window and the guard), matching the player's original accounting.
    fn note_derived(&mut self, key: StepImageKey, image: StepImage<C>, started: Instant) {
        {
            let mut t = timers();
            t.replay_derives += 1;
            t.replay_derive_ms += started.elapsed().as_secs_f64() * 1e3;
        }
        self.map.insert(key, image);
    }
}

/// The `SCRATCHY_SDSC_RB_TIME` knob, as the ONE door every reader outside this module
/// consumes (`vf`'s [sdsc-canvas] map harvests under it): the knob's name lives here,
/// beside [`Diag`]'s own [sdsc-rbkind] print — never restated at a reader.
pub(crate) fn rb_time() -> bool {
    Diag::get().rb_time
}

struct Diag {
    /// `SCRATCHY_SDSC_PEROP_SYNC`: re-enable the per-group host drain. DEFAULT-OFF —
    /// pipeline_barrier + the stream's STRICT_ORDERING guarantee the dataflow, and the drain cost
    /// ~11% of decode (pod-confirmed coherent without it: 24.7 → 27.4 tok/s).
    perop_sync: bool,
    /// `SCRATCHY_SDSC_GROUP_TIME`: per-launch-group device time. Needs a drain to attribute anything,
    /// so it costs what the per-op sync costs — a MEASUREMENT MODE, not something to leave on.
    group_time: bool,
    /// `SCRATCHY_SDSC_SUBMIT_TIME`: host enqueue cost per launch, with NO drain, so the pipeline is
    /// left alone. The honest answer to "is a batch's launch count the cost".
    submit_time: bool,
    /// `SCRATCHY_SDSC_PREFIX_TIME`: one drain per call at a ROTATING group, giving a cumulative
    /// ladder whose successive differences are the per-group device times.
    prefix_time: bool,
    /// `SCRATCHY_SDSC_RB_TIME`: per-op device CYCLES read out of the response blocks' own timestamp
    /// section. The harvest itself is always on — the completion thread records every completed
    /// CB's five cycle counts (`flex_rs::rb_telemetry`) — so this knob costs nothing but the
    /// printing, and needs NO drain beyond the one `synchronize` a step already performs. It is
    /// the drain-free answer to what `group_time`/`prefix_time` pay ~11% of decode to estimate.
    /// Forwards are billed only at a pick with nothing still on the card ([`zip_whole`]), so a
    /// serve that never goes idle holds every forward's entries and prints nothing until it does.
    rb_time: bool,
    /// `SCRATCHY_SDSC_BODY_TRACE`: which body a step actually selected.
    body_trace: bool,
    /// `SCRATCHY_SDSC_SEGADDR_DIAG`: one-shot dump of every segment's resolved runtime base.
    segaddr: bool,
    /// `SCRATCHY_SDSC_PROG_VERIFY`: before every launch, D2H the program allocation and compare it
    /// against the bytes the bake put there — printing ONLY when they differ.
    ///
    /// ⭐ IT ANSWERS A QUESTION THE FAULT PATH CANNOT. The unconditional readback on a failed launch
    /// happens AFTER the hardware already faulted, on a stream the abend may have poisoned, so a
    /// `rc != 0` there is ambiguous between "the image is fine" and "we could not look". Reading
    /// before each launch is the same comparison on a healthy stream, and it dates the divergence:
    /// a program that reads back wrong BEFORE it is ever launched was clobbered by the upload or by
    /// an earlier launch, not by its own.
    ///
    /// A whole-image D2H plus a drain per launch is far too expensive to leave on, hence the knob.
    prog_verify: bool,
    /// `SCRATCHY_SDSC_PHASE_TIME`: preamble-H2D / compute split of a submitted step.
    phase_time: bool,
    /// `SCRATCHY_SDSC_PREP_TIME`: sub-phase timing of prepare.
    prep_time: bool,
    /// `SCRATCHY_SDSC_STAGE_TIME`: per-mode timing of the LPT weight staging (which walk arm
    /// and which transform each byte took, and the slowest items) — the instrument for the
    /// boot layer that runs BEFORE prepare, off its laps.
    stage_time: bool,
    /// `SCRATCHY_SDSC_OPTRACE`: after each on-card op, D2H every segment and print nonzero-count +
    /// max|.| — the op index where the signal collapses IS the divergence.
    optrace: bool,
    /// `SCRATCHY_SDSC_TENSORDUMP=<dir>`: after each on-card op, D2H the readable segments and write
    /// every placement whose bytes MOVED since the last dump as LE-f32 files named to match the
    /// emulator's `SCRATCHY_EMU_TENSORDUMP` (`prog{idx}_seg{seg}_t{tid}.bin` + `.n`, plus a
    /// `op{op}_…` timeline copy and an `ops.txt` mapping op numbers to programs) — the bisection
    /// instrument for a card-vs-emulator divergence. The prog index is a per-FINGERPRINT global in
    /// first-dumped order, and `progs.txt` records the assignment so a diff never has to guess it.
    tensordump: Option<std::path::PathBuf>,
    /// `SCRATCHY_SDSC_LAUNCH_MARK`: one line BEFORE each submit naming the op and rep.
    ///
    /// ⭐ IT EXISTS FOR THE ONE FAULT NO OTHER PATH CAN ATTRIBUTE. `RAS::PCI::BusFence` (0xa35e) is
    /// raised on senlib's OWN `PfMSIMonitor::PollingThread`, which `throw`s into a thread with no
    /// handler — so the process `abort`s and EVERY host-side fault path (including `fault`'s
    /// submit-refused dump above) never runs. The last line this printed is therefore the only
    /// statement of which op the card was executing, and `aiuras.json` gives `BusFence` no `vars`,
    /// so the fence itself names nothing at all.
    launch_mark: bool,
    /// `SCRATCHY_SDSC_RESET_PROBE=N`: after the N-th forward, tear the runtime down and measure the
    /// RSS drop. BREAKS the session; a diagnostic to pick a fix, not a fix.
    reset_probe: Option<i64>,
}

impl Diag {
    fn get() -> &'static Diag {
        static D: std::sync::OnceLock<Diag> = std::sync::OnceLock::new();
        D.get_or_init(|| {
            let on = |k: &str| std::env::var_os(k).is_some();
            Diag {
                perop_sync: on("SCRATCHY_SDSC_PEROP_SYNC"),
                group_time: on("SCRATCHY_SDSC_GROUP_TIME"),
                submit_time: on("SCRATCHY_SDSC_SUBMIT_TIME"),
                prefix_time: on("SCRATCHY_SDSC_PREFIX_TIME"),
                rb_time: on("SCRATCHY_SDSC_RB_TIME"),
                body_trace: on("SCRATCHY_SDSC_BODY_TRACE"),
                segaddr: on("SCRATCHY_SDSC_SEGADDR_DIAG"),
                prog_verify: on("SCRATCHY_SDSC_PROG_VERIFY"),
                phase_time: on("SCRATCHY_SDSC_PHASE_TIME"),
                prep_time: on("SCRATCHY_SDSC_PREP_TIME"),
                stage_time: on("SCRATCHY_SDSC_STAGE_TIME"),
                optrace: on("SCRATCHY_SDSC_OPTRACE"),
                tensordump: std::env::var_os("SCRATCHY_SDSC_TENSORDUMP")
                    .map(std::path::PathBuf::from),
                launch_mark: on("SCRATCHY_SDSC_LAUNCH_MARK"),
                reset_probe: std::env::var("SCRATCHY_SDSC_RESET_PROBE")
                    .ok()
                    .and_then(|v| v.parse().ok()),
            }
        })
    }

    /// Whether EVERY instrument is off — the production configuration. The replay player
    /// (#603 PR2 2c) requires this: each knob above reads state the walk produces (per-op
    /// marks, per-op readbacks, per-op rb_seq entries, per-op dump files, mid-rung drains),
    /// so rather than reason per knob about which are batch-safe one level up, ANY instrument
    /// falls back to the walk bit for bit — the same discipline the collect path already
    /// applies to its five mid-rung knobs ("a drain between ops of an unflushed rung observes
    /// nothing"), extended to the player's whole surface. A knob run therefore measures the
    /// walk, never a half-player; the player's own phase timers (`Timers::replay_*`) carry
    /// its decomposition instead.
    fn is_quiet(&self) -> bool {
        let Diag {
            perop_sync,
            group_time,
            submit_time,
            prefix_time,
            rb_time,
            body_trace,
            segaddr,
            prog_verify,
            phase_time,
            prep_time,
            stage_time,
            optrace,
            tensordump,
            launch_mark,
            reset_probe,
        } = self;
        !(*perop_sync
            || *group_time
            || *submit_time
            || *prefix_time
            || *rb_time
            || *body_trace
            || *segaddr
            || *prog_verify
            || *phase_time
            || *prep_time
            || *stage_time
            || *optrace
            || *launch_mark)
            && tensordump.is_none()
            && reset_probe.is_none()
    }
}

/// One pipeline's harvested TS-phase durations plus a CB count, NAMED per the card-measured slot
/// semantics ([`flex_rs::control_block_wire::ResponseBlockWire::dmai_cycles`] and siblings: the
/// five TS words are event snapshots of one wrapping cycle counter, so a phase duration is the
/// wrapping difference of its pair — never a raw sum, which is why this holds durations and not
/// slot totals). `exec` is the headline — the compute engine's own time, which sums to a
/// forward's device span; `prep` is the queue+prep wait behind earlier CBs on a pipelined
/// stream; `tail` is the writeback tail on compute CBs and the D2H duration on D2H CBs.
#[derive(Default)]
struct RbCycles {
    dmai: u64,
    prep: u64,
    exec: u64,
    tail: u64,
    cbs: u64,
}

impl RbCycles {
    /// A compute CB: every phase is its own (`dmai` is exactly 0 — the card writes the same
    /// snapshot to words 0 and 1 when there is no DMA-in).
    fn add_compute(&mut self, rb: flex_rs::control_block_wire::ResponseBlockWire) {
        self.dmai += rb.dmai_cycles() as u64;
        self.prep += rb.prep_cmpt_cycles() as u64;
        self.exec += rb.exec_cmpt_cycles() as u64;
        self.tail += rb.dmao_cycles() as u64;
        self.cbs += 1;
    }

    /// An H2D CB: only its DMA-in pair is meaningful (words 3-4 read zero).
    fn add_dmai(&mut self, rb: flex_rs::control_block_wire::ResponseBlockWire) {
        self.dmai += rb.dmai_cycles() as u64;
        self.cbs += 1;
    }

    /// A D2H CB: only its DMA-out pair is meaningful (words 0-2 read zero).
    fn add_dmao(&mut self, rb: flex_rs::control_block_wire::ResponseBlockWire) {
        self.tail += rb.dmao_cycles() as u64;
        self.cbs += 1;
    }
}

/// One op's harvested cycles plus the label the launch loop knew it by.
#[derive(Default)]
struct RbOpCycles {
    cycles: RbCycles,
    label: String,
}

/// One launch of [`Timers::rb_seq`]: ((rung length, op index), label).
type RbLaunch = ((usize, usize), String);

/// One card's [`Timers::rb_seq`]: a launch, or a collective's send or wait (`None`, no op's).
type RbSeq = Vec<Option<RbLaunch>>;

/// ⭐ A FORWARD'S PLACE IN ITS CARD'S LAUNCH ORDER, as `SCRATCHY_SDSC_RB_TIME` counts forwards
/// ([`Timers::rb_launched`]). A pick carries the place of the forward it waited for: the compute
/// pipeline retires in submission order, so once that forward has landed, every forward at or
/// before its place has too, and each one's CBs are all in the ring. Zero with RB_TIME unset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct RbForward(u64);

/// One forward's launch sequence, queued behind the forwards before it.
struct QueuedSeq {
    forward: RbForward,
    seq: RbSeq,
}

/// How a drain of the RB zip went wrong ([`zip_whole`]).
#[derive(Debug, PartialEq, Eq)]
enum ZipLoss {
    /// More completed CBs than every queued forward launched: a CB no launch recorded.
    TooMany { entries: usize, owed: usize },
    /// A forward the pick proves retired still lacks CBs: the ring lost entries.
    TooFew {
        forward: RbForward,
        entries: usize,
        owed: usize,
    },
}

/// One card's RB zip state: the completed op entries no forward has claimed yet, the launch
/// sequences still owed entries, the forwards zipped but not yet billed, and whether a loss has
/// put the card out of step.
struct RbZip<E> {
    pending: Vec<E>,
    queue: VecDeque<QueuedSeq>,
    provisional: Vec<(Vec<E>, RbSeq)>,
    out_of_step: bool,
}

/// Empty and in step, whatever the entry (a derive would ask the entry for a default).
impl<E> Default for RbZip<E> {
    fn default() -> Self {
        RbZip {
            pending: Vec::new(),
            queue: VecDeque::new(),
            provisional: Vec::new(),
            out_of_step: false,
        }
    }
}

impl<E> RbZip<E> {
    /// Drop everything unbilled after a loss; with forwards still on the card, stay out of step.
    fn drop_unbilled(&mut self, all_retired: bool) {
        self.pending.clear();
        self.queue.clear();
        self.provisional.clear();
        self.out_of_step = !all_retired;
    }
}

/// ⭐ THE RB ZIP'S BOOKKEEPING, over one card's [`RbZip`]. `drained` joins the pending entries
/// (sorted by `id`); then, oldest first, each queued sequence whose count of entries has
/// completed takes them provisionally (the compute pipeline retires in submission order, so the
/// oldest sequence owns the oldest entries).
///
/// ⭐ NOTHING IS BILLED UNTIL NOTHING IS OWED. A lost entry and the next forward's first entry
/// are the same to a count: with forwards overlapping on the card, a forward short by one takes
/// the next forward's first entry and looks whole, and the shortfall moves to the newest forward.
/// Only a pick whose `retired` is `last_opened` (every forward the card opened has landed) can
/// tell: then every owed entry is in, so the queue and the pending entries must both be empty.
/// At that pick the provisional forwards are returned, to be billed; until then, none are.
///
/// Every way the zip can go wrong drops everything unbilled, never bills it:
/// - more entries than every queued forward launched, at any drain;
/// - at a pick, a sequence at or before the forward it waited for still queued;
/// - at a pick of the last opened forward, anything left queued or pending.
///
/// A loss with forwards still on the card puts the card out of step: every drain then drops what
/// it drained and zips nothing, until a pick of the last opened forward, after which the next
/// forward starts in step.
fn zip_whole<E, K: Ord>(
    zip: &mut RbZip<E>,
    drained: Vec<E>,
    id: impl Fn(&E) -> K,
    retired: Option<RbForward>,
    last_opened: RbForward,
) -> Result<Vec<(Vec<E>, RbSeq)>, ZipLoss> {
    let all_retired = retired == Some(last_opened);
    if zip.out_of_step {
        zip.drop_unbilled(all_retired);
        return Ok(Vec::new());
    }
    zip.pending.extend(drained);
    zip.pending.sort_unstable_by_key(&id);
    let owed: usize = zip.queue.iter().map(|q| q.seq.len()).sum();
    if zip.pending.len() > owed {
        let loss = ZipLoss::TooMany {
            entries: zip.pending.len(),
            owed,
        };
        zip.drop_unbilled(all_retired);
        return Err(loss);
    }
    while let Some(n) = zip.queue.front().map(|q| q.seq.len())
        && zip.pending.len() >= n
        && let Some(q) = zip.queue.pop_front()
    {
        let taken = zip.pending.drain(..n).collect();
        zip.provisional.push((taken, q.seq));
    }
    if let (Some(retired), Some(front)) = (retired, zip.queue.front())
        && front.forward <= retired
    {
        let loss = ZipLoss::TooFew {
            forward: front.forward,
            entries: zip.pending.len(),
            owed: front.seq.len(),
        };
        zip.drop_unbilled(all_retired);
        return Err(loss);
    }
    if all_retired {
        return Ok(std::mem::take(&mut zip.provisional));
    }
    Ok(Vec::new())
}

/// Accumulators the timing modes write into. Process-wide, like the C++ statics.
#[derive(Default)]
struct Timers {
    /// Per launch group, keyed by its LABEL (`bundle fp/group_i`, the launch mark's own name): (total
    /// ms, launches). ⛔ NOT by group index — groups are cut at a fixed descriptor count, so index `i`
    /// holds different ops in every chunk-width bundle (granite-8b's 36-page prompt bundle runs its
    /// cache write in `group_9` and its MLP in `group_10`; a narrower rung's MLP lands lower), and a
    /// per-index total summed across those bundles attributed the MLP's time to the cache write.
    group_ms: BTreeMap<String, (f64, u64)>,
    group_calls: u64,
    submit_ms: f64,
    prep_ms: f64,
    submit_calls: u64,
    /// Launches whose submission carried `pipeline_barrier` — a HOST fence call
    /// (`issue_barrier` waits the OTHER pipelines' fences; a no-op for all-compute runs), NOT a
    /// device barrier. Compute CBs are always built with the CTRL barrier bit clear
    /// (`CtrlSection::new(tag, false)`); what orders the device is the ring FIFO
    /// (STRICT_ORDERING) plus the always-set `cmpt.sync`. Pod-flex @ed96487 audit, 2026-10-17.
    host_fence_launches: u64,
    /// 🛑 KEYED BY (RUNG LENGTH, INDEX), NOT INDEX ALONE. A forward calls the launch loop once per
    /// rung — the body, but also the prefix and suffix lists — and each restarts its numbering at 0,
    /// so a map keyed on the index alone averages a 20-op body's group 2 with a 3-op prefix's.
    prefix_ms: BTreeMap<(usize, usize), (f64, u64, String)>,
    prefix_call: BTreeMap<usize, u64>,
    /// Per-op harvested RB cycles — keyed like `prefix_ms` (same rung-numbering hazard).
    rb_cycles: BTreeMap<(usize, usize), RbOpCycles>,
    /// The DMA crossings' harvested cycles — the preamble-H2D and logits-D2H, which no op owns.
    /// Since #544 both ride the COMPUTE pipeline; `rb_attribute` routes them here by the
    /// direction `RbTiming::dma` carries, so these totals keep their pre-#544 meaning.
    rb_dmai: RbCycles,
    rb_dmao: RbCycles,
    rb_steps: u64,
    /// Forwards whose every CB was attributed to its op ([`rb_attribute`]'s whole forwards).
    rb_forwards: u64,
    rb_cbs: u64,
    /// [`SuperDscSession::rb_step_report`]'s window chain: the last drained window's last
    /// writeback (ts[4], the free-running counter) per telemetry key, so the NEXT window can
    /// state the boundary between them — the card's inter-step segment, where a sharded
    /// world's gates (the collectives' waits) and the step tail live.
    rb_last_end: BTreeMap<usize, u32>,
    /// Cumulative `rb_cbs` at the last periodic report — the count jumps a whole forward at a
    /// time (~162 CBs), so a plain `is_multiple_of` would skip its own thresholds and never fire.
    rb_reported: u64,
    /// `SCRATCHY_SDSC_RB_TIME`'s launch sequence: one entry per compute-pipeline CB this forward,
    /// in launch order — EVERY CB a site stages ([`cb_plan::site_cbs`]), so the entries are the
    /// CBs the telemetry ring completes. A launch is `Some(((rung length, op index), label))`; a
    /// collective's send or wait in front of its consume is `None`: it completes as a compute CB
    /// of its own (no exec), and it is no op's. ONE SEQUENCE PER CARD, keyed by the card's
    /// telemetry source (`PfRuntime::telemetry_key`, the key its ring drains by): every rank of
    /// a sharded world launches in this one process, and a single list interleaved all four
    /// ranks' launches and handed them to whichever rank drained first. Lives here, not on the
    /// executor, because the launch loop holds `self` immutably across the stream reference.
    /// ⭐ ONE SEQUENCE PER FORWARD, QUEUED IN LAUNCH ORDER. A pipelined prefill launches the
    /// next chunk while the last is still on the card, and a middle chunk has no pick to drain
    /// at, so a forward's CBs complete after the next forward has opened its own sequence. Each
    /// forward pushes its sequence at [`forward_half`](Executor::forward_half); every
    /// drain zips the oldest sequence against the oldest completed op entries once all of its
    /// CBs have completed (the compute pipeline retires in submission order), and pops it. See
    /// [`rb_attribute`].
    rb_seq: BTreeMap<usize, RbZip<flex_rs::rb_telemetry::RbTiming>>,
    /// Forwards each card has opened under RB_TIME: the last one's [`RbForward`].
    rb_launched: BTreeMap<usize, u64>,
    forwards: i64,
    // ── #603 PR2 2c — the replay player's own decomposition. Recorded
    // UNCONDITIONALLY (a handful of Instants and counters per STEP, not per
    // op) because every Diag knob forces the walk: these are the only
    // numbers that describe the player, reported on the cadence in
    // `report_replay` — they are also the player's liveness marker (a
    // benchmark whose stderr never shows [sdsc-replay] did not replay).
    /// Steps replayed from an image, and how many found their image already
    /// derived (the rest paid a derivation, counted below).
    replay_steps: u64,
    replay_hits: u64,
    /// Images derived (first use of a body's key) and what those
    /// derivations cost — amortized over every step that reuses the image.
    replay_derives: u64,
    replay_derive_ms: f64,
    /// CBs replayed per step — the player's per-step payload.
    replay_cbs: u64,
    /// The per-step host work: image lookup (key build + map hit) and the
    /// submit call (canvas memcpy + tag stamps + ONE doorbell, all inside it).
    replay_lookup_ms: f64,
    replay_submit_ms: f64,
}

fn timers() -> std::sync::MutexGuard<'static, Timers> {
    static T: std::sync::OnceLock<std::sync::Mutex<Timers>> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  Programs
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ONE LAUNCH GROUP: a contiguous run of up to `group_size()` trips that dxp compiled into a single
/// device program. A group size of `1` makes that one trip per program, which is the fault-isolation end
/// of the same range — not a different mode. See `GroupSize`: a compile-time constant, not an env read.
///
/// Each is launched against the SHARED resident segments, so there is no ModuleStitcher (which
/// orphaned the matmul in the fused bundle). A group that carries an address shift — a KV slot write,
/// a Kᵀ slab restickify, a page fold — is a singleton at ANY group size, because the shift is applied
/// once to the whole group.
pub(crate) struct OpProg<T: ktir_superdsc::collective::Tp> {
    /// The launch: its address shifts and the compiled program they apply to.
    pub(crate) code: &'static bundle::LaunchGroup<'static, T>,
    /// The bundle this launch belongs to, and its position in that bundle's launch order — together,
    /// the whole of "which program is this".
    fp: &'static str,
    index: usize,
    /// Its resident Program-segment allocation. `None` until [`Executor::alloc_ops`] — the split
    /// ladder is allocated lazily, so an unallocated op is a real state, not an invariant break.
    pub(crate) addr: Option<DevAddr>,
    /// The KV facts `fold_plan` reads: whose KV, which pass shape, which strides.
    pub(crate) kv: OpKv,
    /// When this group is a collective's consume: the send its baked placements name and the
    /// session's route — bound once, at [`bind_ops`].
    pub(crate) collective: Option<cb_plan::BoundCollective<T>>,
}

/// ⛔⛔⛔ A SESSION-LIFETIME DEVICE HANDLE IS FORGOTTEN AT DROP ON PURPOSE. Per-step windows
/// (`shifted`, built per layer per launch) are NOT: they drop as owned values while the
/// runtime is alive.
///
/// The forget is kept by choice, and it costs nothing: the device region a session-lifetime
/// handle describes lives until process exit regardless (see the `DevAddr` doc), so a freeing
/// drop could reclaim only a descriptor value, once, at shutdown. Nothing crashes without it
/// today — every session borrows its card's runtime (`&'c`), so the context outlives it, and
/// `DevAddr`'s drop cannot reach the allocator — but the law stays load-bearing anyway:
/// `PfRuntime::reset` (the leak probe) tears the context down MID-PROCESS, and a future
/// `DevAddr` drop that learns to free must not find session handles betting on drop order
/// versus that.
///
/// The law predates this Rust surface: in the C++ runtime, the allocator was torn down before
/// these handles, and the throw out of a `noexcept` destructor turned perfect runs into
/// `RUN_RC=255` (measured 2026-08-12 — every run ended 255 **after** `Batch complete:
/// N succeeded, 0 failed`).
///
/// ⛔ DO NOT "SIMPLIFY" THIS BY FREEING THE SESSION-LIFETIME HANDLES AT DROP. The per-step
/// windows (`shifted`, built per layer per launch) must keep dying as owned values — at ~120
/// per forward a leaked descriptor each grows without bound.
impl<T: ktir_superdsc::collective::Tp> Drop for OpProg<T> {
    fn drop(&mut self) {
        std::mem::forget(self.addr.take());
    }
}

impl<'a, 'c, T: ktir_superdsc::collective::Tp, R: CardSurface<'a, T>> Drop
    for Executor<'a, 'c, T, R>
{
    fn drop(&mut self) {
        // ⭐ THE SESSION'S HOST BYTES OUTLIVE ITS IN-FLIGHT WORK. Its steps ride the card's launch
        // stream, which is not this session's to destroy, and a step still on it reads this
        // session's shadow at device time (the preamble H2D) or lands in its read ring (the pick's
        // D2H) — so the drop waits the stream out before those buffers are unmapped and freed. A
        // stream that took a device error is not waited (its synchronize rethrows instead); that
        // error is the step's that met it, surfaced there.
        let _ = self.card.launches().synchronize();
        for a in &mut self.seg_addr {
            std::mem::forget(a.take());
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> OpProg<T> {
    /// Pair one launch-index entry with the program it names. `per_request` is the bundle's own
    /// verdict — whether ANY of its groups walks — stamped here at load onto every group of the
    /// bundle alike (see `fold_plan`'s request law); it is never baked, so no record states it.
    fn new(
        code: &'static bundle::LaunchGroup<'static, T>,
        fp: &'static str,
        index: usize,
        collective: Option<cb_plan::BoundCollective<T>>,
        per_request: bool,
    ) -> Self {
        let kv = &code.kv;
        OpProg {
            code,
            fp,
            index,
            addr: None,
            collective,
            kv: OpKv {
                // What sends the group's KV shift to zero — a bake fact, carried on the group.
                gathered: kv.gathered,
                walk: kv.walk,
                per_request,
            },
        }
    }

    /// How the timing modes name this program: its bundle's fingerprint and its launch order.
    pub(crate) fn label(&self) -> String {
        self.name().to_string()
    }

    fn name(&self) -> OpName {
        OpName {
            fp: self.fp,
            index: self.index,
        }
    }

    /// What [`cb_plan::site_cbs`] needs to stage this group's control blocks.
    pub(crate) fn site_tp(&self) -> cb_plan::SiteTp<T> {
        cb_plan::SiteTp {
            index: self.index,
            consume: self.code.kv.tp,
            bound: self.collective,
        }
    }
}

/// A launch sequence — a body rung, the prefix, the suffix, or a fold-fused twin.
pub(crate) type Ops<T> = Vec<OpProg<T>>;

/// A program's name: its bundle's fingerprint and its launch order ([`OpProg::label`]).
#[derive(Clone, Copy)]
struct OpName {
    fp: &'static str,
    index: usize,
}

impl std::fmt::Display for OpName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/group_{}", self.fp, self.index)
    }
}

/// ⭐ ONE RUNG OF A ROLLED BODY'S LADDER, AS THE EXECUTOR BINDS IT — the columns its body sweeps,
/// one launch sequence per attention class, and the rung's per-class body records (each class's
/// baked walk, `RungBody::walk`), so a rung's facts travel as one value.
pub(crate) struct BoundRung<T: ktir_superdsc::collective::Tp> {
    /// The columns one fold pass of this rung's body sweeps.
    swept: SweptCols,
    /// One launch sequence per attention class, in the meta's `bodies` order.
    classes: Vec<Ops<T>>,
    /// The rung's per-class body records, in the same order.
    records: &'static [bundle::RungBody<'static>],
}

/// ⭐ THE RUN A BIND'S `[offset, offset + len)` GOES OUT IN — the bind's own FLIT FOOTPRINT:
/// the start is the placement's own offset (a [`bundle::FlitOffset`], on the flit grid by the
/// mint that made it), the end rounded UP to the next flit.
/// The card's DMA control-block fields are flit-granular — chip's `set_dev_len_at` refuses a
/// length that is not a 128-multiple — and every placement's allocated footprint is `align128`
/// of its size, so the flit run lands INSIDE the placement's own footprint: the pad it adds
/// is the placement's own pad, zeros in the step's stage slot ([`crate::step_stage::StepPack::pack`])
/// and zeroed on the device by the boot fill, byte-identical on both sides, and no run can touch a
/// byte of a NEIGHBORING placement. One law for every bind a step packs.
pub(crate) fn flit_run(offset: bundle::FlitOffset, len: u64) -> (u64, u64) {
    (
        offset.get(),
        scratchy_target_spyre::lower_subtile_tape_to_superdsc::align128(offset.get() + len),
    )
}

/// ⭐ B9 — THE BUNDLE'S LAUNCH LISTS, CONSTRUCTED ONCE, CARD-FREE. The re-roll/ladder binding
/// ([`Self::of`]) reads nothing but the baked `code` and the rank the lists are bound for — no
/// card, no runtime — so the same ONE construction serves two readers that exist at different
/// times: the driver that must know a session's device allocations BEFORE its runtime exists
/// (a VF opens and sizes its regions before its backend can, through [`crate::plan::DevicePlan`]),
/// and [`Executor::load`], which moves the lists in as its own. There is no second construction
/// to drift: an `Executor`'s lists ARE the value this built, by move.
pub struct LaunchLists<T: ktir_superdsc::collective::Tp> {
    pub(crate) rolled: Option<Rolled>,
    pub(crate) prefix_ops: Ops<T>,
    /// ONE LIST PER ATTENTION CLASS — `body_ops[c]` is class `c`'s body. A single-class model
    /// (every model but the hybrid-attention ones) has exactly one.
    pub(crate) body_ops: Vec<Ops<T>>,
    pub(crate) suffix_ops: Ops<T>,
    /// sk_bucket LADDER (decode): one [`BoundRung`] per rung, ascending; the top rung is the full
    /// cap. Each rung's records carry each class's baked walk (`RungBody::walk`), which
    /// [`StepBody::walks`] hands the host to stage at.
    pub(crate) body_rungs: Vec<BoundRung<T>>,
}

impl<T: ktir_superdsc::collective::Tp> LaunchLists<T> {
    /// Bind the whole bundle's launch groups — the re-roll's prefix/suffix and the ladder's or
    /// single body's — for a session that runs as `session` (`None` alone). The bodies of
    /// [`Executor::load_rolled`] and [`Executor::load_bodies`] moved here whole: the anchor rule
    /// (`bodies[0]` is this bundle, every other class a sibling the meta names), the
    /// zero-programs refusal, and the counts line are this constructor's, stated once. Public
    /// because the worker's plans closure states a session's [`DevicePlan`](crate::plan) from
    /// these same lists — the enumeration is this one door for every caller, in-crate or not.
    pub fn of(
        code: &'static bundle::BundleCode<'static, T>,
        session: Option<bundle::collective::Rank<T>>,
    ) -> Result<Self> {
        let mut lists = Self {
            rolled: None,
            prefix_ops: Vec::new(),
            body_ops: Vec::new(),
            suffix_ops: Vec::new(),
            body_rungs: Vec::new(),
        };
        if let Some(m) = &code.reroll {
            // ⛔ THE LAUNCH TABLE IS PLAYED AS BAKED. Every layer's body is one the meta carries and
            // every bank (each layer's, the prefix's, the suffix's) one this bundle's layout holds —
            // the bake's proof (`RerollMeta::launch_table_within`), run where the meta is minted beside
            // this very layout, so nothing here re-checks it.
            lists.rolled = Some(Rolled {
                n_bodies: m.bodies.len(),
                launches: m.launches.to_vec(),
                prefix_weight_bank: m.prefix_weight_bank as usize,
                suffix_weight_bank: m.suffix_weight_bank as usize,
            });
            lists.prefix_ops = sibling_ops("rolled prefix", &m.prefix, session)?;
            lists.suffix_ops = sibling_ops("rolled suffix", &m.suffix, session)?;
            debug!(
                "[sdsc-superdsc] load: RE-ROLLED — {} body class(es) + prefix({}) + suffix({}); {} \
                 launch(es)",
                m.bodies.len(),
                m.prefix.as_str(),
                m.suffix.as_str(),
                m.launches.len(),
            );
            // The launch table verbatim — body/iter/w_bank/w_off/kv_bank per layer, in true order. This
            // is the arithmetic the card run's launch loop applies, so a card fault at a known device
            // address is traced to its producing launch by reading this against the region bases the
            // prepare-time seg-alloc debug prints.
            debug!("[sdsc-superdsc] launch table: {:?}", m.launches);
        }
        // Bind the body's launch groups: either the sk_bucket LADDER (one body per attention sweep
        // extent, ONE LIST PER CLASS per rung) or the single bodies (one per class), each with its
        // fold-fused twin where one was baked.
        //
        // ⭐ A ROLLED BODY'S RUNGS COME OFF ITS LADDER (`RerollMeta::ladder`) — never empty, by type
        // (`BakedLadder`). Only an unrolled bundle, which carries no ladder, is ladderless.
        let rungs: &[bundle::LadderRung<'static>] = match &code.reroll {
            Some(m) => m.ladder().rungs(),
            None => &[],
        };
        // An UNROLLED bundle is its one body; a rolled one is its ladder, and runs only its rungs.
        if rungs.is_empty() {
            lists.body_ops = vec![bind_ops(code, session)?];
        }
        // The ladder ascends by `active_cap` by type (`BakedLadder`), so it stays so. Each rung's
        // class 0 body IS this bundle's rung sibling — the registry resolves like any other.
        for r in rungs {
            let bodies = r
                .bodies
                .iter()
                .map(|b| sibling_ops("decode rung", &b.body, session))
                .collect::<Result<Vec<_>>>()?;
            lists.body_rungs.push(BoundRung {
                swept: r.active_cap,
                classes: bodies,
                records: &r.bodies[..],
            });
        }
        // ⛔⛔⛔ THE PROGRAM COUNT IS NOT A DEBUG DETAIL — IT IS WHETHER THIS MODEL COMPUTES.
        //
        // A bundle carries a memory PLAN and a set of device PROGRAMS. The plan is what every session
        // line reports ("session ready", placements, `decode caps`), so a bundle whose programs are
        // MISSING loads clean and serves nothing: no launch, no error, a logits buffer that stays
        // zero, a constant argmax, and `"text": ""` with `finish_reason: "length"`. It took a whole
        // session to find because the only symptoms were an absurd 0.6 ms/token and a `cap` that
        // came out as `num_blocks * 64`.
        //
        // So the counts go at INFO, always, next to the fingerprint: one line that says whether the
        // thing that was loaded can run — the one body or every rung's — and zero says so in its own
        // words rather than by arithmetic.
        let n_body: usize = lists.body_ops.iter().map(|o| o.len()).sum::<usize>()
            + lists
                .body_rungs
                .iter()
                .flat_map(|r| r.classes.iter())
                .map(|o| o.len())
                .sum::<usize>();
        if n_body == 0 && lists.prefix_ops.is_empty() && lists.suffix_ops.is_empty() {
            bail!(
                "bundle {} has ZERO device programs (0 body / 0 prefix / 0 suffix launch groups). \
                 Its memory plan is present, which is why every session line would otherwise report \
                 itself ready — but NOTHING CAN BE LAUNCHED: forwards return in microseconds, the \
                 logits buffer stays zero, argmax lands on a constant token id, and every completion \
                 comes back EMPTY (`finish_reason: \"length\"`, ~0.6 ms/token) with no error anywhere. \
                 REFUSING TO LOAD: serving this is strictly worse than not starting. The cause is a \
                 BAKE that emitted placements without programs — a plan-only build (`spyre-lower` \
                 without `spyre-hw`) compiles no device image.",
                code.fp,
            );
        }
        let caps: Vec<u32> = lists.body_rungs.iter().map(|r| r.swept.get()).collect();
        info!(
            "[sdsc-superdsc] bundle {}: {n_body} body launch group(s) over {} rung(s) (active_cap \
             {caps:?}) + {} prefix + {} suffix",
            code.fp,
            lists.body_rungs.len().max(1),
            lists.prefix_ops.len(),
            lists.suffix_ops.len()
        );
        Ok(lists)
    }

    /// ⭐ THE ONE LIST ENUMERATION — prepare's own allocation order (the prefix, every body
    /// class, every rung's every class, the suffix), the same sequence the plan
    /// ([`crate::plan::DevicePlan`]) numbers a session's program allocations by. Stated here
    /// once; a second spelling of the order anywhere would be the drift this type exists to
    /// make impossible.
    pub(crate) fn lists(&self) -> impl Iterator<Item = (ListSel, &Ops<T>)> + '_ {
        std::iter::once((ListSel::Prefix, &self.prefix_ops))
            .chain(
                self.body_ops
                    .iter()
                    .enumerate()
                    .map(|(c, ops)| (ListSel::Body(c), ops)),
            )
            .chain(self.body_rungs.iter().enumerate().flat_map(|(i, r)| {
                r.classes
                    .iter()
                    .enumerate()
                    .map(move |(c, ops)| (ListSel::Rung(i, c), ops))
            }))
            .chain(std::iter::once((ListSel::Suffix, &self.suffix_ops)))
    }

    /// The same list, read-only — for the per-body facts [`StepBody`] carries, which are read off the
    /// body's own OPS.
    pub(crate) fn list(&self, sel: ListSel) -> &Ops<T> {
        match sel {
            ListSel::Prefix => &self.prefix_ops,
            ListSel::Body(c) => &self.body_ops[c],
            ListSel::Suffix => &self.suffix_ops,
            ListSel::Rung(i, c) => &self.body_rungs[i].classes[c],
        }
    }

    /// The same list, mutable — the bind paths' staging arm.
    pub(crate) fn list_mut(&mut self, sel: ListSel) -> &mut Ops<T> {
        match sel {
            ListSel::Prefix => &mut self.prefix_ops,
            ListSel::Body(c) => &mut self.body_ops[c],
            ListSel::Suffix => &mut self.suffix_ops,
            ListSel::Rung(i, c) => &mut self.body_rungs[i].classes[c],
        }
    }
}

/// A sibling bundle's launch groups — [`LaunchLists::of`]'s helper, a free function because it
/// names no state the lists hold.
///
/// ⛔ A SIBLING IS A FINGERPRINT THE REGISTRY RESOLVES. A rung this binary does not carry is a hard
/// load error naming it and listing what IS carried — the alternative, treating it as absent, runs
/// the batch on a bundle the ladder said was there.
fn sibling_ops<T: ktir_superdsc::collective::Tp>(
    what: &str,
    fp: &bundle::SiblingFp<'static>,
    session: Option<bundle::collective::Rank<T>>,
) -> Result<Ops<T>> {
    let sibling = bundle::sibling(fp).ok_or_else(|| {
        anyhow!(
            "{what} {} is not compiled into this binary — the emit either produced no such \
             bundle or ran for a different model. Registered: {:?}",
            fp.as_str(),
            bundle::registered_fps::<T>(),
        )
    })?;
    bind_ops(sibling, session)
}

/// The fill window step — the walk step of EVERY device-side zero fill, so `zero_seg` and
/// `prepare`'s fills submit the same single-chunk window shapes (the window size only
/// sets how many fill control blocks the walk submits; no host buffer rides the fill).
const FILL_WINDOW: NonZeroU64 = match NonZeroU64::new(64 << 20) {
    Some(w) => w,
    None => unreachable!(),
};

/// The window step of a pre-mapped whole-region send ([`send_premapped`]) — the same 64 MiB
/// the #606 pool's own copies cut, so one window is one DMA control block on the wire and a
/// multi-GiB region costs tens of submissions, not thousands.
const H2D_WINDOW: NonZeroU64 = match NonZeroU64::new(64 << 20) {
    Some(w) => w,
    None => unreachable!(),
};

/// ⭐ THE ONE ZERO-FILL WALK: [`DevAddr::windows`] at [`FILL_WINDOW`], so a multi-chunk
/// (interleaved) region is filled chunk by chunk — every byte the region owns, none it does
/// not — and each window is the single-chunk shape the fill control block resolves. Every
/// device-side fill goes through here (`zero_seg`, `prepare`'s segment and bank fills); a
/// second copy would drift from this one's window shape.
fn fill_zero_walk<'st, S: CardStream<'st>>(stream: &S, addr: &DevAddr, what: &str) -> Result<()> {
    for w in addr.windows(FILL_WINDOW) {
        stream
            .fill_zero(w.addr())
            .map_err(|e| anyhow!("{what}: {e}"))?;
    }
    Ok(())
}

/// [`fill_zero_walk`] OVER THE BYTES PAST `skip` — the pad half of a host-owned slot's boot
/// send (see `send_prefix_and_fill`). The walk keeps [`FILL_WINDOW`]'s own window shapes; the
/// one window `skip` straddles is filled from its tail ([`DevAddr::shifted`]), never from its
/// start, so the fill cannot zero bytes the prefix send already landed. A fill window never
/// straddles a chunk (`windows` cuts them chunk-bounded), so the shifted tail is a legal
/// single-chunk window of the same chunk.
fn fill_zero_walk_from<'st, S: CardStream<'st>>(
    stream: &S,
    addr: &DevAddr,
    skip: usize,
    what: &str,
) -> Result<()> {
    let mut off = 0usize;
    for w in addr.windows(FILL_WINDOW) {
        let win = w.extent();
        if off + win <= skip {
            off += win;
            continue;
        }
        if off < skip {
            let tail = w
                .addr()
                .shifted(ByteSize((skip - off) as u64))
                .ok_or_else(|| {
                    anyhow!(
                        "{what}: the fill window past byte {skip} does not exist in its own chunk"
                    )
                })?;
            stream
                .fill_zero(&tail)
                .map_err(|e| anyhow!("{what}: {e}"))?;
        } else {
            stream
                .fill_zero(w.addr())
                .map_err(|e| anyhow!("{what}: {e}"))?;
        }
        off += win;
    }
    Ok(())
}

/// ⭐ THE BOOT SEND OF ONE HOST-OWNED SLOT: the STAGED PREFIX by pre-mapped H2D, the region's
/// remainder by the device's own zero fill. The bytes past a slot's staged extent are born
/// zeros on the host — pages the staging walk never wrote — and pushing them through the host
/// (grow the shadow to the region, fault every pad page, pin, DMA) is the slow way to say
/// "zero": measured at tp/8, ~13 GB of pad faults at ~0.5 GB/s was 73% of the boot wave,
/// where the card's fill door does the same bytes at ~62 GB/s. So the shadow stays at its
/// staged size, its pad pages are never touched (a page a per-step bind later writes faults
/// at the bind, on demand, exactly as `shadow_for_read` materializes a read), and the device
/// region's boot state is byte-identical to what the whole-region send produced: the staged
/// bytes, then zeros.
///
/// The prefix's end is rounded UP to a page so the DMA's sub-address law holds (the host page
/// law, [`staging_extent`] — coarser than the flit law [`flit_run`] states for the plain door): the
/// send is the staged prefix's page cover off the scratch's own mapping
/// ([`HostBuf::page_prefix`]), whose bytes past the staged prefix are the walk's born zeros and
/// the mapping's own. The region is allocated at the same law, so the cover fits it by
/// construction.
fn send_prefix_and_fill<'p, 'ctx: 'p, T: ktir_superdsc::collective::Tp, R: CardSurface<'ctx, T>>(
    rt: &R,
    stream: &'p R::Stream,
    shadow: &'p HostBuf,
    staged: usize,
    addr: &DevAddr,
    alive: &mut Vec<R::H2dPin<'p>>,
    what: &str,
) -> Result<()> {
    let src = shadow.page_prefix(staged);
    if !src.is_empty() {
        send_premapped(rt, stream, src, addr, alive, what)?;
    }
    if addr.total_size().as_u64() as usize > src.len() {
        fill_zero_walk_from(stream, addr, src.len(), what)?;
    }
    Ok(())
}

/// ⭐ THE PRE-MAPPED SEND OF ONE WHOLE SHADOW — the boot-weight door's consumer side. The
/// shadow's pages are faulted by the writes that staged them; here the buffer
/// is pinned ONCE for its whole extent through the runtime's own pin door
/// ([`CardSurface::pin_h2d`], which refuses a mapping that does not cover the shadow BY
/// NAME — `PremappedH2dRefusal::ShortPin`) and the transfer goes out window by window
/// through the runtime's send door ([`CardSurface::send_pinned_window`]), each window's
/// host slice AND iova derived from the pin itself — the same linear arithmetic the #606
/// pool's slot resolution rides and the law the scheduler states by advancing a caller
/// iova with its host address. One pin, one submit per window, and none of the plain
/// door's per-call DmaBuf setup and pin: ~59 GB/s against its 6-7 (card-measured,
/// `h2d_streams_probe`, 2026-11-10), which is the whole point — a 2b model's ~2.5 GiB of
/// weights.
///
/// The pin is parked in `alive` until the caller's `synchronize` has retired the transfers
/// — but that is the happy path only, and not where the safety lives: the guard's own
/// [`Drop`] synchronizes the stream BEFORE it unpins, so an early return (a refused
/// window, a failed sync, an unwind) retires the DMA too. The unpin never races a
/// transfer, on any exit.
///
/// `src` may be a PREFIX of the region (`send_prefix_and_fill` sends only a slot's staged
/// extent): the window walk stops at `src.len()`, and the window the prefix ends inside is
/// CUT to the bytes it still carries — the pairing law below is why; a partial slice into a
/// full window is refused, so the window itself is sized to the part. The walk covers the
/// region front-to-back, so a prefix send lands the first `src.len()` bytes wherever they
/// fall.
fn send_premapped<'p, 'ctx: 'p, T: ktir_superdsc::collective::Tp, R: CardSurface<'ctx, T>>(
    rt: &R,
    stream: &'p R::Stream,
    src: &'p [u8],
    addr: &DevAddr,
    alive: &mut Vec<R::H2dPin<'p>>,
    what: &str,
) -> Result<()> {
    let pin = rt
        .pin_h2d(stream, src)
        .map_err(|e| anyhow!("{what}: pinning the {} B shadow: {e}", src.len()))?;
    let mut off = 0usize;
    for w in addr.windows(H2D_WINDOW) {
        if off >= src.len() {
            break;
        }
        let win = w.extent();
        let take = win.min(src.len() - off);
        // ⭐ THE PAIRING LAW HOLDS ON THE PREFIX PATH TOO: the send door refuses a slice that
        // is not its window's extent (the pool's `copyRaw` law, `PremappedH2dRefusal::
        // LengthMismatch`) — a WHOLE-shadow send satisfies it structurally because every
        // window's extent is the shadow slice over the same range, but a prefix's last window
        // carries fewer bytes than the region shows past it. So that window is CUT to the
        // bytes it still carries (`DevAddr::window`, the same single-chunk shape `windows`
        // yields), and the full windows go as they are. The tp/8 boot of 2026-11-12 died on
        // every rank at exactly this refusal: seg3's 2,162,688 B prefix sent into a
        // 4,940,416 B window.
        let target = if take == win {
            w.addr().clone()
        } else {
            w.addr()
                .window(ByteOffset(0), ByteSize(take as u64))
                .ok_or_else(|| {
                    anyhow!(
                        "{what}: the prefix's last window of {take} B does not exist in its own chunk"
                    )
                })?
        };
        rt.send_pinned_window(&pin, &target, off..off + take)
            .map_err(|e| anyhow!("{what}: pre-mapped window at byte {off}: {e}"))?;
        off += take;
    }
    assert_eq!(
        off,
        src.len(),
        "{what}: the window walk covered {off} of {} B — DevAddr::windows' \
         cover-each-chunk-once law is broken",
        src.len()
    );
    alive.push(pin);
    Ok(())
}

/// How one boot item's bytes become the device's — the bake's verdict for the weight.
#[derive(Clone, Copy)]
enum StageMode {
    /// IEEE f16 → SEN169 f16 — the default for every magnitude the card holds in fp16.
    Convert,
    /// Retile into the device tile layout this matmul kernel reads.
    Retile(&'static KernelWeight<'static>, Element),
    /// Copy VERBATIM — a resident fp32 constant ([`Executor::bind_const_fp32`]).
    Verbatim,
}

/// ⭐ ONE BOOT BIND'S SOURCE: bytes in hand, a baked constant's image (expanded when the boot
/// stream reaches it), a weight's walk from the checkpoint straight into the ring
/// ([`WeightFeed`]), or a synthetic constant's values, narrowed into the card's own fp16 when its
/// stage is granted ([`scratchy_target_spyre::wiring::ConstValues::card_image`]) — like a walk, it
/// states its own device form, so no stage mode applies to it.
pub enum BootSource {
    Bytes(HostBytes),
    Image(&'static scratchy_target_spyre::const_image::ConstImage),
    Walk(WeightFeed),
    Values(scratchy_target_spyre::wiring::ConstValues),
}

/// An item's bytes as its stager hands them to the stream: staged, or walked into the ring as
/// the stream writes it.
enum StagedBytes {
    Staged(HostBuf),
    Walk(WeightFeed),
}

impl StagedBytes {
    fn len(&self) -> usize {
        match self {
            Self::Staged(b) => b.len(),
            Self::Walk(f) => f.device_bytes(),
        }
    }
}

/// ⭐ WHAT A BOOT VALUE'S BYTES MUST FIT — its placement, the slot's declared capacity past its
/// offset, and a kernel weight's exact device extent — measured once the bytes exist
/// ([`Self::check`], the one statement of the three guards for every source, in hand or fed).
struct Fit {
    id: bundle::PlaceId,
    segment: u32,
    bank: u32,
    offset: usize,
    place: u64,
    cap: u64,
    /// A kernel weight's `prod(device_size) · word_length`: its walk is length-preserving.
    exact: Option<usize>,
}

impl Fit {
    fn check(&self, len: usize) -> Result<()> {
        let Self {
            id,
            segment,
            bank,
            offset,
            place,
            cap,
            exact,
        } = self;
        // OVER-BIND GUARD: a weight whose staged bytes exceed its own placement would
        // overwrite whatever the layout put after it. `>` not `!=`: a short bind is legitimate.
        if len as u64 > *place {
            bail!(
                "stage: weight '{id}' stages {len} B into a {place} B placement (seg{segment} off \
                 {offset}) — REFUSING, this would corrupt the following tensors"
            );
        }
        // ⭐ MEASURED AGAINST THE SLOT'S DECLARED CAPACITY, not this session's shadow: the
        // placement has to fit the segment the bundle DECLARES regardless of who stages it.
        if (offset + len) as u64 > *cap {
            bail!(
                "stage: weight '{id}' off {offset} + {len} B exceeds seg{segment} bank {bank} \
                 ({cap} B)"
            );
        }
        if let Some(want) = exact
            && *want != len
        {
            bail!(
                "stage: kernel weight '{id}' host size {len} B != prod(device_size)*word_length \
                 ({want} B) — manifest/shape mismatch"
            );
        }
        Ok(())
    }
}

/// One host-staged value of a session's boot: its slot (a segment, or a weight bank beyond
/// bank 0 — [`Executor::slot_of`]), its byte offset there, its staging transform, what its
/// bytes must fit, and its source, OWNED — the walk that stages it is its last reader.
struct BootItem {
    slot: usize,
    offset: usize,
    mode: StageMode,
    fit: Fit,
    src: BootSource,
}

impl BootItem {
    /// The most bytes the item stages — its placement ([`Fit::check`] holds the bytes to it),
    /// the size its boot-budget grant takes before its staged bytes exist. A walked weight stages
    /// none: the walk writes the ring.
    fn staged(&self) -> usize {
        match self.src {
            BootSource::Walk(_) => 0,
            BootSource::Bytes(_) | BootSource::Image(_) | BootSource::Values(_) => {
                self.fit.place as usize
            }
        }
    }
}

/// One item's device bytes: a walked weight measured against its fit and handed on, its walk
/// run as the stream writes the ring; a constant's values measured against its fit and narrowed
/// into a buffer of their card bytes; any other source produced, measured against its fit, and
/// the staging walk ([`stage_weight`]) run over it into a buffer of the source's length (the
/// walk is length-preserving — [`Fit::check`] holds a kernel weight to its device extent).
fn stage_item(item: BootItem) -> Result<StagedBytes> {
    let bytes = match item.src {
        BootSource::Walk(feed) => {
            item.fit.check(feed.device_bytes())?;
            return Ok(StagedBytes::Walk(feed));
        }
        BootSource::Values(v) => {
            item.fit.check(v.card_bytes())?;
            return Ok(StagedBytes::Staged(v.card_image()?));
        }
        BootSource::Bytes(b) => b,
        BootSource::Image(image) => HostBytes::Mapped(image.mapped()?),
    };
    item.fit.check(bytes.len())?;
    let src = bytes.as_slice();
    let mut dst = HostBuf::zeroed(src.len())?;
    match item.mode {
        StageMode::Retile(k, elem) => {
            stage_weight(src, &mut dst, RetileWalk { axes: &k.axes }, elem)
        }
        StageMode::Convert => sen_convert::ieee_to_sen_bytes(src, &mut dst),
        StageMode::Verbatim => dst.copy_from_slice(src),
    }
    bytes.release_resident();
    Ok(StagedBytes::Staged(dst))
}

/// ⭐ THE PROCESS'S BOOT BUDGET — the staged bytes every session's boot stream, on every card of
/// the world, may hold at once ([`BootBudget`]): an item's staged bytes from its walk until the
/// ring holds them. A hand-tuned constant, sized to the boot's peak-RSS target: an item's source
/// rides beside its staged bytes while it walks, so the boot's transient is about twice this.
const BOOT_BUDGET_BYTES: usize = 48 << 20;

/// The threads one session's boot stream stages its items on — a hand-tuned constant: every
/// card's prepare streams at once, so a world's stagers are this many per card.
const STAGE_THREADS: usize = 4;

/// ⭐ THE ONE BOOT BUDGET OF THE PROCESS ([`BOOT_BUDGET_BYTES`]) — granted in the order its
/// tickets were issued (FIFO across every stream), each grant waiting until the bytes fit, or
/// until nothing is held (an item larger than the budget stages alone). A stream takes its
/// tickets in its own item order ([`stream_boot_items`]), so every granted item's predecessors
/// in its stream are granted too: the oldest item a stream waits for always holds its grant,
/// and every grant returns.
struct BootBudget {
    state: std::sync::Mutex<BudgetState>,
    turn: std::sync::Condvar,
}

struct BudgetState {
    held: usize,
    issued: u64,
    serving: u64,
}

static BOOT_BUDGET: BootBudget = BootBudget {
    state: std::sync::Mutex::new(BudgetState {
        held: 0,
        issued: 0,
        serving: 0,
    }),
    turn: std::sync::Condvar::new(),
};

/// A place in the budget's line — spent by [`BootBudget::grant`], the only reader.
struct BudgetTicket(u64);

/// Staged bytes the budget granted, returned when the grant drops.
struct BootGrant(usize);

impl BootBudget {
    fn state(&self) -> std::sync::MutexGuard<'_, BudgetState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn ticket(&self) -> BudgetTicket {
        let mut s = self.state();
        let t = s.issued;
        s.issued += 1;
        BudgetTicket(t)
    }

    fn grant(&self, ticket: BudgetTicket, bytes: usize) -> BootGrant {
        let mut s = self.state();
        while s.serving != ticket.0 || (s.held != 0 && s.held + bytes > BOOT_BUDGET_BYTES) {
            s = self
                .turn
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        s.held += bytes;
        s.serving += 1;
        self.turn.notify_all();
        BootGrant(bytes)
    }
}

impl Drop for BootGrant {
    fn drop(&mut self) {
        let mut s = BOOT_BUDGET.state();
        s.held -= self.0;
        BOOT_BUDGET.turn.notify_all();
    }
}

/// One staged item, as a stager hands it to the stream: its slot and offset, its bytes, and the
/// grant they hold.
type Staged = (usize, usize, StagedBytes, BootGrant);

/// ⭐ A SESSION'S BOOT ITEMS, STAGED ON [`STAGE_THREADS`] THREADS AND HANDED TO `put` IN ORDER.
/// Each stager takes the next item with its budget ticket, waits for its grant, stages it
/// ([`stage_item`]) and hands it back; `put` takes the items in their (slot, offset) order,
/// whatever order they finished in, and the item's grant returns when `put` is done with its
/// bytes. So the staged bytes alive at once are the budget's, every card's stream together,
/// and a stager never waits on a batch. A walked weight ([`BootSource::Walk`]) stages nothing:
/// `put`'s side plays it itself, in its turn, and it holds no budget.
///
/// The time `put`'s side blocked for its next item is returned.
///
/// ⭐ A STREAM HOLDS NO BUDGET WHILE ITS `put` WAITS ON THE BOOT READ. A walked weight's `put`
/// waits for read windows the world's cards share ([`WeightFeed`]), and a window returns only
/// once every card that reads it is past it, while the budget is the process's, granted in one
/// line across every card. So a stream takes no ticket for an item past a walk its `put` has not
/// finished: every grant is held by a stream whose `put` only waits on its own card, and every
/// window by a card whose next grant only waits on those.
fn stream_boot_items(
    items: Vec<BootItem>,
    mut put: impl FnMut(usize, usize, &StagedBytes) -> Result<()>,
) -> Result<Duration> {
    use std::sync::atomic::{AtomicBool, Ordering};
    // Per item, the items `put` must be done with before it takes its ticket: every one up to
    // and including the last walk before it.
    let gate: Vec<usize> = items
        .iter()
        .enumerate()
        .scan(0, |walked, (i, it)| {
            let g = *walked;
            if let BootSource::Walk(_) = it.src {
                *walked = i + 1;
            }
            Some(g)
        })
        .collect();
    // The walks `put`'s side plays in their turn, and the items the stagers stage.
    let mut walks: Vec<Option<BootItem>> = Vec::with_capacity(items.len());
    let mut staging: Vec<(usize, BootItem)> = Vec::new();
    for (i, it) in items.into_iter().enumerate() {
        match it.src {
            BootSource::Walk(_) => walks.push(Some(it)),
            _ => {
                walks.push(None);
                staging.push((i, it));
            }
        }
    }
    let stagers = STAGE_THREADS.min(staging.len());
    let queue = std::sync::Mutex::new(staging.into_iter().peekable());
    let stop = AtomicBool::new(false);
    // How many items `put` is done with, and the turn the gated stagers wait on.
    let (done, passed) = (std::sync::Mutex::new(0usize), std::sync::Condvar::new());
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<Staged>)>();
    std::thread::scope(|scope| {
        for _ in 0..stagers {
            let (tx, queue, stop, gate) = (tx.clone(), &queue, &stop, &gate);
            let (done, passed) = (&done, &passed);
            scope.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    // The ticket is issued under the queue's lock, past the item's gate: a
                    // stream's tickets run in its item order.
                    let next = {
                        let mut q = queue
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(&(i, _)) = q.peek() else {
                            break;
                        };
                        let mut d = done
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        while *d < gate[i] && !stop.load(Ordering::Relaxed) {
                            d = passed
                                .wait(d)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        drop(d);
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        q.next().map(|(i, it)| (i, it, BOOT_BUDGET.ticket()))
                    };
                    let Some((i, item, ticket)) = next else {
                        break;
                    };
                    let grant = BOOT_BUDGET.grant(ticket, item.staged());
                    let (slot, offset) = (item.slot, item.offset);
                    let staged = stage_item(item).map(|buf| (slot, offset, buf, grant));
                    if tx.send((i, staged)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        // The receiver and every staged item not yet put drop with this call, so a stream that
        // fails returns every grant it held before the stagers are joined.
        let (put_done, put_passed) = (&done, &passed);
        let consumed = (move || -> Result<Duration> {
            let mut pending: BTreeMap<usize, Staged> = BTreeMap::new();
            let mut wait = Duration::ZERO;
            let ended = || anyhow!("prepare: the boot stream's stagers ended early");
            for (next, walk) in walks.into_iter().enumerate() {
                match walk {
                    // A walk stages nothing: played here, in its turn.
                    Some(item) => {
                        let (slot, offset) = (item.slot, item.offset);
                        put(slot, offset, &stage_item(item)?)?;
                    }
                    None => {
                        let (slot, offset, buf, grant) = loop {
                            if let Some(s) = pending.remove(&next) {
                                break s;
                            }
                            let t = Instant::now();
                            let (i, staged) = rx.recv().map_err(|_| ended())?;
                            wait += t.elapsed();
                            pending.insert(i, staged?);
                        };
                        put(slot, offset, &buf)?;
                        drop((buf, grant));
                    }
                }
                *put_done
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = next + 1;
                put_passed.notify_all();
            }
            Ok(wait)
        })();
        if consumed.is_err() {
            // Under the gate's lock, so a stager past its check sees the stop before it waits.
            let _d = done
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            stop.store(true, Ordering::Relaxed);
            passed.notify_all();
        }
        consumed
    })
}

/// ⛔⛔⛔ EVERY WAY A SOURCE TENSOR'S BYTES CAN GET THERE — THE COMPLETE LIST.
///
/// The device cannot report an unfilled source: it reads whatever the segment happens to hold, or it
/// waits. So the step door refuses to launch when one is [`Self::Nobody`], and this enum is what makes
/// that verdict auditable instead of accidental. Being a closed set is the point — a new fill
/// mechanism cannot be introduced without adding a variant here, and adding a variant breaks every
/// exhaustive match until each has said what it means.
///
/// See [`Executor::filler_of`] for why this exists as a type rather than as a chain of `&& !`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceFiller {
    /// This bundle has no placement for the id, so it is not a source of THIS session.
    NotPlaced,
    /// The generated weight loader bound it before `prepare`, and `stage_weights` wrote it into a
    /// resident segment.
    WeightLoader,
    /// A forward-tape step bound it THIS step (a run of the step's
    /// [`crate::step_stage::StepView`]) — activations, masks, block tables.
    TapeStep,
    /// Declared device-resident by the LOADER: a source BY ID that nothing binds per step, because
    /// its bytes were put there once and persist. Two populations, and they arrive differently — the
    /// paged KV cache, which the DEVICE wrote on a previous step, and the spilled weight tail, which
    /// the host copied into this session's own region at load (`adopt_from_owner`) because its slot
    /// cannot be aliased: the slot also carries an intermediate color, so no two bundles agree on that
    /// segment's extent and [`Self::SegmentOwner`] is unavailable to it.
    DeclaredResident,
    /// ⭐ THE DEVICE'S OWN CHAINSTAGE WROTE IT — the chain's s/l sticks on a stable (`OnCard`)
    /// decode seating, handed over by [`Executor::hand_to_card`]. Not [`SourceFiller::DeclaredResident`]:
    /// that is a LOADER's permanent statement about a source no launch ever binds, while this is a
    /// PER-SEATING hand-off — the host takes the stick back the moment a `Host`-seeded launch
    /// re-binds it (a churned seating's re-seed), which is why a step that binds it clears it
    /// ([`Executor::submit_step`]). Baking it resident instead would mask exactly the refusal that
    /// catches a forgotten seed bind on the first step of a seating.
    ChainStage,
    /// Its segment is ALIASED onto another session's region, so the OWNER filled it. The prefill
    /// ladder rungs and the batched-prefill session are entirely this case for seg1 (weights) and
    /// seg2 (KV): they bind NOTHING, precisely so the 2.6 GB stage+H2D happens once.
    /// `alias_seg_from` has already proven both bundles place the tensor at the same
    /// `(segment, offset, size)`, so the owner's write landed where this session's read will look.
    SegmentOwner,
    /// ⛔ NOBODY. Not a condition to carry on from — see [`Executor::require_sources_filled`].
    Nobody,
}

/// The re-rolled layer loop: ONE BODY PER ATTENTION CLASS, each re-launched for its own layers
/// with the weight segment's base shifted and the KV slot handed that layer's own region, between
/// a prefix (embed) and a suffix
/// (lm_head). ⭐ THE LAUNCH TABLE IS DECLARED DATA — one row per layer, in true layer order, each
/// naming its body, its weight shift and its KV region. There is no per-layer arithmetic left here:
/// no `v·weight_stride`, no `v / layers_per_bank`. A class-split model's classes have DIFFERENT
/// per-layer strides and different layer counts, which is exactly why the shifts are a table the
/// bake proved against the placements rather than formulae the runtime re-derives.
pub(crate) struct Rolled {
    /// How many attention classes there are (one body each). 1 for every single-class model.
    n_bodies: usize,
    /// ⭐ ONE ROW PER LAYER, IN TRUE LAYER ORDER — the baked launch table itself: the launch binds
    /// weight bank `w_bank` into positional slot 1 shifted by `w_off`, and the layer's own KV
    /// region `kv_bank` into slot 2.
    launches: Vec<bundle::LayerLaunch>,
    /// The bank the PREFIX program's weight operands were baked in, and the SUFFIX's — the emitter
    /// proved each group's weights live in ONE bank, because a launch has one base per segment.
    prefix_weight_bank: usize,
    suffix_weight_bank: usize,
    // ⛔ NO HIDDEN-STREAM FIELDS. reroll_meta names `hidden_in`/`hidden_out`/`suffix_in` tids, but
    // the loop-carried residual and the body→suffix seam thread IN-PLACE via emitter placement
    // aliasing (hidden_out and suffix_in are aliased onto hidden_in's resident buffer), so the host
    // neither copies nor addresses them. They were carried here only for a tid-archaeology dump of
    // a bug that is fixed.
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The session
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// One resident SuperDSC session: program + weights + KV resident on-card. Generic over the
/// runtime role it serves on ([`CardSurface`], B4) — defaulting to the PF ([`PfRuntime`]) every
/// existing consumer names — so the session's sequencing (what to allocate, what to launch, in
/// what order, with which base) is one code path over either role's card surface.
pub struct Executor<
    'a,
    'c,
    T: ktir_superdsc::collective::Tp,
    R: CardSurface<'a, T> = PfRuntime<'a, T>,
> {
    /// THE BAKED BUNDLE — this session's program, memory plan and launch index, straight out of the
    /// binary.
    code: &'static bundle::BundleCode<'static, T>,
    /// THE CARD THIS SESSION RUNS ON — every stream and allocation below is this card's. BORROWED
    /// TWICE, and both borrows are proofs the compiler checks: the runtime borrows its CARD for
    /// `'a` (the card's owner opened it once, for the process), and this session borrows the
    /// RUNTIME for `'c` — so a session cannot outlive its runtime, and a runtime cannot outlive
    /// its card.
    card: &'c R,

    pub vocab: Vocab,
    pub kv_dim: KvDim,
    /// The pool page count the caller asked for at create.
    num_blocks: PoolPages,

    // ── Parsed layout (bundle_layout.json) ──
    /// Placement per tensor IDENTITY.
    ///
    /// ⛔ WAS KEYED BY `t{id}` — a string the emitter and the host each built independently and
    /// joined on by convention. A miss was `continue` + an eprintln (a silently unstaged weight),
    /// so a drift in that convention could not surface as a build break. The key is now the id.
    places: BTreeMap<bundle::PlaceId, &'static Placement>,
    segment_bytes: [u64; NUM_SEGMENTS],
    /// Matmul KERNEL weights → their device-tile descriptor. The weight is staged into the device
    /// TILE layout (not row-major flat) by [`stage_weight`].
    kernel_weights: BTreeMap<bundle::PlaceId, &'static KernelWeight<'static>>,
    /// The role-`Logits` tensor — read back each step.
    logits_id: bundle::PlaceId,
    /// Ids `0..num_sources` are CALLER-FILLED every forward, EXCEPT the device-resident ones in
    /// [`Self::resident_sources`]. Set by [`Executor::declare_sources`]; `None` means nothing has
    /// told this executor how many, and the pre-launch completeness check cannot run.
    num_sources: Option<u32>,
    /// ⛔ SOURCES THE HOST DOES NOT WRITE PER STEP. The prefix-KV cache lives in seg2 and is
    /// filled by the pool and by the device's own cachewr — it is a caller-filled source by id,
    /// but no step ever binds it, so a completeness check that does not know this refuses
    /// EVERY launch.
    resident_sources: std::collections::BTreeSet<u32>,
    /// ⭐ THE STICKS A STABLE SEATING HANDED TO THE CARD ([`Executor::hand_to_card`]) — the chain's
    /// s/l sources, written by the previous step's ChainStage on the device. A PER-SEATING set, not
    /// a loader declaration: [`Executor::submit_step`] clears an id from it the moment a step
    /// binds that stick again.
    card_owned: std::collections::BTreeSet<bundle::PlaceId>,

    // ── Programs ──
    /// The bundle's launch lists — constructed once, card-free ([`LaunchLists::of`]), moved in
    /// by [`Executor::load`] or [`Executor::load_with_lists`]. Every list reader below goes
    /// through them ([`Self::list`], [`Self::list_mut`], [`Self::lists`]).
    lists: LaunchLists<T>,

    // ── Device state ──
    // ⭐ NO STREAM OF ITS OWN. Every step this session runs rides its card's ONE launch stream
    // ([`PfRuntime::launches`], through [`Self::launches`]), so its steps and every other
    // session's on the card run in the order the host submitted them; its load-time uploads ride
    // a load stream of [`Self::prepare`]'s own, drained before prepare returns.
    //
    // ⛔ The `DevAddr`s below are leaked at shutdown by `impl Drop for Executor` — see the note on
    // `impl Drop for OpProg` for the abort that forced it.
    seg_addr: [Option<DevAddr>; NUM_SEGMENTS],
    /// ⭐ THE WEIGHT SEGMENT'S EXTRA BANKS — regions, host shadows and extents for banks `1..N`,
    /// index `b - 1`. Bank 0 IS `seg_addr[SEG_WEIGHT]` / `seg_host[SEG_WEIGHT]`, so these three are
    /// EMPTY for every bundle whose weights fit one device region and every path below then behaves
    /// exactly as it did before banking existed.
    ///
    /// A bank is not another segment (there is no free slot, and the SDSC addresses all of them as
    /// segment 1); it is a different REGION bound into the same positional slot by the launch that
    /// needs it. See [`bundle::Placement::bank`] and [`Executor::slot_of`].
    weight_bank_addr: Vec<Option<DevAddr>>,
    /// ⭐ THE BOOT ITEMS — every host-staged value of this session, validated against its
    /// placement and ordered by (slot, offset) at [`Executor::stage_weights`], each owning its
    /// source bytes. [`Executor::prepare`] MOVES them out and streams them through its boot
    /// ring, item by item: an item's source dies when its walk ends, its staged bytes when
    /// their windows are written, so no host image of a region ever exists.
    boot_items: Vec<BootItem>,
    weight_bank_bytes: Vec<u64>,
    /// Per extra bank: its region is BORROWED from an owner session, so never H2D this session's
    /// shadow over it. Mirrors [`Self::seg_aliased`], which cannot cover banks because it is indexed
    /// by segment.
    weight_bank_aliased: Vec<bool>,
    /// ⭐ THE KV SEGMENT'S EXTRA BANKS' REGIONS — one per layer past bank 0, index `b - 1`
    /// ([`KvBank::extra`]); bank 0 IS `seg_addr[SEG_KV]`. Filled once: by [`Self::prepare`] for the
    /// pool's owner, by [`Self::alias_seg_from`] with the owner's own regions for a borrower (a
    /// session borrows the whole pool or none of it — `seg_borrowed[SEG_KV]`). The pools hold no
    /// host bytes, so a bank is a region to zero-fill or alias, never to stage.
    kv_bank_addr: Vec<DevAddr>,
    /// The bundle's KV bank extents ([`bundle::BundleLayout::kv_bank_bytes`]).
    kv_bank_bytes: &'static [u64],
    /// One slot's host side (see [`HostShadow`]): a real staging/mirror buffer, or the typed
    /// statement that the slot is device-only. Sized by [`Executor::stage_weights`] from the
    /// bundle's own role statement (see [`Executor::host_owned_seg`]).
    seg_host: [HostShadow; NUM_SEGMENTS],
    /// ⭐ #32 (C) — THE READS' LANDING RING: one slot per outstanding read, each pinned on this
    /// card when it is made, at the read's own length, and reused forever. Two outstanding reads
    /// of the same stick into one place would race — the later transfer clobbers the earlier
    /// pick before the host slices it out — so every in-flight read has its own bytes; the slot
    /// returns to `read_ring_free` at the finish half, so the ring's live size IS the number of
    /// reads in flight, bounded by the pipeline's own depth.
    read_ring: Vec<CardPinned<'a>>,
    read_ring_free: Vec<usize>,
    /// This segment's device region is BORROWED from another session, so `seg_host` is NOT its
    /// authoritative shadow and must never be H2D'd over it.
    seg_aliased: [bool; NUM_SEGMENTS],
    /// The windows this session's step sends and reads have cut from its segments, each cut once
    /// ([`ClipWindows`]).
    clips: ClipWindows,
    /// Declared BEFORE prepare: this session's own copy is dead on arrival (an alias will repoint
    /// it), so prepare gives it a 128 B placeholder and skips its staging and its H2D.
    seg_borrowed: [bool; NUM_SEGMENTS],

    // ── Host binds ──
    /// The BOOT binds: the resident weights and the load-time constants, bound before prepare and
    /// staged once into the resident segments. A step's binds never land here: they are a value
    /// whose scope is the step ([`crate::step_stage::StepView`]).
    ///
    /// ⭐ BY PROVENANCE, NOT ALWAYS OWNED: a weight staged off the page cache holds a
    /// [`HostBytes::View`] of its mmap (the load's zero-copy alias — see
    /// [`scratchy_target_spyre::allocator::HostBytes`]); a baked constant is its `'static`
    /// image, expanded when the boot stream reaches it; a weight on the card is its rank's walk
    /// ([`WeightFeed`]), played into the ring then. Staging is the binds' last reader: it takes
    /// this map by value and drops each entry the moment its walk ends, so a source and its staged image
    /// never both outlive that one walk.
    bound: BTreeMap<bundle::PlaceId, BootSource>,
    /// ⭐ THE BOOT BINDS' ID SET, for the session's whole life: written only by the one
    /// boot-bind door ([`Self::bind_boot`]), never consumed by staging (which takes
    /// [`Self::bound`] by value), so it survives staging. Whether a boot bind landed in a
    /// resident segment is not a second field beside this one — it is this set read through
    /// [`Self::places`] ([`Self::binds_resident`]).
    weight_ids: BTreeSet<bundle::PlaceId>,
    /// Ids whose last step bound them as the device's bytes verbatim (an index table, a chain
    /// seed) rather than as fp16 — the tensordump's decode of a placement it reads back. The pack
    /// itself carries each bind's encoding ([`crate::step_stage::StepSource`]).
    raw_ids: BTreeSet<bundle::PlaceId>,
    /// ⭐⭐⭐⭐⭐ IDS BOUND THROUGH [`Executor::bind_const_fp32`] — fp32 constants whose LE host
    /// bytes ARE the device encoding (`Df::Fp32` is IEEE_FP32), so staging copies them VERBATIM:
    /// no IEEE→SEN re-encode, no tile walk. The spliced argmax kernel's staged f32 constants
    /// (the one-request rung's exactness island), and nothing else today.
    ///
    /// A set for the same reason [`Self::raw_ids`] is one: the staging loop consults it, and a
    /// flag remembered by the bind call alone is a flag the loop can forget.
    const_fp32_ids: BTreeSet<bundle::PlaceId>,

    prepared: bool,
    staged_host: bool,
    n_weights_staged: usize,
    /// ⭐ TENSORDUMP STATE (`SCRATCHY_SDSC_TENSORDUMP`): this session's last-seen bytes per placed
    /// tensor, its program index (per-fingerprint, first-dumped order — see [`Diag::tensordump`]),
    /// and its own op counter. `None` unless the env gate is set.
    dump: Option<TensorDump>,

    // ── #603 PR2 2c — the replay player ──
    /// Cached step images, keyed by the body the ladder picks — [`StepImageKey`]. EMPTY until a
    /// decode step first reaches a body and derives its image; a chunk or an instrumented step
    /// takes the walk instead, so nothing here is consulted (or populated) off the player's own
    /// path. The image type is the role's stream's ([`CardStream::Rendered`] of `R::Stream`), so
    /// the cache holds exactly what this role's render door produces.
    step_images: StepImageCache<<R::Stream as CardStream<'a>>::Rendered>,
    /// ⭐ THE RANK THIS SESSION RUNS AS — [`RankSeat::Alone`] for a world of one. Bound once, at
    /// load ([`Executor::load`] reads its card's link); every collective's send and wait names its
    /// route, and every consume group this session binds was chosen by its identity.
    seat: RankSeat<T>,
    /// ⭐ THE CARD-OPEN LIFETIME THE RUNTIME UNDERNEATH WAS OPENED FOR — carried, not borrowed.
    /// The session holds its runtime `R` for `'c`, but every door `R` serves (`launches`,
    /// `pin_h2d`, the `H2dPin` GAT) is stated over `'a` by [`CardSurface`], so the session is
    /// bound by `'a` too — and the mark states `R: 'a`, the fact a surface over `'a` can only
    /// be. The same law senlib-host's `mmio.rs` carries as `_borrow`/`_mapping`.
    _card_open: std::marker::PhantomData<&'a R>,
}

/// Per-session state for the card-side tensordump — see [`Diag::tensordump`].
struct TensorDump {
    /// This fingerprint's program index, assigned from the process-global first-dumped registry.
    prog: usize,
    /// This session's op counter (one per launch group, prefix/body/suffix alike).
    op: usize,
    /// Last-seen device bytes per placement (sen format, exactly what D2H brought back).
    snap: std::collections::HashMap<bundle::PlaceId, Vec<u8>>,
}

/// The process-global fingerprint → program-index registry for the tensordump, in first-dumped
/// order. On the card the sessions are built prefill-first-then-decode, which is the emulator's
/// program order (`new_multi`: prefill first, then the decode cap buckets), so the indices line up
/// with an `SCRATCHY_EMU_TENSORDUMP` of the same run for the two sessions that actually run — the
/// ladder rungs that never launch never claim an index.
fn dump_prog_index(fp: &str) -> usize {
    static REG: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, usize>>> =
        std::sync::OnceLock::new();
    let reg = REG.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut reg = reg.lock().unwrap_or_else(|e| e.into_inner());
    let n = reg.len();
    *reg.entry(fp.to_string()).or_insert(n)
}

/// ⭐⭐⭐⭐⭐ A STEP'S BIND **AND THE PLACEMENT IT FITS**, as one value — the only thing a
/// [`crate::step_stage::StepPack`] accepts, and the reason no bind can overrun its tensor.
///
/// A bind measured anywhere else would be two failures wearing one shape:
///
/// * **Too long.** A payload past its own placement overwrites the tensors the layout put after
///   it. For the gather's index table the tensor after it is read as BLOCK NUMBERS, and a block
///   number is a valid address — a clean bake, no fault, another page's keys.
/// * **Not placed at all.** For a raw bind (an index table, a seed) a skip is silent corruption:
///   an index table nobody staged reads as entry 0 on every row, which is page 0's first block —
///   a real address, so the whole batch answers fluently from row 0's history.
///
/// ⛔ THERE IS NO PUBLIC CONSTRUCTOR AND NO PUBLIC FIELD. [`Executor::place_step`] is the only way
/// to make one, against the session's own placement table, so a value that exists has already
/// been measured and the pack carries the placement it was measured against — never a second
/// statement of it.
pub struct StepPlaced<'b> {
    id: bundle::PlaceId,
    seg: SegIdx,
    at: bundle::FlitOffset,
    src: crate::step_stage::StepSource<'b>,
}

impl<'b> StepPlaced<'b> {
    /// Where the bind lands on the card: its segment and its placement's offset — the order the
    /// pack lays a step out in.
    pub(crate) fn lands_at(&self) -> (usize, u64) {
        (self.seg.get(), self.at.get())
    }

    /// The bind's flit footprint in its segment ([`flit_run`]) — the run it takes on the card
    /// and in the step's slot alike.
    pub(crate) fn run(&self) -> (u64, u64) {
        flit_run(self.at, self.src.len())
    }

    /// The bind, its segment, its placement's offset, and its bytes — the pack's one read of it.
    pub(crate) fn into_parts(
        self,
    ) -> (
        bundle::PlaceId,
        SegIdx,
        bundle::FlitOffset,
        crate::step_stage::StepSource<'b>,
    ) {
        (self.id, self.seg, self.at, self.src)
    }
}

/// ⭐ #32 — ONE DEFERRED READ, IN FLIGHT: the enqueue half
/// ([`Executor::defer_read_tensor_ring`]) hands this back instead of the bytes, and the finish
/// half ([`Executor::finish_deferred_read_with`]) parks on `done` and slices the landed bytes out
/// of the read's ring slot. The pipelined decode loop holds the enqueue across its prep-ahead and
/// drains at the token's own deadline.
pub struct DeferredRead {
    id: bundle::PlaceId,
    /// The placement's offset into its segment.
    offset: u64,
    /// The window's END — the placement's offset plus the transfer's flit-rounded length on the
    /// own-window arm, the whole region's size on the fallback. The slot holds only the window,
    /// so the placement's bytes start `offset − win_start` into it.
    end: u64,
    /// The window's start — the placement's offset on the own-window arm,
    /// 0 on the whole-region fallback.
    win_start: u64,
    /// The placement's own size — the return clamp.
    size: u64,
    /// The caller's cap — the return clamp.
    cap: usize,
    /// ⭐ #32 (C) — THE LANDING SLOT in the executor's read ring. The finish half slices the
    /// slot and returns it to the free list — one slot out per outstanding read, one slot back
    /// per finish, so the two lists can never disagree about what is in flight.
    ring: usize,
    /// ⭐ #32 — THE READ'S OWN COMPLETION, armed at the enqueue (the D2H op's
    /// user callback — the per-op hook the seat's `d2h_on_compute_signaled`
    /// arms). The finish half parks on THIS, not on a stream synchronize: the
    /// whole-stream wait retired every op behind the read, including the step
    /// the pipelined loop had just submitted for overlap.
    done: crate::runtime::ReadSignal,
    /// The place of the last forward opened before this read was enqueued ([`RbForward`]): the
    /// stream is in order, so once the read lands, that forward and every one before it have too.
    rb: RbForward,
}

impl DeferredRead {
    /// ⭐ #32 (E) — THE OVERLAP PROBE'S HANDLE: this read's completion
    /// signal, AS A PEEK HANDLE ([`crate::runtime::ReadSignal::peek_handle`]
    /// — `fired` is the whole of its surface, BY TYPE: the handle cannot
    /// wait, so the drain's park on the read's own signal stays its one
    /// waiter, and nothing here reads a byte of the slot). The submit side
    /// holds it for the NEXT submit's non-blocking ask, so the "card busy
    /// at submit" row measures the pipeline's real overlap. The ring law is
    /// untouched: the slot's bytes are still read exactly once, by the drain
    /// that owns the read.
    pub fn signal(&self) -> crate::runtime::ReadPeek {
        self.done.peek_handle()
    }

    /// ⭐ THE QUEUE-ARM FORM — the read's own landing, as the step door's `Arc`, for arming the
    /// lead card's step queue. A read-bearing step's landing IS its D2H's latch (design §3.8.2:
    /// it needs nothing new — the crossing already carries it), so the queue's depth and busy
    /// facts read this latch exactly as a readless step's read their forward's.
    pub fn landing(&self) -> std::sync::Arc<flex_rs::step::Landing> {
        self.done.landing()
    }
}

/// The timers and H2D accounting of a step's FORWARD HALF — everything upstream of the
/// readback that a submitted step's collect shares, held in one struct so the
/// step's tails print from the
/// SAME numbers and cannot drift on anything the step did before its readback.
struct ForwardHalf {
    t_stream0: Instant,
    t0: Instant,
    t0b: Instant,
    t1: Instant,
    t2: Instant,
    h2d_note: String,
    h2d_bytes: u64,
}

/// WHICH RANK A SESSION RUNS AS — the bundle's world and its card's link, agreed at load.
#[derive(Clone, Copy, Debug)]
pub enum RankSeat<T: ktir_superdsc::collective::Tp> {
    /// A world of one: the bundle places no receive window and the card linked no peer.
    Alone,
    /// One rank of a sharded world: the bundle's window is the one whose slots the card's link
    /// pointed its `XSEG` entries at.
    Linked { me: bundle::collective::Rank<T> },
}

/// Why a bundle cannot run in this process's world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatRefusal<T: ktir_superdsc::collective::Tp> {
    /// The bundle was baked for a sharded world, and its card linked no peer to send to.
    Unlinked,
    /// The card runs one rank of a sharded world, and the bundle was baked for a world of one.
    UnshardedBundle,
    /// The bundle's window is not the one the card's link programmed — the peer's sends would
    /// land where this bundle's consumes do not read.
    WindowMoved {
        baked: bundle::collective::RecvWindow<T>,
        linked: bundle::collective::RecvWindow<T>,
    },
    /// The bundle's window cuts are not one flit-aligned window in bank 0 of the weight segment.
    Misplaced(bundle::collective::SendUnplaced),
}

impl<T: ktir_superdsc::collective::Tp> std::fmt::Display for SeatRefusal<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unlinked => write!(
                f,
                "baked for a sharded world, but its card linked no peer (`runtime::link_peers`) — \
                 a world-of-one session cannot run it"
            ),
            Self::UnshardedBundle => write!(
                f,
                "baked for a world of one, but its card runs one rank of a sharded world"
            ),
            Self::WindowMoved { baked, linked } => write!(
                f,
                "its receive window {baked:?} is not the {linked:?} this card's XSEG entries \
                 point at — every bundle a rank runs must bake the same window"
            ),
            Self::Misplaced(why) => write!(
                f,
                "its receive window's cuts are not one flit-aligned window: {why:?}"
            ),
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> std::error::Error for SeatRefusal<T> {}

impl<T: ktir_superdsc::collective::Tp> RankSeat<T> {
    /// The seat a session over `code` takes on a card holding `link`.
    ///
    /// # Errors
    /// [`SeatRefusal`], by name.
    pub fn of(
        code: &bundle::BundleCode<'_, T>,
        link: Option<&PeerLink<T>>,
    ) -> Result<Self, SeatRefusal<T>> {
        Self::of_parts(code, link.map(|l| (l.identity(), l.window())))
    }

    /// The seat from a link's PARTS — the rank and the window — so a transport whose link is not
    /// a [`PeerLink`] (the VF's) seats through the same law without a phantom peer link. Both
    /// roles' one door: [`Self::of`] is the PF's spelling of it.
    pub fn of_parts(
        code: &bundle::BundleCode<'_, T>,
        parts: Option<(
            bundle::collective::Rank<T>,
            bundle::collective::RecvWindow<T>,
        )>,
    ) -> Result<Self, SeatRefusal<T>> {
        Self::agree(Self::baked_window(code)?, parts.map(|(_, w)| w))?;
        Ok(parts.map_or(Self::Alone, |(me, _)| Self::Linked { me }))
    }

    /// The receive window `code` bakes — `None` for a bundle baked for a world of one. What a
    /// world's [`crate::runtime::link_peers`] programs, read off the bundle that will run.
    ///
    /// # Errors
    /// [`SeatRefusal::Misplaced`] when the cuts are not one flit-aligned window
    /// ([`bundle::collective::baked_window`]).
    pub fn baked_window(
        code: &bundle::BundleCode<'_, T>,
    ) -> Result<Option<bundle::collective::RecvWindow<T>>, SeatRefusal<T>> {
        bundle::collective::baked_window::<T>(&code.layout).map_err(SeatRefusal::Misplaced)
    }

    /// The seat law over the two windows: the bundle's and the link's, each present or not.
    fn agree(
        baked: Option<bundle::collective::RecvWindow<T>>,
        linked: Option<bundle::collective::RecvWindow<T>>,
    ) -> Result<(), SeatRefusal<T>> {
        match (baked, linked) {
            (None, None) => Ok(()),
            (Some(_), None) => Err(SeatRefusal::Unlinked),
            (None, Some(_)) => Err(SeatRefusal::UnshardedBundle),
            (Some(baked), Some(linked)) if baked == linked => Ok(()),
            (Some(baked), Some(linked)) => Err(SeatRefusal::WindowMoved { baked, linked }),
        }
    }

    /// The rank this seat runs as — `None` alone.
    fn identity(self) -> Option<bundle::collective::Rank<T>> {
        match self {
            Self::Alone => None,
            Self::Linked { me } => Some(me),
        }
    }
}

/// ⭐ B4 — THE SESSION'S PF-ONLY DOORS. The p2p link's landing-slot programming exists only on a
/// runtime that linked peers, so the door lives on the PF-shaped session ([`PfRuntime`]) and not
/// on the role-generic impl: a session over another role cannot even name it — the world-size law
/// refusing a sharded world by TYPE, never a runtime arm. (A world of one takes the early return
/// inside, exactly as it always did.)
impl<'a, 'c, T: ktir_superdsc::collective::Tp> Executor<'a, 'c, T, PfRuntime<'a, T>> {
    /// ⭐ POINT THIS CARD'S LANDING SLOTS AT THIS SESSION'S RECEIVE WINDOW — the owner session's,
    /// once [`Executor::prepare`] has allocated its weight segment (the window is a placement in
    /// it). A world of one has no window and nothing to point.
    ///
    /// # Errors
    /// An unprepared session, or the link's refusal ([`crate::runtime::point_landing_slots`]).
    pub fn point_landing_slots(&self) -> Result<()> {
        if self.seat_window()?.is_none() {
            return Ok(());
        }
        let region = self.seg_addr[SEG_WEIGHT.get()]
            .as_ref()
            .ok_or_else(|| anyhow!("point_landing_slots: the weight segment is not allocated"))?;
        crate::runtime::point_landing_slots(self.card, region).map_err(|e| anyhow!("{e}"))
    }
}

/// ⭐ THE PROGRAM PHASE'S CROSSINGS, TIMED SEPARATELY (`SCRATCHY_SDSC_PREP_TIME`, the same
///    flag as the prepare laps): the device alloc, the staging copy, and the H2D send —
///    each summed over a list's ops, printed per list. The undivided `program-h2d` lap can
///    say that a boot wave queues somewhere inside it (tp/8: a 3.7 s wave against 0.0 ms
///    tensor-segment allocs beside it) but not WHICH crossing holds the queue, and the fix
///    is a different batch for each answer.
#[derive(Clone, Copy, Default)]
pub(crate) struct UploadTook {
    alloc: Duration,
    stage: Duration,
    send: Duration,
}

/// ⭐ A LIST'S TIMINGS, PRINTED AT ITS CLOSE — the per-list half of the old
/// `alloc_ops_at`'s crossing reports, plus its op-count debug line. The walk closes a
/// list when the next program entry names another list, and once more at the phase's end.
pub(crate) fn report_upload_list(acc: &(ListSel, [Duration; 4], usize)) {
    let (sel, crossings, ops) = acc;
    let d = Diag::get();
    if d.prep_time {
        for (name, secs) in [
            ("prog-alloc", crossings[0]),
            ("prog-stage", crossings[1]),
            ("prog-send", crossings[2]),
            ("prog-sync", crossings[3]),
        ] {
            eprintln!(
                "[sdsc-prep-time] {name:<16} {sel:?} {:.3}s",
                secs.as_secs_f64()
            );
        }
    }
    // Every image stages through the walk's pinnable mapping — the one-time send's lead door
    // rides page-aligned anonymous memory, so the executable's own pages never ride a DMA
    // (the `.rodata` pin fault this path was built around is unrepresentable, not counted).
    debug!(
        "[sdsc-superdsc] program H2D {sel:?}: {ops} op(s) staged through the walk's pinnable \
         mapping",
    );
}

impl<'a, 'c, T: ktir_superdsc::collective::Tp, R: CardSurface<'a, T>> Executor<'a, 'c, T, R> {
    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Create
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Open a session on the baked bundle `code`: index its memory plan, bind every launch group to its
    /// compiled program, and latch the paged geometry the bundle declares. Allocates nothing on-device —
    /// that is [`Executor::prepare`].
    ///
    /// Nothing is read from disk: `code` is `&'static` data in this binary.
    pub fn load(
        card: &'c R,
        code: &'static bundle::BundleCode<'static, T>,
        vocab: Vocab,
        kv_dim: KvDim,
        num_blocks: PoolPages,
    ) -> Result<Executor<'a, 'c, T, R>> {
        // ⭐ ONE LOAD FOR EVERY WORLD. The bundle says whether it was baked sharded (it places a
        // receive window); the card says which rank it runs as (its runtime's seat door — the
        // link fact of its role). The two must agree — see [`RankSeat::of`] — and a sharded
        // session then binds only the launch groups its rank plays.
        let seat = card
            .seat(code)
            .map_err(|e| anyhow!("bundle {}: {e}", code.fp))?;
        let lists = LaunchLists::of(code, seat.identity())?;
        Self::load_with_lists(card, code, seat, lists, vocab, kv_dim, num_blocks)
    }

    /// ⭐ B9 — [`Self::load`] OVER PRE-BUILT LISTS — the door a driver that had to know the
    /// session's device allocations BEFORE its runtime existed takes (a VF opens and sizes its
    /// regions first, through [`crate::plan::DevicePlan`], and only then serves the runtime its
    /// session runs on). The lists and the seat are the caller's BECAUSE they were built before
    /// the runtime: the seat law is [`RankSeat::of`]'s either way, and the lists are
    /// [`LaunchLists::of`]'s — this door only moves them in, so an `Executor` from here and one
    /// from [`Self::load`] hold the same construction's value.
    pub(crate) fn load_with_lists(
        card: &'c R,
        code: &'static bundle::BundleCode<'static, T>,
        seat: RankSeat<T>,
        lists: LaunchLists<T>,
        vocab: Vocab,
        kv_dim: KvDim,
        num_blocks: PoolPages,
    ) -> Result<Executor<'a, 'c, T, R>> {
        // ⛔ A SHARDED RANK'S STEP CANNOT DRAIN MID-SUBMIT: its collectives wait on peers that
        // submit only after it returns, so an instrument that synchronizes between ops waits on a
        // send never issued (measured: a 280 s stream timeout). Those instruments are a one-card
        // tool; a sharded session refuses them at load, by name, rather than hang.
        if <T as ktir_superdsc::collective::World>::SHARDED {
            let d = Diag::get();
            let drains = [
                ("SCRATCHY_SDSC_PEROP_SYNC", d.perop_sync),
                ("SCRATCHY_SDSC_GROUP_TIME", d.group_time),
                ("SCRATCHY_SDSC_PREFIX_TIME", d.prefix_time),
                ("SCRATCHY_SDSC_OPTRACE", d.optrace),
                ("SCRATCHY_SDSC_TENSORDUMP", d.tensordump.is_some()),
            ];
            if let Some((name, _)) = drains.iter().find(|(_, on)| *on) {
                bail!(
                    "{name} drains the stream between a step's ops, and a sharded rank's step \
                     cannot drain before its peers submit — run it on a one-card build"
                );
            }
        }
        let places: BTreeMap<bundle::PlaceId, &'static Placement> =
            code.layout.places.iter().map(|p| (p.id, p)).collect();
        // ⛔⛔⛔ THE MAP MUST NOT HAVE LOST A PLACEMENT. This was keyed by `p.name` (a String) and
        // is now keyed by `p.id`; a `BTreeMap` silently keeps the LAST entry for a duplicate key,
        // so two placements sharing an id would leave one tensor with NO placement at all. The
        // host then never stages it and the device reads whatever that HBM held — which does not
        // fault, it hangs or answers with confident garbage.
        if places.len() != code.layout.places.len() {
            let mut seen = std::collections::BTreeSet::new();
            let dupes: Vec<String> = code
                .layout
                .places
                .iter()
                .filter(|p| !seen.insert(p.id))
                .map(|p| p.id.to_string())
                .collect();
            bail!(
                "bundle {}: {} placements collapse to {} distinct ids — {:?} appear more than \
                 once. Two tensors share an identity, so one of them has no placement.",
                code.fp,
                code.layout.places.len(),
                places.len(),
                dupes
            );
        }
        let logits_id = code
            .layout
            .logits()
            .ok_or_else(|| anyhow!("bundle {} places no Logits tensor", code.fp))?
            .id;
        let kernel_weights = code
            .layout
            .kernel_weights
            .iter()
            .map(|k| (k.id, k))
            .collect();

        let ex = Executor {
            code,
            card,
            vocab,
            kv_dim,
            num_blocks,
            places,
            segment_bytes: code.layout.segment_bytes,
            kernel_weights,
            logits_id,
            num_sources: None,
            resident_sources: std::collections::BTreeSet::new(),
            card_owned: std::collections::BTreeSet::new(),
            lists,
            seg_addr: [const { None }; NUM_SEGMENTS],
            // ⭐ THE WEIGHT BANKS, STRAIGHT FROM THE BAKED LAYOUT — the bundle decided how many
            // regions its weights need at cargo-build; nothing here chooses. Empty (one bank) for
            // every model whose weights fit one region.
            weight_bank_addr: code.layout.weight_bank_bytes.iter().map(|_| None).collect(),
            boot_items: Vec::new(),
            weight_bank_bytes: code.layout.weight_bank_bytes.to_vec(),
            weight_bank_aliased: vec![false; code.layout.weight_bank_bytes.len()],
            kv_bank_addr: Vec::new(),
            kv_bank_bytes: &code.layout.kv_bank_bytes,
            seg_host: [const { HostShadow::Host(HostBuf::empty()) }; NUM_SEGMENTS],
            read_ring: Vec::new(),
            read_ring_free: Vec::new(),
            seg_aliased: [false; NUM_SEGMENTS],
            clips: ClipWindows::default(),
            seg_borrowed: [false; NUM_SEGMENTS],
            bound: BTreeMap::new(),
            weight_ids: BTreeSet::new(),
            raw_ids: BTreeSet::new(),
            const_fp32_ids: BTreeSet::new(),
            prepared: false,
            staged_host: false,
            n_weights_staged: 0,
            dump: None,
            step_images: StepImageCache::default(),
            seat,
            _card_open: std::marker::PhantomData,
        };

        debug!(
            "[sdsc-superdsc] load OK — bundle={}, {} placements, seg_bytes={:?}, logits={}, \
             vocab={} kv_dim={} num_blocks={}",
            code.fp,
            ex.places.len(),
            ex.segment_bytes,
            ex.logits_id,
            ex.vocab.0,
            ex.kv_dim.0,
            ex.num_blocks.0,
        );
        Ok(ex)
    }

    /// The rank this session runs as, when it runs one rank of a sharded world.
    fn session(&self) -> Option<bundle::collective::Rank<T>> {
        self.seat.identity()
    }

    /// The rank this executor plays as — `None` alone. What the host stages per rank reads it:
    /// the chained head's tables and seeds are its rank's vocabulary block.
    pub fn tp_identity(&self) -> Option<bundle::collective::Rank<T>> {
        self.session()
    }

    /// This session's card's host — where a per-rank fan-out runs this rank's share as a peer.
    /// For the card's own `'c`, not this borrow: a fan-out lends the executor itself to it.
    pub(crate) fn card_host(&self) -> &'c crate::host_thread::CardHost {
        self.card.host()
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Binding
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// How many leading tensor ids are sources, and which of them the host does NOT write each
    /// step (the prefix-KV cache). Both come from the generated wiring. Without them
    /// [`Executor::require_sources_filled`] cannot run and the step door says so.
    pub fn declare_sources(&mut self, n: u32, resident: impl IntoIterator<Item = u32>) {
        self.num_sources = Some(n);
        self.resident_sources = resident.into_iter().collect();
    }

    /// ⛔⛔⛔ REFUSE TO LAUNCH WITH A SOURCE NOBODY FILLED.
    ///
    /// Ids `0..num_sources` are written by the host every forward — by the generated weight loader
    /// before prepare, or by a forward-tape step each step. One that NEITHER wrote is not an error
    /// the device reports: it reads whatever the segment holds, or it waits. The failure surfaces
    /// as a HANG, or as fluent-but-wrong output, with nothing in any log.
    ///
    /// This is the runtime half of the bake-time completeness lock in the `#[forward]` macro. The
    /// bake proves the WIRING names a filler for every source; this proves the filler actually
    /// ran. Both exist because the gap between them is invisible: `superdsc_bake` refuses a plan
    /// with no device programs for the same reason — a binary that links, serves, and does
    /// nothing is worse than one that fails.
    fn require_sources_filled<S>(&self, step: &StepView<'_, T, S>) -> Result<()> {
        let Some(n) = self.num_sources else {
            bail!(
                "submit_step: no source count was declared, so the executor cannot check that every \
                 caller-filled tensor was written. Call `declare_sources` from the generated \
                 wiring at load — refusing to launch unchecked."
            );
        };
        let missing: Vec<bundle::PlaceId> = (0..n)
            .map(bundle::PlaceId::Act)
            // ⛔ SPELLED OUT, NOT `== Nobody`. A sixth fill mechanism added to `SourceFiller` fails
            // to compile HERE until someone says whether it counts as filled — which is the only
            // reason the classification is a type instead of a boolean.
            .filter(|id| match self.filler_of(id, step) {
                SourceFiller::Nobody => true,
                SourceFiller::NotPlaced
                | SourceFiller::WeightLoader
                | SourceFiller::TapeStep
                | SourceFiller::DeclaredResident
                | SourceFiller::ChainStage
                | SourceFiller::SegmentOwner => false,
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        bail!(
            "submit_step: {} caller-filled source(s) were never written this step — {}. The device \
             does not report this: it reads memory the host never filled, which surfaces as a \
             HANG or as confident garbage with no error anywhere. Refusing to launch.",
            missing.len(),
            missing
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    /// ⛔⛔⛔ WHO FILLED THIS SOURCE — ONE ANSWER, FROM ONE PLACE.
    ///
    /// This used to be an open-coded chain of negations inside `require_sources_filled`:
    /// `places.contains && !weight_ids.contains && !bound.contains && !resident_sources.contains`.
    /// The bug that shape produced: adding a FIFTH way to fill a source needs a fifth `&& !`, and
    /// forgetting it does not fail to compile — it silently reads as "nobody filled this", so the
    /// executor refuses a launch that was perfectly well fed. That is exactly what happened to the
    /// prefill ladder, which fills its weights by ALIAS and was refused for 642 of them.
    ///
    /// A total function into [`SourceFiller`] fixes the shape, not just the instance: the mechanisms
    /// are enumerated once, `Nobody` is one named case among them rather than the absence of all the
    /// others, and every consumer matches EXHAUSTIVELY — so a new variant is a compile error at
    /// every site that has to account for it.
    fn filler_of<S>(&self, id: &bundle::PlaceId, step: &StepView<'_, T, S>) -> SourceFiller {
        // Not in this bundle at all ⇒ not this session's source and not its problem.
        if !self.places.contains_key(id) {
            return SourceFiller::NotPlaced;
        }
        // ⭐ ORDER IS DELIBERATE: an id can be reachable by more than one mechanism, and the FIRST
        // match is the one that actually wrote the bytes. Any of them ⇒ filled, so the order
        // changes only the label, never the verdict.
        if self.weight_ids.contains(id) {
            SourceFiller::WeightLoader
        } else if step.binds(id, self.tp_identity()) {
            SourceFiller::TapeStep
        } else if self.resident_sources.contains(&id.tid()) {
            SourceFiller::DeclaredResident
        } else if self.card_owned.contains(id) {
            SourceFiller::ChainStage
        } else if self.source_segment_is_aliased(id) {
            SourceFiller::SegmentOwner
        } else {
            SourceFiller::Nobody
        }
    }

    /// Does this source live in a segment this session has ALIASED onto an owner's region?
    ///
    /// Keyed on `seg_aliased`, not `seg_borrowed`: `mark_borrowed` only PROMISES an alias and
    /// shrinks the segment to a 128 B placeholder. A session that marked and then failed to alias
    /// reads that placeholder, which is precisely the fill-nobody-did this guard exists to refuse.
    fn source_segment_is_aliased(&self, id: &bundle::PlaceId) -> bool {
        self.places
            .get(id)
            .and_then(|p| SegIdx::checked(p.segment as i64))
            .is_some_and(|seg| self.seg_aliased[seg.get()])
    }

    /// Bind a WEIGHT by name, taking ownership of its bytes. Weights are bound before
    /// [`Executor::prepare`], staged once into the resident segments, and their host bytes are
    /// reclaimed there.
    ///
    /// ⭐ MOVES, never copies. The C++ took a pointer to caller memory precisely to avoid
    /// duplicating an 8.9 GB model across the FFI; owning the bytes gets the same zero copies
    /// with no lifetime contract to violate. A staged weight arrives as a [`HostBytes::View`]
    /// of its mmap — the move is a keepalive handle, so the page cache the staging walk is
    /// about to read stays alive in `bound` and no private copy of the checkpoint ever exists.
    pub fn bind_weight(&mut self, id: bundle::PlaceId, src: BootSource) {
        self.bind_boot(id, src);
    }

    /// ⭐ THE ONE BOOT-BIND DOOR — every value staging will walk ([`Self::bind_weight`],
    /// [`Self::bind_const_fp32`]) enters here, the one writer of [`Self::bound`] and of
    /// [`Self::weight_ids`].
    fn bind_boot(&mut self, id: bundle::PlaceId, src: BootSource) {
        self.weight_ids.insert(id);
        self.bound.insert(id, src);
    }

    /// ⭐⭐⭐⭐⭐ MEASURE ONE OF A STEP'S BINDS AGAINST ITS PLACEMENT — the only constructor of the
    /// value a [`crate::step_stage::StepPack`] accepts ([`StepPlaced`]), by the session that owns
    /// the placement table. Every card of a world places a step's inputs identically (one bundle,
    /// SPMD), so the lead's measure is every card's.
    ///
    /// * A RESIDENT WEIGHT is never sent by a step, so a per-step bind of one places nothing
    ///   (`Ok(None)`), and so does an fp16 bind of a name this bundle never placed (not a program
    ///   input of this bundle).
    /// * A RAW bind (an index table, a seed) this bundle never placed, or that is not a whole
    ///   number of int32 entries, is refused: a skipped index table reads as entry 0, which is a
    ///   REAL address (page 0's first block), and a partial trailing entry is a truncated one.
    /// * A bind LONGER than its own placement is refused — past it is the next tensor's bytes.
    ///   SHORT IS LEGITIMATE, which is why this is `>` and not `!=`: several activations bind less
    ///   than their placement on purpose (pmask reserves `[nqh*mq, cap]` and binds one broadcast
    ///   row).
    /// * A placement in a segment no step writes from the host ([`Self::step_bound_segs`]) is
    ///   refused: the bundle's own role statement says no step binds there.
    pub fn place_step<'b>(
        &self,
        id: bundle::PlaceId,
        src: crate::step_stage::StepSource<'b>,
    ) -> Result<Option<StepPlaced<'b>>> {
        if !self.prepared {
            bail!("bind '{id}' before prepare — a step binds into a prepared session");
        }
        if self.weight_ids.contains(&id) {
            return Ok(None);
        }
        let len = src.len();
        let raw = src.is_raw();
        let Some(p) = self.places.get(&id) else {
            if raw {
                bail!(
                    "bind: raw tensor '{id}' ({len} B) has no placement in this bundle — an \
                     unstaged index reads as entry 0, page 0's first block, a REAL address"
                );
            }
            return Ok(None);
        };
        if raw && !len.is_multiple_of(4) {
            bail!(
                "bind: raw tensor '{id}' ({len} B) is not a whole number of int32 entries — a \
                 partial trailing entry is a truncated address"
            );
        }
        if len > p.size {
            bail!(
                "bind: activation '{id}' binds {len} B into a {} B placement (seg{} off {}) — \
                 REFUSING, this would corrupt the following tensors",
                p.size,
                p.segment,
                p.offset.get()
            );
        }
        let Some(seg) = SegIdx::checked(p.segment as i64) else {
            return Ok(None);
        };
        if !self.step_bound_segs()[seg.get()] {
            bail!(
                "bind: activation '{id}' names seg{}, which no step writes from the host — the \
                 placement and the bundle's own role statement disagree",
                p.segment
            );
        }
        Ok(Some(StepPlaced {
            id,
            seg,
            at: p.offset,
            src,
        }))
    }

    /// ⭐⭐⭐ HAND AN ACTIVATION TO THE CARD — the sticks of a stable decode seating. The
    /// previous step's ChainStage writes them on the device, and this step's gather reads
    /// them there. A step sends only what it bound, so a stable step that binds no seed sends
    /// nothing over the card's own pick; what this door adds is the stick's OWNER for the
    /// completeness walk: without it `filler_of` would read the stick as `Nobody`-filled and
    /// refuse every stable launch (`submit_step: caller-filled source(s) were never written`).
    /// Declaring it here, per seating, keeps the first step's refusal — the one that catches a
    /// forgotten `Host` seed bind — intact. A later step that binds the stick (a churned
    /// seating re-seeds from the collected picks) takes it back ([`Self::submit_step`]).
    pub fn hand_to_card(&mut self, id: bundle::PlaceId) {
        self.card_owned.insert(id);
    }

    /// ⭐⭐⭐⭐⭐ Bind a RESIDENT FP32 CONSTANT at load — staged VERBATIM, once, never re-bound.
    /// The spliced argmax kernel's staged f32 constants (the one-request rung's
    /// exactness island), and nothing else today.
    ///
    /// ⛔ THIS IS NOT A STEP'S RAW BIND, AND NOT A LAZIER [`Self::bind_weight`]. The raw channel
    /// is PER-STEP ([`Self::place_step`], after prepare); the weight channel re-encodes every
    /// byte through `ieee_to_sen_bytes`, which reads a 4-byte fp32 as two fp16s and rewrites
    /// both mantissas. A const bound here is a WEIGHT — resident, never sent by a step — whose
    /// bytes need no conversion at all, because `Df::Fp32` IS IEEE fp32 and the host's LE bytes
    /// are the device's own.
    ///
    /// Validated the way [`Self::place_step`] validates a raw bind: a whole number of f32
    /// entries, and no longer than the const's own placement (`>` not `!=` — the over-bind law;
    /// a short bind leaves the placement's tail zero, which is a valid constant image).
    pub fn bind_const_fp32(
        &mut self,
        id: bundle::PlaceId,
        image: &'static scratchy_target_spyre::const_image::ConstImage,
    ) -> Result<()> {
        if self.prepared {
            bail!(
                "bind_const_fp32({id}): session ALREADY PREPARED — a resident constant must be \
                 bound before prepare, whose boot stream stages it once at load"
            );
        }
        let Some(p) = self.places.get(&id) else {
            bail!(
                "bind_const_fp32({id}): NO placement in this bundle — the layout did not place \
                 this const, so the caller's bind and the bundle's layout disagree about the \
                 staged constants. REFUSING"
            );
        };
        if !image.len().is_multiple_of(4) {
            bail!(
                "bind_const_fp32({id}): {} B is not a whole number of fp32 entries",
                image.len()
            );
        }
        if image.len() as u64 > p.size {
            bail!(
                "bind_const_fp32({id}): {} B exceeds its own {} B placement (seg{} off {}) — \
                 REFUSING, this would corrupt the following tensors",
                image.len(),
                p.size,
                p.segment,
                p.offset.get()
            );
        }
        self.const_fp32_ids.insert(id);
        self.bind_boot(id, BootSource::Image(image));
        Ok(())
    }

    /// ⭐⭐⭐ STAGE THE LOAD-TIME CONSTANTS — every entry of the wiring's
    /// [`load_consts`](scratchy_target_spyre::wiring::Wiring::load_consts) list, bound ONCE at
    /// load, before prepare (each is a function of the graph alone, so
    /// re-binding per step would re-upload constants). Must be called before
    /// [`Executor::prepare`], exactly like [`Self::bind_weight`].
    ///
    /// The fp32-verbatim vs fp16-convert choice keys off the ENTRY'S OWN
    /// dtype, never off the op that minted it: a resident fp32 constant's LE
    /// bytes are the device's own (`Df::Fp32` = IEEE_FP32 —
    /// [`Self::bind_const_fp32`]), and i32 rides the SAME verbatim channel
    /// (`Df::SenUint32` shares IEEE_FP32's 4-byte/32-stick geometry, so the
    /// LE words ARE the device encoding — the hash constants' own width),
    /// while everything else rides the weight channel's IEEE→SEN convert
    /// ([`Self::bind_weight`]), bit-exact for every value a staged table
    /// states. An entry whose tid is a graph OUTPUT simply binds that
    /// output's initial bytes into its own placement — the ops that
    /// overwrite it per step do so over these bytes, exactly as the card
    /// behaves.
    ///
    /// ⭐ THE BYTES ARE THE CARD FORM ([`LoadConst::card_bytes`]), derived by
    /// the bake at this session's seat and copied here from the binary
    /// ([`scratchy_target_spyre::wiring::BakedLoadConst::card`]) into a mapping the boot wave
    /// drops: the ten
    /// UNIFORM `[rows, 1]` tables spread to each row's stick head — the seat's
    /// own law — and every other table is verbatim. The emulator's gate legs
    /// stage the dense value form instead; the two memory models are each
    /// leg's own stated law, one value derivation.
    ///
    /// ⛔ AND A UNIFORM COL TABLE MUST EXACTLY FILL ITS PLACEMENT. The general
    /// over-bind law permits a short bind (a placement's zero tail is a valid
    /// constant image), but a `[rows, 1]` table short of its placement means
    /// the KIND'S rows and the RUNG'S placement rows disagree — some row's
    /// stick head was never staged and reads ZERO (Finding 1: a rows=1 kind
    /// staged into a rows=N rung left every row past 0 with a zero hash
    /// multiplier). Refuse it by name, both directions, never serve it.
    pub fn bind_load_consts(
        &mut self,
        consts: &[scratchy_target_spyre::wiring::BakedLoadConst],
    ) -> Result<()> {
        if self.prepared {
            bail!(
                "bind_load_consts: session ALREADY PREPARED — load-time constants are resident, \
                 staged once at load"
            );
        }
        for c in consts {
            let (tid, kind) = (c.tid(), c.kind());
            // The chain's decompose tables are this rank's vocabulary block's (`chain_block`).
            let (image, dt) = c.card(self.session());
            let id = bundle::PlaceId::Act(tid);
            if kind.is_uniform_col() {
                let placed = self.places.get(&id).map(|p| p.size);
                match placed {
                    Some(size) if image.len() as u64 != size => bail!(
                        "bind_load_consts(t{tid}): the uniform `[rows, 1]` table stages {} B \
                         against its own {} B placement — the kind's rows and the rung's \
                         placement rows disagree, and the short side's rows read ZERO at their \
                         stick heads (Finding 1). REFUSING",
                        image.len(),
                        size
                    ),
                    None => bail!(
                        "bind_load_consts(t{tid}): the uniform `[rows, 1]` table has NO placement \
                         in this bundle — the layout did not place the const the wiring stages. \
                         REFUSING"
                    ),
                    _ => {}
                }
            }
            if matches!(
                dt,
                scratchy_tensors::DType::F32 | scratchy_tensors::DType::I32
            ) {
                self.bind_const_fp32(id, image)?;
            } else {
                self.bind_weight(id, BootSource::Image(image));
            }
        }
        Ok(())
    }

    /// Declare, BEFORE prepare, that `seg` will be BORROWED from another session via
    /// [`Executor::alias_seg_from`]: prepare gives it a 128 B placeholder, skips its host staging
    /// and skips its H2D, so the session never builds the copy the alias immediately discards.
    ///
    /// The caller MUST then alias it — a borrowed segment left un-aliased holds only the
    /// placeholder, so a failed alias is fatal for that session.
    ///
    /// This is what makes the prefill WIDTH LADDER cheap. Measured per session (granite-3.1-2b,
    /// 2.6 GB of weights): stage 1.70s + bind 0.40s + seg1 H2D 0.45s ≈ 2.6s, all of it producing a
    /// duplicate the alias then throws away.
    pub fn mark_borrowed(&mut self, seg: SegIdx) -> Result<()> {
        // Must precede prepare: afterwards the full region is already allocated and H2D'd, so the
        // flag would silently do nothing. Refuse instead of pretending it took effect.
        if self.prepared {
            bail!(
                "mark_borrowed(seg{}): session ALREADY PREPARED — the segment is allocated and \
                 H2D'd; mark it before prepare",
                seg.get()
            );
        }
        self.seg_borrowed[seg.get()] = true;
        Ok(())
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Host staging
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Convert + stage the bound weights into host staging (IEEE→SEN / tile-retile), in PARALLEL.
    /// Split out of prepare so the caller can run it WHILE the background device prewarm brings the
    /// card up — the ~1s convert then costs nothing on the critical path. Idempotent; prepare falls
    /// back to staging inline if this was never called.
    /// ⭐ THE SHADOW/REGION SLOT a `(segment, bank)` pair names: the segments first, then the weight
    /// segment's EXTRA banks, which is why staging can treat both as one flat list.
    ///
    /// ⛔ THE SEGMENT INDEX ALONE STOPPED BEING AN ADDRESS the moment one segment could be served by
    /// several regions. Everything that reaches for a shadow or a region by segment goes through
    /// here, so a banked weight cannot silently resolve to bank 0's bytes — which would be one whole
    /// program (the suffix, i.e. the lm_head) reading another bank's weights: fluent, wrong output.
    ///
    /// `None` for a bank this session has no region for, which callers turn into a refusal rather
    /// than a fallback.
    fn slot_of(&self, p: &bundle::Placement) -> Option<usize> {
        let (seg, bank) = (p.segment as usize, p.bank);
        let held = match bank {
            0 => seg < NUM_SEGMENTS,
            b => seg == SEG_WEIGHT.get() && (b as usize) <= self.weight_bank_bytes.len(),
        };
        held.then(|| p.boot_slot())
    }

    /// ⭐ WHETHER THIS SESSION BINDS ANYTHING INTO A RESIDENT SEGMENT — what "reserve only"
    /// asks. NOT `bound.is_empty()`: a reserving or borrowing session still binds its own staged
    /// constants (the sampler's tables, placed in the never-aliased activation segment), and
    /// counting those made the prefill anchor stage and upload a full weight shadow it then
    /// aliases away. The law lives in the facts the session already holds, not a memo: a boot
    /// bind is resident exactly when its id is a boot bind ([`Self::weight_ids`]) whose
    /// placement is in a resident segment.
    fn binds_resident(&self) -> bool {
        self.weight_ids.iter().any(|id| {
            self.places
                .get(id)
                .is_some_and(|p| is_resident_seg(p.segment as usize))
        })
    }

    /// ⭐ WHETHER THIS SESSION STAGES WEIGHTS AT ALL — the session rule every
    /// weight-carrying slot follows (the weight segment's banks and the spilled tail).
    /// A session that binds nothing resident (a reserving anchor) or whose weight
    /// segment is aliased from an owner (a borrower) stages no weights: its tail
    /// arrives later through [`Self::write_seg_prefix`], which materializes exactly
    /// the prefix, and its banks are never staged — so those slots are device-filled
    /// at boot rather than host-allocated and zero-pushed over the wire.
    fn stages_weights(&self) -> bool {
        self.binds_resident() && !self.seg_borrowed[SEG_WEIGHT.get()]
    }

    /// ⭐ WHETHER A SEGMENT'S BOOT CONTENT IS HOST-STAGED — the bundle's own statement, not a
    /// measurement of what staging wrote. `SegRole` names each segment's job; `WeightTail`
    /// names the one intermediate-colour slot that carries spilled weights (a bare role
    /// table would device-fill the spilled lm_head, so the spill is part of the statement).
    /// The spill slot carries WEIGHTS, so it also carries the weight-carrying slots' own
    /// SESSION rule ([`Self::stages_weights`]): a borrower stages no tail, and its slot is
    /// device-filled at boot exactly like its banks.
    ///
    /// The segments named here are the ones whose boot content the host STAGES (weights, the
    /// spill tail, the activation segment's staged constants) and sends by H2D through the
    /// pre-mapped door ([`send_premapped`]); every other segment — the KV pool, the intermediates — is device-filled
    /// at boot ([`CardStream::fill_zero`], ~62 GB/s measured, vs ~6-7 GB/s for host-pushed zeros
    /// — for the KV pool alone that is ~10 GB of wire time), which deletes the ~10 GB a 2b
    /// model allocated, memset, and held in RSS for the session's whole life.
    ///
    /// This is the BOOT-send statement only. Which segments a STEP writes from the host is a
    /// different question with a different law — [`Self::step_bound_segs`] — and the two must
    /// not be conflated: the weight segment's boot content is host-staged, yet no step ever
    /// writes into it from the host.
    fn host_owned_seg(&self, i: usize) -> bool {
        use scratchy_target_spyre::lower_subtile_tape_to_superdsc::SegRole;
        i == SegRole::Weight.segment()
            || i == SegRole::Activation.segment()
            || i == SegRole::Logits.segment()
            || (self.code.layout.weight_tail.holds_weights(i) && self.stages_weights())
    }

    /// ⭐ THE SEGMENTS A STEP CAN WRITE FROM THE HOST — the one law that decides where a step's
    /// bind may land ([`Self::place_step`]), READ off the bundle the bake packed (the layout's
    /// own fold over its placements, [`bundle::StepBoundSegs`]): a segment is step-bound iff it
    /// holds a placement whose role is not the weight segment's — the packed weights, the
    /// banks, a spilled tail and the tp-recv window blocks minted into it AS weights are the
    /// only placements the host never writes per step. The bake states the verdict once; this
    /// never re-derives it.
    fn step_bound_segs(&self) -> [bool; NUM_SEGMENTS] {
        self.code.layout.step_bound_segs.0
    }

    /// ⭐ THE ONE DOOR THAT MATERIALIZES A HOST SHADOW FOR A READ. A device-only slot holds
    /// no host bytes by design; a read (`read_seg`, `read_tensor`, the deferred reads, the
    /// logits readback) is what asks for some, so it lands D2H bytes in a fresh zeroed
    /// buffer of exactly the window it reads. A mirrored buffer shorter than `want` grows —
    /// the bytes past its old end are born zeros, and the D2H overwrites the window anyway.
    /// The buffer is MAPPED memory, so a materialization or growth the kernel refuses is a
    /// refusal the caller reports, never a panic or a shorter buffer.
    fn shadow_for_read(&mut self, seg: SegIdx, want: usize) -> Result<()> {
        let i = seg.get();
        match self.seg_host[i].host_buf_mut() {
            Some(v) if v.len() >= want => {}
            Some(v) => v.resize(want)?,
            // `None` carries no live borrow, so the slot can be replaced in this arm.
            None => self.seg_host[i] = HostShadow::Host(HostBuf::zeroed(want)?),
        }
        Ok(())
    }

    pub fn stage_weights(&mut self) -> Result<()> {
        if self.staged_host {
            return Ok(());
        }
        // NOTHING BOUND ⇒ this session holds allocations only; it is aliased onto an owner's
        // populated regions before use, so every host shadow here is dead. The shadows are sized
        // BELOW, once the staged extents say which slots carry content at all.
        let reserve_only = !self.binds_resident();

        // ── Collect the boot items, validating each against its own placement. ──
        // ⭐ THE STREAM OWNS ITS SOURCES: the boot binds leave `bound` by value here, each rides
        // its own item into prepare's boot ring, and its pages return the moment its walk ends.
        // Every entry of `bound` is a boot bind ([`Self::bind_boot`] is its only writer).
        let mut items: Vec<BootItem> = Vec::new();
        for (nm, src) in std::mem::take(&mut self.bound) {
            let nm = &nm;
            // A raw bind (an index table, a seed) is a step's ([`Self::place_step`], after
            // prepare), so none reaches this loop, whose every destination is re-encoded.
            let Some(p) = self.places.get(nm) else {
                // ⛔ WAS `eprintln!` + `continue` — a weight the bake never placed was SKIPPED, so
                // the device read whatever the segment happened to hold and the model produced
                // fluent garbage. With the id as the key, a miss means the host bound a tensor this
                // bundle does not have: a wiring bug, not a condition to carry on from.
                bail!("stage: weight {nm} has NO placement in this bundle — REFUSING");
            };
            let Some(slot) = self.slot_of(p) else {
                bail!(
                    "stage: weight '{nm}' names seg{} bank {}, which this session has no shadow for \
                     ({} weight bank(s))",
                    p.segment,
                    p.bank,
                    self.weight_bank_bytes.len() + 1
                );
            };
            let cap = match slot.checked_sub(NUM_SEGMENTS) {
                None => self.segment_bytes[slot],
                Some(b) => self.weight_bank_bytes[b],
            };
            let mut exact = None;
            let mode = if self.const_fp32_ids.contains(nm) {
                // A resident fp32 const — its LE bytes are the device encoding, so nothing
                // here may touch them. Checked FIRST so the kernel-weight lookup below can
                // never hand a const a tile walk (it has no KernelWeight, but the ordering
                // makes that a structural fact rather than a happy one).
                StageMode::Verbatim
            } else {
                match self.kernel_weights.get(nm) {
                    Some(&k) => {
                        let dev_elems: u64 = k.axes.iter().map(|&(e, _)| e).product();
                        exact = Some(dev_elems as usize * k.word_length as usize);
                        let Some(elem) = Element::from_word_length(k.word_length) else {
                            bail!(
                                "stage: kernel weight '{nm}' word_length {} has no tile walk",
                                k.word_length
                            );
                        };
                        StageMode::Retile(k, elem)
                    }
                    None => StageMode::Convert,
                }
            };
            let offset = p.offset.get() as usize;
            let fit = Fit {
                id: *nm,
                segment: p.segment,
                bank: p.bank,
                offset,
                place: p.size,
                cap,
                exact,
            };
            items.push(BootItem {
                slot,
                offset,
                mode,
                fit,
                src,
            });
        }

        // ── WHICH SLOTS TAKE BOOT CONTENT, BY THE BUNDLE'S OWN ROLE STATEMENT
        //    ([`Self::host_owned_seg`]): a host-staged segment (staged weights, the spill tail,
        //    the activation segment's staged constants) that is neither borrowed nor about to
        //    be aliased away, and every extra weight bank of a session that stages weights (a
        //    bank holds only weights, so it follows [`Self::stages_weights`]). Every other slot
        //    — the KV pool, the intermediates — is device-filled at prepare and takes no item.
        //    And no slot keeps a host shadow: every slot is born [`HostShadow::DeviceOnly`]; a
        //    step's inputs live in the world's step stage, and a read door materializes the
        //    window it reads. ──
        let mut takes_items = vec![false; NUM_SEGMENTS + self.weight_bank_bytes.len()];
        for (i, takes) in takes_items.iter_mut().enumerate().take(NUM_SEGMENTS) {
            // A BORROWED segment is never staged by this session (an alias repoints the region
            // at the owner's) — but ONLY the segments an alias replaces
            // ([`scratchy_spyre_bundle::RESIDENT_SEGMENTS`]) are aliased away; the ACTIVATION
            // segment is bound per-forward by this very session.
            let aliased_later = reserve_only && is_resident_seg(i);
            *takes = !(self.seg_borrowed[i] || aliased_later || !self.host_owned_seg(i));
            self.seg_host[i] = HostShadow::DeviceOnly;
        }
        let stages_weights = self.stages_weights();
        for takes in takes_items.iter_mut().skip(NUM_SEGMENTS) {
            *takes = stages_weights;
        }
        for it in &items {
            if !takes_items[it.slot] {
                bail!(
                    "stage: a weight would land in slot {}, which is DEVICE-ONLY — weights only \
                     stage into host-owned slots (the weight segment, its banks, the spill \
                     slot), so the placement and the bundle's own role statement disagree",
                    it.slot
                );
            }
        }
        // ⭐ THE SLOT SPACE IS THE SEGMENTS **THEN** THE EXTRA WEIGHT BANKS, in that order —
        // `slot_of`'s space — and the items ride in (slot, offset) order, the order prepare's
        // staging walk ([`Self::prepare`]) writes their shadows by.
        items.sort_by_key(|it| (it.slot, it.offset));
        self.n_weights_staged = items.len();
        self.boot_items = items;
        self.staged_host = true;
        Ok(())
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Prepare
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Init the device runtime + stream; allocate + H2D every program ONCE; allocate the ≤7 packed
    /// tensor-segment regions; H2D the staged weights; then reclaim the host bytes that are dead.
    pub fn prepare(&mut self) -> Result<()> {
        if self.prepared {
            return Ok(());
        }
        let d = Diag::get();
        let start = Instant::now();
        let mut t0 = Instant::now();
        let lap = |what: &str, from: &mut Instant| {
            if d.prep_time {
                eprintln!(
                    "[sdsc-prep-time] {what:<16} {:.3}s",
                    from.elapsed().as_secs_f64()
                );
            }
            *from = Instant::now();
        };

        // ⭐ THE LOAD STREAM — this prepare's own, for the session's one-time uploads (programs,
        // weights, the device fills), drained and destroyed before prepare returns. NOT the card's
        // launch stream: a ladder prepares its sessions in parallel, and their uploads queued on
        // the one stream every step rides would serialize the wave behind each other's DMAs. The
        // drain below is what orders them before this session's first step on the launch stream.
        // (The card's launch stream itself is minted once at bring-up — see
        // [`crate::runtime::PfRuntime::launches`] — and the scheduler retires each op's fence
        // from its per-stream deque at completion (`SchedulerState::retire_fence`), so a
        // whole-life shared stream accumulates nothing.)
        let load = self
            .card
            .create_stream()
            .map_err(|e| anyhow!("prepare: could not create the load stream: {e}"))?;
        lap("stream-create", &mut t0);

        // ── ⭐ B9 — THE PLAN WALK. This session's device allocations, enumerated ONCE
        //    ([`crate::plan::DevicePlan`] — the same value a VF's open sizes its regions from,
        //    built by the same constructor) and walked here in prepare's own order: every
        //    program (list by list, op by op), then the segments natural, then the weight
        //    banks, then the KV banks. What this walk allocates IS the plan by construction —
        //    the sizing laws ([`staging_extent`], `SegmentHold`, `prog_image`) live in their
        //    one homes and the plan states their results, so there is no parity left to prove
        //    at load. ──
        //
        // ⛔⛔⛔⭐⭐⭐ THE ALLOCATION ORDER IS NATURAL (seg 0..N), AND WEIGHT-FIRST IS **MEASURABLY
        // WORSE** — tried and rejected 2026-08-16, so nobody spends another bake on the inference.
        //
        // An allocation ahead of the weights taxes decode and leaves prefill alone. It is TEMPTING to
        // read that as "so allocate the weights first", especially since 8b puts 110 MB of SEG_INTERMEDIATE ahead of an 8.9 GB weight region
        // while 2b puts only 16 MB ahead of 5.07 GB, and 8b streams at 103 GB/s against 2b's 185.
        //
        // MEASURED, granite-3.1-8b fp8, 10 runs each:
        //   natural order  modal 12.1-12.2 tok/s, ITL 82.4 ms
        //   weight-first   modal 11.8-11.9 tok/s, ITL 84.4 ms   <-- WORSE
        //
        // So the region effect is REAL but NOT MONOTONIC IN ORDER: allocating the weights first does
        // not hand them the fast region, it lands them somewhere slower. Whatever selects the fast
        // region is not "earliest large allocation", so an ordering heuristic here cannot reach it —
        // consistent with the recorded finding that flex exposes no placement input and only the region
        // table is readable. The plan states this order; the walk never re-sorts it.
        let plan = crate::plan::DevicePlan::of(self.code, &self.lists, &self.seg_borrowed)?;
        // Heap copies of any `.rodata`-backed program bytes, kept alive until the program phase's
        // closing sync (see the `Cow` match in [`Self::upload_op_at`]). ONE sync closes the whole
        // program phase now — the per-list syncs it replaces ordered nothing the load stream's FIFO
        // does not (same DMAs, same order), they only blocked the host per list.
        let mut pinnable: Vec<HostBuf> = Vec::new();
        // ⭐ THE PROGRAM PATH'S CROSSINGS, TIMED PER LIST (`SCRATCHY_SDSC_PREP_TIME`, the same flag
        //    as the prepare laps): the device alloc, the staging copy, the H2D send, and the phase's
        //    closing sync — each summed over the list's ops, printed per list. The undivided
        //    `program-h2d` lap can say that a boot wave queues somewhere inside it (tp/8: a 3.7 s
        //    wave against 0.0 ms tensor-segment allocs beside it) but not WHICH crossing holds the
        //    queue, and the fix is a different batch for each answer.
        let mut list: Option<(ListSel, [Duration; 4], usize)> = None;
        let mut in_programs = false;
        for a in plan.entries() {
            match a.slot {
                crate::plan::AllocSlot::Program(sel, i) => {
                    in_programs = true;
                    let acc = list.get_or_insert((sel, [Duration::ZERO; 4], 0));
                    if acc.0 != sel {
                        report_upload_list(acc);
                        *acc = (sel, [Duration::ZERO; 4], 0);
                    }
                    let took = self.upload_op_at(sel, i, a, &load, &mut pinnable)?;
                    let acc = list.as_mut().expect("just inserted");
                    acc.1[0] += took.alloc;
                    acc.1[1] += took.stage;
                    acc.1[2] += took.send;
                    acc.2 += 1;
                }
                slot => {
                    if in_programs {
                        // ⛔ BEFORE `pinnable` DROPS — the program H2Ds are asynchronous, so the
                        // staging buffers must still exist when the DMA reads them. Programs are
                        // uploaded once at load, so this sync costs nothing per step.
                        if !pinnable.is_empty() {
                            let t = Instant::now();
                            load.synchronize()
                                .map_err(|e| anyhow!("program H2D sync: {e}"))?;
                            if let Some(acc) = list.as_mut() {
                                acc.1[3] += t.elapsed();
                            }
                        }
                        if let Some(acc) = list.take() {
                            report_upload_list(&acc);
                        }
                        in_programs = false;
                        lap("program-h2d", &mut t0);
                    }
                    let what = match slot {
                        crate::plan::AllocSlot::Segment(i) => format!("seg{}", i.get()),
                        crate::plan::AllocSlot::WeightBank(b) => format!("weight bank {}", b + 1),
                        crate::plan::AllocSlot::KvBank(b) => format!("KV bank {}", b + 1),
                        crate::plan::AllocSlot::Program(..) | crate::plan::AllocSlot::Scratch => {
                            unreachable!("matched as a non-program slot above")
                        }
                    };
                    let card = self.card;
                    let whole =
                        DevAddr::alloc(card, slot, ByteSize(a.reserve), a.kind).map_err(|e| {
                            anyhow!("prepare: {what} alloc of {} B failed: {e}", a.reserve)
                        })?;
                    let dev = a.place(whole)?;
                    match slot {
                        crate::plan::AllocSlot::Segment(i) => self.seg_addr[i.get()] = Some(dev),
                        crate::plan::AllocSlot::WeightBank(b) => {
                            self.weight_bank_addr[b] = Some(dev)
                        }
                        // The plan enumerates the banks in order, so the push order IS the bank
                        // order — the index itself is not needed to place it.
                        crate::plan::AllocSlot::KvBank(_) => self.kv_bank_addr.push(dev),
                        crate::plan::AllocSlot::Program(..) | crate::plan::AllocSlot::Scratch => {
                            unreachable!("matched as a non-program slot above")
                        }
                    }
                }
            }
        }
        // The closing phase's lap (a plan always carries segments, so the program phase's own
        // closing above has fired by here whenever there was one).
        lap("seg-alloc", &mut t0);
        // ⭐ THE REGION BASES, ONCE PER SESSION. A card HMI fault names a device address; these
        // lines are what turns that address into "which segment/bank, which offset" — chunk0's
        // (region, offset) plus the alloc's padded total, for every segment and every weight bank.
        // Read against the launch-table debug line: together they are the full addressing state the
        // launch loop computes from.
        for i in 0..NUM_SEGMENTS {
            let Some(a) = self.seg_addr[i].as_ref() else {
                continue;
            };
            debug!(
                "[sdsc-superdsc] seg-alloc seg{i}: bytes={} chunk0={:?} (padded total {})",
                self.segment_bytes[i],
                a.chunk0(),
                a.total_size().as_u64()
            );
        }
        for b in 0..self.weight_bank_bytes.len() {
            let Some(a) = self.weight_bank_addr[b].as_ref() else {
                continue;
            };
            debug!(
                "[sdsc-superdsc] seg-alloc bank{}: bytes={} chunk0={:?} (padded total {})",
                b + 1,
                self.weight_bank_bytes[b],
                a.chunk0(),
                a.total_size().as_u64()
            );
        }
        for (b, (a, bytes)) in self.kv_bank_addr.iter().zip(self.kv_bank_bytes).enumerate() {
            debug!(
                "[sdsc-superdsc] seg-alloc kv-bank{}: bytes={bytes} chunk0={:?} (padded total {})",
                b + 1,
                a.chunk0(),
                a.total_size().as_u64()
            );
        }

        // ── Convert + stage weights into the boot staging — a NO-OP if the caller already ran it
        //    off the critical path. The per-slot STAGED EXTENT (`staged_extent`) is all the host bytes
        //    the sends below carry: the rest of every region is born zeros on the host, and the
        //    device's own fill door states those bytes at ~62 GB/s where pushing them through
        //    the host (grow + fault + pin) states them at ~0.5 GB/s (measured at tp/8: 13 GB of
        //    pad faults was 73% of the boot wave). The shadow is therefore never grown to the
        //    region at prepare, and its pad pages are never faulted — a page a per-step bind
        //    later writes faults at the bind, on demand, exactly as [`Self::shadow_for_read`]
        //    materializes a read. ──
        self.stage_weights()?;
        let reserve_only = !self.binds_resident();
        let n_weights = self.n_weights_staged;
        lap("boot-items", &mut t0);

        // ⭐ THE BOOT STAGING MOVES INTO THIS SCOPE — prepare IS the send, and the staging's
        // scope is its send (the prepare-local shadows below). Declared BEFORE `pinned` on purpose:
        // locals drop in reverse declaration order, so the pins retire (each guard's own
        // Drop synchronizes before it unpins) before the scratch munmaps, and the borrow
        // checker itself proves no pin can outlive the bytes it pins — a DMA reading a page
        // after its munmap is UNREPRESENTABLE, not merely audited for. The staging dies at
        // prepare's end on every exit path — early return, refusal, unwind, and success
        // alike — by `HostBuf`'s own `Drop`, which is the whole fix: boot-staged pages
        // cannot outlive the boot wave because the value holding them is gone.
        // ⭐ THE COLLECTED BOOT ITEMS STAGE INTO PREPARE-LOCAL SHADOWS HERE, under the
        //    process's own boot budget ([`stream_boot_items`]): every item's bytes — a staged
        //    value the bake's own walkers produced, or a weight walked from the checkpoint
        //    straight into its shadow — land in their slot's shadow at their offset, and the
        //    per-slot STAGED EXTENT is the furthest byte any item reached. The sends below
        //    read those extents; nothing else does. The shadows are born empty and grown
        //    only by the items themselves — never pre-grown to the regions.
        let items = std::mem::take(&mut self.boot_items);
        let n_slots = NUM_SEGMENTS + self.weight_bank_addr.len();
        let mut staging: Vec<HostBuf> = (0..n_slots).map(|_| HostBuf::empty()).collect();
        let mut staged_extent: Vec<usize> = vec![0; n_slots];
        if !items.is_empty() {
            let shadows = &mut staging;
            let extents = &mut staged_extent;
            let t_items = stream_boot_items(items, |slot, offset, staged| {
                let bytes = staged.len();
                let want = offset + bytes;
                let shadow = &mut shadows[slot];
                if shadow.len() < want {
                    shadow
                        .resize(want)
                        .map_err(|e| anyhow!("prepare: slot {slot}'s shadow: {e}"))?;
                }
                match staged {
                    StagedBytes::Staged(buf) => shadow[offset..][..bytes].copy_from_slice(&buf[..]),
                    StagedBytes::Walk(feed) => {
                        let mut walk = feed.stream();
                        let out = &mut shadow[offset..][..bytes];
                        walk.fill(0..bytes, out)
                            .map_err(|e| anyhow!("prepare: slot {slot}: the boot read: {e}"))?;
                    }
                }
                if extents[slot] < want {
                    extents[slot] = want;
                }
                Ok(())
            })?;
            if d.stage_time {
                eprintln!(
                    "[sdsc-stage-time] {n_weights} item(s) staged into {n_slots} shadow(s), \
                     staging waits {:.3}s",
                    t_items.as_secs_f64()
                );
            }
            lap("boot-staging", &mut t0);
        }
        // ── SEND every tensor-segment region's content ONCE, ROUTED BY THE BUNDLE'S OWN ROLE
        //    STATEMENT ([`Self::host_owned_seg`]): a host-staged slot (the weight segment, the
        //    spill slot, the activation segment with its staged constants) goes out by the
        //    PRE-MAPPED door ([`send_premapped`]) from its DYING SCRATCH — pinned once, ~59
        //    GB/s, where the plain per-call door pays its DmaBuf setup for 6-7; every other
        //    slot — the KV pool, the intermediates — holds only zeros at boot, and those go
        //    out as a DEVICE-SIDE FILL ([`CardStream::fill_zero`], ~62 GB/s measured), which for
        //    the KV pool alone is ~10 GB of wire time on a 2b model. Activations refill per
        //    step. ──
        // `pinned` holds every guard the sends below take. Each guard owns its mapping (minted
        // through the runtime's own pin door, the role's mapping law) and borrows the shadow it
        // pinned, and its own Drop synchronizes before unpinning — so the guards are safe to drop
        // on ANY exit from here on, not just the sync below.
        let mut pinned: Vec<R::H2dPin<'_>> = Vec::new();
        for i in 0..NUM_SEGMENTS {
            // BORROWED: the owner already sent this region and `alias_seg` is about to point us at
            // it. DMA'ing our placeholder would be waste — and once aliased, writing our stale
            // shadow over the owner's live data would be WRONG.
            if self.seg_borrowed[i] {
                continue;
            }
            // Nothing bound ⇒ the resident segments hold no content worth sending and are about to
            // be aliased.
            if reserve_only && is_resident_seg(i) {
                continue;
            }
            let (stream, addr) = (&load, self.seg_addr[i].as_ref().unwrap());
            let host_owned = self.host_owned_seg(i);
            if !host_owned {
                fill_zero_walk(stream, addr, &format!("prepare: seg{i} zero fill"))?;
                continue;
            }
            // The staged prefix goes out by the pre-mapped door, the pad by the device's own
            // fill (see `send_prefix_and_fill`). The staging slot is this segment's DYING
            // SCRATCH: an empty one (nothing staged) simply sends nothing and fills the whole
            // region — `staged_extent` is 0 exactly when no item reached the slot, which is
            // exactly when the scratch is empty.
            let shadow = &staging[i];
            let staged = staged_extent[i];
            if d.prep_time {
                eprintln!(
                    "[sdsc-prep-time] seg{i}: region {} B → pre-mapped H2D {} B + device fill {} B",
                    addr.total_size().as_u64(),
                    staged,
                    addr.total_size().as_u64() as usize
                        - staged.min(addr.total_size().as_u64() as usize),
                );
            }
            send_prefix_and_fill(
                self.card,
                stream,
                shadow,
                staged,
                addr,
                &mut pinned,
                &format!("prepare: seg{i}"),
            )?;
        }
        // ⭐ AND EVERY EXTRA WEIGHT BANK, under the weight segment's own session rule
        // ([`Self::stages_weights`]) — a bank holds only weights by construction, so it
        // always follows the host-owned route when this session stages any: staged prefix by
        // the pre-mapped door, pad by the device fill, same law as the segments above.
        if self.stages_weights() {
            for b in 0..self.weight_bank_bytes.len() {
                let (stream, addr) = (
                    &load,
                    self.weight_bank_addr[b]
                        .as_ref()
                        .ok_or_else(|| anyhow!("prepare: weight bank {} has no region", b + 1))?,
                );
                let shadow = &staging[NUM_SEGMENTS + b];
                send_prefix_and_fill(
                    self.card,
                    stream,
                    shadow,
                    staged_extent[NUM_SEGMENTS + b],
                    addr,
                    &mut pinned,
                    &format!("prepare: weight bank {}", b + 1),
                )?;
            }
        }
        // ⭐ AND EVERY LAYER'S KV REGION IS BORN ZEROS, like seg2 itself, by the device's own fill.
        // A borrowed pool is the owner's, already filled and holding live KV; a reserve-only
        // session is about to be aliased — the same pass the segment loop gives seg2.
        if !self.seg_borrowed[SEG_KV.get()] && !reserve_only {
            for (b, addr) in self.kv_bank_addr.iter().enumerate() {
                fill_zero_walk(
                    &load,
                    addr,
                    &format!("prepare: KV bank {} zero fill", b + 1),
                )?;
            }
        }
        lap("tensor-h2d", &mut t0);
        load.synchronize()
            .map_err(|e| anyhow!("prepare: sync: {e}"))?;
        lap("sync", &mut t0);
        // ⭐ THE PINS RETIRE HERE — and would on any earlier exit too: the sync above waited
        // out every pre-mapped window, and each guard's own Drop synchronizes before it
        // unpins, so no DMA reads a shadow's iova after its pin is gone on this path, a
        // refused one, or an unwind. Dropping here (rather than at scope end) simply unpins
        // before the ladder runs on.
        drop(pinned);
        // The load stream goes with them: drained above, so its destroy waits on nothing, and
        // every step of this session rides the card's launch stream from here on.
        drop(load);
        self.prepared = true;

        // ⭐ AND THE BOUND WEIGHT VALUES' SCOPE ENDS HERE — the same law the staging just
        // enacted for its bytes. Staging was their last reader (it walked them into the
        // scratch), but their PRESENCE in `bound` is also what `binds_resident` — the
        // session rule the send loop above routed by — keys on, so they ride until the boot
        // wave is done and leave with it. After this, `bound` holds only what a step can
        // bind; nothing boot-staged is reachable from the session.
        for nm in &self.weight_ids {
            self.bound.remove(nm);
        }
        debug!(
            "[sdsc-superdsc] prepare OK — {n_weights} weight(s) placed into {NUM_SEGMENTS} packed \
             segments"
        );
        lap("reclaim", &mut t0);
        if d.prep_time {
            eprintln!(
                "[sdsc-prep-time] {:<16} {:.3}s  (laps above should sum to this; a gap is work no \
                 lap covers)",
                "TOTAL",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    /// The card's one launch stream ([`CardSurface::launches`]) — every step this session runs,
    /// and every door it opens after prepare, rides it.
    fn launches(&self) -> &R::Stream {
        self.card.launches()
    }

    /// The card's step queue ([`CardSurface::steps`]) — the launch stream's landings, in
    /// submission order. The submitting thread arms it with each step's landing right after
    /// the submit that carries it; the drain pops the oldest.
    pub(crate) fn steps(&self) -> &flex_rs::step::StepQueue<'a, R::Role> {
        self.card.steps()
    }

    /// Give ONE op its Program-segment allocation and upload its device binary on `load`,
    /// [`Self::prepare`]'s load stream — the staging/H2D half of the old per-list
    /// `alloc_ops_at`, the allocation itself now the plan walk's (the entry carries the
    /// resolved [`scratchy_spyre_bundle::ProgImage`], the one value both sized the reservation
    /// and placed the upload). `pinnable` is the walk's, so the copies outlive every list's
    /// async H2Ds until the phase's closing sync.
    fn upload_op_at(
        &mut self,
        sel: ListSel,
        i: usize,
        entry: &crate::plan::DeviceAlloc,
        load: &R::Stream,
        pinnable: &mut Vec<HostBuf>,
    ) -> Result<UploadTook> {
        // The field, not Executor's delegating method: the method takes `&mut self` (the whole
        // executor), which would pin `self.card` behind the op borrow below.
        let ops = self.lists.list_mut(sel);
        let op = &mut ops[i];
        // ⛔⛔⛔ THE IMAGE IS NOT ALWAYS AT THE HEAD OF ITS ALLOCATION. dxp's
        // `InitTransfer.dev_ptr` — which `parse_spyrecode` has REFUSED unless it equals
        // `job_bin_ptr` — can name an address above `PROG_OFFSET_BASE`, reserving a prologue
        // it does not fill. So `head` is that prologue, and it is the SAME number the launch
        // passes as the bootstrap offset below: the device starts where the image starts
        // because both come from `job_bin_ptr`, not because both happen to be zero.
        //
        // ⛔ IT WAS ZERO FOR EVERY PROGRAM THAT HAS EVER SHIPPED, which is why uploading at
        // offset 0 worked until the batched-decode collapse produced the first group with a
        // non-zero one — and then failed as `syndrome=0xc00 [PrepZeroFlitCnt, PrepSwVer]`,
        // `job_count=0`, at exactly `PROG_OFFSET_BASE + head`: the device read the image's own
        // flit `head/128` as its first job header. The image content was byte-identical to the
        // bake (D2H'd and diffed, all 8 and all 20 programs of both faulting bundles); only
        // its placement was wrong.
        //
        // ⭐ AND IT IS ONE VALUE, NOT A SUBTRACTION REPEATED AT THE LAUNCH. `prog_image` is the
        // only place `job_bin_ptr` becomes an offset — read ONCE, at plan construction, and
        // carried by the entry — so the upload destination and the start address cannot be
        // computed from different arithmetic (this site used `checked_sub` + a refusal while
        // the launch used a bare `-`).
        let img = match entry.cut {
            crate::plan::AllocCut::Program { img } => img,
            _ => bail!("a program slot's plan entry carries no ProgImage — the plan is torn"),
        };
        let head = img.bootstrap();
        let t = Instant::now();
        let addr = DevAddr::alloc(
            self.card,
            entry.slot,
            ByteSize(entry.reserve),
            MemoryType::Program,
        )
        .map_err(|e| {
            anyhow!(
                "program alloc of {} B ({head} B prologue + {} B image) failed: {e}",
                img.alloc_bytes(),
                img.image_bytes()
            )
        })?;
        let alloc_dur = t.elapsed();
        // ⛔⛔⛔ DMA A PROGRAM OUT OF ANONYMOUS MEMORY, NEVER OUT OF THE EXECUTABLE.
        //
        // A BAKED program is `Cow::Borrowed(&'static [u8])`, which lives in the executable's
        // read-only FILE-BACKED mapping — the failing pin's `hmva` sat inside
        // `r--p 00000000 … /target/release/scr`. Pinning THAT for DMA returned `EFAULT`,
        // which senlib reports as RAS `0xad15` "Unable to map DMA to the device address" — a
        // message about the DEVICE address for a fault on the HOST side. The stream was
        // poisoned, the rest of that rung's programs were rejected, `destroy_stream`
        // swallowed the residue while draining, and granite-3.1-8b lost prefill rung m=11
        // out of its ladder.
        //
        // ⚠️ WHAT IS *NOT* ESTABLISHED: that pinning `.rodata` always fails. It plainly does
        // not — the `debug!` at the list's close counts EVERY program as `Cow::Borrowed` (3 of
        // 3, 66 of 66, every list), so this path DMA'd hundreds of programs out of the
        // executable and exactly one pin failed, deterministically, on the 8b and never on the
        // 2b. Why that one is open. What is certain is that the whole class is avoidable for
        // the price of a load-time copy, so the fix does not depend on the answer.
        //
        // The `BakedImage` variant IS the provenance: `Raw(Owned)` is a heap `Vec`
        // (anonymous, private, always pinnable); `Raw(Borrowed)` is the executable's pages;
        // `Baked` is the executable's pages of the FRAME, which is not the program at all
        // until decoded. So copy exactly the borrowed case, and decode the baked case into
        // the same staging — a decompressed image is a fresh heap `Vec`, the identical
        // class the copy above exists to produce. The staging buffers must outlive the
        // ASYNC transfer, hence the walk's closing sync.
        let t = Instant::now();
        // So EVERY image — the executable's borrowed bytes, an owned one, or a frame decoded in
        // place — stages into a fresh page-aligned [`HostBuf`], the grid the one-time send's
        // lead door ([`HostLead`]) rides: anonymous, private, always pinnable.
        let staged: &HostBuf = {
            let bytes: std::borrow::Cow<'_, [u8]> = match &op.code.init_binary {
                bundle::BakedImage::Raw(raw) => std::borrow::Cow::Borrowed(raw.as_ref()),
                bundle::BakedImage::Baked { images, row } => std::borrow::Cow::Owned(
                    crate::baked_image::decompress(images, *row)
                        .map_err(|e| anyhow!("op {}: {e}", op.label()))?,
                ),
            };
            let mut buf = HostBuf::zeroed(bytes.len()).map_err(|e| {
                anyhow!(
                    "op {}: staging its {} B image: {e}",
                    op.label(),
                    bytes.len()
                )
            })?;
            buf.copy_from_slice(&bytes);
            pinnable.push(buf);
            pinnable.last().expect("just pushed")
        };
        // ⛔ THE PROGRAM'S OWN BYTES, NOT THE REGION'S PADDED EXTENT. `DevAddr::alloc`
        // rounds up, so `addr.total_size()` can exceed the binary — sending that many bytes
        // reads past its end. The pad needs no content: nothing executes past the program.
        let dst = addr
            .window(ByteOffset(head), ByteSize(op.code.init_binary.len() as u64))
            .ok_or_else(|| anyhow!("program window at {head} B unaddressable"))?;
        let stage_dur = t.elapsed();
        let t = Instant::now();
        load.h2d(HostLead::of(staged, staged.len()), &dst)
            .map_err(|e| anyhow!("program H2D: {e}"))?;
        let send_dur = t.elapsed();
        op.addr = Some(addr);
        Ok(UploadTook {
            alloc: alloc_dur,
            stage: stage_dur,
            send: send_dur,
        })
    }

    fn list_mut(&mut self, sel: ListSel) -> &mut Ops<T> {
        self.lists.list_mut(sel)
    }

    /// The same list, read-only — for the per-body facts [`StepBody`] carries, which are read off the
    /// body's own OPS.
    fn list(&self, sel: ListSel) -> &Ops<T> {
        self.lists.list(sel)
    }

    /// ⭐⭐⭐⭐⭐ **THE BODY THIS STEP WILL RUN**, and the only way anyone gets one.
    ///
    /// ⛔⛔⛔ IT TAKES THE WRITE SLOT AND NOTHING ELSE, WHICH IS THE WHOLE POINT. The selector's input
    /// is `valid_len`, a function of the slot this step writes — so if a caller could pass it, it could
    /// pass one the launch will not use, and then the host's index table, the host's mask FORM and the
    /// launched descriptor would be about different bodies.
    /// Derived here, from the one value the host also hands to `run_step` as `start`, there is no second
    /// derivation to drift.
    ///
    /// ⛔ AND THIS IS THE THIRD TIME THE HOST ASKED A PER-BODY QUESTION OF THE WRONG BUNDLE.
    /// `bake_gathers_kv` asked the m=1 decode bucket (`8f03f9974`), the gather scratch's window count
    /// came off the CEILING body while an interior rung was launched (`49a99fd45`), and the swept extent
    /// the unswept-slot guard used was the ceiling's too. All three had the same shape: a fact that
    /// differs per BODY, read from something that is per BUNDLE. The fix is not a third careful call
    /// site — it is that `DecodeRung` no longer HAS a `swept` or a `gathers_kv` field to read, and the
    /// only value that answers either question is minted here, by the selector, from the selector's own
    /// answer.
    /// The baked bundle this executor runs.
    pub fn code(&self) -> &'static bundle::BundleCode<'static, T> {
        self.code
    }

    pub fn step_body(&mut self, seq_pos: SeqPos) -> Result<StepBody> {
        // `valid_len = seq_pos + 1` — positions [0..seq_pos] are filled, including the token written to
        // KV before attention. Spelled ONCE, here, for every reader of the selection.
        let sel = self.select_body(seq_pos.0 + 1)?;
        // ⭐ EVERY CLASS'S OWN OPS ANSWER IT, folded to the strongest claim: the gather scratch must
        // satisfy every class that reads through one, and the unswept-slot guard must use the
        // NARROWEST sweep any class runs (a rung's extent is shared by every class, so this is the
        // same number for each — but reading it per class keeps the fact with the ops that carry
        // it). A bake fact rides on the launch group that carries it (`bundle::KvShifts::gathered`), so a body
        // that gathers cannot be driven as one that does not, or the reverse.
        let mut gathers_any = false;
        // Same authority, same reason: whether this body re-launches a page fold is the
        // `page_fold` its own launch groups carry (what `fold_plan::reps` multiplies by) — any
        // class's fold makes the step a fold, not a chunk.
        let mut folds_any = false;
        for c in 0..self.n_classes() {
            let ls = self.list_sel_for(sel, c);
            gathers_any |= scratchy_target_spyre::wiring::GathersKv::of_launch_groups(
                self.list(ls).iter().map(|o| o.kv.gathered),
            )
            .get();
            folds_any |= self.list(ls).iter().any(|o| o.kv.page_fold());
        }
        Ok(StepBody {
            sel,
            swept: self.body_swept(sel),
            walks: self.body_walks(sel),
            gathers: scratchy_target_spyre::wiring::GathersKv::of_launch_groups([gathers_any]),
            folds: folds_any,
            // The rung's op-local pin slots, the same layout's baked sum — every bundle of the
            // rung carries the same number, so the body's own artifact is as good a seat as any.
            lx_op_local_bytes: self.code.layout.lx_op_local_bytes,
            // The chunk form's probability-part pins, the same layout's recorded term — the
            // admission summed it beside the gathers, so the host's read must carry it too.
            lx_prob_pin_bytes: self.code.layout.lx_prob_pin_bytes,
        })
    }

    /// How many attention classes this session carries (one body each). 1 for every single-class
    /// model — the case every existing rolled bundle was.
    fn n_classes(&self) -> usize {
        self.lists.rolled.as_ref().map_or(1, |r| r.n_bodies).max(1)
    }

    /// THIS selection's swept extent — its own ladder rung's `active_cap`, which every class of a
    /// rung shares (a rung IS one swept extent; the classes are the programs baked for it). `None` for
    /// the ladderless arm (`Body`: an UNROLLED bundle, which bakes no rung and so states
    /// no sweep — there is no walk to stage for it, and none is made up).
    fn body_swept(&self, sel: BodySel) -> Option<SweptCols> {
        match sel {
            BodySel::Rung(i) => Some(self.lists.body_rungs[i].swept),
            BodySel::Body => None,
        }
    }

    /// THIS selection's per-class body records — its own ladder rung's, each carrying the walk its
    /// class's step is staged at (`RungBody::walk`, minted at the bake). `None` for the ladderless
    /// arm, which bakes no rung.
    fn body_walks(&self, sel: BodySel) -> Option<&'static [bundle::RungBody<'static>]> {
        match sel {
            BodySel::Rung(i) => Some(self.lists.body_rungs[i].records),
            BodySel::Body => None,
        }
    }

    /// One `ListSel` for every class of a body selection — the class dimension is the launch
    /// table's to supply, not the selector's: a rung is ONE swept extent shared by every class.
    fn list_sel_for(&self, sel: BodySel, class: usize) -> ListSel {
        match sel {
            BodySel::Body => ListSel::Body(class),
            BodySel::Rung(i) => ListSel::Rung(i, class),
        }
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Body selection
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Select the decode body for a valid KV length of `valid_len` positions: the smallest rung whose
    /// `active_cap` ≥ it, which bounds the O(cap) attention sweep. Every body is allocated at prepare.
    fn select_body(&mut self, valid_len: i64) -> Result<BodySel> {
        // The reroll alone says whether there is a ladder: the load binds `body_rungs` from exactly
        // its ladder, which is never empty (`BakedLadder`), and an unrolled bundle carries none.
        let Some(meta) = self.code.reroll.as_ref() else {
            // The ladderless single body — traced: an untraced return is indistinguishable from a
            // step that never reached the selector at all.
            self.trace_body("noladder", valid_len, 0);
            return Ok(BodySel::Body);
        };
        // ⭐ THE ONE SELECTION (`Ladder::rung_for`): the narrowest rung whose sweep covers
        // `valid_len` (`SweptCols::covers`, never `>=` on bare integers — the sibling ladder is keyed
        // by the batch WIDTH), else the baked fallback.
        let (at, rung) = meta.ladder().rung_for(valid_len.max(0) as u64);
        let variant = if rung.active_cap.covers(valid_len.max(0) as u64) {
            "rung"
        } else {
            "rung-CEILING"
        };
        self.trace_body(variant, valid_len, rung.active_cap.get() as i64);
        Ok(BodySel::Rung(at))
    }

    /// WHICH BODY A STEP ACTUALLY RUNS — printed, because it was unobservable and that cost a day.
    fn trace_body(&self, variant: &str, valid_len: i64, rung: i64) {
        if !Diag::get().body_trace {
            return;
        }
        eprintln!("[body-choice] {variant} valid_len={valid_len} -> rung={rung}");
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  The launch loop
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Launch each group of `sel` IN ORDER against the shared resident segments
    /// (positional `tensor_allocs[i]` = segment i's region). Tensors stay
    /// resident — a producer op's output and the consumer's input resolve to the SAME
    /// segment+offset (one global placement per tensor), so threading is automatic.
    ///
    /// `where_` is the launch row's own ([`Self::forward_rows`]): the per-segment offsets (zero for
    /// prefix/suffix, the layer's weight shift for a body launch), the weight bank backing
    /// positional slot 1, the KV region backing slot 2. `land` is the forward's landing when this
    /// list is the forward's last ([`Self::launch_forward`]): the list's last submission arms it.
    fn launch_list(
        &mut self,
        sel: ListSel,
        where_: LaunchWhere,
        land: Option<&ReadSignal>,
    ) -> Result<()> {
        let d = Diag::get();
        // The list is taken out so `&self` stays free for the stream and the fold state; every op
        // is read-only here, which is the point of the C++ `const std::vector&` — this function
        // runs once per forward per REQUEST, so anything written back through it is state one
        // request leaves for the next.
        let ops = std::mem::take(self.list_mut(sel));
        let r = self.launch_ops_inner(&ops, where_, d, land);
        *self.list_mut(sel) = ops;
        r
    }

    fn launch_ops_inner(
        &mut self,
        ops: &Ops<T>,
        where_: LaunchWhere,
        d: &Diag,
        land: Option<&ReadSignal>,
    ) -> Result<()> {
        // `weight_bank` is read only inside `cb_plan::launch_site`, through `where_`.
        let byte_off = where_.byte_off;
        // 🛑 THE DRAIN AT THE START IS WHAT MAKES THE LADDER MEAN ANYTHING. A launch is async and
        // the stream is in-order, so at any moment the device is a whole layer behind the host.
        // Timing from an un-drained start measures `backlog + ops[0..j]`, and the backlog shrinks by
        // exactly the ops the rung adds — so every rung after the first read the SAME number, and
        // one came out NEGATIVE. Draining first costs one settle per layer instead of one per group.
        if d.prefix_time {
            let _ = self.launches().synchronize();
        }
        let px0 = Instant::now();
        let px_target: Option<usize> = (d.prefix_time && !ops.is_empty()).then(|| {
            let mut t = timers();
            let c = t.prefix_call.entry(ops.len()).or_insert(0);
            let target = (*c as usize) % ops.len();
            *c += 1;
            target
        });

        // ⛔ NO KNOB OF ITS OWN — THE BATCH IS THE PATH. Every launch this rung would make is
        // collected below and paid as ONE doorbell at the end (the vendor's multi-CB branch;
        // `Stream::compute_batch`). The knobs that sync MID-RUNG cannot see a
        // pending batch — a drain between ops of an unflushed rung observes nothing — so each of
        // them falls back to this function's per-op submission, bit for bit:
        // `perop_sync`/`group_time` (drain per op), `prefix_time`
        // (drains at a rotating MID-RUNG group), `optrace` and `tensordump` (drain + D2H after
        // each op). `prog_verify`/`segaddr`/`launch_mark`/`submit_time` are batch-safe: they read
        // program memory or host state this rung's compute ops never write, and `submit_time`
        // measures the flush itself as the enqueue.
        let collect =
            !(d.perop_sync || d.group_time || d.prefix_time || d.optrace || d.tensordump.is_some());
        let mut pending: Vec<PendingLaunch> = Vec::new();
        // The OR of every entry's per-op barrier — one head barrier on the batch is equivalent
        // to per-op barriers for an all-compute list (flex-rs drains the OTHER pipelines'
        // fences on the first true barrier and waits on nothing after; the ring stays FIFO).
        let mut batch_barrier = false;

        // ⭐ THE ONE ENUMERATION — `fold_plan::launches`: a walking bundle's span repeats once per
        // request of the launch, request-outer (the seed re-runs ahead of each request's body), and
        // every other op launches once. At one request this is exactly the op-major
        // `for op { for rep }` sequence it has always been. The per-op diag epilogue below fires at
        // each op's run end — a run is the op's contiguous stretch of the sequence, so at one
        // request it fires exactly where the old nested loop's did.
        let kvs: Vec<fold_plan::OpKv> = ops.iter().map(|o| o.kv).collect();
        let seq = fold_plan::launches(&kvs, where_.requests.count);
        let mut at = 0;
        while at < seq.len() {
            let oi = seq[at].op;
            let op = &ops[oi];

            while at < seq.len() && seq[at].op == oi {
                let l = seq[at];
                at += 1;
                // The list's last launch carries the forward's landing when it submits on its own
                // (the per-op paths below); the batched path arms it on the rung's one flush.
                let arm = if at == seq.len() { land } else { None };
                let (request, rep) = (l.request, l.rep);
                let stream = self.launches();
                // ⭐ ONE (op, relaunch)'S ARITHMETIC, SINGLE-SOURCED. The request and walk shifts,
                //    the shifted tensor bases, the weight bank, the program and the bootstrap are
                //    `cb_plan::launch_site` — the submit walk below, the diag printers it feeds, and
                //    the replay canvas's derivation (which renders exactly this
                //    computation) all read the ONE function.
                let site = cb_plan::launch_site(
                    ops,
                    oi,
                    request,
                    rep,
                    &cb_plan::SegTables {
                        seg: &self.seg_addr,
                        banks: &self.weight_bank_addr,
                        kv_banks: &self.kv_bank_addr,
                    },
                    &where_,
                )?;
                // The walk's own locals, re-bound from the site: `ta` as the borrows the submit
                // and dump paths take, everything else by copy or borrow.
                let ta: Vec<&DevAddr> = site.ta.iter().collect();
                // Every launch fences: the host fence is one call per launch, never a wire bit.
                let (off, prog, bootstrap, barrier) = (site.off, &site.prog, site.bootstrap, true);
                let gt0 = Instant::now();
                if d.launch_mark {
                    // ⛔ ONE WRITE, and it must reach the fd BEFORE the submit: an abort from senlib's
                    // monitor thread takes the process down with no unwinding, so a buffered line is a
                    // line that never existed. Same single-`format!` discipline as `[progverify]`.
                    // ⭐ THE SEGMENT SHIFTS RIDE THE MARK. A gathered fold's index lives in seg3 and
                    // moves ONLY by `delta.mask`, so "did the host shift pass p's index" is answered
                    // by this line and nothing else — `[gather]` prints the TABLE, not the base.
                    let one = format!(
                        "[mark] op[{}] req={request} rep={rep} seg0+{} seg2+{} seg3+{} gathered={} \
                         pf={} {}\n",
                        op.index,
                        off[SEG_INTERMEDIATE.get()],
                        off[SEG_KV.get()],
                        off[SEG_MASK.get()],
                        op.kv.gathered,
                        op.kv.page_fold(),
                        op.label()
                    );
                    eprint!("{one}");
                }

                if d.segaddr
                    && oi == 0
                    && byte_off[SEG_WEIGHT.get()] == 0
                    && byte_off[SEG_KV.get()] == 0
                {
                    self.dump_seg_addrs(&ta, op, prog, bootstrap, &off);
                }
                // ⛔ EVERY FAULTING LAUNCH NAMES ITS OWN AIM. The one-shot dump above describes op[0]
                // of whichever list launched FIRST, which is a different bundle from the one that
                // faults — and that mis-attribution cost a session: `job_bin_ptr=0x1c00000000` was
                // read off a prefill op and carried onto a decode fault whose bootstrap nobody had
                // measured. A fault path is not a mode, so this has no knob.
                let fault = |e: HwError| -> anyhow::Error {
                    self.dump_launch_site("FAULT(submit-refused)", &ta, op, prog, bootstrap, &off);
                    let sweep = self.prog_images_sweep("FAULT", ops);
                    eprint!("{sweep}");
                    launch_err(e)
                };
                // ⭐ DATES THE DIVERGENCE. The fault path's readback runs after the abend, on a stream
                // that may no longer answer; this one runs on a healthy stream immediately before the
                // launch, so a program that already reads back wrong here was clobbered by its upload
                // or by an EARLIER launch rather than by its own. Silent when the image matches —
                // every launch printing "OK" would bury the one that does not.
                if d.prog_verify {
                    // ⭐ THE WHOLE LIST BEFORE ITS FIRST LAUNCH — on a HEALTHY stream, which the fault
                    // path's sweep is not. Both of the load-time ways a program image can be wrong
                    // (the H2D staged the wrong bytes; two program allocations overlap, so the second
                    // upload lands in the first's flits) are already true here, before any op of this
                    // list has run, so this dates them without depending on the abend leaving the
                    // stream able to answer a D2H at all.
                    if oi == 0 {
                        let sweep = self.prog_images_sweep("PRE", ops);
                        eprint!("{sweep}");
                    }
                    let r = self.prog_image_report(op, prog);
                    if !r.starts_with("progimg: IDENTICAL") {
                        // ⛔ ONE WRITE. A multi-argument `eprintln!` reaches the fd in pieces and the
                        // CB-error lines are written from flex's completion THREAD, so a report built
                        // by the formatter came back shredded mid-number.
                        let one = format!("[progverify] op[{}] {} {r}\n", op.index, op.label());
                        eprint!("{one}");
                    }
                }

                // ⭐ THIS SITE'S CONTROL BLOCKS — the launch, and in front of a collective's consume
                // its send and its wait — staged by `cb_plan::site_cbs`, the one function the
                // replay canvas stages through too.
                let cbs = cb_plan::site_cbs(op.site_tp(), site.batched_compute())?;
                if d.rb_time {
                    // The launch sequence the post-synchronize drain zips against: entry i is the
                    // i-th compute CB of this forward in submission order — one per CB `cbs`
                    // stages, so a collective's sends and waits keep the zip 1:1 under TP. A launch
                    // is keyed by (rung length, op index) so prefix/body/suffix op numbers cannot
                    // average into each other. Recorded before the collect branch so a batched
                    // rung's CBs land here in the same submission order its single doorbell emits.
                    let mut t = timers();
                    let key = self.card.telemetry_key();
                    let forward = RbForward(t.rb_launched.get(&key).copied().unwrap_or(0));
                    let queue = &mut t.rb_seq.entry(key).or_default().queue;
                    if queue.is_empty() {
                        queue.push_back(QueuedSeq {
                            forward,
                            seq: RbSeq::new(),
                        });
                    }
                    if let Some(QueuedSeq { seq, .. }) = queue.back_mut() {
                        for cb in &cbs {
                            seq.push(match cb {
                                BatchedCb::Compute(_) | BatchedCb::Consume(_) => {
                                    Some(((ops.len(), oi), op.label()))
                                }
                                BatchedCb::Send(_) | BatchedCb::Wait { .. } => None,
                            });
                        }
                    }
                }
                if collect {
                    // STAGE, DON'T SUBMIT — the rung pays one doorbell at its end. The item OWNS
                    // its handles because the shifted bases and `ta` borrows above are rep-local.
                    // ⭐ And it is built by `LaunchSite::batched_compute` — the ONE constructor
                    // `cb_plan::walk_items` stages through too — so the item the real walk
                    // submits and the item the replay canvas renders cannot drift apart in
                    // shape.
                    let st0 = Instant::now();
                    pending.extend(cbs.into_iter().map(|item| PendingLaunch {
                        item,
                        op_index: oi,
                        request,
                        rep,
                        off,
                    }));
                    batch_barrier |= barrier;
                    if d.submit_time {
                        // Prep is still per-op; the enqueue it feeds is now the rung's single
                        // flush, timed there — so only the prep half accumulates here.
                        let mut t = timers();
                        t.prep_ms += (st0 - gt0).as_secs_f64() * 1e3;
                    }
                } else if d.submit_time {
                    // `submit` is the enqueue alone: no synchronize on purpose — a drain would make
                    // this measure the very pipeline it is trying to leave undisturbed.
                    let st0 = Instant::now();
                    stream.submit_batch(&cbs, barrier, arm).map_err(fault)?;
                    let st1 = Instant::now();
                    let mut t = timers();
                    t.submit_ms += (st1 - st0).as_secs_f64() * 1e3;
                    t.prep_ms += (st0 - gt0).as_secs_f64() * 1e3;
                    t.submit_calls += 1;
                    if barrier {
                        t.host_fence_launches += 1;
                    }
                } else {
                    // ONE SUBMISSION PER SITE off the batched path, through the one compute door:
                    // a plain launch is a list of one (kernel_name="", matching torch-spyre's
                    // JobPlanStepCompute — the resident dxp binary runs by its bootstrap address),
                    // and a collective's send, wait and consume ride one doorbell, in order, so no
                    // diag mode can split them.
                    stream.submit_batch(&cbs, barrier, arm).map_err(fault)?;
                }

                // DEFAULT-OFF: skipping the per-group drain removes the ~868-ops/layer
                // serialization — STRICT_ORDERING (ring FIFO) plus the always-set cmpt.sync
                // preserve the on-device dataflow (pod-confirmed coherent and ~11% faster);
                // `pipeline_barrier` itself is a host fence call, a no-op for all-compute runs.
                if d.perop_sync {
                    let _ = stream.synchronize();
                }
                if d.group_time {
                    // Needs a drain to attribute anything, so it costs what the per-op sync costs.
                    let _ = stream.synchronize();
                    let ms = gt0.elapsed().as_secs_f64() * 1e3;
                    let mut t = timers();
                    let e = t.group_ms.entry(op.label()).or_insert((0.0, 0));
                    e.0 += ms;
                    e.1 += 1;
                    t.group_calls += 1;
                    if t.group_calls.is_multiple_of(20_000) {
                        report_group_time(&t);
                    }
                }
            } // end walk relaunch

            if Some(oi) == px_target {
                // AFTER every rep of this group, so a fold's whole pass count lands in one rung.
                let _ = self.launches().synchronize();
                let mut t = timers();
                let e = t
                    .prefix_ms
                    .entry((ops.len(), oi))
                    .or_insert((0.0, 0, String::new()));
                e.0 += px0.elapsed().as_secs_f64() * 1e3;
                e.1 += 1;
                if e.2.is_empty() {
                    e.2 = op.label();
                }
            }

            if d.optrace {
                self.optrace(oi)?;
            }
            if d.tensordump.is_some() {
                self.tensordump(oi, op)?;
            }
        }

        // ── THE RUNG'S ONE DOORBELL ──
        // Everything the loop staged goes to the card as ONE submission: one capacity gate, one
        // grouped completion, one `QueueControlBlocksSBF`. The CB ring is FIFO, so the device
        // sees exactly the sequence the per-op path would have submitted — fewer doorbells,
        // same order, same dataflow (the head barrier carries the OR of the per-op barriers;
        // see `Stream::compute_batch`).
        if !pending.is_empty() {
            // Split the site context from the items once, at the boundary: the items are what
            // the doorbell takes, the context is what a refusal dumps.
            let mut sites: Vec<(usize, u32, i64, [u64; NUM_SEGMENTS])> =
                Vec::with_capacity(pending.len());
            let items: Vec<BatchedCb> = pending
                .drain(..)
                .map(|p| {
                    sites.push((p.op_index, p.request, p.rep, p.off));
                    p.item
                })
                .collect();
            let stream = self.launches();
            let st0 = Instant::now();
            // The flush is the list's last submission, so it carries the forward's landing when
            // this list ends the forward.
            let r = stream.submit_batch(&items, batch_barrier, land);
            let st1 = Instant::now();
            if let Err(e) = r {
                // ⛔ EVERY FAULTING LAUNCH NAMES ITS OWN AIM — the flush's refusal must too.
                // The loop locals the per-op `fault` closure dumps from are gone here, so the
                // offending entry's site is rebuilt from what the batch carries: flex-rs wraps
                // the failing element's index when it has one; a refusal that names no element
                // (shutdown, capacity) still gets the sweep and the rung's shape.
                if let HwError::Stream(RuntimeStreamError::BatchElement { index, .. }) = &e
                    && let Some(&(oi, request, rep, off)) = sites.get(*index)
                {
                    // ⛔ ONE WRITE — same single-`format!` discipline as `[progverify]`.
                    let one = format!(
                        "[flush] refused at batch entry {index} (op {oi}, req {request}, rep \
                         {rep}) of {} staged launch(es)\n",
                        items.len()
                    );
                    eprint!("{one}");
                    // A launch dumps its aim; a send or wait has no program to dump, and its op's
                    // launch sits two entries on.
                    if let BatchedCb::Compute(l) | BatchedCb::Consume(l) = &items[*index] {
                        let ta: Vec<&DevAddr> = l.tensor_allocs.iter().collect();
                        self.dump_launch_site(
                            "FAULT(batch-flush)",
                            &ta,
                            &ops[oi],
                            &l.prog,
                            l.bootstrap_offset,
                            &off,
                        );
                    }
                }
                let sweep = self.prog_images_sweep("FAULT", ops);
                eprint!("{sweep}");
                return Err(launch_err(e).context(format!(
                    "rung flush refused: {} launch(es), one doorbell, barrier={batch_barrier}",
                    items.len()
                )));
            }
            if d.submit_time {
                // The flush IS the enqueue the loop's per-op prep times fed: one submit call
                // for the whole rung, so `submit_calls` counts doorbells, not ops, on this
                // path — the honest answer to "what does one doorbell cost" is the flush.
                let mut t = timers();
                t.submit_ms += (st1 - st0).as_secs_f64() * 1e3;
                t.submit_calls += 1;
                if batch_barrier {
                    t.host_fence_launches += 1;
                }
            }
        }
        Ok(())
    }

    /// ONE-SHOT SEGMENT-BASE DUMP: every segment's resolved runtime base (region, byte offset,
    /// chunk size) for the FIRST op of the FIRST layer — checkable by hand against
    /// bundle_layout.json's declared (segment, offset), instead of guessing from static JSON.
    fn dump_seg_addrs(
        &self,
        ta: &[&DevAddr],
        op: &OpProg<T>,
        prog: &DevAddr,
        bootstrap: u64,
        off: &[u64; NUM_SEGMENTS],
    ) {
        static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.dump_launch_site("op[0]", ta, op, prog, bootstrap, off);
    }

    /// ⭐⭐⭐ WHERE ONE LAUNCH WAS AIMED — every resolved segment base and, decisively, the PROGRAM
    /// segment's own two numbers: the bootstrap offset the device starts executing at and the extent
    /// of the allocation holding the binary.
    ///
    /// ⛔ THIS IS WHAT SEPARATES A PROGRAM FAULT FROM A DATA FAULT. A QGI/HMI address is a DMVA, and a
    /// DMVA's top bits ARE the segment (`SEGMENT_SIZE_BITS = 34`, `PROG_SEGMENT = 7`), so an address in
    /// `0x1c00000000..` is in the program segment by construction — but that is equally the shape of a
    /// data operand whose base got resolved against segment 7, so the segment bits alone settle
    /// nothing. The number that settles it is THIS LAUNCH'S BOOTSTRAP: if the faulting DMVA is
    /// `PROG_OFFSET_BASE + bootstrap`, the device faulted on the very address the host told it to start
    /// at, and no data operand is involved at all.
    fn dump_launch_site(
        &self,
        who: &str,
        ta: &[&DevAddr],
        op: &OpProg<T>,
        prog: &DevAddr,
        bootstrap: u64,
        off: &[u64; NUM_SEGMENTS],
    ) {
        // ⛔ ONE WRITE, NOT TWELVE. `eprintln!` reaches the fd in several unlocked pieces and the
        // tracing subscriber writes the CB-error lines from the completion THREAD, so a per-line dump
        // came back shredded mid-number — unreadable exactly when it matters.
        use std::fmt::Write as _;
        let mut out = String::new();
        for (i, a) in ta.iter().enumerate() {
            match a.chunk0() {
                Some(c) if a.is_single_chunk() => {
                    let _ = writeln!(
                        out,
                        "[segaddr] {who} seg{i} region={} offset={} size={} shift={}",
                        c.region.0, c.offset.0, c.size.0, off[i]
                    );
                }
                _ => {
                    let _ = writeln!(out, "[segaddr] {who} seg{i} MULTI-CHUNK shift={}", off[i]);
                }
            }
        }
        let base = crate::runtime::prog_offset_base();
        match prog.chunk0() {
            Some(c) => {
                let _ = writeln!(
                    out,
                    "[segaddr] {who} seg7/PROG region={} offset={} size={} (binary {} B)",
                    c.region.0,
                    c.offset.0,
                    c.size.0,
                    op.code.init_binary.len()
                );
            }
            None => {
                let _ = writeln!(out, "[segaddr] {who} seg7/PROG no chunk");
            }
        }
        let _ = writeln!(
            out,
            "[segaddr] {who} op[{}] {} job_bin_ptr={:#x} PROG_OFFSET_BASE={base:#x} \
             bootstrap={bootstrap:#x} ({bootstrap} B = flit {}) bootstrap_dmva={:#x} \
             prog_extent={} B = {} flit(s)",
            op.index,
            op.label(),
            op.code.job_bin_ptr,
            // A flit IS a stick: 128 B (`sys-arch-spec/sysdef.cpp bytesPerStick`), the unit QGI and
            // HMI report their addresses in.
            bootstrap
                / u64::from(scratchy_target_spyre::lower_subtile_tape_to_superdsc::STICK_BYTES),
            base + bootstrap,
            prog.total_size().as_u64(),
            prog.total_size().as_u64()
                / u64::from(scratchy_target_spyre::lower_subtile_tape_to_superdsc::STICK_BYTES),
        );
        let _ = writeln!(out, "[segaddr] {who} {}", self.prog_image_report(op, prog));
        eprint!("{out}");
    }

    /// ⭐⭐⭐ EVERY PROGRAM IN ONE LIST, READ BACK AND DIFFED — the reading that needs no attribution.
    ///
    /// ⛔ THE FAULTING OP IS NOT THE OP THAT REPORTS THE FAULT, and assuming otherwise is a live
    /// hazard here. A compute launch returns `rc = 0` at submit and the hardware's verdict arrives
    /// later on its own control block, so what a failed `compute` call actually means is "the stream
    /// is in an error state from a PRIOR operation" — the log reads
    /// `scheduler rejected submission: deferred error from a prior operation`. The op named by the
    /// launch-site dump is therefore the first op to be REFUSED, which is some op after the one that
    /// faulted. Sweeping the whole list sidesteps the question entirely: if any program's device copy
    /// differs from its baked bytes, this finds it without having to know which one the hardware was
    /// running.
    fn prog_images_sweep(&self, who: &str, ops: &Ops<T>) -> String {
        use std::fmt::Write as _;
        let mut same = 0usize;
        let mut unread = 0usize;
        let mut bad: Vec<usize> = Vec::new();
        let mut detail = String::new();
        for op in ops.iter() {
            let Some(prog) = op.addr.as_ref() else {
                continue;
            };
            let r = self.prog_image_report(op, prog);
            if r.starts_with("progimg: IDENTICAL") {
                same += 1;
            } else if r.starts_with("progimg: DIFFERS") {
                bad.push(op.index);
                if bad.len() <= 4 {
                    let i = op.index;
                    let _ = writeln!(detail, "[progsweep] {who} op[{i}] {} {r}", op.label());
                }
            } else {
                unread += 1;
                if unread == 1 {
                    let i = op.index;
                    let _ = writeln!(detail, "[progsweep] {who} op[{i}] {} {r}", op.label());
                }
            }
        }
        format!(
            "[progsweep] {who} {} op(s): {same} IDENTICAL, {} DIFFER {:?}, {unread} \
             UNREADABLE\n{detail}",
            ops.len(),
            bad.len(),
            bad,
        )
    }

    /// ⭐⭐⭐ THE DEVICE'S OWN COPY OF ONE PROGRAM, READ BACK AND DIFFED AGAINST THE BAKED BYTES.
    ///
    /// ⛔ THIS IS THE DIRECT READ OF THE ONLY SURVIVING CLASS behind a `PrepZeroFlitCnt`+`PrepSwVer`
    /// fault. Those two cases are the job-header parser refusing a header, and the baked header chain
    /// has been walked in full — every program is well-formed under dip's own writer arithmetic, and
    /// the flit the hardware names is ordinary payload, never a declared job boundary. Two statements
    /// that cannot both be true, so one of them is not about the same bytes: the device is executing
    /// an image that differs from the one the bake produced. Everything else about the launch (the
    /// allocation's size, the H2D's length, `bootstrap`, the segment-7 translation) has been measured
    /// and agrees, and none of those readings can see the CONTENT.
    ///
    /// The comparison is byte-for-byte over the binary's own length — never the allocation's
    /// alignment-padded extent, which holds nothing and is not uploaded.
    ///
    /// ⚠️ WHAT AN "IDENTICAL" READING DOES *NOT* PROVE: that the device fetched these bytes. A D2H
    /// resolves the host's `DevAddr` — region, offset, length — so it re-reads through the host's own
    /// notion of where the program is. If the device fetched instructions through a DIFFERENT
    /// translation for segment 7 than the one this address describes, the bytes here are the correct
    /// ones and the fault is in the mapping, not the image. That is the shape "identical" leaves
    /// standing, and it is worth naming because it is the only one left after this.
    fn prog_image_report(&self, op: &OpProg<T>, prog: &DevAddr) -> String {
        use std::fmt::Write as _;
        // The image the upload staged — `Raw` bytes as they are, a `Baked` frame decoded. The
        // diff below is against the SAME bytes the card received, whichever arm held them.
        let baked: Vec<u8> = match &op.code.init_binary {
            bundle::BakedImage::Raw(c) => c.to_vec(),
            bundle::BakedImage::Baked { images, row } => {
                match crate::baked_image::decompress(images, *row) {
                    Ok(bytes) => bytes,
                    Err(e) => return format!("progimg: {e}"),
                }
            }
        };
        let stick =
            usize::try_from(scratchy_target_spyre::lower_subtile_tape_to_superdsc::STICK_BYTES)
                .expect("STICK_BYTES fits usize");
        let stream = self.launches();
        // ⛔ READ WHERE THE IMAGE WAS PUT, not where the allocation starts — `alloc_ops_at` places it
        // at dxp's declared prologue, so a base-relative readback would diff the prologue against the
        // image and call every such program corrupt.
        let head = op
            .code
            .job_bin_ptr
            .saturating_sub(crate::runtime::prog_offset_base());
        let Some(win) = prog.window(ByteOffset(head), ByteSize(baked.len() as u64)) else {
            return "progimg: program window unaddressable".to_string();
        };
        let mut host = match HostBuf::zeroed(baked.len()) {
            Ok(h) => h,
            Err(e) => return format!("progimg: readback buffer: {e} — no verdict"),
        };
        let len = host.len();
        if let Err(e) = stream.d2h(HostLeadMut::of(&mut host, len), &win) {
            return format!("progimg: D2H: {e} — THE READBACK ITSELF FAILED, no verdict");
        }
        if let Err(e) = stream.synchronize() {
            return format!("progimg: D2H sync: {e} — THE READBACK ITSELF FAILED, no verdict");
        }
        // The header as dip writes it and `QGHeader` reads it (`dip/dip.cpp:77-91`, `senulator/qg.h`):
        // `u8[0]` is `SW_VER`, bits 21:8 are the flit count EXCLUDING the header's own flit
        // (`myflits = totalFlits_ - 1`), and bit 22 marks the last job of a program.
        let hdr = |b: &[u8], f: usize| -> String {
            match b.get(f * stick..f * stick + 4) {
                None => "(short)".to_string(),
                Some(w) => {
                    let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                    format!(
                        "{v:#010x} swver={:#04x} count={} term={}",
                        v & 0xff,
                        (v >> 8) & 0x3fff,
                        (v >> 22) & 1
                    )
                }
            }
        };
        let hex = |b: &[u8], f: usize| -> String {
            let Some(s) = b.get(f * stick..f * stick + 32) else {
                return "(short)".to_string();
            };
            let mut h = String::new();
            for x in s {
                let _ = write!(h, "{x:02x}");
            }
            h
        };
        let Some(first) = (0..baked.len()).find(|&i| host[i] != baked[i]) else {
            return format!(
                "progimg: IDENTICAL {} B — the device's copy of this program IS the baked image \
                 (flit0 {})",
                baked.len(),
                hdr(&baked, 0)
            );
        };
        let ndiff = (0..baked.len()).filter(|&i| host[i] != baked[i]).count();
        let nflits = baked.len() / stick;
        let bad: Vec<usize> = (0..nflits)
            .filter(|&f| {
                (f * stick..(f + 1) * stick).any(|i| i < baked.len() && host[i] != baked[i])
            })
            .collect();
        let ff = first / stick;
        let mut out = format!(
            "progimg: DIFFERS {} B of {} B, FIRST at byte {first} = flit {ff} + {} — \
             {} of {nflits} flit(s) differ, first differing flits {:?}{}",
            ndiff,
            baked.len(),
            first % stick,
            bad.len(),
            &bad[..bad.len().min(24)],
            if bad.len() > 24 { " …" } else { "" },
        );
        let _ = write!(
            out,
            "\n[segaddr]   flit0  hdr baked={} | device={}\
             \n[segaddr]   flit{ff} hdr baked={} | device={}\
             \n[segaddr]   flit{ff} baked [0..32]={}\
             \n[segaddr]   flit{ff} devic [0..32]={}",
            hdr(&baked, 0),
            hdr(&host, 0),
            hdr(&baked, ff),
            hdr(&host, ff),
            hex(&baked, ff),
            hex(&host, ff),
        );
        out
    }

    /// ONE-PASS OPTRACE: after each on-card op, D2H the activation/intermediate/KV segments and
    /// print nonzero-count + max|.|. One prefill run then shows the signal flow op-by-op; the op
    /// index where nz collapses to 0 (or max → inf) IS the divergence. seg1 (weights, ~2.6 GB) is
    /// deliberately SKIPPED: static across the pass and already ruled out.
    fn optrace(&mut self, oi: usize) -> Result<()> {
        let _ = self.launches().synchronize();
        let mut line = format!("[optrace] op[{oi}]");
        for i in [0usize, 2, 3, 4, 5, 6] {
            let seg = SegIdx::checked(i as i64).expect("literal < NUM_SEGMENTS");
            // Device-only segments hold no mirror; this probe wants their real bytes,
            // so it materializes one first (`read_seg`'s own rule).
            let _ = self.mirror_seg_shadow(seg);
            let got = self.d2h_seg_clamped(seg);
            let stat = match got {
                Ok(got) => {
                    let shadow = self.seg_host[i].host().unwrap_or(&[]);
                    let host = &shadow[..got.min(shadow.len())];
                    let (mut nz, mut mx) = (0usize, 0.0f32);
                    let mut n_inf = 0usize;
                    // First NON-FINITE element offsets (element index in the segment), so a divergence
                    // probe can say WHICH tensor went inf rather than only that the segment holds one.
                    // `SCRATCHY_SDSC_OPTRACE_INF=1` opts in: printing offsets costs a scan this line
                    // already pays, but the extra string only matters when it fires.
                    let mut inf_at: Vec<usize> = Vec::new();
                    // `as_chunks` over `chunks_exact`: a CONSTANT chunk width yields `&[u8; 2]`, so the
                    // pair cannot be short (clippy::chunks_exact_to_as_chunks).
                    for (ei, c) in host.as_chunks::<2>().0.iter().enumerate() {
                        let bits = u16::from_le_bytes(*c);
                        if bits != 0 {
                            nz += 1;
                            let v = sen_convert::sen_to_f32(sen_convert::SenF16(bits)).abs();
                            if v > mx {
                                mx = v;
                            }
                            if !v.is_finite() {
                                n_inf += 1;
                                if inf_at.len() < 4 {
                                    inf_at.push(ei);
                                }
                            }
                        }
                    }
                    if n_inf > 0 && std::env::var_os("SCRATCHY_SDSC_OPTRACE_INF").is_some() {
                        format!("nz={nz} max={mx:.3} INF={n_inf} at {inf_at:?}")
                    } else {
                        format!("nz={nz} max={mx:.3}")
                    }
                }
                Err(_) => "unreadable".to_string(),
            };
            line.push_str(&format!(" | seg{i} {stat}"));
        }
        eprintln!("{line}");
        Ok(())
    }

    /// ⭐ CARD-SIDE TENSORDUMP (`SCRATCHY_SDSC_TENSORDUMP=<dir>`) — the emulator-diff half of the
    /// bisection instrument. After the op at `oi` settles, D2H every readable segment and write each
    /// placement whose bytes MOVED since the last dump:
    ///
    /// * `prog{P}_seg{S}_t{T}.bin` + `.n` — the LATEST value, named to match the emulator's
    ///   `SCRATCHY_EMU_TENSORDUMP` (`ktir-emulator/src/resident.rs`) so a diff joins on
    ///   (program, tensor id). The emulator's `seg` is ITS planned-segment index (a run of fused
    ///   nodes) while ours is the memory segment — the join key is (prog, tid), never the seg number.
    /// * `op{O}_prog{P}_seg{S}_t{T}.bin` + `.n` — the timeline copy, one file per write, so the
    ///   FIRST divergent op for a tensor is the first `op…` file that disagrees with the emulator's
    ///   trajectory for that tid.
    /// * `ops.txt` — one line per op: `op{O} prog{P} list-oi {label}`. `progs.txt` — the
    ///   fingerprint → program-index assignment.
    ///
    /// First-writer semantics match the emulator's dump law (only tensors the segment actually
    /// wrote), by CHANGE DETECTION on the host shadow rather than by an output list: a card launch
    /// group carries its program's arg→tensor mapping but no direction, and a byte-move is the same
    /// evidence the emulator's `PROBE6` change detection uses. A recolored slot whose bytes moved
    /// under an ALIASED tensor fires here too — the diff script must tolerate a card-only dump file
    /// (the emulator has no entry for that tid at that point), which is why every file is
    /// self-describing via `.n`.
    ///
    /// Elements are LE f32 converted from the device's SEN169 fp16 (2 B/elem) — the same
    /// `sen_to_f32` the optrace's stats use. RAW int32 tensors (the gather index table, in
    /// `raw_ids`) are dumped as i32→f32 with `.n = size/4` so the file stays comparable; the
    /// emulator never dumps those (host-bound sources), so they simply have no reference file.
    /// Bank ≥ 1 weights are skipped (not in their segment's region), and a placement past what
    /// was read back is a layout shock — each with one `skip.txt` line so the gap is visible
    /// rather than silent. Every segment is materialized to its full region before the D2H, so
    /// the intermediates the ops compute into are dumped exactly as they were when every shadow
    /// was host-mirrored; nothing reads back as a quiet 0 B.
    fn tensordump(&mut self, oi: usize, op: &OpProg<T>) -> Result<()> {
        let Some(dir) = Diag::get().tensordump.clone() else {
            return Ok(());
        };
        if self.dump.is_none() {
            let prog = dump_prog_index(&self.code.fp);
            let _ = std::fs::create_dir_all(&dir);
            // Append (never truncate): a run may build several sessions, and the registry line for
            // each is one row.
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("progs.txt"))
            {
                let _ = writeln!(f, "prog{prog} fp={}", self.code.fp);
            }
            self.dump = Some(TensorDump {
                prog,
                op: 0,
                snap: std::collections::HashMap::new(),
            });
        }
        let _ = self.launches().synchronize();
        // D2H every segment a placement can live in — `read_seg`'s own rule: this tool exists to
        // see the bytes the ops COMPUTE (the intermediates above all), which are device-only slots,
        // so every segment with a region materializes its shadow first. An aliased segment's
        // device region belongs to its owner — reading it back is still SOUND (a read never
        // writes), it just reflects the owner's bytes, which is exactly what this session's
        // launches compute against. And a failed read is an `Err`, never a quiet 0 B: a segment
        // that reads as nothing would hide every placement in it from the diff.
        let mut got = [0usize; NUM_SEGMENTS];
        for (i, g) in got.iter_mut().enumerate() {
            if self.seg_addr[i].is_none() {
                continue;
            }
            let seg = SegIdx::checked(i as i64).expect("< NUM_SEGMENTS");
            self.mirror_seg_shadow(seg)?;
            *g = self.d2h_seg_clamped(seg)?;
        }
        let dump = self.dump.as_mut().expect("just initialized");
        dump.op += 1;
        let (prog, opno) = (dump.prog, dump.op);
        {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("ops.txt"))
            {
                let _ = writeln!(f, "op{opno} prog{prog} list-oi={oi} {}", op.label());
            }
        }
        let mut skipped = String::new();
        for (id, p) in &self.places {
            if p.bank != 0 || p.size == 0 {
                continue; // a banked weight is not in its segment's region
            }
            let i = p.segment as usize;
            if i >= NUM_SEGMENTS || self.seg_addr[i].is_none() {
                continue;
            }
            // Only whole-tensor reads that the clamped D2H actually brought back: a placement past
            // what was read would read stale host bytes and masquerade as a write. Every segment
            // was materialized to its full region above, so a miss here is a layout shock in ANY
            // segment — and the skip is WRITTEN, never silent (the doc's own law).
            let avail = got[i] as u64;
            if avail == 0 || p.offset.get() + p.size > avail {
                skipped.push_str(&format!(
                    "op{opno} prog{prog} {id}: seg{} off {} size {} past the {} B read back\n",
                    p.segment,
                    p.offset.get(),
                    p.size,
                    avail
                ));
                continue;
            }
            // The loop above materialized every segment with a region, and `avail > 0` proves the
            // D2H brought its bytes back — a `DeviceOnly` slot here is a wiring bug, refused.
            let Some(host) = self.seg_host[i].host() else {
                bail!(
                    "tensordump: placement {id} names seg{i}, which is DEVICE-ONLY despite the \
                     materialize pass above — the shadow state and the dump loop disagree"
                );
            };
            let cur = &host[p.offset.get() as usize..][..p.size as usize];
            let moved = match dump.snap.get(id) {
                Some(prev) => prev.as_slice() != cur,
                None => cur.iter().any(|b| *b != 0),
            };
            if !moved {
                continue;
            }
            dump.snap.insert(*id, cur.to_vec());
            let raw = self.raw_ids.contains(id);
            let elems = if raw {
                p.size as usize / 4
            } else {
                p.size as usize / 2
            };
            let mut vals = Vec::with_capacity(elems);
            if raw {
                for c in cur.as_chunks::<4>().0 {
                    vals.push(i32::from_le_bytes(*c) as f32);
                }
            } else {
                for c in cur.as_chunks::<2>().0 {
                    vals.push(sen_convert::sen_to_f32(sen_convert::SenF16(
                        u16::from_le_bytes(*c),
                    )));
                }
            }
            let raw_bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            let stem = format!("prog{prog}_seg{}_t{id}", p.segment);
            let tl = format!("op{opno}_prog{prog}_seg{}_t{id}", p.segment);
            let _ = std::fs::write(dir.join(format!("{stem}.bin")), &raw_bytes);
            let _ = std::fs::write(dir.join(format!("{stem}.n")), format!("{elems}\n"));
            let _ = std::fs::write(dir.join(format!("{tl}.bin")), &raw_bytes);
            let _ = std::fs::write(dir.join(format!("{tl}.n")), format!("{elems}\n"));
        }
        if !skipped.is_empty() {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("skip.txt"))
            {
                let _ = write!(f, "{skipped}");
            }
        }
        Ok(())
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Predict
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// Attribute the harvested RB timings to the ops that launched them, and report on the same
    /// cadence `group_time` does. The completion thread records every CB's five device cycle
    /// counts as it completes (`flex_rs::rb_telemetry`); this drains them at a pick and at each
    /// forward's start, so a pipelined prefill's middle chunks, which no pick drains, are
    /// attributed too. Forwards are billed at a pick that leaves nothing owed ([`zip_whole`]),
    /// the one point where a lost entry cannot pass for the next forward's. Op compute
    /// entries (DMA crossings excluded by [`flex_rs::rb_telemetry::RbTiming::dma`]) sorted by
    /// submission id zip 1:1 against the oldest queued [`Timers::rb_seq`], which the launch loop
    /// filled in the same order. This is the attribution `group_time`/`prefix_time` pay ~11% of
    /// decode to estimate, read for free instead.
    fn rb_attribute(&mut self, retired: Option<RbForward>) {
        let key = self.card.telemetry_key();
        let mut entries = flex_rs::rb_telemetry::drain_source(key);
        let mut t = timers();
        t.rb_steps += 1;
        // The DMA crossings belong to no op — the preamble-H2D and logits-D2H — so they
        // accumulate wherever they arrive, attribution-free. Since #544 those two ride the
        // COMPUTE pipeline (they used to take the async ones), so `pipeline` alone no longer
        // routes them: a Compute entry carrying a direction is a crossing and goes to its
        // direction's total, exactly where it lived before the move.
        for e in &entries {
            match (e.pipeline, e.dma) {
                (flex_rs::scheduler::PipelineId::AsyncDmaI, _)
                | (
                    flex_rs::scheduler::PipelineId::Compute,
                    Some(flex_rs::dma::DmaDirection::HostToDevice),
                ) => t.rb_dmai.add_dmai(e.rb),
                (flex_rs::scheduler::PipelineId::AsyncDmaO, _)
                | (
                    flex_rs::scheduler::PipelineId::Compute,
                    Some(flex_rs::dma::DmaDirection::DeviceToHost),
                ) => t.rb_dmao.add_dmao(e.rb),
                (flex_rs::scheduler::PipelineId::Compute, None) => {}
            }
        }
        // PIN THE MAPPING ON-CARD: raw per-CB records for the first few forwards, verbatim. The
        // aggregates below blend forwards (prefill and decode CBs differ) and cannot decide the
        // slot-to-name mapping; these can — an H2D CB lights the dmai slots, a D2H the dmao
        // slots, a compute CB the rest, and only same-domain slot pairs difference to durations.
        // The compute-pipeline DMA crossings print here too (a Compute line in this print IS one
        // — no op entry reaches it), so their own slot mapping gets pinned the same way.
        if t.rb_steps <= 3 {
            for e in entries.iter().filter(|e| {
                !matches!(e.pipeline, flex_rs::scheduler::PipelineId::Compute) || e.dma.is_some()
            }) {
                eprintln!(
                    "[sdsc-rbtime] fwd {} {:?} id {} slots {:?} power {}",
                    t.rb_steps,
                    e.pipeline,
                    e.id,
                    e.rb.timestamps(),
                    e.rb.power()
                );
            }
        }
        // The inter-step device-idle gap's raw material, one line EVERY forward (the raw
        // per-CB probe above stops at three): each class's device-clock window. The
        // post-processor differences fwd N's `last` into fwd N+1's `first` — wrap-exact at
        // any real step gap, the counter is free-running u32 — and decomposes the window by
        // class: last compute end → D2H span → host tail → H2D span → first compute start.
        // Classes mirror the routing above: crossings by direction on whichever pipeline
        // carried them, non-crossing async/fill CBs as `other`, op CBs as `compute`.
        {
            use flex_rs::dma::DmaDirection;
            use flex_rs::scheduler::PipelineId;
            let compute = rb_class_window(&entries, |e| {
                matches!(e.pipeline, PipelineId::Compute) && e.dma.is_none()
            });
            let h2d = rb_class_window(&entries, |e| e.dma == Some(DmaDirection::HostToDevice));
            let d2h = rb_class_window(&entries, |e| e.dma == Some(DmaDirection::DeviceToHost));
            let other = rb_class_window(&entries, |e| {
                e.dma.is_none() && !matches!(e.pipeline, PipelineId::Compute)
            });
            let all = rb_class_window(&entries, |_| true);
            let fmt = |w: &Option<RbClassWindow>| match w {
                Some(w) => format!("[{},{},{}]", w.first, w.last, w.n),
                None => "-".to_string(),
            };
            eprintln!(
                "[sdsc-rbgap] fwd {} all{} compute{} h2d{} d2h{} other{}",
                t.rb_steps,
                fmt(&all),
                fmt(&compute),
                fmt(&h2d),
                fmt(&d2h),
                fmt(&other)
            );
        }
        // ⭐ ONE FORWARD'S DEVICE TIME BY CB KIND — one line per forward, every forward: the span
        // from the first compute CB's start to the last's end, the summed compute EXEC, and the
        // gaps (span − exec: waits, sends, idle). A replayed forward records no launch sequence,
        // so this is the replay path's one decomposition; a decode step of a sharded world reads
        // its collectives' cost straight off it.
        {
            let ops: Vec<&flex_rs::rb_telemetry::RbTiming> = entries
                .iter()
                .filter(|e| {
                    matches!(e.pipeline, flex_rs::scheduler::PipelineId::Compute) && e.dma.is_none()
                })
                .collect();
            let exec: u64 = ops.iter().map(|e| u64::from(e.rb.exec_cmpt_cycles())).sum();
            let busy = ops.iter().filter(|e| e.rb.exec_cmpt_cycles() > 0).count();
            let start = ops
                .iter()
                .map(|e| e.rb.timestamps()[0])
                .filter(|&t| t != 0)
                .min();
            let end = ops.iter().map(|e| e.rb.timestamps()[4]).max();
            if let (Some(a), Some(b)) = (start, end) {
                let span = u64::from(b.wrapping_sub(a));
                // The top exec-time CBs, by their place in the forward: which CB of the step the
                // time is in (the sends, waits and consumes sit at fixed places in a replayed
                // step, the same every forward).
                let mut by_place: Vec<(u32, usize)> = ops
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (e.rb.exec_cmpt_cycles(), i))
                    .collect();
                by_place.sort_unstable_by(|x, y| y.cmp(x));
                let top: Vec<String> = by_place
                    .iter()
                    .take(6)
                    .map(|(c, i)| format!("{i}:{c}"))
                    .collect();
                // Where the gaps sit: the largest waits between one CB's end and the next's start.
                let mut gaps: Vec<(u32, usize)> = ops
                    .windows(2)
                    .enumerate()
                    .map(|(i, w)| {
                        (
                            w[1].rb.timestamps()[2].wrapping_sub(w[0].rb.timestamps()[4]),
                            i + 1,
                        )
                    })
                    .filter(|(g, _)| *g < 1 << 31)
                    .collect();
                gaps.sort_unstable_by(|x, y| y.cmp(x));
                let gtop: Vec<String> = gaps
                    .iter()
                    .take(6)
                    .map(|(g, i)| format!("{i}:{g}"))
                    .collect();
                eprintln!(
                    "[sdsc-rbkind] fwd {} cbs {} (exec>0 {busy}) span {span} exec {exec} gap {} \
                     cycles  top-exec {} top-gap {}",
                    t.rb_steps,
                    ops.len(),
                    span.saturating_sub(exec),
                    top.join(" "),
                    gtop.join(" ")
                );
            }
        }
        // The op entries: compute CBs that are not DMA crossings. A crossing kept here would
        // both break the 1:1 zip below and bill the preamble/readback to whichever op it
        // happened to sort next to.
        entries.retain(|e| {
            matches!(e.pipeline, flex_rs::scheduler::PipelineId::Compute) && e.dma.is_none()
        });
        // ⭐ EVERY WHOLE FORWARD, OLDEST FIRST ([`zip_whole`]). LOUD, NOT SILENT on a loss: per-op
        // attribution would be WRONG, not merely missing, so it is skipped; the DMA totals above
        // stay honest either way.
        let whole = {
            let last_opened = RbForward(t.rb_launched.get(&key).copied().unwrap_or(0));
            match zip_whole(
                t.rb_seq.entry(key).or_default(),
                entries,
                |e| e.id,
                retired,
                last_opened,
            ) {
                Ok(whole) => whole,
                Err(loss) => {
                    eprintln!(
                        "[sdsc-rbtime] sequence mismatch: {loss:?} — per-op attribution SKIPPED \
                         for the forwards it reaches"
                    );
                    return;
                }
            }
        };
        let mut new_cbs = 0u64;
        for (done, seq) in whole {
            t.rb_forwards += 1;
            let zipped: Vec<_> = done.iter().zip(seq).collect();
            if t.rb_forwards <= 3 {
                let n = zipped.len();
                for (i, (e, launch)) in zipped
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i < 20 || *i + 8 >= n)
                {
                    let at = match launch {
                        Some(((rung, oi), label)) => format!("op ({rung},{oi})  {label}"),
                        None => "collective send/wait".to_string(),
                    };
                    eprintln!(
                        "[sdsc-rbtime] fwd {} rec {i} id {} slots {:?} power {}  {at}",
                        t.rb_forwards,
                        e.id,
                        e.rb.timestamps(),
                        e.rb.power(),
                    );
                }
            }
            // A collective's send or wait is no op's: its CB kept the zip aligned and is billed
            // nowhere.
            for (e, ((rung, oi), label)) in zipped
                .into_iter()
                .filter_map(|(e, launch)| launch.map(|l| (e, l)))
            {
                let acc = t.rb_cycles.entry((rung, oi)).or_default();
                acc.cycles.add_compute(e.rb);
                new_cbs += 1;
                if acc.label.is_empty() {
                    acc.label = label;
                }
            }
        }
        t.rb_cbs += new_cbs;
        // Same cadence as `group_time`'s report: rare enough not to distort, often enough that a
        // long run does not have to end first. Watermarked rather than `is_multiple_of` because
        // the cumulative count jumps a whole forward at a time.
        if t.rb_cbs - t.rb_reported >= 20_000 {
            t.rb_reported = t.rb_cbs;
            report_rb_time(&t);
        }
    }

    /// ⭐ THE QUIET PATH'S OWN STEP DECOMPOSITION — the pipelined step's RB
    /// records read WITHOUT leaving the quiet path. The Diag family's
    /// attribution ([`Self::rb_attribute`]) costs the walk ([`Diag::is_quiet`]
    /// sends every knob there), so the numbers this path's step needs — the
    /// device span, the compute engine's Σ exec, and the span's non-exec
    /// residue, with the largest inter-CB waits named — were unreadable on
    /// the very path being measured. This arm prints them under
    /// `RUST_LOG=debug` (the level the replay's own liveness line already
    /// runs under — proven quiet), one line per pick's collect, from the
    /// same door `rb_attribute` drains. Print-only, never a decision — the
    /// instrument family's law; the Diag arm keeps precedence when both
    /// would fire, so the source drains exactly once.
    fn rb_step_report(&mut self) {
        use flex_rs::control_block_wire::CYCLES_PER_USEC;
        use flex_rs::dma::DmaDirection;
        use flex_rs::scheduler::PipelineId;
        let ms = |cycles: u64| cycles as f64 / CYCLES_PER_USEC as f64 / 1000.0;
        let entries = flex_rs::rb_telemetry::drain_source(self.card.telemetry_key());
        timers().rb_steps += 1;
        // The step's compute CBs in pickup order (execution order on a FIFO
        // queue), and the crossings by direction — the same classes
        // `rb_attribute` routes.
        let mut ops: Vec<&flex_rs::rb_telemetry::RbTiming> = entries
            .iter()
            .filter(|e| matches!(e.pipeline, PipelineId::Compute) && e.dma.is_none())
            .collect();
        ops.sort_unstable_by_key(|e| e.rb.timestamps()[2]);
        let h2d = rb_class_window(&entries, |e| e.dma == Some(DmaDirection::HostToDevice));
        let d2h = rb_class_window(&entries, |e| e.dma == Some(DmaDirection::DeviceToHost));
        if let (Some(start), Some(end)) = (
            ops.iter()
                .map(|e| e.rb.timestamps()[0])
                .filter(|&t| t != 0)
                .min(),
            ops.iter().map(|e| e.rb.timestamps()[4]).max(),
        ) {
            let span = u64::from(end.wrapping_sub(start));
            let exec: u64 = ops.iter().map(|e| u64::from(e.rb.exec_cmpt_cycles())).sum();
            // The fat CB: exec is a sum, and one fat CB (a sampler, an attention
            // over two pages) is a different finding than every CB uniformly
            // slower — the position states which.
            let (exec_max, exec_at) = ops
                .iter()
                .enumerate()
                .map(|(i, e)| (e.rb.exec_cmpt_cycles(), i))
                .max_by_key(|(c, _)| *c)
                .unwrap_or((0, 0));
            // The BOUNDARY: this window's first pickup to the PREVIOUS window's
            // last writeback — the card's inter-step segment (the step tail's
            // crossings, the host's submit, a sharded world's gates). The
            // counter wraps every ~4.2 s, so the difference is wrapping and a
            // boundary past half-range is wrap noise, not time.
            let boundary = {
                let key = self.card.telemetry_key();
                let prior = timers().rb_last_end.get(&key).copied();
                timers().rb_last_end.insert(key, end);
                prior
                    .filter(|p| p != &end)
                    .map(|p| u64::from(start.wrapping_sub(p)))
                    .filter(|b| *b < 1 << 31)
            };
            // The inter-CB waits: one CB's writeback to the next's pickup.
            // A few large ones are starvation (the window, the response
            // latency); many small ones are a per-CB transport cost.
            let mut gaps: Vec<(u32, usize)> = ops
                .windows(2)
                .enumerate()
                .map(|(i, w)| {
                    (
                        w[1].rb.timestamps()[2].wrapping_sub(w[0].rb.timestamps()[4]),
                        i + 1,
                    )
                })
                .filter(|(g, _)| *g < 1 << 31)
                .collect();
            gaps.sort_unstable_by(|x, y| y.cmp(x));
            let (gap_max, gap_at) = gaps.first().copied().unwrap_or((0, 0));
            let gap_big = gaps
                .iter()
                .filter(|(g, _)| u64::from(*g) > CYCLES_PER_USEC * 50)
                .count();
            // The gap's own split, and the record classes it can belong to. LATE:
            // the queue freed before the next record's dmai began — arrival
            // starvation, the R5's serial message service (the firmware's side
            // of the ring). LEAD: each record's own dmai→pickup setup. THIN:
            // records whose exec is under 20 µs — the collective legs (fills,
            // DMOs, window pairs), which the telemetry does not flag and which
            // ride the compute queue as plain records. The gap mass belonging
            // to THIN EXEC is OURS to remove (the async DMA ride exists —
            // `DmaRide` is a wire door, and a gate-held landing's ordering
            // never needed the compute queue); the gap mass belonging to LATE
            // is the firmware's floor. Records with no dmai timestamp (ts[0]
            // == 0) are excluded from both sums — a zero minus a live counter
            // is wrap noise, not time.
            let late: u64 = ops
                .windows(2)
                .filter(|w| w[1].rb.timestamps()[0] != 0)
                .map(|w| u64::from(w[1].rb.timestamps()[0].wrapping_sub(w[0].rb.timestamps()[4])))
                .filter(|&g| g < 1 << 31)
                .sum();
            let lead: u64 = ops
                .iter()
                .filter(|e| e.rb.timestamps()[0] != 0)
                .map(|e| u64::from(e.rb.timestamps()[2].wrapping_sub(e.rb.timestamps()[0])))
                .filter(|&l| l < 1 << 31)
                .sum();
            let (thin_n, thin_exec): (usize, u64) = ops
                .iter()
                .filter(|e| u64::from(e.rb.exec_cmpt_cycles()) < CYCLES_PER_USEC * 20)
                .map(|e| (1, u64::from(e.rb.exec_cmpt_cycles())))
                .fold((0, 0), |(n, s), (a, b)| (n + a, s + b));
            let window = |w: &Option<RbClassWindow>| match w {
                Some(w) => format!(
                    "{} ({:.2} ms)",
                    w.n,
                    ms(u64::from(w.last.wrapping_sub(w.first)))
                ),
                None => "-".to_string(),
            };
            let boundary = match boundary {
                Some(b) => format!("{:.2} ms", ms(b)),
                None => "-".to_string(),
            };
            debug!(
                "[sdsc-rbstep] fwd {} key {}: {} cb exec {:.2} ms span {:.2} ms gap {:.2} ms \
                 (max {:.3} ms at #{}, {} wait(s) > 50us) top-cb {:.3} ms at #{} | late {:.2} ms \
                 lead {:.2} ms | thin {} ({:.2} ms exec) | boundary {} | h2d {} | d2h {}",
                timers().rb_steps,
                self.card.telemetry_key(),
                ops.len(),
                ms(exec),
                ms(span),
                ms(span.saturating_sub(exec)),
                ms(u64::from(gap_max)),
                gap_at,
                gap_big,
                ms(u64::from(exec_max)),
                exec_at,
                ms(late),
                ms(lead),
                thin_n,
                ms(thin_exec),
                boundary,
                window(&h2d),
                window(&d2h),
            );
        }
    }

    /// The FORWARD HALF of a step ([`Self::submit_step`]'s body): the prepared/source gates, the
    /// RB window reset, the activation refill, and the replay-or-launch decision — the refill
    /// law, the replay gate and the launch are ONE behavior every step rides, never a copy.
    /// `suffix` is [`SuffixLaunch::Skipped`] only for a forward whose pick nobody reads.
    ///
    /// Returns the forward's landing beside its timers: the latch its last submission armed
    /// ([`Self::launch_forward`]), which fires when the card has retired the forward.
    fn forward_half(
        &mut self,
        step: &StagedStep<'_, 'a, T>,
        card: &mut SlotCard<T>,
        seq_pos: SeqPos,
        form: StepForm,
        d: &Diag,
    ) -> Result<(ForwardHalf, ForwardLatch)> {
        if !self.prepared {
            bail!("submit_step before prepare");
        }
        self.require_sources_filled(step)?;

        // RB timing: open this forward's launch sequence behind every forward still owed its
        // CBs. With a forward still on the card (a pipelined prefill's previous chunk), what the
        // ring holds is that forward's, so it is attributed, not dropped. With none, what is left
        // in the ring is pre-forward history (prepare's weight uploads belong to no op).
        if d.rb_time {
            let key = self.card.telemetry_key();
            let owed = timers()
                .rb_seq
                .get(&key)
                .is_some_and(|z| !z.queue.is_empty());
            if owed {
                // Later CBs may still be in flight here, so no forward is proven retired.
                self.rb_attribute(None);
            } else {
                let _ = flex_rs::rb_telemetry::drain_source(key);
                timers().rb_seq.entry(key).or_default().pending.clear();
            }
            let mut t = timers();
            let n = t.rb_launched.entry(key).or_default();
            *n += 1;
            let forward = RbForward(*n);
            t.rb_seq.entry(key).or_default().queue.push_back(QueuedSeq {
                forward,
                seq: RbSeq::new(),
            });
        }

        // The launch stream is the CARD'S, persistent for the process: the scheduler retires each
        // op's fence from its per-stream deque the moment that fence resolves
        // (SchedulerState::retire_fence), so nothing per-forward accumulates on it. Nothing here
        // waits on the forward before this one — it may still be on the card, this session's or
        // another's; the step stage's quiet point, taken before the step was packed, is the one
        // wait its sends ask for.
        let t_stream0 = Instant::now();
        let t0 = t_stream0;
        let (h2d_note, h2d_bytes) = self.refill_activations(step, card, d)?;
        let t0b = Instant::now();
        // ⛔ A SHARDED RANK NEVER DRAINS MID-SUBMIT. Its forward's collectives wait on every peer's
        // sends, and a peer submits only after this rank returns: a drain here waits on a send that
        // cannot have been issued yet, and the stream times out (measured: 280 s, every phase-timed
        // tp/2 prefill). The phase split of a sharded step is the finish side's alone.
        let sharded = <T as ktir_superdsc::collective::World>::SHARDED;
        if d.phase_time && !sharded {
            let _ = self.launches().synchronize();
        }
        let t1 = Instant::now();

        // ⭐ A DECODE STEP PLAYS ITS BODY'S IMAGE (canvas copy + patches + ONE doorbell); a chunk
        // walks ([`StepForm`]). `try_replay_forward` hands a decode step back to the walk only
        // while a Diag instrument reads walk state.
        let replayed = match form {
            StepForm::Decode => self.try_replay_forward(seq_pos)?,
            StepForm::Chunk(_) => None,
        };
        let landed = match replayed {
            Some(landed) => landed,
            None => self.launch_forward(seq_pos, form.suffix())?,
        };

        if d.phase_time && !sharded {
            let _ = self.launches().synchronize();
        }
        let t2 = Instant::now();
        Ok((
            ForwardHalf {
                t_stream0,
                t0,
                t0b,
                t1,
                t2,
                h2d_note,
                h2d_bytes,
            },
            landed,
        ))
    }

    /// The `[sdsc-phase]` block of one submitted forward (`SCRATCHY_SDSC_PHASE_TIME`): the
    /// refill's enqueue and, on a one-card world, the drains `forward_half` takes around the
    /// launch — so `compute` is the forward's own device time there. A sharded world drains
    /// nothing mid-submit, so its `compute` is the host's submit time alone. The rbgap and
    /// phase harnesses grep these lines.
    fn print_forward_phase(half: &ForwardHalf, n_new: i64) {
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        let ForwardHalf {
            t_stream0,
            t0,
            t0b,
            t1,
            t2,
            h2d_note,
            h2d_bytes,
        } = half;
        eprintln!(
            "[sdsc-phase] preamble_h2d={:.2}  compute={:.2}  submit_total={:.2} ms  (n_new={})\n\
             [sdsc-phase]   h2d: {}KB over{} | enqueue={:.2} sync={:.2}",
            ms(*t0, *t1),
            ms(*t1, *t2),
            ms(*t_stream0, *t2),
            n_new,
            h2d_bytes >> 10,
            if h2d_note.is_empty() {
                " (nothing)".to_string()
            } else {
                h2d_note.clone()
            },
            ms(*t0, *t0b),
            ms(*t0b, *t1),
        );
    }

    /// The FLEX-LEAK PROBE (one-shot, `SCRATCHY_SDSC_RESET_PROBE`): after the N-th submitted
    /// forward, tear the whole runtime down — its streams, the card's launch stream among them.
    /// This BREAKS the card (no re-prepare) — measure, then stop the serve.
    fn leak_probe(&mut self, d: &Diag) {
        if let Some(n) = d.reset_probe {
            let mut t = timers();
            t.forwards += 1;
            if t.forwards == n {
                let before = vmrss_kb();
                let _ = self.card.reset();
                let after = vmrss_kb();
                eprintln!(
                    "[sdsc-leak-probe] fwd={n} VmRSS {before} -> {after} kB (freed {} kB)",
                    before - after
                );
            }
        }
    }

    /// ⭐ PARK ON ONE LATCH OF THIS CARD'S LAUNCH STREAM — the one wait every fence here takes
    /// (a read's landing, a peer's forward). `wait` parks on the latch with the stream's death as
    /// its escape ([`ReadSignal::wait_or`]). A latch that never fired because the stream died
    /// underneath it surfaces the stream's deferred error through the synchronize (which does not
    /// wait a dead stream, it rethrows); if that returns anyway, what the latch guarded never
    /// happened, and nothing may be handed back as if it had.
    pub(crate) fn park_on_latch(
        &self,
        wait: impl FnOnce(&dyn Fn() -> bool) -> bool,
        what: impl std::fmt::Display,
    ) -> Result<()> {
        let dead = || self.launches().is_dead();
        if wait(&dead) {
            return Ok(());
        }
        self.launches()
            .synchronize()
            .map_err(|e| anyhow!("{what}: sync: {e}"))?;
        bail!("{what}: the stream died before it landed");
    }

    /// ⭐ A PEER RANK'S HALF OF A PICK'S COLLECT — what a sharded step's non-lead card does when
    /// the lead's stick read lands: wait its own `forward` of that step out, and nothing else.
    /// Its stream may hold the step the pipelined loop already submitted behind
    /// this one, so a whole-stream synchronize here would fence that step too and serialize the
    /// pipeline; the forward's own latch waits this step and nothing behind it.
    ///
    /// Why the forward and not only the shadow: a forward submitted after the collect starts its
    /// first collective in the receive window's cut, and a forward that ends on the cut the next
    /// one starts on would otherwise let a fast rank's first send of the next forward land in a
    /// slow peer's cut while that peer still consumes this forward's last collective there. Every
    /// card retiring the forward at the collect closes that boundary whatever the cuts. It costs
    /// nothing in the pipelined cadence: the peers' collectives tie them to the lead, so the
    /// forward retires on every card with the lead's read, and the step queued behind it keeps
    /// running through the wait.
    pub fn settle_peer_pick(&mut self, forward: &ForwardLatch) -> Result<()> {
        self.park_on_latch(
            |dead| forward.wait_or(dead),
            "the forward of a pick on a peer card",
        )?;
        // A peer's RB records — whatever of its steps has completed (`[sdsc-rbkind]`). The forward
        // waited for has landed, and every one before it.
        if Diag::get().rb_time {
            self.rb_attribute(match forward {
                ForwardLatch::Queued { rb, .. } => Some(*rb),
                ForwardLatch::Nothing => None,
            });
        }
        Ok(())
    }

    /// ⭐ THE PIPELINED STEP'S SUBMIT HALF — EVERY STEP'S: a decode step, every chunk of a prompt,
    /// a wave of tails. One forward with NO trailing drain: the refill, the forward's launches on
    /// the card's one launch stream ([`Self::launches`]), and the host returns. Nothing here waits
    /// on the card — not on this session's previous step, not on another session's: the stream's
    /// order is the device's, so a step submitted behind another runs behind it. The one host wait
    /// on the whole path is a pick's read ([`Self::finish_deferred_read_with`]), taken where the
    /// token is needed; the step stage's quiet point ([`crate::step_stage::StepStage::quiet`]),
    /// taken before the step was packed, waits a slot's H2Ds, never a forward.
    ///
    /// `step` is the step's packed inputs — the ONLY bytes this submit sends: the runs this card
    /// plays (every run seated on every card, and the runs seated on its own rank), each
    /// straight out of the world's slot by this card's pin of it. `card` is this card's hold on
    /// that slot — its rank, whose pin the sends lend, and its latch, recorded the moment each
    /// send is enqueued, so the slot is rewritten only after the card has read it. A source this
    /// step leaves alone keeps what the device holds, and the step must say who wrote it
    /// ([`Self::filler_of`]): a stick a stable seating handed to the card stays the card's until
    /// a step binds it again, here.
    ///
    /// `form` is the caller's ([`StepForm`]): a decode step, which picks and plays its body's
    /// image, or a chunk, walked, whose suffix is [`SuffixLaunch::Launched`] when somebody will
    /// read its pick and [`SuffixLaunch::Skipped`] when nobody does. It is the only step door:
    /// the forward's whole body is `forward_half` (the refill, the doorbells, the accounting).
    ///
    /// Returns the forward's [`ForwardLatch`]: its latch fires when the card has retired this
    /// forward, so the caller can arm the card's step queue with it, ask whether the card still
    /// owes it work, and retire it on every card at a pick's collect
    /// ([`Self::settle_peer_pick`]).
    ///
    /// The Diag instruments that report per forward report here, after the submit: the phase
    /// line and the submit/prefix/RB timer reports (`SCRATCHY_SDSC_PHASE_TIME`), and the leak
    /// probe (`SCRATCHY_SDSC_RESET_PROBE`). RB attribution rides the pick's collect
    /// ([`Self::finish_deferred_read_with`]), where the forward's records have landed.
    pub(crate) fn submit_step(
        &mut self,
        step: StagedStep<'_, 'a, T>,
        card: &mut SlotCard<T>,
        n_new: NewTokens,
        seq_pos: SeqPos,
        form: StepForm,
    ) -> Result<ForwardLatch> {
        let d = Diag::get();
        self.take_step_binds(&step);
        let (half, landed) = self.forward_half(&step, card, seq_pos, form, d)?;
        if d.phase_time {
            Self::print_forward_phase(&half, n_new.0);
            report_phase_timers((half.t2 - half.t1).as_secs_f64() * 1e3);
        }
        self.leak_probe(d);
        Ok(landed)
    }

    /// ⭐ WHAT A STEP'S BINDS TELL THE SESSION — the two facts the session keeps past the step,
    /// read off the step that carries them: a stick this step binds is the
    /// host's again (it leaves [`Self::card_owned`]), and each bound id's encoding is the one the
    /// tensordump decodes it by ([`Self::raw_ids`]).
    fn take_step_binds<S>(&mut self, step: &StepView<'_, T, S>) {
        for r in step.runs_for(self.tp_identity()) {
            self.card_owned.remove(&r.id);
            if r.raw {
                self.raw_ids.insert(r.id);
            } else {
                self.raw_ids.remove(&r.id);
            }
        }
    }

    /// ⭐ SEND THIS STEP'S INPUTS — every run this card plays, straight out of the world's step
    /// slot, each to its own placement. Weights (seg1) and KV (seg2) stay RESIDENT — never
    /// re-uploaded, which is the whole perf point — and a source this step does not bind keeps
    /// what the device holds. Every send is pre-mapped: its bytes are lent with their iova by
    /// this card's pin of the slot ([`StagedStep::lend`]), so the card DMAs them where they lie.
    ///
    /// `card` takes the latch of this card's LAST send: the stream retires its transfers in order,
    /// so that one firing is every send of this card out of the slot having executed — the slot's
    /// quiet point ([`crate::step_stage::StepStage::quiet`]). The sends ahead of it carry no latch
    /// of their own ([`Stream::h2d_on_compute`]). Each piece is one chunk of its region (a
    /// [`ChunkWindow`], cut by [`DevAddr::clip`]) and the door lends the slot's bytes at its
    /// extent, so no pairing is left to refuse: an enqueue fails only on a dead stream (the
    /// scheduler reports every later failure through the op's completion), and a dead stream is
    /// the quiet point's escape.
    fn refill_activations(
        &mut self,
        step: &StagedStep<'_, 'a, T>,
        card: &mut SlotCard<T>,
        d: &Diag,
    ) -> Result<(String, u64)> {
        // ⛔ A WHOLE-SEGMENT H2D IS THE O(cap) DECODE CLIFF. seg3 is 8425 KB and a bs=8 decode step
        // writes a small fraction of it, so nearly every byte uploaded is unchanged — a flat
        // ~1.5 ms no amount of shrinking the mask could reach, because the transfer is sized by the
        // SEGMENT and not by the content. Each bind goes out in its own FLIT FOOTPRINT
        // ([`flit_run`], the pack's run), and runs that sit end to end on BOTH sides — in the
        // placement and in the slot — go out as one send.
        //
        // NEVER H2D a BORROWED segment: its device region belongs to another session, so a send
        // into it would overwrite the owner's live data (for seg2 that is the whole KV cache).
        //
        // The runs arrive in the order they land on the card — the pack's layout
        // ([`crate::step_stage::StepPack::pack`], the only maker of a step's view) — so runs that
        // touch on the card are neighbours here.
        let me = self.tp_identity();
        let aliased = &self.seg_aliased;
        let sent_runs = || step.runs_for(me).filter(|r| !aliased[r.seg.get()]);
        if d.phase_time {
            for r in sent_runs() {
                eprintln!(
                    "[sdsc-bind] '{}' -> seg{} off={} slot={} inputsize={:.3} MB",
                    r.id,
                    r.seg.get(),
                    r.at.get(),
                    r.from,
                    r.len as f64 / 1048576.0
                );
            }
        }
        let mut sent = [0u64; NUM_SEGMENTS];
        let mut sends = 0usize;
        // ON THE COMPUTE PIPELINE (#544): the preamble is the FIRST op of every step with the
        // step's COMPUTE ops right behind it. Riding ASYNC_DMAI made the compute submission
        // HOST-BLOCK on the preamble's fence (its switch barrier drained the DMAI deque), and made
        // the preamble itself block on the PREVIOUS step's readback (its own barrier drained the
        // DMAO deque). On COMPUTE the junction isn't a switch at all, the remaining cross-step
        // barrier drains deques that hold nothing, and the queue's own FIFO orders the preamble CB
        // ahead of the step's compute CBs — the whole step submits with no host-side waits.
        let stream = self.card.launches();
        // The piece enqueued once the next is known: the last one is the one that lands.
        let mut ahead = None;
        let mut runs = sent_runs().peekable();
        while let Some(first) = runs.next() {
            let (i, lo, from) = (first.seg.get(), first.at.get(), first.from);
            let mut hi = lo + first.len;
            while let Some(next) = runs.next_if(|next| {
                next.seg.get() == i && next.at.get() == hi && next.from == from + (hi - lo) as usize
            }) {
                hi += next.len;
            }
            let addr = self.seg_addr[i]
                .as_ref()
                .ok_or_else(|| anyhow!("preamble: seg{i} has no region"))?;
            // ⭐ CHUNK-CLIPPED ([`DevAddr::clip`], cut once per span by [`ClipWindows`]): no run
            // ever crosses a chunk boundary on the wire.
            for (piece, win) in self.clips.clip(addr, lo..hi) {
                let at = from + (piece.start - lo) as usize;
                if let Some((i, at, win)) = ahead.replace((i, at, win.clone())) {
                    stream
                        .h2d_on_compute(&win, |len| step.lend(card, at, len))
                        .map_err(|e| anyhow!("preamble H2D seg{i} window: {e}"))?;
                }
                sends += 1;
            }
            sent[i] += hi - lo;
        }
        if let Some((i, at, win)) = ahead {
            card.record(
                stream
                    .h2d_on_compute_signaled(&win, |len| step.lend(card, at, len))
                    .map_err(|e| anyhow!("preamble H2D seg{i} window: {e}"))?,
            );
        }
        let mut note = String::new();
        if d.phase_time {
            for (i, s) in sent.iter().enumerate().filter(|(_, s)| **s > 0) {
                note.push_str(&format!(" seg{i}={}KB", s >> 10));
            }
            note.push_str(&format!(" sends={sends}"));
        }
        Ok((note, sent.iter().sum()))
    }

    /// The forward itself: prefix → body×iters → suffix (rolled), or the single body — the rows
    /// [`Self::forward_rows`] states, launched in order. `suffix` is [`SuffixLaunch::Skipped`]
    /// only for a forward whose pick nobody reads.
    ///
    /// ⭐ THE FORWARD'S LANDING rides its LAST row: that list's last submission arms the latch, so
    /// it fires once the card has retired the whole forward (the stream is in order). A forward
    /// whose rows are all empty put nothing on the card, and its landing says so
    /// ([`ForwardLatch::Nothing`]) — nothing of it is in flight, so it has landed.
    fn launch_forward(&mut self, seq_pos: SeqPos, suffix: SuffixLaunch) -> Result<ForwardLatch> {
        // ⭐ THE SAME DOOR THE HOST ASKS THROUGH — [`Executor::step_body`], from the same write
        // slot. One call site here and one on the host, both taking `seq_pos` and nothing else, so
        // the body the host staged for IS the body launched.
        let sel = self.step_body(seq_pos)?.sel;
        let rows = self.forward_rows(sel, suffix);
        let Some((&(last, last_where), lead)) = rows.split_last() else {
            return Ok(ForwardLatch::Nothing);
        };
        for &(ls, where_) in lead {
            self.launch_list(ls, where_, None)?;
        }
        let landing = ReadSignal::new();
        self.launch_list(last, last_where, Some(&landing))?;
        Ok(ForwardLatch::Queued {
            landing,
            rb: self.rb_forward_now(),
        })
    }

    /// The place of the last forward this card opened under RB_TIME ([`RbForward`]); the default
    /// with RB_TIME unset, which takes no lock.
    fn rb_forward_now(&self) -> RbForward {
        if !Diag::get().rb_time {
            return RbForward::default();
        }
        RbForward(
            timers()
                .rb_launched
                .get(&self.card.telemetry_key())
                .copied()
                .unwrap_or(0),
        )
    }

    /// ⭐ ONE FORWARD'S LAUNCH ROWS, IN ORDER — the one statement of what a forward launches, read
    /// by the walk ([`Self::launch_forward`]) and by the replay image's derivation
    /// ([`Self::derive_step_image`]), so the image is the walk's own sequence by construction.
    /// Each row is a list and where it lands; a list with no ops launches nothing and is no row.
    fn forward_rows(&self, sel: BodySel, suffix: SuffixLaunch) -> Vec<(ListSel, LaunchWhere)> {
        let zero = [0u64; NUM_SEGMENTS];
        let row = |byte_off, weight_bank, kv_bank| LaunchWhere {
            byte_off,
            weight_bank,
            kv_bank,
            // One request — the count a packed prefill launch states is a later law's; every
            // launch today serves one, and the span law is inert at one.
            requests: fold_plan::Requests::default(),
        };
        let mut rows: Vec<(ListSel, LaunchWhere)> = Vec::new();
        match self.lists.rolled.as_ref() {
            Some(r) => {
                rows.push((
                    ListSel::Prefix,
                    row(zero, r.prefix_weight_bank, KvBank::BASE),
                ));
                // sk_bucket ladder: `sel` is this step's body rung, picked by its KV length
                // (valid_len = seq_pos+1 — positions [0..seq_pos] are filled, including the token
                // just written to KV before attention). The same rung serves every layer this
                // step; only the swept extents differ, and the resident KV is shared.
                //
                // ⭐⭐ THE LAUNCH TABLE IS THE WHOLE PER-LAYER ARITHMETIC. One row per layer, in
                // true layer order, each naming its body's CLASS, its weight shift and its own KV
                // region — no `v·stride`, no `v / layers_per_bank`, no class base to add. The bake
                // PROVED every row against the placements that were baked (see the launch-table
                // guard in `lower_subtile_tape_to_ktir`), so this cannot disagree with the layout:
                // it reads the table the layout was checked against.
                //
                // A class-split model runs its bodies OUT of tape order here — the table is TRUE
                // ORDER (sorted by absolute layer id), which a single-class roll degenerates to
                // `[(0,0), (0,1), …]`: the sequence the `for v in 0..iters` loop used to run.
                for l in r.launches.iter() {
                    let mut off = zero;
                    off[SEG_WEIGHT.get()] = l.w_off;
                    rows.push((
                        self.list_sel_for(sel, l.body as usize),
                        row(off, l.w_bank as usize, l.kv_bank),
                    ));
                }
                // NO HOST ROUTING: the loop-carried residual + the body→suffix seam thread
                // IN-PLACE via emitter placement aliasing (hidden_out/suffix_in aliased onto
                // hidden_in's resident buffer). No D2H/memcpy/H2D — the residual lives on-device
                // across iterations.
                //
                // ⭐ A FORWARD WHOSE PICK NOBODY READS STOPS AT THE BODIES. The suffix (final norm
                // → lm-head → the minted sampler) only READS the residual the last layer left in
                // that shared buffer and writes the suffix's own tensors, which only the pick's
                // read consumes: the KV every later chunk attends was written by the bodies above.
                // MEASURED (granite-2b fp16, RB_TIME): 2.73 ms per prompt chunk at 512 rows, 2.11
                // at 256, run on every chunk though only the last chunk's pick is ever read — 53 ms
                // of a ~10k prompt's 20 chunks.
                if suffix == SuffixLaunch::Launched {
                    rows.push((
                        ListSel::Suffix,
                        row(zero, r.suffix_weight_bank, KvBank::BASE),
                    ));
                }
            }
            // UNROLLED: one body over the whole model (class 0 — an unrolled bundle has no class
            // split), and an unrolled bundle has no layer boundary to bank on — its weights are
            // one region by construction (`bank_weight_segment` refuses to bank without layer
            // classes), so bank 0 is the only bank there is.
            None => rows.push((self.list_sel_for(sel, 0), row(zero, 0, KvBank::BASE))),
        }
        rows.retain(|(ls, _)| !self.list(*ls).is_empty());
        rows
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  #603 PR2 2c — the replay player: one decode step as canvas-copy + ONE doorbell
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// ⭐ THE PLAYER — the decode step's whole forward from a cached image:
    /// select the image by its body, hand its rows to the role's step-image
    /// door (which stamps the pool-leased tags on its own copy), and ring the
    /// step's doorbell(s). The per-step host work is a copy, N tag stamps and
    /// one submission — no per-op `launch_site`, no `BatchedCompute` build, no
    /// per-rung flush. The image is the walk's own staged batch by type
    /// (`cb_plan::WalkCanvas` — one constructor, from the walk's enumeration).
    /// Nothing a launch addresses moves with the step's position, so the
    /// image IS every step's CBs for that body.
    ///
    /// Returns `Ok(None)` — the caller takes the walk — when any Diag
    /// instrument is on ([`Diag::is_quiet`] — each one reads walk state). There
    /// is no other path and no toggle: the production configuration is the
    /// player.
    ///
    /// A replayed step lands the way a walked one does: the image is the step's one submission,
    /// so it carries the forward's landing ([`Self::launch_forward`]).
    fn try_replay_forward(&mut self, seq_pos: SeqPos) -> Result<Option<ForwardLatch>> {
        if !Diag::get().is_quiet() {
            return Ok(None);
        }
        let sel = self.step_body(seq_pos)?.sel;
        let key = StepImageKey { sel };
        let image = match self.step_images.lookup_cached(&key) {
            Some(hit) => hit,
            None => {
                let t1 = Instant::now();
                let image = self.derive_step_image(sel)?;
                self.step_images.note_derived(key, image.clone(), t1);
                image
            }
        };
        let stream = self.launches();
        let t1 = Instant::now();
        let cbs = image.data.rows.iter().map(|r| r.len()).sum::<usize>();
        let landing = ReadSignal::new();
        let r = stream.submit_step_image(
            image.data.rows.iter().map(|r| r.image()),
            image.barrier(),
            Some(&landing),
        );
        let t2 = Instant::now();
        if let Err(e) = r {
            // The image itself was proven at derivation (per-row gates); a refused submit here is
            // capacity or shutdown, not addressing — so the refusal names the image and the step.
            return Err(anyhow::Error::new(e).context(format!(
                "replay submit refused: {cbs} CB(s) over {} launch row(s), barrier={}, \
                 sel={sel:?}, step at {}",
                image.data.rows.len(),
                image.barrier(),
                seq_pos.0
            )));
        }
        let mut t = timers();
        t.replay_steps += 1;
        t.replay_cbs += cbs as u64;
        t.replay_submit_ms += (t2 - t1).as_secs_f64() * 1e3;
        // First step AND the 256 cadence: the canonical gate cell is 64 tokens,
        // so a cadence-only marker would stay silent in exactly the run that
        // must prove replay happened — the line IS the liveness proof, under
        // `RUST_LOG=debug` like every other `[sdsc-replay]` line: a plain
        // `scr chat` (level `info`) must emit nothing.
        if t.replay_steps == 1 || t.replay_steps.is_multiple_of(256) {
            report_replay(&t);
        }
        Ok(Some(ForwardLatch::Queued {
            landing,
            rb: self.rb_forward_now(),
        }))
    }

    /// Derive one step image at its first use — the row sequence is
    /// EXACTLY `launch_forward`'s (that is the image's one law: the step's
    /// CBs, in the order the walk would submit them): the rows are
    /// [`Self::forward_rows`]' own, with the suffix every image carries, each
    /// rendered from the walk's own enumeration at its own `where_`. The rows
    /// stay rows — the ROLE's submit door states what concatenation means
    /// ([`CardStream::submit_step_image`]) — and the step's host fence is the
    /// OR over them, stated once here.
    fn derive_step_image(
        &self,
        sel: BodySel,
    ) -> Result<StepImage<<R::Stream as CardStream<'a>>::Rendered>> {
        let stream = self.launches();
        let mut rows = Vec::new();
        for (ls, where_) in self.forward_rows(sel, SuffixLaunch::Launched) {
            let ops = self.list(ls);
            rows.push(cb_plan::WalkCanvas::of_walk(
                ops,
                &cb_plan::SegTables {
                    seg: &self.seg_addr,
                    banks: &self.weight_bank_addr,
                    kv_banks: &self.kv_bank_addr,
                },
                &where_,
                stream,
            )?);
        }
        let barrier = rows.iter().fold(false, |acc, row| acc | row.barrier());
        // The old merge's zero-CB refusal, restated over the rows: a body
        // selection whose every row renders nothing (or that yields no row at
        // all) mirrors a walk that launches nothing.
        if rows.iter().all(|r| r.is_empty()) {
            bail!(
                "replay image derivation REFUSED: sel={sel:?} produced zero CBs — the walk it \
                 mirrors launches nothing, which no body selection can do"
            );
        }
        let cbs = rows.iter().map(|r| r.len()).sum::<usize>();
        debug!(
            "[sdsc-replay] derived image sel={sel:?}: {cbs} CB(s) over {} launch row(s), \
             barrier={barrier}",
            rows.len()
        );
        Ok(StepImage {
            data: std::sync::Arc::new(StepImageData { rows, barrier }),
        })
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Selftest entry points (opt-in bisection; NOT a run path)
    // ──────────────────────────────────────────────────────────────────────────────────────────
}

impl<'a, 'c, R: CardSurface<'a, ktir_superdsc::collective::TpWorld<1>>>
    Executor<'a, 'c, ktir_superdsc::collective::TpWorld<1>, R>
{
    /// Pack `binds` as one step, send them, then run ONLY the prefix program, leaving every tid
    /// resident for read-back so the caller can compare each to the `eval_dag` golden. A run of
    /// one card, so a world of one by type: the run's pack is pinned on this card, its rank the
    /// world's only one.
    ///
    /// ⭐ THE RUN OWNS THE STEP'S PACK, AND THE PACK DIES ONLY AFTER THE STREAM IS WAITED OUT, ON
    /// EVERY ARM: a send or a launch that fails can leave earlier sends queued that still read
    /// the pack's bytes, so the wait comes before the run's own error is handed back. No caller
    /// ever holds the bytes a card may still be reading, so none can rewrite them.
    pub fn run_prefix_only(
        &mut self,
        binds: Vec<(StepPlaced<'_>, Seat<ktir_superdsc::collective::TpWorld<1>>)>,
    ) -> Result<()> {
        if !self.prepared {
            bail!("run_prefix_only before prepare");
        }
        let slot = PinnedSlot::on(bundle::collective::PerRank::from_fn(|_| {
            self.card.pin_source()
        }))
        .map_err(|e| anyhow!("run_prefix_only: pinning the step's slot: {e}"))?;
        let mut pack = StepPack::new(slot);
        pack.pack(binds)
            .map_err(|e| anyhow!("run_prefix_only: growing the step's slot: {e}"))?;
        let step = pack.view();
        self.take_step_binds(&step);
        let mut card = SlotCard::new(bundle::collective::Rank::of::<0>());
        let zero = [0u64; NUM_SEGMENTS];
        let (sel, bank) = match self.lists.rolled.as_ref() {
            Some(r) => (ListSel::Prefix, r.prefix_weight_bank),
            None => (ListSel::Body(0), 0),
        };
        let ran = self
            .refill_activations(&step, &mut card, Diag::get())
            .and_then(|_| {
                self.launch_list(
                    sel,
                    LaunchWhere {
                        byte_off: zero,
                        weight_bank: bank,
                        kv_bank: KvBank::BASE,
                        requests: fold_plan::Requests::default(),
                    },
                    None,
                )
            });
        let waited = self
            .launches()
            .synchronize()
            .map_err(|e| anyhow!("run_prefix_only sync: {e}"));
        ran.and(waited)
    }
}

impl<'a, 'c, T: ktir_superdsc::collective::Tp, R: CardSurface<'a, T>> Executor<'a, 'c, T, R> {
    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Read-back / segment surgery
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// D2H a whole tensor segment into its host shadow, CLAMPED to the shadow's allocated size.
    ///
    /// ⛔ A DEVICE-ONLY SLOT IS REFUSED, NOT READ AS 0 B. This is the clamped reader every read
    /// door lands in; if it answered "0 B, `debug!`" for a slot with no host mirror, that answer
    /// would stand in for every caller's own decision — and a caller that had nothing to say
    /// about it (tensordump, once) would hand back a silently empty dump. The doors that want a
    /// device-only slot's bytes (`read_seg`, `read_tensor`, `optrace`, `tensordump`, the logits
    /// readback) materialize a shadow through [`Self::shadow_for_read`] FIRST; a caller that
    /// reaches this reader with a `DeviceOnly` slot is a wiring bug, and this is its `Err`.
    ///
    /// The two sizes may still differ — a read may have materialized only a window — and then
    /// only the shadow's leading window transfers, with the clamped-vs-requested sizes printed:
    /// a truncated readback is visible, never silent. Returns the bytes transferred.
    fn d2h_seg_clamped(&mut self, seg: SegIdx) -> Result<usize> {
        let i = seg.get();
        let dev = self.seg_addr[i]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{i} has no region"))?
            .total_size()
            .as_u64();
        // The shadow, the region and the card (whose launch stream the DMA rides) are disjoint
        // fields of `self`; splitting the borrow here is what lets the DMA write into a real
        // `&mut [u8]` instead of a pointer conjured from a shared reference.
        let Executor {
            seg_addr,
            seg_host,
            card,
            ..
        } = self;
        let addr = seg_addr[i].as_ref().expect("checked above");
        let stream = card.launches();
        let Some(shadow) = seg_host[i].host_buf_mut() else {
            bail!(
                "read seg{i}: DEVICE-ONLY — no host mirror to read into. A read door that wants \
                 these bytes materializes one first (shadow_for_read); one that does not know \
                 what they mean has no business reading this segment"
            );
        };
        let host = shadow.len() as u64;
        if host >= dev {
            stream
                .d2h(HostLeadMut::of(shadow, dev as usize), addr)
                .map_err(|e| anyhow!("seg{i} D2H: {e}"))?;
            stream
                .synchronize()
                .map_err(|e| anyhow!("seg{i} D2H sync: {e}"))?;
            return Ok(dev as usize);
        }
        if !addr.is_single_chunk() {
            bail!(
                "read seg{i}: host shadow {host} B < device region {dev} B and the region is \
                 multi-chunk — readback REFUSED (no addressable leading window)"
            );
        }
        if host > 0 {
            let win = addr
                .window(ByteOffset(0), ByteSize(host))
                .ok_or_else(|| anyhow!("seg{i} window unaddressable"))?;
            stream
                .d2h(HostLeadMut::of(shadow, host as usize), &win)
                .map_err(|e| anyhow!("seg{i} D2H: {e}"))?;
            stream
                .synchronize()
                .map_err(|e| anyhow!("seg{i} D2H sync: {e}"))?;
        }
        debug!(
            "[sdsc-superdsc] read seg{i} CLAMPED to its host shadow: {host} of {dev} B D2H'd \
             (readable window = the leading {host} B; the rest has no host mirror)"
        );
        Ok(host as usize)
    }

    /// D2H tensor `id`'s segment and convert its `[offset, size)` slice to IEEE-f16 elements.
    /// Clamped to `cap_elems` and to what the transfer actually brought back.
    pub fn read_tensor(&mut self, id: bundle::PlaceId, cap_elems: usize) -> Result<Vec<u8>> {
        let name = id;
        let p = self
            .places
            .get(&id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown tensor {id}"))?;
        let seg = SegIdx::checked(p.segment as i64)
            .ok_or_else(|| anyhow!("tensor '{name}' segment {} out of range", p.segment))?;
        // ⛔ A BANKED TENSOR IS NOT IN ITS SEGMENT'S REGION. `d2h_seg_clamped` reads `seg_addr[seg]`,
        // which for a weight or a layer's pools in bank ≥ 1 is a DIFFERENT region — the read would
        // return bank 0's bytes at this offset and the caller would compare a golden against another
        // tensor entirely. This is a selftest/debug reader, so refusing is free; making it
        // bank-aware would mean giving every segment reader the bank coordinate for a path no
        // forward uses.
        if p.bank != 0 {
            bail!(
                "read_tensor('{name}'): it is in bank {} of seg{}, and a segment read addresses \
                 only bank 0's region — REFUSING rather than returning another bank's bytes",
                p.bank,
                p.segment
            );
        }
        // ⭐ THE WHOLE SEGMENT, NOT WHAT A DEVICE-ONLY SLOT HAPPENS TO MIRROR: this is the
        // probe harness's reader, and an intermediate's slot holds no host bytes until a read
        // asks. Materialize the full region first (the same door `read_seg` takes), or the
        // clamped D2H below would hand back 0 B and this door would report a truncated file
        // as success.
        let dev = self.seg_addr[seg.get()]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{} has no region", seg.get()))?
            .total_size()
            .as_u64() as usize;
        self.shadow_for_read(seg, dev)?;
        let got = self.d2h_seg_clamped(seg)?;
        let mut elems = (p.size / 2) as usize;
        elems = elems.min(cap_elems);
        // The convert may only read the bytes the transfer actually brought back: a placement
        // reaching past the shadow's window yields what exists, and says how much.
        let avail = (got as u64).saturating_sub(p.offset.get());
        if elems as u64 * 2 > avail {
            debug!(
                "[sdsc-superdsc] read_tensor({name}): {elems} elems requested at seg{} off {} but \
                 only {got} B of the segment are host-readable — CLAMPED to {} elems",
                p.segment,
                p.offset.get(),
                avail / 2
            );
            elems = (avail / 2) as usize;
        }
        if elems == 0 {
            return Ok(Vec::new()); // a wholly-unreadable placement also has no valid base
        }
        let src = self.seg_host[seg.get()]
            .host()
            .and_then(|h| h.get(p.offset.get() as usize..p.offset.get() as usize + elems * 2))
            .ok_or_else(|| {
                anyhow!(
                    "read_tensor('{name}'): seg{} lost its host mirror",
                    p.segment
                )
            })?;
        let mut out = vec![0u8; elems * 2];
        sen_convert::sen_to_ieee_bytes(src, &mut out);
        Ok(out)
    }

    /// ⭐ THE RAW TWIN OF [`Self::read_tensor`] — the placement's own bytes,
    /// VERBATIM, no f16 convert: a rung whose result is not the f16 row (an
    /// index stick, read at the dtype its producer's kernel signature stated)
    /// is decoded by the CALLER, because only the wiring knows the dtype. Same
    /// clamps: to `cap_bytes`, and to what the transfer actually brought back.
    ///
    /// ⭐ THE TRANSFER IS THE PLACEMENT'S OWN WINDOW, never its segment's
    /// allocation — the same law the logits row's read always took: this
    /// sits on the TOKEN critical path (the answer re-point's whole point is
    /// that the ~100 KB row readback collapses to the stick's own bytes), and
    /// a whole-segment D2H would price the token by whatever else the segment
    /// packs (measured: the whole-segment read held mean ITL at the row
    /// readback's level — the collapse never reached the wire). Rides the
    /// COMPUTE pipeline for the same #544 reason the row's readback does: its
    /// CB queues behind the step's compute CBs and the FIFO carries the
    /// ordering the host-side wait used to.
    pub fn read_tensor_raw(&mut self, id: bundle::PlaceId, cap_bytes: usize) -> Result<Vec<u8>> {
        let read = self.defer_read_tensor_ring(id, cap_bytes)?;
        self.finish_deferred_read_raw(&read)
    }

    /// ⭐ #32 — THE ENQUEUE HALF of [`Self::read_tensor_raw`]: the same placement law, the same
    /// window, but the transfer is ARMED (`d2h_on_compute_signaled`) and the handle comes back
    /// UNRESOLVED — the one-shot caller resolves it immediately (the pair composes into the
    /// one-shot contract), while the pipelined loop holds the enqueue across its prep-ahead and
    /// drains at the token's own deadline.
    ///
    /// ⭐ #32 (C) — EVERY READ LANDS IN ITS OWN RING SLOT, never a window of the segment's host
    /// shadow: two outstanding reads of the same stick would race there (the later transfer
    /// clobbers the earlier pick before the host slices it out). Each slot is pinned on this card
    /// when it is made ([`CardPinned`]), so the read DMAs straight into it — no per-read pin, no
    /// shadow, no copy back. A slot is made at the first read that finds none free, at that read's
    /// length, and replaced by a larger one only when a wider read takes it free; the ring's live
    /// size is the number of reads in flight, bounded by the pipeline's own depth.
    pub fn defer_read_tensor_ring(
        &mut self,
        id: bundle::PlaceId,
        cap_bytes: usize,
    ) -> Result<DeferredRead> {
        let p = self
            .places
            .get(&id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown tensor {id}"))?;
        let seg = SegIdx::checked(p.segment as i64)
            .ok_or_else(|| anyhow!("tensor '{id}' segment {} out of range", p.segment))?;
        // The bank law is read_tensor's own: a segment read addresses bank 0's
        // region only, and handing back another bank's bytes at this offset is
        // worse than refusing.
        if p.bank != 0 {
            bail!(
                "read_tensor_raw('{id}'): it is in bank {} of seg{}, and a segment read \
                 addresses only bank 0's region — REFUSING rather than returning another bank's \
                 bytes",
                p.bank,
                p.segment
            );
        }
        let addr = self.seg_addr[seg.get()]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{} has no region", seg.get()))?;
        let tot = addr.total_size().as_u64();
        let want = p.size.min(cap_bytes as u64);
        // The round-up to a flit is not optional (`Flits::from_bytes` TRUNCATES),
        // and the same two facts the logits row's window relies on hold here by the
        // same cargo-build guard (`audit_layout_addresses`): the offset is
        // 128-aligned and offset+size stays inside the region.
        let len = scratchy_target_spyre::lower_subtile_tape_to_superdsc::align128(want)
            .min(tot - p.offset.get());
        // The read's extent in its region: the placement's own window, or the whole region when
        // the window would be the region.
        let (a, b) = if len < tot {
            (p.offset.get(), p.offset.get() + len)
        } else {
            (0, tot)
        };
        let need = (b - a) as usize;
        // The landing slot. Field-direct on purpose — `addr` holds the shared borrow of
        // `seg_addr` this whole body is written under, and the slot's take and replacement are
        // moves on `read_ring`/`read_ring_free`, disjoint from it and from the card.
        let pins = self.card.pin_source();
        let fit =
            |len: usize| card_pinned(NonZeroUsize::new(len).unwrap_or(NonZeroUsize::MIN), &pins);
        let slot = match self.read_ring_free.pop() {
            Some(s) if self.read_ring[s].len() >= need => s,
            // A wider read than the slot has held (a different bundle's cap): a larger pinned
            // slot replaces it at the same index. The slot is free, so no transfer is landing in
            // the one it drops, and outstanding handles name other slots.
            Some(s) => match fit(need) {
                Ok(wider) => {
                    self.read_ring[s] = wider;
                    s
                }
                Err(e) => {
                    self.read_ring_free.push(s);
                    bail!("read_tensor_raw({id}): pinning a {need} B ring slot: {e}");
                }
            },
            None => {
                self.read_ring.push(fit(need).map_err(|e| {
                    anyhow!("read_tensor_raw({id}): pinning a {need} B ring slot: {e}")
                })?);
                self.read_ring.len() - 1
            }
        };
        // ⭐ CHUNK-CLIPPED ([`DevAddr::clip`], the refill's own walk): each chunk the read covers
        // goes out as its own pre-mapped transfer into its piece of the slot. The stream retires
        // in order, so the LAST piece's latch is the read's landing. The stream comes by field
        // path off the card: `ring` holds a live `&mut` into `read_ring`, so no method on `self`
        // may borrow the whole executor here.
        let stream = self.card.launches();
        let ring = &mut self.read_ring[slot];
        let mut done = None;
        for (piece, win) in self.clips.clip(addr, a..b) {
            done = Some(
                stream
                    .d2h_on_compute_signaled(win, |len| {
                        let at = (piece.start - a) as usize;
                        ring.lend_mut(at..at + len)
                    })
                    .map_err(|e| anyhow!("read_tensor_raw({id}) D2H: {e}"))?,
            );
        }
        let done = done.ok_or_else(|| {
            anyhow!(
                "read_tensor_raw({id}): bytes {a}..{b} of seg{} cover no chunk of its region",
                seg.get()
            )
        })?;
        Ok(DeferredRead {
            id,
            offset: p.offset.get(),
            end: b,
            win_start: a,
            size: p.size,
            cap: cap_bytes,
            ring: slot,
            done,
            rb: self.rb_forward_now(),
        })
    }

    /// ⭐ #32 — THE STICK READ'S FINISH HALF: the loop's ONE fence, now scoped
    /// to THIS read — park on the transfer's own completion signal (armed at
    /// the enqueue, `d2h_on_compute_signaled`), then slice the landed bytes out
    /// of whichever site the handle names (the shadow window, one-shot, or the
    /// ring slot, in-flight, returned to the free list here, the slot's
    /// one-way-out) under `read_tensor_raw`'s own return clamps. The two halves
    /// compose into exactly the old one-shot contract — `read_tensor_raw` above
    /// IS this pair — so the one-shot caller keeps its behavior byte-for-byte
    /// while the pipelined loop holds the enqueue across its prep-ahead.
    ///
    /// ⛔ THE WAIT IS THE READ'S OWN SIGNAL, NOT THE STREAM. The whole-stream
    /// synchronize this replaces retired EVERY op the stream held — including
    /// the step the pipelined loop had just submitted for overlap — so each
    /// per-step drain fenced a full step anyway and the depth-2 queue bought
    /// nothing (measured 2026-10-25: fence mean = one step ≈ 23.8 ms, ≈ serial
    /// tok/s). The read's own D2H is the bytes this call hands the visitor, so
    /// the park costs the read and not the step, and the steps' COMPUTE behind
    /// it runs through the drain.
    ///
    /// The dead arm is the error escape, and it surfaces the SAME error the
    /// whole-stream wait did by the SAME door: a failed op never fires its
    /// user callback (the stream records a deferred error and goes
    /// sticky-shutdown, `make_completion_callback`'s Err arm), so the signal's
    /// timeout tick hands the park back and the synchronize
    /// ([`Self::park_on_latch`]) — which does not wait a dead stream, it
    /// rethrows — carries the root cause out.
    ///
    /// ⭐ ZERO-ALLOC: the landed window is handed to `f` BY BORROW, in place —
    /// the ring slot's own bytes, or the shadow window's — and the slot is
    /// recycled only after the visitor returns, so the serving path's stick
    /// read pays no copy and no fresh Vec per step. `f` takes only the bytes
    /// (no session access, by signature), so it cannot re-enter the executor
    /// while a slot is held — the no-reentry law carried by the TYPE. The
    /// visitor's output crosses by value: it may not borrow the window, or the
    /// slot's recycle would not compile. [`Self::finish_deferred_read_raw`] is
    /// this door composed with `.to_vec()` — the one-shot owned contract — so
    /// the doors cannot drift apart.
    pub fn finish_deferred_read_with<X>(
        &mut self,
        read: &DeferredRead,
        f: impl FnOnce(&[u8]) -> X,
    ) -> Result<X> {
        // The read's own landing. A dead stream's transfer never landed and the
        // bytes below would be a lie — refused rather than sliced. The ring slot
        // is deliberately NOT returned on that path: only its own signal (or
        // teardown) walks a slot back.
        self.park_on_latch(
            |dead| read.done.wait_or(dead),
            format_args!("read_tensor_raw({})", read.id),
        )?;
        // The pipelined step's RB records — its one decomposition, since a replayed step records
        // no launch sequence (`[sdsc-rbkind]`). The read has landed, and every forward before it.
        // The Diag arm pays the walk; the quiet path's own line ([`Self::rb_step_report`]) runs
        // under `RUST_LOG=debug`, which stays quiet.
        if Diag::get().rb_time {
            self.rb_attribute(Some(read.rb));
        } else if tracing::enabled!(tracing::Level::DEBUG) {
            self.rb_step_report();
        }
        // May only hand the visitor the bytes the transfer actually brought back.
        let avail = (read.end - read.offset) as usize;
        let n = (read.size as usize).min(read.cap).min(avail);
        // The slot holds the WINDOW; the placement's bytes start `offset − win_start` into it (0
        // on the own-window arm — the placement IS the window's start). The visitor runs while
        // the slot is still held; the free-list push is a different field, so the borrows are
        // disjoint.
        let start = (read.offset - read.win_start) as usize;
        let out = f(&self.read_ring[read.ring].bytes()[start..][..n]);
        self.read_ring_free.push(read.ring);
        Ok(out)
    }

    /// The stick read's finish half COMPOSED WITH A COPY — the one-shot
    /// contract (owned bytes) over [`Self::finish_deferred_read_with`]: the
    /// doors that genuinely need the bytes to outlive the slot (inspection,
    /// debug readback) buy the Vec; the serving path takes the visitor and
    /// pays nothing.
    pub fn finish_deferred_read_raw(&mut self, read: &DeferredRead) -> Result<Vec<u8>> {
        self.finish_deferred_read_with(read, |bytes| bytes.to_vec())
    }

    /// The byte size a [`Executor::read_seg`] of `seg` returns: the DEVICE region's
    /// extent — a read materializes the shadow to exactly that, whatever the slot's
    /// role (`read_seg`'s own rule, via [`Self::mirror_seg_shadow`]).
    pub fn seg_bytes(&self, seg: SegIdx) -> usize {
        self.seg_addr[seg.get()]
            .as_ref()
            .map(|a| a.total_size().as_u64() as usize)
            .unwrap_or(0)
    }

    /// ZERO a whole tensor segment ON THE DEVICE, with the vendor's fill op.
    ///
    /// Exists so zeroing the KV pool requires neither a host mirror of it nor host-pushed
    /// zeros. The pool has to start zeroed — a page handed to a request otherwise holds
    /// whatever was in device memory, and decode computes q·k over the WHOLE page before the
    /// validity mask applies, so uninitialised bytes go through the arithmetic as denormals
    /// and NaN. And the bytes must not ride the host→device path to get there: that path is
    /// bandwidth-bound (~3.5 GB/s effective), so a host-pushed fill of a 16384 MB pool costs
    /// seconds, while the card writes its own memory far faster
    /// ([`CardStream::fill_zero`]; measured rate on the card: `fill_zero_probe`).
    ///
    /// The walk is [`DevAddr::windows`] at 64 MB, so a multi-chunk (interleaved) region is
    /// zeroed chunk by chunk — every byte the region owns, none it does not — and each window
    /// is the single-chunk shape the fill control block resolves.
    pub fn zero_seg(&mut self, seg: SegIdx) -> Result<()> {
        let i = seg.get();
        let addr = self.seg_addr[i]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{i} has no region"))?;
        let total = addr.total_size().as_u64();
        if total == 0 {
            return Ok(());
        }
        // The window size only sets how many fill control blocks the walk submits (each is a
        // fixed enqueue cost on both host and device); no host buffer rides the fill.
        let stream = self.launches();
        fill_zero_walk(stream, addr, &format!("zero fill (seg{i})"))?;
        stream
            .synchronize()
            .map_err(|e| anyhow!("zero sync (seg{i}): {e}"))?;
        Ok(())
    }

    /// D2H the WHOLE tensor segment (raw sen-fp16 bytes, NO conversion).
    ///
    /// ⭐ MATERIALIZES THE SHADOW FIRST (see [`Self::mirror_seg_shadow`]): device-only
    /// segments hold no mirror at all, and a clamped short read here would quietly
    /// hide most of the segment this door exists to show.
    pub fn read_seg(&mut self, seg: SegIdx) -> Result<Vec<u8>> {
        self.mirror_seg_shadow(seg)?;
        let got = self.d2h_seg_clamped(seg)?;
        let host = self.seg_host[seg.get()].host().unwrap_or(&[]);
        Ok(host[..got.min(host.len())].to_vec())
    }

    /// Materialize `seg`'s host shadow to its device region's full extent — the
    /// one materialize rule ([`Self::shadow_for_read`]) applied at region scale.
    /// Device-only segments (the KV pool, the intermediates) hold NO mirror after
    /// [`Executor::stage_weights`] — nothing in a forward ever touches their host
    /// side — so the inspection doors that DO want their bytes (`read_seg`,
    /// `optrace`, the logits readback's multi-chunk fallback) materialize one
    /// here, on demand. Returns the region's size in bytes.
    fn mirror_seg_shadow(&mut self, seg: SegIdx) -> Result<usize> {
        let i = seg.get();
        let dev = self.seg_addr[i]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{i} has no region"))?
            .total_size()
            .as_u64() as usize;
        self.shadow_for_read(seg, dev)?;
        Ok(dev)
    }

    /// Overwrite the FIRST `data.len()` bytes of a tensor segment and H2D exactly that window.
    ///
    /// ⛔ WHY A PREFIX AND NOT A WHOLE-SEGMENT COPY: the thing this exists for — handing a BORROWING
    /// session its own copy of the spilled weight tail — crosses two bundles whose extents for that
    /// segment DIFFER. The spill slot is also an intermediate COLOR segment, and a prefill rung's
    /// intermediates are wider than decode's, so a whole-segment copy is not merely wasteful but
    /// unrepresentable: MEASURED, 421,257,216 source bytes against a 432,218,112 B segment.
    ///
    /// The tail occupies `[0, len)` by construction (`spill_weight_tail` places it at offset 0 for
    /// exactly this reason), so writing that prefix and leaving the rest of the shadow as `prepare`
    /// zeroed it is both the correct result and the smaller transfer.
    pub fn write_seg_prefix(&mut self, seg: SegIdx, data: &[u8]) -> Result<()> {
        let i = seg.get();
        // ⭐ MEASURED AGAINST THE REGION, NOT THE SHADOW: a device-only slot holds no
        // mirror at all (nothing staged into it), but the spilled tail this exists to
        // hand a borrower still fits the REGION the bundle allocated — so the shadow
        // materializes to the prefix and only the prefix is H2D'd, exactly the window
        // the doc above promises.
        // (The region is re-borrowed below: the address borrows `self` immutably, and the
        // copy in between needs it mutably.)
        let dev = self.seg_addr[i]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{i} has no region"))?
            .total_size()
            .as_u64() as usize;
        if data.len() > dev {
            bail!(
                "write_seg_prefix(seg{i}): {} B does not fit this session's {dev} B segment",
                data.len()
            );
        }
        // The one materialize rule, at prefix scale: a Host slot shorter than the
        // prefix grows; a DeviceOnly slot becomes one.
        self.shadow_for_read(seg, data.len())?;
        // Field-direct: `dst` holds a live `&mut` into `seg_host`, so the region and the stream
        // come by field path, disjoint from it, never through a method on `self`.
        let dst = self.seg_host[i]
            .host_buf_mut()
            .ok_or_else(|| anyhow!("write_seg_prefix(seg{i}): lost the host mirror"))?;
        dst[..data.len()].copy_from_slice(data);
        let addr = self.seg_addr[i]
            .as_ref()
            .ok_or_else(|| anyhow!("seg{i} has no region"))?;
        let win = addr
            .window(ByteOffset(0), ByteSize(data.len() as u64))
            .ok_or_else(|| anyhow!("seg{i} window 0..{} unaddressable", data.len()))?;
        let stream = self.card.launches();
        stream
            .h2d(HostLead::of(dst, data.len()), &win)
            .map_err(|e| anyhow!("write_seg_prefix H2D seg{i}: {e}"))?;
        stream
            .synchronize()
            .map_err(|e| anyhow!("write_seg_prefix sync seg{i}: {e}"))
    }

    /// The receive window this session's bundle bakes, `None` in a world of one.
    fn seat_window(&self) -> Result<Option<bundle::collective::RecvWindow<T>>> {
        RankSeat::baked_window(self.code).map_err(|e| anyhow!("bundle {}: {e}", self.code.fp))
    }

    /// Point THIS session's segment `seg` at `owner`'s DEVICE region so the two SHARE it outright
    /// and no copy is ever needed.
    ///
    /// Used to alias the batched-PREFILL session's seg2 (resident KV) onto the DECODE session's.
    /// Both bundles place seg2 identically BY CONSTRUCTION — `compute_bundle_layout` sizes kc/vc at
    /// `nqh*hd*cap*2` and the resident kct at `nkvh*hd*cap*2` per AttnDecode node in node order, and
    /// not one of those terms depends on the query-row count. So the prefill forward can write the
    /// KV directly where decode will read it, deleting a 188,743,680 B per-prompt D2H+H2D round trip
    /// (~125-133 ms including the two 90 MiB host memcpys).
    ///
    /// Only THIS session's descriptor is replaced; `owner` is untouched, so aliasing prefill onto
    /// decode leaves the decode session bit-for-bit unchanged. MUST be called AFTER both sessions'
    /// prepare (which zero-inits and H2Ds every segment).
    pub fn alias_seg_from(&mut self, owner: &Executor<'a, '_, T, R>, seg: SegIdx) -> Result<()> {
        let i = seg.get();
        let (Some(dst), Some(src)) = (self.seg_addr[i].as_ref(), owner.seg_addr[i].as_ref()) else {
            bail!("alias_seg(seg{i}): a session has no region for it");
        };
        // A session that DECLARED this segment borrowed holds a 128 B placeholder on purpose, so
        // its region size is expected to differ — skip only that comparison for it. The two checks
        // that actually prove the layouts match are untouched.
        if self.segment_bytes[i] != owner.segment_bytes[i]
            || (!self.seg_borrowed[i] && dst.total_size() != src.total_size())
        {
            bail!(
                "alias_seg(seg{i}): SIZE MISMATCH dst(packed={},region={}) src(packed={},region={}) \
                 — REFUSING",
                self.segment_bytes[i],
                dst.total_size().as_u64(),
                owner.segment_bytes[i],
                src.total_size().as_u64()
            );
        }
        // Every tensor EITHER session places in this segment must agree on (offset, size). This is
        // the real layout-equality check; a byte total alone would happily accept two different
        // packings that sum the same.
        for (nm, p) in &self.places {
            if p.segment as usize != i {
                continue;
            }
            match owner.places.get(nm) {
                // ⛔ THE BANK IS PART OF THE ADDRESS. Two bundles could agree on every offset and
                // size and still put a weight in DIFFERENT regions, and sharing the regions then
                // gives the borrower one program's worth of the wrong weights. Comparing the bank is
                // what makes "the layouts match" mean the same thing it meant before banking.
                Some(q)
                    if q.segment == p.segment
                        && q.bank == p.bank
                        && q.offset == p.offset
                        && q.size == p.size => {}
                _ => bail!("alias_seg(seg{i}): PLACEMENT MISMATCH for '{nm}' — REFUSING"),
            }
        }
        for (nm, p) in &owner.places {
            if p.segment as usize == i && !self.places.contains_key(nm) {
                bail!("alias_seg(seg{i}): '{nm}' placed in src but ABSENT in dst — REFUSING");
            }
        }
        // The rebuild can only express a single-chunk region (the same restriction every windowed
        // transfer operates under). Refuse loudly rather than aliasing only the first chunk.
        let c0 = src
            .chunk0()
            .filter(|_| src.is_single_chunk())
            .ok_or_else(|| anyhow!("alias_seg(seg{i}): src region is MULTI-CHUNK — REFUSING"))?;
        // Infallible by construction: `DevAddr::from_chunk` builds a descriptor value.
        self.seg_addr[i] = Some(DevAddr::from_chunk(c0));
        // The borrowed segment is marked so this session's preamble can never H2D its own stale
        // host shadow over the owner's live data.
        self.seg_aliased[i] = true;
        debug!(
            "[sdsc-superdsc] alias_seg(seg{i}): dst now SHARES src's region ({} B)",
            c0.size.0
        );
        // ⭐⭐ AND THE WEIGHT SEGMENT'S EXTRA BANKS — because they ARE the weight segment. Aliasing
        // seg1 while leaving a bank pointing at this session's own (zero-filled) region would give
        // the borrower a working body and a suffix that reads zeros: an lm_head of zeros makes every
        // logit zero, so argmax returns token 0. One wrong token, no crash.
        //
        // ⭐ THIS IS THE PAYOFF OVER THE SEG6 TAIL SPILL. A bank holds ONLY weights, placed
        // identically in every bundle of the ladder, so both equality checks above pass and the
        // region can be SHARED. The spill slot was also an intermediate COLOUR, whose extent depends
        // on the rung's query width, so it could never be aliased and every borrowing session needed
        // its own COPY of the tail — 27–28 × 419,430,400 B = 10.5 GiB of device memory and ~7.6 s of
        // load for granite-3.1-8b-fp16, all of which banking removes.
        if i == SEG_WEIGHT.get() {
            if self.weight_bank_bytes.len() != owner.weight_bank_bytes.len() {
                bail!(
                    "alias_seg(seg{i}): BANK COUNT MISMATCH dst has {} extra weight bank(s), src \
                     has {} — REFUSING",
                    self.weight_bank_bytes.len(),
                    owner.weight_bank_bytes.len()
                );
            }
            for b in 0..self.weight_bank_bytes.len() {
                if self.weight_bank_bytes[b] != owner.weight_bank_bytes[b] {
                    bail!(
                        "alias_seg(seg{i}): weight bank {} SIZE MISMATCH dst={} src={} — REFUSING",
                        b + 1,
                        self.weight_bank_bytes[b],
                        owner.weight_bank_bytes[b]
                    );
                }
                let Some(sb) = owner.weight_bank_addr[b].as_ref() else {
                    bail!(
                        "alias_seg(seg{i}): src has no region for weight bank {}",
                        b + 1
                    );
                };
                let bc0 = sb
                    .chunk0()
                    .filter(|_| sb.is_single_chunk())
                    .ok_or_else(|| {
                        anyhow!(
                            "alias_seg(seg{i}): src weight bank {} is MULTI-CHUNK — REFUSING",
                            b + 1
                        )
                    })?;
                // Infallible by construction: `DevAddr::from_chunk` builds a descriptor value.
                self.weight_bank_addr[b] = Some(DevAddr::from_chunk(bc0));
                self.weight_bank_aliased[b] = true;
            }
        }
        // ⭐⭐ AND EVERY LAYER'S KV REGION — they ARE the KV segment. The placement-equality check
        // above compared every pool's (bank, offset, size), and every bundle of the model places
        // its pools through the one `place_kv_pools`, so the owner's regions are this bundle's.
        if i == SEG_KV.get() {
            self.kv_bank_addr = owner.kv_bank_addr.clone();
        }
        Ok(())
    }

    // ──────────────────────────────────────────────────────────────────────────────────────────
    //  Accessors + the declared session facts
    // ──────────────────────────────────────────────────────────────────────────────────────────

    /// ⛔⛔⛔ THE COLUMNS THE BROADCAST PREFIX MASK RESERVES — **READ OFF THE PLACEMENT THE BIND GUARD
    /// CHECKS AGAINST**, so the extent the host stages and the size it is validated against are ONE
    /// FIELD and cannot disagree.
    ///
    /// This exists because they did disagree. The mask extent used to come from [`Self::cap`], and for an
    /// UNPAGED bundle that is `num_blocks * 64` — a fact about the POOL with no request in it. Sizing the
    /// pool from the card took it to 513 * 64 = 32832 slots against placements reserving 8192, and every
    /// prompt died in `refill_activations`: `binds 65664 B into a 16384 B placement`. Fixing the prefill
    /// staging alone moved the SAME over-bind to the solo decode staging one step later
    /// (`run_step (pos 6)`), because two readers shared one wrong number.
    ///
    /// ⛔ ONLY FOR THE BROADCAST (`pm_rows == 1`) MASK a prompt chunk or a SOLO decode step stages. A
    /// decode-BATCH bundle places `[nqh*mq, ...]` instead, and its staging is blocked by the DECLARED fold
    /// grid (`PrefixMaskShape` / `MaskBlocks`), not by this. `None` when the bundle placed no mask, or when
    /// the placement is not a whole number of pages — either way the caller must refuse rather than guess.
    pub fn pmask_slots(&self) -> Option<usize> {
        let nm = bundle::PlaceId::Act(
            scratchy_target_spyre::lower_subtile_tape_to_superdsc::ATTN_MASK_TID,
        );
        let slots = (self.places.get(&nm)?.size / 2) as usize;
        let per_page = ktir_superdsc::sdsc_abstract::PagedKvPool::POOL_PAGE_SLOTS.as_usize();
        (slots != 0 && slots.is_multiple_of(per_page)).then_some(slots)
    }
}

/// ⭐ WHICH BODY — NOT WHICH LIST. The selector picks the BODY (a swept extent); the launch table then names the CLASS whose list runs it. Splitting the two is
/// what keeps a hybrid model's selector identical to a single-class one: a rung is one extent
/// shared by every class, so "which body serves this context" never needs a class argument.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum BodySel {
    Body,
    Rung(usize),
}

/// Which op list a selection names. An index rather than a reference so the selector can hand one
/// back while `&mut self` is still needed to allocate it.
///
/// ⭐ EVERY BODY ARM CARRIES A CLASS INDEX. A hybrid-attention model has one body per attention
/// class; a single-class model has exactly one, so `Body(0)`/`Rung(i, 0)` is the
/// case every existing rolled bundle was. The RUNG index names the ladder entry (shared by every
/// class — a rung is one swept extent); the class index names which class's list inside it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ListSel {
    Prefix,
    Body(usize),
    Suffix,
    Rung(usize, usize),
}

/// ⭐ ONE SUBMITTED FORWARD'S LANDING ON ITS CARD ([`Executor::submit_step`]) — total over every
/// forward, so nothing about it can be refused: a forward that put work on the card carries the
/// latch its last submission armed, and one whose every list is empty put nothing there and has
/// landed by that fact.
///
/// The latch is the step door's own ([`ReadSignal`], refounded over the flex `Landing`): it fires
/// when the card has retired the forward (the launch stream is in order, so the whole forward with
/// it). The CALLER arms the card's step queue with the lead rank's latch — one landing per
/// submitted forward, in submission order — and a pick's collect retires every peer's forward
/// through it ([`Executor::settle_peer_pick`]).
pub enum ForwardLatch {
    /// The latch the forward's last submission carries; it fires when the card retires the
    /// forward (the launch stream is in order, so the whole forward with it). `rb` is the
    /// forward's place in RB_TIME's count ([`RbForward`]).
    Queued { landing: ReadSignal, rb: RbForward },
    /// The forward launched nothing — nothing of it is on the card.
    Nothing,
}

impl ForwardLatch {
    /// A read-only view for whoever asks whether the card still owes this forward work — the
    /// in-flight probe. The waiter stays here ([`Executor::settle_peer_pick`]).
    pub fn peek_handle(&self) -> Option<ReadPeek> {
        match self {
            ForwardLatch::Queued { landing, .. } => Some(landing.peek_handle()),
            ForwardLatch::Nothing => None,
        }
    }

    /// Park until the forward has retired; `dead` is [`ReadSignal::wait_or`]'s error escape.
    /// `true` once retired, `false` when the stream died underneath it. A forward that launched
    /// nothing has landed by that fact.
    pub fn wait_or(&self, dead: impl Fn() -> bool) -> bool {
        match self {
            ForwardLatch::Queued { landing, .. } => landing.wait_or(dead),
            ForwardLatch::Nothing => true,
        }
    }
}

/// Whether a forward launches its suffix (final norm → lm-head → the minted sampler) — the one
/// fact that differs between a forward whose pick somebody reads and one whose pick nobody does.
/// [`Executor::submit_step`] takes it from its caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SuffixLaunch {
    /// The suffix runs: the forward picks (a decode step, a prompt's final chunk, a wave that
    /// finishes a prompt).
    Launched,
    /// The suffix is not launched: nobody reads this forward's pick (a prompt chunk that does not
    /// finish its prompt) — the KV every later chunk attends is the bodies' work, already done.
    Skipped,
}

/// ⭐ HOW A STEP REACHES THE CARD, AS THE STEP'S OWN FACT — [`Executor::submit_step`] takes it from
/// its caller, which knows what it is launching.
///
/// A decode step — of any width: each width is its own rung session, with its own bundle — plays
/// its body's step image: nothing a launch addresses moves with the batch's rows (their
/// positions, pages, pads and seeds ride the step's H2D, never a control block), so the image is
/// every decode step's control blocks for that body, and the step costs a canvas copy and one
/// doorbell. A chunk or a wave walks: a prompt's chunks sweep a fresh page count each, so an
/// image per chunk would be a derivation per chunk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepForm {
    /// A decode step: its forward picks, from its body's image.
    Decode,
    /// A prompt chunk or a wave, walked, its suffix as its end states.
    Chunk(SuffixLaunch),
}

impl StepForm {
    /// Whether this step's forward launches its suffix — a decode step always picks.
    pub const fn suffix(self) -> SuffixLaunch {
        match self {
            Self::Decode => SuffixLaunch::Launched,
            Self::Chunk(suffix) => suffix,
        }
    }
}

/// ⭐⭐⭐⭐⭐ THE BODY ONE STEP RUNS, AND THE PER-BODY FACTS THE HOST MUST DECIDE FROM — as ONE value,
/// minted only by [`Executor::step_body`].
///
/// ⛔ WHY THE FACTS TRAVEL WITH THE SELECTION AND NOT BESIDE IT. The host has to stage the gather's
/// index table and choose the prefix mask's block FORM **before** the launch, and both answers belong
/// to the body the launch will pick — not to the bundle, which holds several. Staging the wrong form is
/// silent in both directions (`PerRowPage` against a collapsed fold leaves `mq-1` of every `mq` rows at
/// −∞; `PerPage` against an uncollapsed one gives every pass row 0's validity), and staging no index for
/// a body that gathers is `0xa35e RAS::PCI::BusFence` with no operand named. So the selection and the
/// facts are one value: holding the facts means having asked the selector.
///
/// ⛔ `sel` IS PRIVATE. The host may not name a body — only ask which one, and read what it declares.
#[derive(Clone, Copy, Debug)]
pub struct StepBody {
    sel: BodySel,
    swept: Option<SweptCols>,
    walks: Option<&'static [bundle::RungBody<'static>]>,
    gathers: scratchy_target_spyre::wiring::GathersKv,
    folds: bool,
    lx_op_local_bytes: u64,
    lx_prob_pin_bytes: u64,
}

impl StepBody {
    /// ⭐ THE COLUMNS ONE FOLD PASS OF **THIS** BODY SWEEPS — its own `active_cap`.
    ///
    /// Two host decisions derive from it and both used to take the CEILING rung's: the gather scratch's
    /// window count (`nb`), and how far the fold's sweep reaches (`first_unswept_slot`). The ceiling is
    /// the LOOSE bound for the guard — it passed at 1536 covered slots while a 128-column body really
    /// covered 768 — and for the scratch it is a different NUMBER from the one the body reads.
    /// `None` for an unrolled bundle's body, which bakes no rung and so states no sweep.
    pub const fn swept(self) -> Option<SweptCols> {
        self.swept
    }

    /// ⭐ EACH CLASS'S WALK AT **THIS** BODY — its rung's baked records, one per class in the
    /// wiring's class order (`RungBody::walk`, minted at the bake by `PagedStep::staged_walk`). The
    /// host stages each class's step at its record and derives no walk. `None` for an unrolled
    /// bundle's body, which bakes no rung and so states no walk.
    pub const fn walks(self) -> Option<&'static [bundle::RungBody<'static>]> {
        self.walks
    }

    /// ⭐ WHETHER **THIS** BODY READS ITS KV THROUGH A GATHERED SCRATCH — off the body's own launch
    /// groups (`bundle::KvShifts::gathered`).
    pub const fn gathers(self) -> scratchy_target_spyre::wiring::GathersKv {
        self.gathers
    }

    /// ⭐ WHETHER **THIS** BODY IS A SPLIT-KV CHUNK — it gathers and carries no page fold, so it attends
    /// exactly its own chunk in one launch and the host stages the CHUNK's index and mask, not the
    /// fold's. On a decode batch this is what separates a chunk rung from the gathered fold below and
    /// past it — both gather, and staging one's table for the other reads real block numbers from the
    /// wrong layout.
    pub const fn chunk(self) -> bool {
        self.gathers.get() && !self.folds
    }

    /// ⭐ THE RUNG'S OP-LOCAL LX PIN SLOTS, in bytes — read off the selected body's own baked
    /// layout (`bundle::BundleLayout::lx_op_local_bytes`), the host's term of the one
    /// `lx_window_fits` budget. The host's chunk-table arm threads this into
    /// `chunk_gather_index_table`, so the host refuses exactly the chunks the bake's `lx_form`
    /// witness refused — neither arm budgets against another rung's pins.
    pub const fn lx_op_local_bytes(self) -> u64 {
        self.lx_op_local_bytes
    }

    /// ⭐ THE CHUNK FORM'S PROBABILITY-PART LX PINS, in bytes — read off the selected body's own
    /// baked layout (`bundle::BundleLayout::lx_prob_pin_bytes`), the host's SECOND core-local
    /// term of the same budget: the bake's `lx_form` admission summed it beside the gather pins,
    /// and the host's chunk-table arm threads it in beside [`Self::lx_op_local_bytes`], so the
    /// host refuses exactly what the bake refused.
    pub const fn lx_prob_pin_bytes(self) -> u64 {
        self.lx_prob_pin_bytes
    }
}

/// This bundle's launches that the session running as `session` plays, in launch order — every
/// group of a world of one; a sharded rank's minus every other rank's consumes
/// ([`bundle::collective::plays_on`], the law the bundle's CB pipeline reads too). Each consume
/// carries its send, read off the bundle's baked placements.
///
/// A launch IS its program ([`bundle::LaunchGroup`]), so there is no index that could name a
/// program the bundle does not carry. What can fail is the WORLD: a consume bound by a session of
/// a world of one, or a rank-selected consume baked for another world, is a bundle the session was
/// never meant to run.
fn bind_ops<T: ktir_superdsc::collective::Tp>(
    code: &'static bundle::BundleCode<'static, T>,
    session: Option<bundle::collective::Rank<T>>,
) -> Result<Ops<T>> {
    let sends: BTreeMap<usize, bundle::collective::TpSend<T>> =
        bundle::collective::sends(&code.layout, &code.groups)
            .map_err(|u| {
                anyhow!(
                    "bundle {}: group {}'s collective send names no baked bytes: {:?}",
                    code.fp,
                    u.group,
                    u.why
                )
            })?
            .into_iter()
            .map(|s| (s.group, s.send))
            .collect();
    let mut ops = Vec::with_capacity(code.groups.len());
    // ⭐ DOES THIS BUNDLE WALK — stated once, from the bundle's own groups, and stamped onto every
    // group of it below: a walking program's whole span (seed, walk body, epilogue) serves one
    // request per relaunch, so the seed re-runs between requests. Derived here because the span is
    // a fact of WHICH GROUPS SIT IN ONE BUNDLE — no single group's record can state it.
    let per_request = code.groups.iter().any(|g| g.kv.walk.is_some());
    for (i, g) in code.groups.iter().enumerate() {
        let mut collective = None;
        if let Some(consume) = g.kv.tp {
            let Some(me) = session else {
                bail!(
                    "bundle {} group {i} is a collective's consume, so the bundle was baked for a \
                     sharded world — a world-of-one session cannot run it (link the world's \
                     cards before loading: `runtime::link_peers`)",
                    code.fp
                );
            };
            if !bundle::collective::plays_on(Some(consume), me) {
                continue;
            }
            let Some(&send) = sends.get(&i) else {
                bail!(
                    "bundle {} group {i}: a consume `sends` did not resolve",
                    code.fp
                );
            };
            // The window the send was resolved against — the waits' landings read the same value
            // (one window, both ends), so the binding carries it beside the send it cut.
            let window = bundle::collective::baked_window::<T>(&code.layout)
                .map_err(|why| anyhow!("bundle {}: group {i}'s window: {why:?}", code.fp))?
                .ok_or_else(|| {
                    anyhow!(
                        "bundle {} group {i}: a collective's consume with no baked receive window",
                        code.fp
                    )
                })?;
            collective = Some(cb_plan::BoundCollective { send, me, window });
        }
        ops.push(OpProg::new(g, &code.fp, i, collective, per_request));
    }
    Ok(ops)
}

fn launch_err(e: HwError) -> anyhow::Error {
    anyhow!("compute launch: {e}")
}

/// Process RSS in KB (for the flex-leak reset probe).
fn vmrss_kb() -> i64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    s.lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.split_whitespace().next())
        .and_then(|v| v.parse().ok())
        .unwrap_or(-1)
}

fn report_group_time(t: &Timers) {
    let total: f64 = t.group_ms.values().map(|(ms, _)| ms).sum();
    let mut top: Vec<_> = t
        .group_ms
        .iter()
        .map(|(label, (ms, n))| (*ms, label.as_str(), *n))
        .collect();
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!(
        "[sdsc-grouptime] top groups by total ms (of {total:.1} ms over {} launches)",
        t.group_calls
    );
    // Every group: a prompt spans one bundle per chunk width, each with its own groups.
    for (ms, label, n) in &top {
        eprintln!(
            "[sdsc-grouptime]   {label:<40}  {ms:8.1} ms total  {:6.3} ms/launch  {n:6} launches  \
             {:5.1}%",
            ms / *n as f64,
            100.0 * ms / total.max(1e-9)
        );
    }
}

/// One CB class's device-clock window inside one forward: the extreme WRITTEN timestamp snapshots
/// over that class's CBs. The five TS words are snapshots of one free-running u32 counter
/// ([`flex_rs::control_block_wire::ResponseBlockWire::timestamps`]'s measured layout: ~1012
/// cyc/µs, ~4.2 s wrap; a slot a CB does not write reads zero), so `first`/`last` are raw ticks —
/// consecutive forwards' windows difference wrap-exactly into the inter-step device-idle gap
/// (fwd N `last` → fwd N+1 `first`), the number #603's loop closure exists to move.
struct RbClassWindow {
    first: u32,
    last: u32,
    n: usize,
}

/// The window of every entry matching `class`, over written (nonzero) TS slots only: a CB
/// hardware left unwritten cannot bound the window, and a class with no CBs is `None` — absent,
/// never zero-bounded, so a missing class cannot swallow the gap being measured.
fn rb_class_window(
    entries: &[flex_rs::rb_telemetry::RbTiming],
    class: impl Fn(&flex_rs::rb_telemetry::RbTiming) -> bool,
) -> Option<RbClassWindow> {
    let mut window: Option<RbClassWindow> = None;
    for e in entries.iter().filter(|e| class(e)) {
        let mut cb_first: Option<u32> = None;
        let mut cb_last = 0u32;
        for &ts in &e.rb.timestamps() {
            if ts != 0 {
                cb_first = Some(cb_first.map_or(ts, |f: u32| f.min(ts)));
                cb_last = cb_last.max(ts);
            }
        }
        let Some(cb_first) = cb_first else {
            continue;
        };
        match &mut window {
            Some(w) => {
                w.first = w.first.min(cb_first);
                w.last = w.last.max(cb_last);
                w.n += 1;
            }
            None => {
                window = Some(RbClassWindow {
                    first: cb_first,
                    last: cb_last,
                    n: 1,
                })
            }
        }
    }
    window
}

/// The RB-timestamp report: per-op device cycles, harvested from the response blocks at
/// completion (no drain), cumulative across the run. Phases are named per the card-measured slot
/// semantics ([`flex_rs::control_block_wire::ResponseBlockWire::exec_cmpt_cycles`] and siblings):
/// `exec` is the compute engine's own time, `prep` the queue+prep wait behind earlier CBs — on a
/// pipelined stream consecutive CBs overlap (the next CB's prep runs during the previous CB's
/// exec), so Σ exec, not Σ total, is the stream's device span.
fn report_rb_time(t: &Timers) {
    let exec_total: u64 = t.rb_cycles.values().map(|a| a.cycles.exec).sum();
    let prep_total: u64 = t.rb_cycles.values().map(|a| a.cycles.prep).sum();
    let dma_total = t.rb_dmai.dmai + t.rb_dmao.tail;
    eprintln!(
        "[sdsc-rbtime] device exec cycles by op (of {exec_total} exec + {prep_total} prep + \
         {dma_total} dma cycles over {} compute CBs, {} forwards)",
        t.rb_cbs, t.rb_steps
    );
    let mut top: Vec<_> = t
        .rb_cycles
        .iter()
        .map(|(k, a)| (a.cycles.exec, *k, a))
        .collect();
    top.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (cyc, (rung, oi), a) in top.iter().take(20) {
        eprintln!(
            "[sdsc-rbtime]   op ({rung},{oi:<3}) {:>12} cyc exec  {:>9} cyc/cb  {:6} cbs  \
             prep {:>12}  {}",
            cyc,
            cyc / a.cycles.cbs.max(1),
            a.cycles.cbs,
            a.cycles.prep,
            a.label
        );
    }
    eprintln!(
        "[sdsc-rbtime]   dmai: {} cb, {} cyc ({} cyc/cb)  |  dmao: {} cb, {} cyc ({} cyc/cb)",
        t.rb_dmai.cbs,
        t.rb_dmai.dmai,
        t.rb_dmai.dmai / t.rb_dmai.cbs.max(1),
        t.rb_dmao.cbs,
        t.rb_dmao.tail,
        t.rb_dmao.tail / t.rb_dmao.cbs.max(1),
    );
}

/// The replay player's decomposition — cumulative since process start, on a
/// 256-step cadence. ⛔ ONE WRITE: the same single-`format!` discipline as
/// `[progverify]` — an abort from senlib's monitor thread takes the process
/// down with no unwinding, so a buffered line is a line that never existed.
/// This line is also the player's LIVENESS MARKER: a `RUST_LOG=debug` run
/// whose stderr never shows it replayed nothing. A plain `scr chat` (level
/// `info`) sees nothing — debug output is asked for, never imposed.
fn report_replay(t: &Timers) {
    let steps = t.replay_steps.max(1);
    let derives = t.replay_derives.max(1);
    debug!(
        "[sdsc-replay] {} step(s) replayed: {:.1}% from cached image(s) | {:.1} CB(s)/step | \
         lookup {:.1} us/step, submit {:.3} ms/step | {} derivation(s) at {:.1} ms each",
        t.replay_steps,
        100.0 * t.replay_hits as f64 / steps as f64,
        t.replay_cbs as f64 / steps as f64,
        1000.0 * t.replay_lookup_ms / steps as f64,
        t.replay_submit_ms / steps as f64,
        t.replay_derives,
        t.replay_derive_ms / derives as f64,
    );
}

/// The submit / prefix-ladder reports, emitted with the phase line.
fn report_phase_timers(compute_ms: f64) {
    let d = Diag::get();
    let mut t = timers();
    // WHERE THE COMPUTE PHASE'S TIME ISN'T: `compute` is wall time from the last H2D to the drain,
    // so it holds device work AND whatever the host spent feeding the stream. These say how much of
    // it the host owns, per launch — the number that decides whether a batch's launch count is the
    // cost.
    if d.submit_time && t.submit_calls > 0 {
        eprintln!(
            "[sdsc-phase]   host: {} launches ({} with a host fence call) | submit={:.2} ms \
             ({:.1} us/ea) prep={:.2} ms ({:.1} us/ea) | = {:.0}% of compute",
            t.submit_calls,
            t.host_fence_launches,
            t.submit_ms,
            1000.0 * t.submit_ms / t.submit_calls as f64,
            t.prep_ms,
            1000.0 * t.prep_ms / t.submit_calls as f64,
            100.0 * (t.submit_ms + t.prep_ms) / compute_ms.max(1e-9),
        );
        t.submit_ms = 0.0;
        t.prep_ms = 0.0;
        t.submit_calls = 0;
        t.host_fence_launches = 0;
    }
    // THE HARVEST, DRAIN-FREE: per-op device cycles the response blocks carried all along. This
    // section rides the phase line (turn `SCRATCHY_SDSC_RB_TIME` on WITH `phase_time` for the
    // per-forward view; alone, the report fires on the same 20k-CB cadence as `group_time`).
    if d.rb_time && t.rb_cbs > 0 {
        report_rb_time(&t);
    }
    // THE LADDER: T(j) is the mean time from a layer's first launch to the drain after group j, so
    // the RISE from one rung to the next is group j's own device time. A rung with a small rise is a
    // group the card finishes while the host is still submitting. Ragged rungs mean the backlog
    // assumption broke down for that sample and the rise is not readable — take more layers.
    if d.prefix_time && !t.prefix_ms.is_empty() {
        let mut prev = 0.0;
        let mut cur_len = 0usize;
        for ((len, oi), (ms, n, prog)) in &t.prefix_ms {
            if *len != cur_len {
                cur_len = *len;
                prev = 0.0;
                eprintln!(
                    "[sdsc-prefix] {cur_len}-group rung: cumulative ladder per call (rise = that \
                     group's device time)"
                );
            }
            let v = ms / *n as f64;
            eprintln!(
                "[sdsc-prefix]   op {oi:<3}  T={v:7.3} ms  dev={:+7.3} ms  n={n:<4}  {prog}",
                v - prev
            );
            prev = v;
        }
        t.prefix_ms.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A queued forward at `place` that launched `n` op CBs.
    fn queued(place: u64, n: usize) -> QueuedSeq {
        QueuedSeq {
            forward: RbForward(place),
            seq: (0..n).map(|i| Some(((n, i), format!("op{i}")))).collect(),
        }
    }

    /// A zip state with `forwards` queued, as `(place, CBs)`.
    fn zip_of(forwards: &[(u64, usize)]) -> RbZip<u32> {
        RbZip {
            queue: forwards.iter().map(|&(p, n)| queued(p, n)).collect(),
            ..RbZip::default()
        }
    }

    /// The ids each whole forward took, in the order the zip handed them out.
    fn ids(whole: Result<Vec<(Vec<u32>, RbSeq)>, ZipLoss>) -> Result<Vec<Vec<u32>>, ZipLoss> {
        whole.map(|w| w.into_iter().map(|(e, _)| e).collect())
    }

    /// ⭐ TWO PIPELINED FORWARDS WHOSE CBS ARRIVE ACROSS TWO DRAINS: the first drain holds all of
    /// forward 1 and part of forward 2, so forward 1 zips provisionally and forward 2 waits, and
    /// nothing is billed while forward 2 is still owed; the pick of forward 2 (the last opened)
    /// brings its rest, and both are billed with exactly their own ids, in id order whatever order
    /// the ring handed them in.
    #[test]
    fn two_pipelined_forwards_bill_at_the_pick_that_leaves_nothing_owed() {
        let mut zip = zip_of(&[(1, 3), (2, 2)]);
        let first = zip_whole(&mut zip, vec![12, 10, 11, 13], |&e| e, None, RbForward(2));
        assert_eq!(ids(first), Ok(vec![]));
        assert_eq!(
            zip.pending,
            vec![13],
            "forward 2's first CB waits for its second"
        );
        let second = zip_whole(&mut zip, vec![14], |&e| e, Some(RbForward(2)), RbForward(2));
        assert_eq!(ids(second), Ok(vec![vec![10, 11, 12], vec![13, 14]]));
        assert!(zip.pending.is_empty() && zip.queue.is_empty() && zip.provisional.is_empty());
    }

    /// ⭐ A FORWARD STILL PARTLY ON THE CARD STAYS QUEUED: a drain at a forward's start proves
    /// nothing retired, so a short forward waits rather than being skipped, and a pick of an
    /// EARLIER forward does not condemn it either. Nothing is billed while it is owed.
    #[test]
    fn a_forward_still_on_the_card_stays_queued() {
        let mut zip = zip_of(&[(1, 2), (2, 3)]);
        let at_start = zip_whole(&mut zip, vec![1, 2, 3], |&e| e, None, RbForward(2));
        assert_eq!(ids(at_start), Ok(vec![]));
        let at_pick_of_1 = zip_whole(&mut zip, vec![], |&e| e, Some(RbForward(1)), RbForward(2));
        assert_eq!(ids(at_pick_of_1), Ok(vec![]));
        assert_eq!(
            (zip.pending.len(), zip.queue.len()),
            (1, 1),
            "forward 2 is owed two CBs"
        );
        assert_eq!(zip.provisional.len(), 1);
        assert!(!zip.out_of_step);
    }

    /// ⭐ TOO MANY ENTRIES SKIP LOUDLY: a completed CB no launch recorded means attribution
    /// would be wrong, so nothing is billed, and with forwards still open the card is out of step.
    #[test]
    fn more_entries_than_launches_skips_loudly() {
        let mut zip = zip_of(&[(1, 2)]);
        let r = zip_whole(&mut zip, vec![1, 2, 3], |&e| e, None, RbForward(1));
        assert_eq!(
            r.map(|_| ()),
            Err(ZipLoss::TooMany {
                entries: 3,
                owed: 2
            })
        );
        assert!(zip.pending.is_empty() && zip.queue.is_empty() && zip.out_of_step);
    }

    /// ⭐ A LOST ENTRY IS NEVER BILLED AS THE NEXT FORWARD'S. Forward 1 lost a CB (3 is gone) and
    /// forward 2's first CB (4) is already in, so at forward 1's pick forward 1 looks whole with
    /// `[1, 2, 4]`: a count cannot tell. Nothing is billed there. At forward 2's pick, the last
    /// opened, forward 2 is owed a CB that will never come, so the loss is found and nothing from
    /// either forward is billed. The forward after it bills in step.
    #[test]
    fn a_lost_entry_is_never_billed_as_the_next_forwards() {
        let mut zip = zip_of(&[(1, 3), (2, 2)]);
        let at_1s_pick = zip_whole(
            &mut zip,
            vec![1, 2, 4],
            |&e| e,
            Some(RbForward(1)),
            RbForward(2),
        );
        assert_eq!(
            ids(at_1s_pick),
            Ok(vec![]),
            "nothing is billed while forward 2 is owed"
        );
        let at_2s_pick = zip_whole(&mut zip, vec![5], |&e| e, Some(RbForward(2)), RbForward(2));
        assert_eq!(
            at_2s_pick.map(|_| ()),
            Err(ZipLoss::TooFew {
                forward: RbForward(2),
                entries: 1,
                owed: 2
            })
        );
        assert!(!zip.out_of_step, "every opened forward has retired");
        assert!(zip.pending.is_empty() && zip.queue.is_empty() && zip.provisional.is_empty());
        zip.queue.push_back(queued(3, 2));
        let next = zip_whole(
            &mut zip,
            vec![6, 7],
            |&e| e,
            Some(RbForward(3)),
            RbForward(3),
        );
        assert_eq!(ids(next), Ok(vec![vec![6, 7]]));
    }

    /// ⭐ A LOSS WITH FORWARDS STILL ON THE CARD ATTRIBUTES NOTHING UNTIL EVERY OPENED FORWARD HAS
    /// RETIRED: at forward 1's pick, forward 1 is short and forward 2 is still running, so the
    /// card is out of step; forward 3's start and forward 2's pick bill nothing; the pick of
    /// forward 3, the last opened, resumes, and forward 4 bills in step.
    #[test]
    fn a_loss_attributes_nothing_until_every_opened_forward_has_retired() {
        let mut zip = zip_of(&[(1, 3), (2, 2)]);
        let lost = zip_whole(
            &mut zip,
            vec![1, 2],
            |&e| e,
            Some(RbForward(1)),
            RbForward(2),
        );
        assert_eq!(
            lost.map(|_| ()),
            Err(ZipLoss::TooFew {
                forward: RbForward(1),
                entries: 2,
                owed: 3
            })
        );
        assert!(zip.out_of_step);
        zip.queue.push_back(queued(3, 2));
        let at_3s_start = zip_whole(&mut zip, vec![5], |&e| e, None, RbForward(3));
        assert_eq!(ids(at_3s_start), Ok(vec![]));
        let at_2s_pick = zip_whole(&mut zip, vec![6], |&e| e, Some(RbForward(2)), RbForward(3));
        assert_eq!(ids(at_2s_pick), Ok(vec![]));
        assert!(zip.out_of_step, "forward 3 is still owed");
        let at_3s_pick = zip_whole(&mut zip, vec![7], |&e| e, Some(RbForward(3)), RbForward(3));
        assert_eq!(ids(at_3s_pick), Ok(vec![]));
        assert!(!zip.out_of_step && zip.pending.is_empty() && zip.queue.is_empty());
        zip.queue.push_back(queued(4, 2));
        let next = zip_whole(
            &mut zip,
            vec![8, 9],
            |&e| e,
            Some(RbForward(4)),
            RbForward(4),
        );
        assert_eq!(ids(next), Ok(vec![vec![8, 9]]));
    }

    /// The smallest page a host maps — the tests' spelling of
    /// `scratchy_spyre_bundle::HOST_PAGE_BYTES`. The code's own page law goes through
    /// `page_cover` and never needs the bare size; the tests assert
    /// against it (alignment, born zeros past a page edge, the rounded-send property).
    const HOST_PAGE: usize = scratchy_spyre_bundle::HOST_PAGE_BYTES as usize;

    /// ⭐ THE SHADOW BUFFER'S OWN LAWS — everything the pre-mapped send rests on that a card
    /// is not needed for: page alignment (the vendor's pre-mapped contract), born zeros
    /// (mmap semantics — the pad extents a staging walk never touches still read as zero),
    /// and `Vec::resize`'s grow/shrink contract.
    #[test]
    fn a_host_buf_is_page_aligned_born_zero_and_resizes_like_a_vec() {
        let mut b = HostBuf::zeroed(3 * HOST_PAGE + 100).expect("mmap of a few pages");
        assert_eq!(b.len(), 3 * HOST_PAGE + 100);
        // Page alignment is the pre-mapped door's contract, so it is the type's contract.
        assert_eq!(
            b.as_ptr() as usize % HOST_PAGE,
            0,
            "the shadow buffer must be page-aligned for the pre-mapped door"
        );
        // Born zeros — every byte, including the mapping's whole page-rounded extent.
        assert!(b.iter().all(|&x| x == 0));
        assert_eq!(
            scratchy_spyre_bundle::page_cover(b.len() as u64) as usize,
            4 * HOST_PAGE
        );

        // Write, then grow: the prefix is carried, the tail is born zeros (Vec::resize's
        // contract, which `shadow_for_read`'s mirror-growth relies on).
        b[..7].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        b.resize(5 * HOST_PAGE).expect("growth by mremap or copy");
        assert_eq!(&b[..7], &[1, 2, 3, 4, 5, 6, 7]);
        assert!(b[7..].iter().all(|&x| x == 0));
        assert_eq!(b.len(), 5 * HOST_PAGE);

        // Shrink drops the tail; a regrown buffer does not remember it.
        b.resize(HOST_PAGE).expect("shrink");
        assert_eq!(&b[..7], &[1, 2, 3, 4, 5, 6, 7]);
        b.resize(2 * HOST_PAGE).expect("regrow");
        assert!(b[HOST_PAGE..].iter().all(|&x| x == 0));

        // The empty buffer is a value like any other: no mapping, reads as empty, and a
        // resize out of it is a fresh born-zero buffer.
        let mut e = HostBuf::empty();
        assert!(e.is_empty());
        e.resize(64).expect("resize out of empty");
        assert_eq!(&e[..], &[0u8; 64]);
        e.resize(0).expect("resize to empty");
        assert!(e.is_empty());
    }

    /// ⭐ THE STAGING SLOT'S OWN LAW — a bake may declare a segment of any byte size (the
    /// gemma-4 12b bf16 build's seg1 held 17,035,401,216 B — a whole 2 KiB page count, half a
    /// 4 KiB one), and the region it is born at must end on a whole page, so the boot ring's
    /// last window is whole pages. Pinned here without a card: `staging_extent` covers the
    /// slot, ends on a page, adds less than one, and leaves a whole-page slot as it is.
    #[test]
    fn a_staging_slot_is_born_at_whole_pages() {
        // The bake's own number, half a page past the last whole one.
        let seg = 17_035_401_216usize;
        assert_eq!(
            seg % (HOST_PAGE / 2),
            0,
            "the fixture's premise: 2 KiB-aligned"
        );
        assert_eq!(seg % HOST_PAGE, HOST_PAGE / 2, "…but not 4 KiB-aligned");
        let region = staging_extent(seg as u64) as usize;
        assert_eq!(
            region,
            scratchy_spyre_bundle::page_cover(seg as u64) as usize
        );
        assert_eq!(
            region % HOST_PAGE,
            0,
            "a {region} B region ends on a whole page"
        );
        assert!(
            (seg..seg + HOST_PAGE).contains(&region),
            "a {region} B region covers the {seg} B slot and adds less than a page"
        );
        assert_eq!(staging_extent(4 * HOST_PAGE as u64) as usize, 4 * HOST_PAGE);
    }

    /// The seat law: a bundle runs in a process only when both agree on the world — no window and
    /// no link, or the link's window exactly — and every disagreement refuses by name.
    #[test]
    fn a_bundle_runs_only_where_the_process_linked_its_window() {
        use bundle::collective::{Payload, RecvWindow, TpWorld, WireBytes};
        type W4 = TpWorld<4>;
        let at = |offset| RecvWindow::<W4>::new(offset, Payload::from(WireBytes::CAP)).unwrap();
        assert_eq!(RankSeat::<W4>::agree(None, None), Ok(()));
        assert_eq!(
            RankSeat::agree(Some(at(1 << 20)), Some(at(1 << 20))),
            Ok(())
        );
        assert_eq!(
            RankSeat::agree(Some(at(1 << 20)), None),
            Err(SeatRefusal::Unlinked)
        );
        assert_eq!(
            RankSeat::agree(None, Some(at(1 << 20))),
            Err(SeatRefusal::UnshardedBundle)
        );
        assert_eq!(
            RankSeat::agree(Some(at(2 << 20)), Some(at(1 << 20))),
            Err(SeatRefusal::WindowMoved {
                baked: at(2 << 20),
                linked: at(1 << 20)
            })
        );
    }

    /// A compile-time-named segment cannot be out of range, and a runtime one is checked.
    #[test]
    fn segment_indices_are_bounded() {
        assert_eq!(SEG_INTERMEDIATE.get(), 0);
        assert_eq!(SEG_WEIGHT.get(), 1);
        assert_eq!(SEG_KV.get(), 2);
        assert_eq!(SEG_MASK.get(), 3);
        assert!(SegIdx::checked(6).is_some());
        assert!(
            SegIdx::checked(7).is_none(),
            "seg7 is the PROGRAM segment, not a tensor segment"
        );
        assert!(SegIdx::checked(-1).is_none());
        assert_eq!(SegIdx::all().count(), NUM_SEGMENTS);
    }

    /// `Seg::known` is const-evaluated, so this is a compile-time proof rather than a test — the
    /// value exists only if the assert held.
    const _SEG6: SegIdx = SegIdx::known::<6>();

    /// ⭐ A PACKED BIND GOES OUT AS ITS OWN FLIT FOOTPRINT, ITS BYTES THE SEN RE-ENCODE, ITS PAD
    /// ZEROS: each run starts at the placement's own offset, covers the bind, and ends at the next
    /// flit; its bytes in the slot are `ieee_to_sen_bytes`' of the bound fp16 (the two-pass
    /// `f32_to_f16_le` → `ieee_to_sen_bytes`); the pad past the bind is zeros, as the
    /// device's boot fill is. Over lengths on both sides of the 128 B flit grid, so the end
    /// round-up moves, and at offsets already on the grid, so the start never does (a
    /// placement's own offset is a `FlitOffset` — on the grid by its mint).
    #[test]
    fn a_packed_bind_goes_out_as_its_flit_footprint() {
        type W = ktir_superdsc::collective::TpWorld<2>;
        let vals: Vec<f32> = (0..3000).map(|i| (i as f32 - 1500.0) * 0.37).collect();
        let ieee_vals = sen_convert::f32_to_f16_le(&vals);
        let mut pack = crate::step_stage::StepPack::<W, HostBuf>::new(HostBuf::empty());
        let cases = [
            (0u64, 1usize),
            (128, 2048),
            (4224, 3000),
            (8064, 64),
            (16384, 2048),
        ];
        // Bound in the reverse of their placement order: the pack lays them out as they land.
        let binds = cases.iter().enumerate().rev().map(|(k, &(offset, n))| {
            let placed = StepPlaced {
                id: bundle::PlaceId::Act(k as u32),
                seg: SEG_MASK,
                at: bundle::FlitOffset::mint(offset),
                src: crate::step_stage::StepSource::F16(&ieee_vals[..2 * n]),
            };
            (placed, crate::step_stage::Seat::<W>::Every)
        });
        pack.pack(binds).expect("mmap of the slot");
        let view = pack.view();
        let runs: Vec<_> = view.runs_for(None).collect();
        assert_eq!(runs.len(), cases.len(), "one run per bind");
        // Runs that sit end to end on the card sit end to end in the slot, so they go out as one
        // send: the binds at 128 (2048 values, 4096 B) and 4224 touch on the card.
        for w in runs.windows(2) {
            assert!(
                w[0].at.get() < w[1].at.get(),
                "the slot is in placement order"
            );
            if w[0].at.get() + w[0].len == w[1].at.get() {
                assert_eq!(
                    w[0].from + w[0].len as usize,
                    w[1].from,
                    "runs adjacent on the card are adjacent in the slot"
                );
            }
        }
        assert_eq!(runs[1].at.get() + runs[1].len, runs[2].at.get());
        for (r, &(offset, n)) in runs.iter().zip(&cases) {
            let len = n as u64 * 2;
            let (a, b) = flit_run(bundle::FlitOffset::mint(offset), len);
            assert_eq!(a, offset, "the run starts at the placement's own offset");
            assert_eq!(
                b,
                scratchy_target_spyre::lower_subtile_tape_to_superdsc::align128(offset + len),
                "the run ends at the next flit"
            );
            assert_eq!((r.at.get(), r.len), (a, b - a), "the run is the footprint");
            let bytes = view.bytes(r.from, r.len);
            let ieee = sen_convert::f32_to_f16_le(&vals[..n]);
            let mut two = vec![0u8; ieee.len()];
            sen_convert::ieee_to_sen_bytes(&ieee, &mut two);
            assert!(
                bytes[..len as usize] == two[..],
                "offset {offset} n {n}: the run's bytes differ from the two-pass convert"
            );
            assert!(
                bytes[len as usize..].iter().all(|&x| x == 0),
                "offset {offset} n {n}: the run's pad is not zeros"
            );
        }
        // The slot holds the step and no more: the runs laid end to end.
        assert_eq!(
            pack.packed_bytes() as u64,
            runs.iter().map(|r| r.len).sum::<u64>()
        );
    }

    /// ⭐ A SEED SITS ON ITS OWN CARD ONLY, AND A LATER BIND OF AN ID REPLACES THE EARLIER — a run
    /// seated on every card is every card's; one seated on a rank is that rank's alone; and a
    /// second bind of the same id on the same seat in one step leaves one run, the later bytes.
    #[test]
    fn a_seed_is_its_own_cards_and_a_rebind_replaces() {
        use crate::step_stage::StepSource;
        use ktir_superdsc::collective::Rank;
        type W = ktir_superdsc::collective::TpWorld<2>;
        let (r0, r1) = (Rank::<W>::of::<0>(), Rank::<W>::of::<1>());
        let place = |id, at, src| StepPlaced {
            id: bundle::PlaceId::Act(id),
            seg: SEG_MASK,
            at: bundle::FlitOffset::mint(at),
            src,
        };
        let mut pack = StepPack::<W, HostBuf>::new(HostBuf::empty());
        pack.pack(vec![
            (place(1, 0, StepSource::Words(&[1, 2])), Seat::Every),
            (place(2, 128, StepSource::Words(&[10])), Seat::Own(Some(r0))),
            (place(2, 128, StepSource::Words(&[11])), Seat::Own(Some(r1))),
            (place(1, 0, StepSource::Words(&[3, 4])), Seat::Every),
        ])
        .expect("mmap");
        let view = pack.view();
        let seen = |me| -> Vec<(bundle::PlaceId, Vec<u8>)> {
            view.runs_for(Some(me))
                .map(|r| (r.id, view.bytes(r.from, 8).to_vec()))
                .collect()
        };
        let words = |w: [u32; 2]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(
            seen(r0),
            vec![
                (bundle::PlaceId::Act(1), words([3, 4])),
                (bundle::PlaceId::Act(2), words([10, 0])),
            ],
            "rank 0: the later bind of the shared input, then its own seed, in placement order"
        );
        assert_eq!(
            seen(r1),
            vec![
                (bundle::PlaceId::Act(1), words([3, 4])),
                (bundle::PlaceId::Act(2), words([11, 0])),
            ],
            "rank 1: its own seed, never rank 0's"
        );
        assert!(view.binds(&bundle::PlaceId::Act(2), Some(r1)));
        assert!(!view.binds(&bundle::PlaceId::Act(3), Some(r1)));
        assert!(view.runs_for(Some(r0)).all(|r| r.raw), "words are raw");
    }

    /// Two steps on ONE image key: the first derives, the second hits the cache —
    /// and the hit arm must COUNT it. The cadence line's "% from cached" read 0.0
    /// forever because it didn't: 256 replayed steps off 4 derivations
    /// printed "0.0% from cached" on a live card.
    #[test]
    fn replay_image_cache_counts_its_hits() {
        let (hits, derives) = {
            let t = timers();
            (t.replay_hits, t.replay_derives)
        };
        let mut cache = StepImageCache::default();
        let key = StepImageKey {
            sel: BodySel::Rung(0),
        };
        let dummy = StepImage {
            data: std::sync::Arc::new(StepImageData {
                rows: vec![cb_plan::WalkCanvas::empty()],
                barrier: false,
            }),
        };
        assert!(
            cache.lookup_cached(&key).is_none(),
            "an empty cache has no image: the first step derives"
        );
        cache.note_derived(key.clone(), dummy, Instant::now());
        assert!(
            cache.lookup_cached(&key).is_some(),
            "the second step on the same key must hit the cache"
        );
        let t = timers();
        assert_eq!(t.replay_hits, hits + 1, "the hit arm counted it");
        assert_eq!(t.replay_derives, derives + 1);
    }

    /// The rbgap window takes the extreme WRITTEN TS slots per class: a CB whose slots hardware
    /// left zero never bounds it, and a class with no CBs is absent rather than zero-bounded —
    /// the inter-step gap differences consecutive forwards' windows, so a bogus zero would
    /// swallow the very window being measured.
    #[test]
    fn rbgap_window_bounds_only_written_slots() {
        use flex_rs::control_block_wire::{RB_NUM_BYTES, ResponseBlockWire, TS_SECTION};
        use flex_rs::dma::DmaDirection;
        use flex_rs::rb_telemetry::RbTiming;
        use flex_rs::scheduler::PipelineId;

        let rb = |ts: [u32; 5]| {
            let mut b = [0u8; RB_NUM_BYTES];
            for (i, w) in ts.iter().enumerate() {
                b[TS_SECTION + i * 4..TS_SECTION + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            ResponseBlockWire::from_bytes(&b)
        };
        let entry =
            |id: u64, pipeline: PipelineId, dma: Option<DmaDirection>, ts: [u32; 5]| RbTiming {
                source: 0,
                id,
                pipeline,
                dma,
                rb: rb(ts),
            };
        // A compute CB writes all five words (word1 == word0 per the measured layout); a D2H
        // crossing writes only words 3-4; one pathological CB writes nothing at all.
        let entries = vec![
            entry(1, PipelineId::Compute, None, [100, 100, 120, 200, 210]),
            entry(
                2,
                PipelineId::Compute,
                Some(DmaDirection::DeviceToHost),
                [0, 0, 0, 300, 340],
            ),
            entry(3, PipelineId::AsyncDmaI, None, [0; 5]),
        ];
        let all = rb_class_window(&entries, |_| true).unwrap();
        assert_eq!((all.first, all.last, all.n), (100, 340, 2));
        let compute = rb_class_window(&entries, |e| {
            matches!(e.pipeline, PipelineId::Compute) && e.dma.is_none()
        })
        .unwrap();
        assert_eq!((compute.first, compute.last, compute.n), (100, 210, 1));
        let d2h = rb_class_window(&entries, |e| e.dma == Some(DmaDirection::DeviceToHost)).unwrap();
        assert_eq!((d2h.first, d2h.last, d2h.n), (300, 340, 1));
        assert!(
            rb_class_window(&entries, |e| e.dma == Some(DmaDirection::HostToDevice)).is_none(),
            "an absent class is absent, not zero-bounded"
        );
    }
}
